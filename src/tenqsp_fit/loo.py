# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Leave-one-out cross-validation (PSIS-LOO), LOO-PIT and posterior predictive checks.

**What is held out** (``held out`` in the problem, or ``held_out=`` here): an observation,
an occasion, a unit (the default) or a column of whole units (a study, a lab). Every check
names it. A held-out unit or study is predicted as a *new* one: for each draw of the
population quantities its own parameter values are integrated out (importance sampling with
the unit's conditional distribution as proposal), never taken from its own posterior, which
saw its data. A held-out observation or occasion keeps its unit's own values (drawn with
the population quantities), an occasion's own effect integrated out.

**The draws.** After ``nuts``, the posterior draws (thinned to ``draws``). After
``laplace``, ``saem`` or ``optimize``, draws from the estimates' normal approximation (a
multivariate t on the estimation scale, from the covariance of the fit), weighted to the
likelihood (and the written priors) by importance sampling: each draw's -2LL is that of the
data with every unit's values integrated out, by importance sampling as for
``result.exact_m2ll()``. A flat prior on the estimation scale is implied where none is
written. With parameters that vary between units, each draw also takes every unit's values,
drawn from its importance draws by their weights.

**PSIS-LOO** (Vehtari, Gelman & Gabry 2017): for each held-out group the draws are
reweighted by 1 / its likelihood (times the draws' own weights after an approximate fit),
the largest ratios smoothed by a generalized Pareto fit (``arviz-stats``); the fit's shape
``k`` says whether the estimate holds (k <= 0.7). For groups with k > 0.7 the estimate is
replaced by an exact refit without the group (``refit``); when more groups exceed 0.7 than
K-fold has folds, by grouped K-fold cross-validation instead (fewer refits). ``elpd`` is
the expected log predictive density (higher is better), ``p_loo`` = lppd - elpd the
effective number of parameters; the SE of a sum over groups is sqrt(G) × the SD of its terms.

**LOO-PIT**: each measurement's probability integral transform under the prediction made
without its held-out group: the LOO weights' average of P(y_rep <= y), the error model's
normal CDF given each draw's prediction (for a new unit, with its values drawn from the
distribution between units). A censored measurement's PIT is drawn uniformly below the
probability of being under its limit. Under the model the PIT values are uniform.

**Posterior predictive checks**: statistics of each held-out group's measurements (by
unit, study or occasion; by unit when observations are held out), computed on the data and
on ``n`` replicate data sets with the same design. New units for a held-out unit or study,
the data's own units (their values from the posterior) for a held-out observation or
occasion. A replicated measurement below its limit is reported at the limit, as the data
are."""

from __future__ import annotations

import dataclasses
import time
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln, logsumexp

K_BAD = 0.7  # Pareto k above which PSIS-LOO does not hold
DRAWS = 400
SAMPLES = 100  # importance draws per draw of the population quantities
DF = 5.0  # the multivariate t proposal of an approximate fit
ADAPT = 2  # rounds of adapting that proposal at most
ADAPT_ESS = 0.25  # adapt while the draws' effective sample size is below this share
STATS = ("max", "min", "tmax", "last", "mean", "auc")
DEFAULT_STATS = ("max", "tmax", "last")


# ----------------------------------------------------------------------------- the groups
@dataclasses.dataclass
class _Held:
    kind: str  # "observation", "unit", "occasion" or "column"
    name: str  # as written: observation, ID, OCC, STUDY
    declared: bool


def held_out_of(result, held_out=None) -> _Held:
    """What is held out: ``held_out``, else the problem's ``held out`` line, else the unit."""
    p = result.problem
    declared = held_out is None and p._held_out is not None
    h = held_out if held_out is not None else p._held_out
    unit = p._unit
    if h is None:
        if unit is None:
            raise ValueError(
                f"{p.name}: no unit is named, so the data are one unit; hold out observations "
                "(held_out='observation', or held out observation in the problem)."
            )
        return _Held("unit", unit, False)
    if not isinstance(h, str):
        raise ValueError(f"held_out is observation or a column name, got {h!r}.")
    if h in ("experiment", "EXPERIMENT") and getattr(p, "_names", None):  # whole experiments
        from .experiments import own_quantities

        own = {e: own_quantities(result.names, e) for e in p._names}
        own = {e: q for e, q in own.items() if q}
        if own:
            listed = "; ".join(f"{e}: {', '.join(q)}" for e, q in own.items())
            raise ValueError(
                "held out experiment: an experiment's own quantities are known only from its "
                "own data, so the model cannot predict it without them "
                f"({listed}). Hold out its units or observations instead; to hold out whole "
                "experiments, share their error models by name (error conc ~ "
                "proportional(s)) and estimate nothing in one experiment only."
            )
        h = "EXPERIMENT"
    if h == "observation":
        return _Held("observation", h, declared)
    if h == unit:
        return _Held("unit", h, declared)
    if h == p._occasion:
        return _Held("occasion", h, declared)
    df = p._data.table
    if h not in df.columns:
        raise ValueError(f"held out {h}: not a column of the data (held out is observation, "
                         f"the unit, the occasion, or a column of whole units).")  # fmt: skip
    if unit is None:
        raise ValueError(f"held out {h}: no unit is named; hold out observation.")
    if (df.groupby(unit, sort=False)[h].nunique(dropna=False) > 1).any():
        raise ValueError(
            f"held out {h}: {h} changes within a unit; a held-out group is whole units, an "
            "occasion (name it with occasion) or an observation."
        )
    return _Held("column", h, declared)


def measurements(result) -> pd.DataFrame:
    """One row per measurement, in the order of ``result.tables()``'s sdtab: the unit (its
    index ``_u`` and id), the link (``_l``, ``link``), the position in the padded arrays
    (``_j``), TIME, DV, CENS, LIMIT, the data row (``_row``, from 0) and the occasion."""
    obj = result.objective
    cond = getattr(obj, "_cond", obj)
    rows = []
    for li, lk in enumerate(cond._links):
        lhs = lk["lhs"]
        for i, u in enumerate(cond._units):
            o = u.observations.get(lhs)
            if o is None:
                continue
            k = len(o.times)
            cens = np.zeros(k, bool) if o.censored is None else np.asarray(o.censored, bool)
            limit = np.full(k, np.nan) if o.below is None else np.asarray(o.below, float)
            starts = np.asarray(u.starts, float)
            occ = np.searchsorted(starts, np.asarray(o.times, float), side="right")
            for j in range(k):
                value = float(limit[j]) if cens[j] else float(o.values[j])
                row = int(o.rows[j]) - 1
                rows.append((i, u.id, li, lhs, j, float(o.times[j]), value, bool(cens[j]),
                             float(limit[j]), row, int(occ[j])))  # fmt: skip
    return pd.DataFrame(rows, columns=["_u", "unit", "_l", "link", "_j", "TIME", "DV", "CENS",
                                       "LIMIT", "_row", "_occ"])  # fmt: skip


def groups_of(result, held: _Held, meas: pd.DataFrame):
    """Each measurement's group (an index), the groups' labels and, per group, its units."""
    if held.kind == "observation":
        labels = [f"{r.unit}/{r.link}@{r.TIME:g}" for r in meas.itertuples()]
        g = np.arange(len(meas))
    elif held.kind == "unit":
        keys = meas._u.to_numpy()
        order = sorted(set(keys))
        g = np.searchsorted(order, keys)
        cond = getattr(result.objective, "_cond", result.objective)
        labels = [str(cond._units[i].id) for i in order]
    elif held.kind == "occasion":
        cond = getattr(result.objective, "_cond", result.objective)
        pairs = list(zip(meas._u, meas._occ, strict=True))
        order = sorted(set(pairs))
        index = {p: k for k, p in enumerate(order)}
        g = np.array([index[p] for p in pairs])

        def occ_label(i, o):
            u = cond._units[i]
            return f"{u.id}/{u.occasions[o] if u.occasions else o + 1}"

        labels = [occ_label(i, o) for i, o in order]
    else:
        df = result.problem._data.table
        values = df[held.name].to_numpy()[meas._row.to_numpy()]
        order = sorted(set(values), key=lambda v: (str(type(v)), v))
        index = {v: k for k, v in enumerate(order)}
        g = np.array([index[v] for v in values])
        labels = [str(v) for v in order]
    units = [sorted(set(meas._u[g == k])) for k in range(len(labels))]
    return g, labels, units


# ----------------------------------------------------------------------------- the draws
@dataclasses.dataclass
class Draws:
    X: np.ndarray  # (S, p) the quantities, on their own scale
    Z: np.ndarray | None  # (S, n, q) every unit's normal scores, or None
    lw: np.ndarray  # (S,) normalized log weights (all equal after nuts)
    source: str
    ll_units: np.ndarray | None = None  # (S, n) log p(y_i | X_s), values integrated out


def _measure_terms(result):
    """A function of (X (b, p), Z (b, n, q) or None) giving -2 log-density per measurement,
    per link (b, units, measurements), batched and compiled once."""
    obj = result.objective
    cond = getattr(obj, "_cond", obj)
    q = getattr(obj, "q", 0)

    if q:

        def terms(x, Z):
            preds = obj._preds(cond._model_params(x, Z))
            parts, _ = obj._local(x, preds)
            return tuple(t for t, _, _ in parts)
    else:

        def terms(x, Z):
            out = cond._terms(x, cond._run(cond._model_params(x)))
            return tuple(out[lk["lhs"]] for lk in cond._links)

    run = jax.jit(cond._tolerant(jax.vmap(terms), values=True))

    def F(X, Z=None):
        X = jnp.asarray(X, dtype=jnp.float64)
        if Z is None:
            Z = jnp.zeros((len(X), len(cond.units), max(q, 1)))
        out = []
        for a in range(0, len(X), 50):
            part = run(X[a : a + 50], jnp.asarray(Z[a : a + 50], dtype=jnp.float64), tol=cond._tol0)
            out.append([np.asarray(t) for t in part])
        return [np.concatenate([o[li] for o in out]) for li in range(len(cond._links))]

    return F


def _pointwise(T, meas):
    """Per measurement (b, M) -2 log-density from the per-link arrays ``T``."""
    out = np.empty((T[0].shape[0], len(meas)))
    for li in range(len(T)):
        sel = (meas._l == li).to_numpy()
        out[:, sel] = T[li][:, meas._u[sel].to_numpy(), meas._j[sel].to_numpy()]
    return out


def _thin(m: int, S: int) -> np.ndarray:
    return np.unique(np.linspace(0, m - 1, min(S, m)).round().astype(int))


def _unit_ll(result, X, samples, seed, keep=False, Z0=None, leave=None):
    """log p(y_i | X_s) per draw and unit (S, n) by importance sampling, each unit's values
    integrated out: per draw, a multivariate t at the units' conditional modes there with
    FOCE-I's curvature (and the distribution between units), common random numbers across
    draws. With ``keep``, also one set of every unit's scores per draw, drawn by the
    importance weights (S, n, q). ``Z0``: where the first mode search starts. With
    ``leave=(F, meas, g, G)`` (the measurements' terms function, the measurements, their
    groups), returns instead of the scores the log-likelihood of each unit without each group
    of its measurements (S, G), from the same draws (their weights over the group's
    density)."""
    from .saem import Runs, _importance_round

    obj = result.objective
    eng = Runs(obj)
    S = len(X)
    ll = np.empty((S, eng.n))
    Zk = np.empty((S, eng.n, eng.q)) if keep else None
    minus = np.empty((S, leave[3])) if leave is not None else None
    pick = np.random.default_rng(seed + 1)
    warm = np.zeros((eng.n, eng.q)) if Z0 is None else np.asarray(Z0, float)
    for s in range(S):
        x = np.asarray(X[s], float)
        try:
            m = np.asarray(obj.modes(x, warm))
            H = np.asarray(obj.curvature(jnp.asarray(obj._u(x)), m))
            cov = np.linalg.inv(H)
            if not (np.all(np.isfinite(m)) and np.all(np.isfinite(cov))):
                raise np.linalg.LinAlgError
            warm = m
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            m, cov = warm, np.broadcast_to(np.eye(eng.q), (eng.n, eng.q, eng.q))
        Zs, logw = _importance_round(eng, jnp.asarray(x), [(m, cov)], samples,
                                     np.random.default_rng(seed))  # fmt: skip
        ll[s] = logsumexp(logw, axis=0) - np.log(samples)
        if leave is not None:
            F, meas, g, G = leave
            T = -0.5 * _pointwise(F(np.repeat(x[None], samples, 0), Zs), meas)  # (M, meas)
            Tg = np.zeros((samples, G))
            np.add.at(Tg.T, g, T.T)
            unit = meas._u.to_numpy()
            gu = np.zeros(G, int)
            gu[g] = unit
            lw_minus = logw[:, gu] - Tg
            minus[s] = logsumexp(lw_minus, axis=0) - np.log(samples)
        if keep:
            w = np.exp(logw - logw.max(0))
            w = np.where(np.isfinite(w), w, 0.0)
            for i in range(eng.n):
                tot = w[:, i].sum()
                Zk[s, i] = Zs[pick.choice(samples, p=w[:, i] / tot if tot > 0 else None), i]
    return ll, (minus if leave is not None else Zk)


def draws_of(result, *, draws=DRAWS, samples=SAMPLES, seed=0, units=False, scores=False) -> Draws:
    """The draws of a fit (see the module): ``units``: with each unit's log-likelihood, its
    values integrated out; ``scores``: with every unit's scores."""
    from .optimize import to_x

    obj = result.objective
    q = getattr(obj, "q", 0)
    if result.method == "nuts":
        kept = np.asarray(result.kept_draws)
        flat = kept.reshape(-1, kept.shape[-1])
        idx = _thin(len(flat), draws)
        X = flat[idx]
        Z = None
        if q:
            Zall = np.asarray(result.unit_scores).reshape(-1, obj.n, q)
            Z = Zall[idx]
        out = Draws(X, Z, np.full(len(X), -np.log(len(X))), f"{len(X)} draws (NUTS)")
        if units:
            if q:
                out.ll_units, _ = _unit_ll(result, X, samples, seed, Z0=np.median(Zall, 0))
            else:
                out.ll_units = _units_from_terms(result, X)
        return out
    if result.status == "stopped":
        raise ValueError("a stopped fit (Ctrl-C) has no standard errors to draw from; refit.")
    cov_u = np.asarray(getattr(result, "cov_u", np.nan), float)
    u0 = np.asarray(obj._u(np.asarray(result.x, float)) if q else _u_of(result), float)
    free = np.flatnonzero(np.isfinite(np.diag(cov_u))) if cov_u.ndim == 2 else np.array([], int)
    if not len(free):
        raise ValueError(f"{result.problem.name}: the fit has no standard errors "
                         f"({result.covariance_status}); LOO after {result.method} draws from "
                         "them. Fix what the doctor reports, or sample with method "
                         "nuts.")  # fmt: skip
    C = cov_u[np.ix_(free, free)]
    sc = result.scales
    rng = np.random.default_rng(seed)
    comps = [(u0[free], C)]  # the proposal: t at the estimates, then adapted (see below)
    for rnd in range(ADAPT + 1):
        U, log_q = _t_mixture(comps, u0, free, draws, rng)
        X = np.asarray(jax.vmap(lambda v: to_x(v, sc))(jnp.asarray(U)))
        Z = None
        if q:
            ll, Z = _unit_ll(result, X, samples, seed, keep=scores, Z0=result.modes)
        else:
            ll = _units_from_terms(result, X)
        log_target = ll.sum(1) + _log_prior(result, X)
        lw = np.where(np.isfinite(log_target), log_target - log_q, -np.inf)
        lw -= logsumexp(lw)
        ess = 1.0 / np.sum(np.exp(2 * lw))
        if ess >= ADAPT_ESS * draws or rnd == ADAPT:
            break
        # the approximation is off (FOCE-I's estimates away from the exact likelihood's, or
        # its curvature): t at the weighted draws' mean and covariance, the first kept as a
        # defensive component
        w = np.exp(lw)
        m = w @ U[:, free]
        dv = U[:, free] - m
        cov = (w[:, None] * dv).T @ dv + 1e-10 * np.eye(len(free))
        comps = [(u0[free], C), (m, cov)]
    source = (f"{draws} draws from the estimates' normal approximation, importance-weighted"
              + (f" (proposal adapted {rnd}x)" if rnd else ""))  # fmt: skip
    return Draws(X, Z, lw, source, ll)


def _t_mixture(comps, u0, free, draws, rng):
    """Draws from a mixture of multivariate t (DF) on the estimation scale, the quantities
    ``free`` (the others held at ``u0``), with the mixture's log density. With two
    components the first (the estimates' own) has a share of 0.2."""
    share = np.array([1.0]) if len(comps) == 1 else np.array([0.2, 0.8])
    counts = np.floor(share * draws).astype(int)
    counts[-1] += draws - counts.sum()
    d = len(free)
    chol = [np.linalg.cholesky(c + 1e-12 * np.eye(d)) for _, c in comps]
    Y = np.empty((draws, d))
    a = 0
    for (m, _), Lc, n in zip(comps, chol, counts, strict=True):
        e = rng.standard_normal((n, d))
        w = rng.chisquare(DF, n) / DF
        Y[a : a + n] = m + (e @ Lc.T) / np.sqrt(w)[:, None]
        a += n
    parts = []
    for (m, _), Lc in zip(comps, chol, strict=True):
        z = np.linalg.solve(Lc, (Y - m).T).T
        const = gammaln((DF + d) / 2) - gammaln(DF / 2) - d / 2 * np.log(DF * np.pi)
        maha = np.sum(z**2, 1)
        parts.append(const - np.sum(np.log(np.diag(Lc))) - (DF + d) / 2 * np.log1p(maha / DF))
    log_q = logsumexp(np.stack(parts) + np.log(share)[:, None], axis=0)
    U = np.repeat(u0[None], draws, 0)
    U[:, free] = Y
    return U, log_q


def _u_of(result):
    from .optimize import to_u

    return np.asarray(to_u(np.asarray(result.x, float), result.scales))


def _units_from_terms(result, X):
    """log p(y_i | X_s) per draw and unit, no values that vary between units."""
    meas = measurements(result)
    T = _pointwise(_measure_terms(result)(X), meas)
    out = np.zeros((len(X), int(meas._u.max()) + 1))
    for i in range(out.shape[1]):
        out[:, i] = -0.5 * T[:, (meas._u == i).to_numpy()].sum(1)
    return out


def _log_prior(result, X):
    from .priors import written_penalty

    pen = written_penalty(result.problem, list(result.names), np.asarray(result.x0, float),
                          result.scales)  # fmt: skip
    if pen is None:
        return np.zeros(len(X))
    return np.asarray(jax.vmap(lambda x: -0.5 * pen(x))(jnp.asarray(X)))


# ----------------------------------------------------------------------------- pointwise
def group_loglik(result, d: Draws, held: _Held, meas, g, G, units_of, seed=0,
                 samples=SAMPLES):  # fmt: skip
    """log p(y_g | draw s) (S, G): for a held-out unit or study the units' values
    integrated out; for an observation the unit's own values (the draw's); for an occasion,
    its density given the unit's other measurements, log p(y_i | X) - log p(y_i without the
    occasion | X), both by importance sampling over the unit's values (its occasion effects
    included)."""
    S = len(d.X)
    if held.kind in ("unit", "column"):
        out = np.zeros((S, G))
        for k in range(G):
            out[:, k] = d.ll_units[:, units_of[k]].sum(1)
        return out
    q = getattr(result.objective, "q", 0)
    F = _measure_terms(result)
    if held.kind == "occasion" and q:
        unit_of = np.array([u[0] for u in units_of])
        ll, minus = _unit_ll(result, d.X, samples, seed, Z0=_start_modes(result),
                             leave=(F, meas, g, G))  # fmt: skip
        return ll[:, unit_of] - minus
    T = -0.5 * _pointwise(F(d.X, d.Z), meas)  # (S, M) log-density
    if held.kind == "observation":
        return T
    out = np.zeros((S, G))  # an occasion without values that vary: its terms
    np.add.at(out.T, g, T.T)
    return out


def _start_modes(result):
    if result.method == "nuts" and result.unit_scores is not None:
        return np.median(np.asarray(result.unit_scores).reshape(-1, *result.modes.shape), 0)
    return result.modes


def psis_loo(L, lw):
    """PSIS-LOO from the groups' log-likelihoods ``L`` (S, G) and the draws' normalized log
    weights ``lw`` (S,): elpd, lppd and Pareto k per group, and the LOO log weights (G, S)."""
    from arviz_stats.base import array_stats

    keep = np.isfinite(lw)  # a draw of weight 0 (its model did not run) is left out
    Lk = np.where(np.isfinite(L[keep]), L[keep], -1e300)
    lr = lw[keep][None, :] - Lk.T  # (G, S) log ratios
    lr = np.minimum(lr, np.max(lr[np.isfinite(lr)], initial=0.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # arviz-stats takes minus the log ratios (the log-likelihood, for plain draws)
        sm, k = array_stats.psislw(-lr, axis=-1)
    sm = np.asarray(sm)
    sm = sm - logsumexp(sm, axis=1, keepdims=True)
    full = np.full((L.shape[1], L.shape[0]), -np.inf)
    full[:, keep] = sm
    elpd = logsumexp(sm + Lk.T, axis=1)
    lppd = logsumexp(lw[keep][:, None] + Lk, axis=0)
    return elpd, lppd, np.asarray(k, float), full


# ----------------------------------------------------------------------------- refits
def _with_starts(problem, values: dict):
    """A copy of ``problem`` whose estimated quantities start at ``values`` (by name)."""
    from .problem import _Error, _Estimate
    from .results import _copy

    p = _copy(problem)
    params = []
    for dcl in problem._params:
        if isinstance(dcl, _Estimate) and dcl.dist is None and dcl.name in values:
            v = float(values[dcl.name])
            if dcl.bounds is not None:
                lo, hi = dcl.bounds
                v = min(max(v, lo + 1e-12 * (abs(lo) + 1)), hi - 1e-12 * (abs(hi) + 1))
            dcl = dataclasses.replace(dcl, start=v)
        elif isinstance(dcl, _Estimate) and dcl.dist is not None:
            args = tuple((k, float(values.get(f"{dcl.name}.{k}", v)) if isinstance(v, float) else v)
                         for k, v in dcl.dist.args)  # fmt: skip
            dcl = dataclasses.replace(dcl, dist=dataclasses.replace(dcl.dist, args=args))
        params.append(dcl)
    p._params = params
    p._correlations = [
        dataclasses.replace(c, start=float(values.get(f"corr({c.names[0]},{c.names[1]})",
                                                      c.start or 0.0)))
        if len(c.names) == 2 else c
        for c in problem._correlations
    ]  # fmt: skip
    errors = []
    for e in problem._errors:
        args = tuple(
            float(values.get(f"{e.lhs}.{qn}", a)) if isinstance(a, float) else a
            for qn, a in zip(e.model.quantities, e.model.args, strict=True)
        )
        errors.append(_Error(e.lhs, dataclasses.replace(e.model, args=args), origin=e.origin))
    p._errors = errors
    return p


HELD_COLUMN = "LOO__HELD"


def _without(result, rows_drop=None, meas_rows=None):
    """A copy of the problem without the data rows ``rows_drop`` (whole units), or with the
    measurements in data rows ``meas_rows`` left out (an ignore line on a marker column),
    starting from the fit's estimates."""
    from .problem import _Data, _Ignore, _Observe

    prob = result.problem
    if getattr(prob, "_source", None) is not None:  # several experiments: each one's table
        from .experiments import without

        p = _with_starts(without(prob, rows_drop, meas_rows, HELD_COLUMN), result.estimates)
        p._options = {**prob._options, "progress": "none", "starts": 1}
        return p
    p = _with_starts(prob, result.estimates)
    df = prob._data.table.copy()
    if rows_drop is not None:
        df = df.drop(index=df.index[rows_drop]).reset_index(drop=True)
    if meas_rows is not None:
        df[HELD_COLUMN] = 0
        df.loc[df.index[meas_rows], HELD_COLUMN] = 1
        cols = list(dict.fromkeys(x.column for x in prob._links if isinstance(x, _Observe)))
        p._links = [*prob._links, *(_Ignore(c, f"{HELD_COLUMN} == 1") for c in cols)]
    p._data = _Data(None, {}, df, "", None, origin=prob._data.origin)
    p._options = {**prob._options, "progress": "none", "starts": 1}
    return p


def _refit(result, rows_drop=None, meas_rows=None):
    from .fit import _fit

    return _fit(_without(result, rows_drop, meas_rows), with_se=result.method != "nuts")


def _refit_elpd(result, refit, held, meas, g, ks, units_of, *, draws, samples, seed):
    """log p(y_g | data without the groups ``ks``) for each group in ``ks``, from the refit:
    its draws, mapped onto the full data's units."""
    full_obj = result.objective
    q = getattr(full_obj, "q", 0)
    d = draws_of(refit, draws=draws, samples=samples, seed=seed, units=False,
                 scores=held.kind == "observation" and q > 0)  # fmt: skip
    rd = Draws(d.X, None, d.lw, d.source)
    if held.kind in ("unit", "column"):
        if q:
            # the held-out units under the refit's draws: their values integrated out
            rd.ll_units, _ = _unit_ll(result, d.X, samples, seed, Z0=result.modes)
        else:
            rd.ll_units = _units_from_terms(result, d.X)
    elif q:
        # the units of the refit's data in the full data's order (a held-out occasion or
        # observation leaves every unit in)
        ids = [u.id for u in getattr(refit.objective, "_cond", refit.objective)._units]
        pos = {v: i for i, v in enumerate(ids)}
        full_ids = [u.id for u in getattr(full_obj, "_cond", full_obj)._units]
        Z = np.zeros((len(d.X), len(full_ids), q))
        for i, v in enumerate(full_ids):
            if v in pos:
                Z[:, i] = d.Z[:, pos[v]]
        rd.Z = Z
    L = group_loglik(result, rd, held, meas, g, int(g.max()) + 1, units_of, seed, samples)
    return {k: float(logsumexp(rd.lw + L[:, k])) for k in ks}


# ----------------------------------------------------------------------------- LOO
@dataclasses.dataclass
class Loo:
    """Leave-one-out cross-validation of a fit (``result.loo()``): ``elpd`` (SE ``se``),
    ``p_loo``, ``table`` (per held-out group: measurements, elpd, Pareto k, how computed),
    ``pit`` (per measurement: LOO-PIT), ``compare(other)``, ``plot_k()``, ``plot_pit()``."""

    elpd: float
    se: float
    p_loo: float
    lppd: float
    table: pd.DataFrame
    pit: pd.DataFrame
    held: str
    held_kind: str
    source: str
    refitted: list
    kfold: int | None
    name: str = ""
    seconds: float = 0.0

    @property
    def bad(self) -> pd.DataFrame:
        """The groups with Pareto k > 0.7."""
        return self.table[self.table.pareto_k > K_BAD]

    def __repr__(self) -> str:
        G = len(self.table)
        what = {"unit": "units", "column": "groups", "occasion": "occasions",
                "observation": "observations"}[self.held_kind]  # fmt: skip
        new = " (as new units)" if self.held_kind in ("unit", "column") else ""
        lines = [f"<LOO of {self.name}: held out {self.held} ({G} {what}{new}), {self.source}",
                 f" elpd {self.elpd:.1f} (SE {self.se:.1f}), p_loo {self.p_loo:.1f}"]  # fmt: skip
        bad = self.bad
        if len(bad):
            names = ", ".join(map(str, bad.group[:6])) + (" ..." if len(bad) > 6 else "")
            if self.kfold:
                how = f"grouped {self.kfold}-fold cross-validation"
            elif self.refitted:
                how = "refitted exactly"
            else:
                how = "not refitted (refit=False)"
            lines.append(f" Pareto k > 0.7 for {len(bad)} {what} ({names}): {how}")
        else:
            lines.append(" Pareto k <= 0.7 for all")
        return "\n".join(lines) + "; .table, .pit, .compare(), .plot_k(), .plot_pit()>"

    def compare(self, other: Loo) -> pd.DataFrame:
        """The difference in elpd with ``other`` (a LOO of another model of the same data,
        the same held-out groups): positive favours this one. Its SE is from the groups'
        paired differences."""
        if not isinstance(other, Loo):
            raise TypeError("compare: give another LOO (other_result.loo()).")
        a, b = self.table, other.table
        if list(a.group) != list(b.group) or self.held != other.held:
            raise ValueError("compare: the two LOOs hold out different groups; hold out the "
                             "same (the same data and held_out).")  # fmt: skip
        diff = a.elpd.to_numpy() - b.elpd.to_numpy()
        se = float(np.sqrt(len(diff)) * diff.std(ddof=1)) if len(diff) > 1 else float("nan")
        return pd.DataFrame({"model": [self.name, other.name], "elpd": [self.elpd, other.elpd],
                             "se": [self.se, other.se],
                             "elpd_diff": [0.0, -float(diff.sum())],
                             "se_diff": [0.0, se]})  # fmt: skip

    def plot_k(self, ax=None):
        """Pareto k per held-out group, with the 0.7 line; refitted groups marked."""
        from .results import _pyplot, _tight

        plt = _pyplot()
        fig = None
        if ax is None:
            fig, ax = plt.subplots(figsize=(7.0, 3.2))
        t = self.table
        x = np.arange(len(t))
        ax.plot(x, t.pareto_k, "o", ms=4, color="#1f77b4")
        r = t.how != "PSIS"
        ax.plot(x[r], t.pareto_k[r], "o", ms=7, mfc="none", color="#d62728", label="refitted")
        ax.axhline(K_BAD, ls="--", color="0.4", lw=1)
        ax.set_xlabel(f"held-out group ({self.held})")
        ax.set_ylabel("Pareto k")
        if r.any():
            ax.legend(fontsize=7)
        if len(t) <= 40:
            ax.set_xticks(x, t.group, rotation=90, fontsize=6)
        ax.set_title(f"{self.name}: PSIS-LOO Pareto k", fontsize=10)
        if fig is not None:
            _tight(fig)
        return ax.figure

    def pit_test(self) -> tuple[float, float]:
        """The largest distance of the PIT values' ECDF from the uniform and its p-value
        (Kolmogorov–Smirnov; the values of one unit are not independent, so it is a guide)."""
        v = self.pit.pit.dropna().to_numpy()
        res = stats.kstest(v, "uniform")
        return float(res.statistic), float(res.pvalue)

    def plot_pit(self, ax=None):
        """The ECDF of the LOO-PIT values minus the uniform, with a simultaneous 95 % band
        (Kolmogorov–Smirnov). Above the band at low values: observations below the
        predictions (bias); an S shape: predictions too wide; the reverse S: too narrow."""
        from .results import _pyplot, _tight

        plt = _pyplot()
        fig = None
        if ax is None:
            fig, ax = plt.subplots(figsize=(5.0, 3.6))
        v = np.sort(self.pit.pit.dropna().to_numpy())
        n = len(v)
        grid = np.linspace(0, 1, 201)
        ecdf = np.searchsorted(v, grid, side="right") / max(n, 1)
        band = stats.kstwo.ppf(0.95, n) if n else np.nan
        ax.fill_between(grid, -band, band, color="0.85", label="95 % band")
        ax.plot(grid, ecdf - grid, "-", color="#1f77b4", lw=1.5)
        ax.axhline(0, color="0.4", lw=1)
        ax.set_xlabel("LOO-PIT")
        ax.set_ylabel("ECDF - uniform")
        ax.set_title(f"{self.name}: LOO-PIT ({n} measurements)", fontsize=10)
        ax.legend(fontsize=7)
        if fig is not None:
            _tight(fig)
        return ax.figure


def _pit(result, d: Draws, held, meas, sm, g, seed):
    """LOO-PIT per measurement: the LOO weights' average of the error model's CDF at the
    measurement, given each draw's prediction (a new unit's values drawn from the
    distribution between units, for a held-out unit or study)."""
    obj = result.objective
    cond = getattr(obj, "_cond", obj)
    q = getattr(obj, "q", 0)
    if any(lk["error"] is None for lk in cond._links):
        return np.full(len(meas), np.nan)
    rng = np.random.default_rng(seed + 7)
    X = jnp.asarray(d.X, dtype=jnp.float64)
    if q and held.kind in ("unit", "column"):
        E = rng.standard_normal((len(d.X), len(cond.units), q))
        Z = np.stack([E[s] @ np.linalg.cholesky(np.asarray(obj._R(d.X[s]))).T
                      for s in range(len(d.X))])  # fmt: skip
    else:
        Z = d.Z

    def one(x, z):
        P = cond._model_params(x, z) if q else cond._model_params(x)
        preds = cond._predictions(x, cond._run(P))
        return tuple((preds[lk["lhs"]], cond._sd(lk, x, preds[lk["lhs"]])) for lk in cond._links)

    run = jax.jit(cond._tolerant(jax.vmap(one), values=True))
    Zj = jnp.zeros((len(d.X), len(cond.units), 1)) if Z is None else jnp.asarray(Z)
    parts = []
    for a in range(0, len(d.X), 50):
        parts.append(jax.tree.map(np.asarray, run(X[a : a + 50], Zj[a : a + 50], tol=cond._tol0)))
    F = [np.concatenate([p[li][0] for p in parts]) for li in range(len(cond._links))]
    SD = [np.concatenate([p[li][1] for p in parts]) for li in range(len(cond._links))]
    f = _pointwise(F, meas)  # (S, M)
    sd = _pointwise(SD, meas)
    dv = meas.DV.to_numpy()
    cdf = stats.norm.cdf((dv[None] - f) / sd)
    W = np.exp(sm[g].T)  # (S, M): each measurement's group's LOO weights
    pit = np.sum(W * np.where(np.isfinite(cdf), cdf, 0.0), axis=0) / np.sum(W, axis=0)
    cens = meas.CENS.to_numpy()
    pit[cens] = rng.uniform(0.0, pit[cens])  # below the limit: uniform under its probability
    return pit


def loo(result, *, held_out=None, draws: int = DRAWS, refit="auto", k: int = 10,
        samples: int = SAMPLES, seed: int = 0) -> Loo:  # fmt: skip
    """PSIS-LOO of a fit, grouped by what is held out (see the module)."""
    if getattr(getattr(result.objective, "_cond", None), "groups", None) is not None:
        raise NotImplementedError(
            "loo with group levels (group STUDY, SITE) is not available yet: the units of a "
            "group are not independent, and a held-out unit would be predicted within its "
            "groups."
        )
    t0 = time.perf_counter()
    if result.method not in ("nuts", "laplace", "saem", "optimize"):
        raise ValueError(f"loo: not available after method {result.method}.")
    if refit not in ("auto", True, False):
        raise ValueError(f"loo: refit is 'auto', True or False, got {refit!r}.")
    for name, v, lo in (("draws", draws, 50), ("samples", samples, 20), ("k", k, 2)):
        if isinstance(v, bool) or not isinstance(v, int) or v < lo:
            raise ValueError(f"loo: {name} is a whole number, {lo} at least, got {v!r}.")
    held = held_out_of(result, held_out)
    obj = result.objective
    q = getattr(obj, "q", 0)
    meas = measurements(result)
    g, labels, units_of = groups_of(result, held, meas)
    G = len(labels)
    quiet = result.problem._options.get("progress") == "none"
    say = (lambda text: None) if quiet else (lambda text: print(text, flush=True))
    say(f"loo: held out {held.name} ({G} groups), {draws} draws ...")
    need_units = held.kind in ("unit", "column") or result.method != "nuts"
    need_scores = q > 0 and held.kind == "observation"
    d = draws_of(result, draws=draws, samples=samples, seed=seed, units=need_units,
                 scores=need_scores)  # fmt: skip
    L = group_loglik(result, d, held, meas, g, G, units_of, seed, samples)
    elpd, lppd, kk, sm = psis_loo(L, d.lw)
    how = np.array(["PSIS"] * G, dtype=object)
    bad = np.flatnonzero(kk > K_BAD)
    refitted, kfold = [], None
    if len(bad) and refit is not False:
        rows_of = _rows_of_groups(result, held, meas, g, units_of)
        exact = refit is True or len(bad) <= k  # K-fold only where it takes fewer refits
        n_fits = len(bad) if exact else min(k, G)
        each = float(getattr(result, "seconds", 0.0) or 0.0) + (time.perf_counter() - t0)
        plan = f"{n_fits} exact refits" if exact else f"grouped {n_fits}-fold cross-validation"
        say(f"loo: Pareto k > {K_BAD} for {len(bad)} of {G} groups: {plan}, about "
            f"{_duration(n_fits * each)} (refit=False skips them)")  # fmt: skip
        if exact:
            for j, kb in enumerate(bad):
                say(f"loo: refit {j + 1} of {len(bad)}, without {labels[kb]}")
                rf = _refit(result, **rows_of([kb]))
                elpd[kb] = _refit_elpd(result, rf, held, meas, g, [kb], units_of, draws=draws,
                                       samples=samples, seed=seed)[kb]  # fmt: skip
                how[kb] = "refit"
                refitted.append(labels[kb])
        else:
            kfold = min(k, G)
            folds = np.random.default_rng(seed).permutation(G) % kfold
            for f in range(kfold):
                say(f"loo: fold {f + 1} of {kfold}")
                ks = list(np.flatnonzero(folds == f))
                rf = _refit(result, **rows_of(ks))
                vals = _refit_elpd(result, rf, held, meas, g, ks, units_of, draws=draws,
                                   samples=samples, seed=seed)  # fmt: skip
                for kb in ks:
                    elpd[kb] = vals[kb]
                    how[kb] = f"fold {f + 1}"
    table = pd.DataFrame({"group": labels, "measurements": np.bincount(g, minlength=G),
                          "elpd": elpd, "pareto_k": kk, "how": how})  # fmt: skip
    pit = meas[["unit", "link", "TIME", "DV", "CENS"]].copy()
    pit["group"] = [labels[k] for k in g]
    pit["pit"] = _pit(result, d, held, meas, sm, g, seed)
    total = float(elpd.sum())
    se = float(np.sqrt(G) * elpd.std(ddof=1)) if G > 1 else float("nan")
    return Loo(elpd=total, se=se, p_loo=float(lppd.sum() - total), lppd=float(lppd.sum()),
               table=table, pit=pit, held=held.name, held_kind=held.kind, source=d.source,
               refitted=refitted, kfold=kfold, name=result.problem.name,
               seconds=time.perf_counter() - t0)  # fmt: skip


def _duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def _rows_of_groups(result, held, meas, g, units_of):
    """For the groups ``ks``: the keyword arguments of ``_refit`` that leave them out."""
    unit_col = result.problem._unit
    df = result.problem._data.table

    def rows(ks):
        if held.kind in ("unit", "column"):
            cond = getattr(result.objective, "_cond", result.objective)
            ids = {cond._units[i].id for kk in ks for i in units_of[kk]}
            keys = df[unit_col].map(lambda v: _plain(v))
            return {"rows_drop": np.flatnonzero(keys.isin({_plain(v) for v in ids}).to_numpy())}
        sel = np.isin(g, ks)
        return {"meas_rows": meas._row.to_numpy()[sel]}

    return rows


def _plain(v):
    from .units import plain_id

    return plain_id(v)


# ----------------------------------------------------------------------------- PPC
@dataclasses.dataclass
class PPC:
    """Posterior predictive checks (``result.ppc()``): ``table`` (per statistic: the data's
    median over groups, the replicates' median of it and 90 % interval, the two-sided
    posterior predictive p-value), ``groups`` (per group and statistic: the data's value and
    its quantile among the group's replicates), ``replicates`` (n, groups) per statistic,
    ``plot()``."""

    table: pd.DataFrame
    groups: pd.DataFrame
    replicates: dict
    held: str
    held_kind: str
    n: int
    name: str = ""
    failed: int = 0

    def __repr__(self) -> str:
        worst = self.table.sort_values("p").head(3)
        ps = ", ".join(f"{r.statistic} {r.p:.2g}" for r in worst.itertuples())
        kind = "new units" if self.held_kind in ("unit", "column") else "the data's units"
        return (
            f"<PPC of {self.name}: held out {self.held}, {self.n} replicates ({kind}); "
            f"{len(self.table)} statistics, smallest p: {ps}; .table, .groups, .plot()>"
        )

    def plot(self, fig=None):
        """Per statistic: the replicates' median over groups (histogram) with the data's
        (line); and the groups' quantiles of the data among their replicates (should be
        uniform)."""
        from .results import _pyplot, _tight

        plt = _pyplot()
        st = list(self.table.statistic)
        if fig is None:
            fig = plt.figure(figsize=(3.0 * len(st), 5.2))
        ax = fig.subplots(2, len(st), squeeze=False)
        for c, s in enumerate(st):
            rep = np.nanmedian(self.replicates[s], axis=1)
            obs = float(self.table.observed[self.table.statistic == s].iloc[0])
            ax[0, c].hist(rep[np.isfinite(rep)], bins="auto", color="#1f77b4", alpha=0.6)
            ax[0, c].axvline(obs, color="#d62728", lw=2)
            ax[0, c].set_title(s, fontsize=9)
            ax[0, c].set_xlabel("median over groups")
            qv = self.groups["quantile"][self.groups.statistic == s].dropna()
            ax[1, c].hist(qv, bins=np.linspace(0, 1, 11), color="0.6")
            ax[1, c].axhline(len(qv) / 10, color="0.3", lw=1, ls="--")
            ax[1, c].set_xlabel("quantile of the data in its replicates")
        fig.suptitle(
            f"{self.name}: posterior predictive checks (held out {self.held})", fontsize=11
        )
        _tight(fig)
        return fig


def _stat_fn(name):
    if name == "max":
        return lambda d: float(d.DV.max())
    if name == "min":
        return lambda d: float(d.DV.min())
    if name == "tmax":
        return lambda d: float(d.TIME.to_numpy()[np.argmax(d.DV.to_numpy())])
    if name == "last":
        return lambda d: float(d.DV.to_numpy()[np.argmax(d.TIME.to_numpy())])
    if name == "mean":
        return lambda d: float(d.DV.mean())
    if name == "auc":
        return lambda d: (
            float(np.trapezoid(d.DV.to_numpy(), d.TIME.to_numpy())) if len(d) > 1 else np.nan
        )
    raise ValueError(f"ppc: unknown statistic {name!r}; the built-in ones are "
                     f"{', '.join(STATS)}, or give a function of a group's "
                     "measurements.")  # fmt: skip


def _statistics(stat_spec, links):
    """[(label, function of a group's frame, link or None)]."""
    if stat_spec is None:
        stat_spec = list(DEFAULT_STATS)
    if isinstance(stat_spec, str):
        stat_spec = [stat_spec]
    items = stat_spec.items() if isinstance(stat_spec, dict) else [(s, s) for s in stat_spec]
    out = []
    for label, s in items:
        if isinstance(s, str):
            fn = _stat_fn(s)
            for lhs in links:
                out.append((f"{label}({lhs})" if len(links) > 1 else label, fn, lhs))
        elif callable(s):
            out.append((str(label), s, None))
        else:
            raise ValueError(f"ppc: a statistic is a built-in name ({', '.join(STATS)}) or a "
                             f"function of a group's measurements, got {s!r}.")  # fmt: skip
    return out


def ppc(result, stats_=None, *, held_out=None, n: int = 200, seed: int = 0) -> PPC:
    """Posterior predictive checks (see the module)."""
    if getattr(getattr(result.objective, "_cond", None), "groups", None) is not None:
        raise NotImplementedError(
            "ppc with group levels (group STUDY, SITE) is not available yet: the units of a "
            "group are not independent, and a held-out unit would be predicted within its "
            "groups."
        )
    from .results import _vpc_tol, simulate_studies

    if isinstance(n, bool) or not isinstance(n, int) or n < 20:
        raise ValueError(f"ppc: n is a whole number of replicates, 20 at least, got {n!r}.")
    held = held_out_of(result, held_out)
    obj = result.objective
    cond = getattr(obj, "_cond", obj)
    q = getattr(obj, "q", 0)
    meas = measurements(result)
    if held.kind == "observation":  # statistics by unit
        pg = _Held("unit", result.problem._unit or "unit", False)
        g, labels, _ = groups_of(result, pg, meas) if result.problem._unit else (
            np.zeros(len(meas), int), ["all"], None)  # fmt: skip
    else:
        g, labels, _ = groups_of(result, held, meas)
    links = list(dict.fromkeys(meas.link))
    specs = _statistics(stats_, links)
    conditional = held.kind in ("observation", "occasion") and q > 0
    d = draws_of(result, draws=n, samples=SAMPLES, seed=seed, units=False, scores=conditional)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(d.X), size=n, p=np.exp(d.lw - logsumexp(d.lw)))
    xs = d.X[idx]
    scores = d.Z[idx] if conditional else None
    tol = _vpc_tol(obj, None, None)
    ys, ran, failed = simulate_studies(result.problem.name, obj, xs, rng, tol=tol, scores=scores)
    n_ran = int(ran.sum())
    lim = meas.LIMIT.to_numpy()

    def values_of(r):  # replicate r's measurements in the order of ``meas``
        v = np.empty(len(meas))
        for li, lk in enumerate(cond._links):
            sel = (meas._l == li).to_numpy()
            v[sel] = ys[lk["lhs"]][r, meas._u[sel].to_numpy(), meas._j[sel].to_numpy()]
        with np.errstate(invalid="ignore"):
            below = v < lim
        return np.where(below, lim, v)

    G = len(labels)
    frames = [meas[g == k] for k in range(G)]

    def stat_table(frame_of):
        out = np.full((len(specs), G), np.nan)
        for k in range(G):
            fr = frame_of(k)
            for si, (_, fn, lhs) in enumerate(specs):
                sub = fr if lhs is None else fr[fr.link == lhs]
                if len(sub):
                    try:
                        out[si, k] = float(fn(sub))
                    except (ValueError, IndexError, ZeroDivisionError):
                        out[si, k] = np.nan
        return out

    obs = stat_table(lambda k: frames[k])
    reps = np.empty((n_ran, len(specs), G))
    for r in range(n_ran):
        v = values_of(r)
        reps[r] = stat_table(lambda k, v=v: frames[k].assign(DV=v[g == k]))
    rows, grows = [], []
    for si, (label, _, _) in enumerate(specs):
        o = float(np.nanmedian(obs[si]))
        rep_med = np.nanmedian(reps[:, si], axis=1)
        rep_med = rep_med[np.isfinite(rep_med)]
        above = np.mean(rep_med > o) + 0.5 * np.mean(rep_med == o)
        p = float(min(1.0, 2 * min(above, 1 - above)))
        rows.append((label, o, float(np.median(rep_med)), float(np.quantile(rep_med, 0.05)),
                     float(np.quantile(rep_med, 0.95)), p))  # fmt: skip
        for k in range(G):
            rk = reps[:, si, k]
            rk = rk[np.isfinite(rk)]
            qv = (np.mean(rk < obs[si, k]) + 0.5 * np.mean(rk == obs[si, k])) if len(rk) else np.nan
            grows.append((labels[k], label, float(obs[si, k]),
                          float(np.median(rk)) if len(rk) else np.nan, float(qv)))  # fmt: skip
    table = pd.DataFrame(rows, columns=["statistic", "observed", "replicated", "lo90", "hi90", "p"])
    groups = pd.DataFrame(grows, columns=["group", "statistic", "observed", "replicated",
                                          "quantile"])  # fmt: skip
    return PPC(table=table, groups=groups,
               replicates={label: reps[:, si] for si, (label, _, _) in enumerate(specs)},
               held=held.name, held_kind=held.kind, n=n_ran, name=result.problem.name,
               failed=failed)  # fmt: skip
