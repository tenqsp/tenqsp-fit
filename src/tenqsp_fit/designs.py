# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Candidate designs compared by the expected Fisher information.

A design (``tf.design(times=..., units=..., regimen=..., covariates=...)``) says when each
output is measured, in how many units, under which doses and for which covariate values;
what it does not give is the data's. Its expected standard errors come from the Fisher
information at the estimates (after a fit) or at the starting values (before one):

- **One set of parameters** (no variability between units): the measurements are normal
  around the predictions with the error model's SD.
- **Parameters that vary between units:** each unit's measurements are taken as jointly
  normal, mean the typical unit's prediction and covariance G R G' + diag(sd^2), where G is
  the predictions' derivative by the unit's normal scores at 0 and R their correlation: the
  first-order (FO) approximation PopED and PFIM use (Mentre, Mallet & Baccar 1997; Retout &
  Mentre 2003). Each term of the information comes from exact derivatives (JAX).

The information is on the estimation scales (log for a positive quantity); the standard
errors are carried to the quantities by the delta method and shown relative to the value
(the RSE, in %), as PopED does. With ``units=`` the data's units are taken as a sample of the
population: the information is theirs scaled to that many units. Censoring is left out (each
measurement counts as observed).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

GRID = 50  # candidate sampling times for the best added measurement
SINGULAR = 1e-10  # smallest over largest eigenvalue (correlation form) below this: singular


@dataclass(frozen=True)
class Design:
    """A candidate design (see the module). ``times``: one list for every output, or a dict
    by output; ``units``: how many; ``regimen``: a TenQSP regimen for every unit;
    ``covariates``: one value per covariate for every unit. None: the data's."""

    times: object = None
    units: int | None = None
    regimen: object = None
    covariates: dict | None = None

    def describe(self) -> str:
        parts = []
        if self.times is not None:
            t = self.times
            if isinstance(t, dict):
                parts.append("; ".join(f"{k} at {_times_text(v)}" for k, v in t.items()))
            else:
                parts.append(f"measured at {_times_text(t)}")
        if self.units is not None:
            parts.append(f"{self.units} units")
        if self.regimen is not None:
            from .predict import _regimen_text

            parts.append(_regimen_text(self.regimen))
        if self.covariates:
            parts.append(", ".join(f"{k} = {v:g}" for k, v in self.covariates.items()))
        return "; ".join(parts) or "the data's design"


def _times_text(t) -> str:
    return ", ".join(f"{float(v):g}" for v in t)


def design(*, times=None, units: int | None = None, regimen=None, covariates=None) -> Design:
    """A candidate design for ``compare_designs``: ``times`` (a list for every output, or a
    dict by output), ``units`` (how many), ``regimen`` (``tq.bolus(...)``, for every unit),
    ``covariates`` (a dict, one value each, for every unit). What is not given is the data's."""
    import tenqsp as tq

    if times is not None:
        items = times.items() if isinstance(times, dict) else [("", times)]
        for k, v in items:
            arr = np.asarray(v, float).ravel()
            if not len(arr) or not np.all(np.isfinite(arr)) or np.any(arr < 0):
                raise ValueError(f"design: times{' of ' + k if k else ''} are finite times "
                                 f"from 0, got {v!r}.")  # fmt: skip
        if isinstance(times, dict):
            times = {k: tuple(sorted(float(t) for t in v)) for k, v in times.items()}
        else:
            times = tuple(sorted(float(t) for t in times))
    if units is not None and (isinstance(units, bool) or not isinstance(units, int) or units < 1):
        raise ValueError(f"design: units is a positive whole number, got {units!r}.")
    if regimen is not None and not isinstance(regimen, tq.Regimen):
        raise TypeError(f"design: regimen is a TenQSP regimen (tq.bolus(...), "
                        f"tq.infusion(...)), got {type(regimen).__name__}.")  # fmt: skip
    if covariates is not None and not isinstance(covariates, dict):
        raise TypeError(f"design: covariates is a dict, e.g. {{'WT': 70}}, got "
                        f"{type(covariates).__name__}.")  # fmt: skip
    return Design(times, units, regimen, dict(covariates) if covariates else None)


# ----------------------------------------------------------------------------- information
class _Info:
    """The Fisher information of designs for one problem, at one point."""

    def __init__(self, problem, obj, x, sc):
        self.problem = problem
        self.obj = obj
        self.cond = getattr(obj, "_cond", obj)
        self.q = int(getattr(obj, "q", 0) or 0)
        self.x = np.asarray(x, float)
        self.sc = sc
        self.names = list(self.cond.names)
        from .optimize import to_u

        self.u = np.asarray(to_u(self.x, sc), float)

    # ---- the data's measurement times, per unit and link
    def data_times(self) -> list[list[np.ndarray]]:
        cond = self.cond
        out = []
        for lk in cond._links:
            idx = np.asarray(lk["idx"])
            m = np.asarray(lk["obs"], bool) | np.asarray(lk["cens"], bool)
            out.append([np.asarray(s.times, float)[idx[i][m[i]]]
                        for i, s in enumerate(cond._scenarios)])  # fmt: skip
        return out

    def _per_link(self, d: Design) -> list:
        """The design's times per link: None (the data's) or one array for every unit."""
        lhs = [lk["lhs"] for lk in self.cond._links]
        if d.times is None:
            if d.regimen is not None:
                raise ValueError("compare_designs: a new regimen needs its sampling times: "
                                 "design(times=..., regimen=...).")  # fmt: skip
            return [None] * len(lhs)
        per = d.times if isinstance(d.times, dict) else {k: d.times for k in lhs}
        bad = [k for k in per if k not in lhs]
        if bad:
            from .errors import nearest

            raise ValueError(f"compare_designs: '{bad[0]}' is not an output the fit measures."
                             f"{nearest(bad[0], lhs)} Its outputs: {', '.join(lhs)}.")  # fmt: skip
        if not any(per.get(k) for k in lhs):
            raise ValueError("compare_designs: the design measures nothing.")
        return [np.asarray(per.get(k, ()), float) for k in lhs]

    def runner(self, regimen, grid, covariates):
        """The information as a function of the masks (n, links x grid), compiled once: the
        model solved on ``grid`` for every unit (TenQSP's JAX backend: the information needs
        second derivatives), under ``regimen`` (None: each unit's own doses)."""
        from .optimize import to_x

        cond, q = self.cond, self.q
        tol = {"rtol": float(self.problem._options.get("rtol") or 1e-6)}
        if self.problem._options.get("atol") is not None:
            tol["atol"] = float(self.problem._options["atol"])
        reg = {} if regimen is None else {"regimen": regimen}
        scen = [s.replace(times=tuple(map(float, grid)), **reg) for s in cond._scenarios]
        fs = cond._sim.function(scen, wrt=cond._wrt_arg, check=False)
        n = len(cond.units)
        covs = None
        if covariates is not None:
            from .predict import _covariates

            given = _covariates(self.problem, covariates, who="compare_designs")
            covs = {k: jnp.full(n, v) for k, v in given.items()}
        from .likelihood import _floor

        def predict(x, Z):
            P = cond._model_params(x, Z, covs) if covs is not None else cond._model_params(x, Z)
            raw = fs(P, **tol)
            res = []
            for lk in cond._links:
                vals = [raw[k] for k in lk["names"]]
                if lk["transformed"]:
                    vals = [_floor(v, cond.floor) for v in vals]
                res.append(lk["fn"](*vals))
            return res

        def mean_cov(u, mask):
            x = to_x(u, self.sc)
            Z0 = jnp.zeros((n, q)) if q else None
            preds = predict(x, Z0)
            f = jnp.concatenate(preds, axis=1)
            pairs = zip(cond._links, preds, strict=True)
            sd = jnp.concatenate([cond._sd(lk, x, p) for lk, p in pairs], axis=1)
            V = jax.vmap(jnp.diag)(jnp.where(mask, sd, 1.0) ** 2)
            if q:

                def col(e):
                    d = jax.jvp(lambda Z: predict(x, Z), (Z0,), (jnp.broadcast_to(e, (n, q)),))
                    return jnp.concatenate(d[1], axis=1)

                G = jnp.where(mask[None], jax.vmap(col)(jnp.eye(q)), 0.0)  # (q, n, M)
                V = V + jnp.einsum("kim,kl,lij->imj", G, self.obj._R(x)[:q, :q], G)
            return jnp.where(mask, f, 0.0), V

        def info(mask):
            u = jnp.asarray(self.u)
            Jm, JV = jax.jacfwd(lambda v: mean_cov(v, mask))(u)
            _, V = mean_cov(u, mask)
            Vi = jnp.linalg.inv(V)
            F = jnp.einsum("imp,imk,ikr->pr", Jm, Vi, Jm)
            A = jnp.einsum("iab,ibcp->iacp", Vi, JV)  # V^-1 dV/du_p
            F = F + 0.5 * jnp.einsum("iabp,ibar->pr", A, A)
            return 0.5 * (F + F.T)

        return jax.jit(info)

    def masks(self, per_link, grid, add=None) -> np.ndarray:
        """(n, links x grid): where each unit is measured, per link: the design's times (the
        data's own where None), plus ``add`` for every output."""
        pos = {float(t): k for k, t in enumerate(grid)}
        n, T = len(self.cond.units), len(grid)
        own = self.data_times()
        out = []
        for li, times in enumerate(per_link):
            m = np.zeros((n, T), bool)
            for i in range(n):
                ts = own[li][i] if times is None else times
                m[i, [pos[float(t)] for t in ts]] = True
                if add is not None:
                    m[i, pos[float(add)]] = True
            out.append(m)
        return np.concatenate(out, axis=1)

    def grid(self, per_links, extra=()) -> np.ndarray:
        ts = set(map(float, extra))
        own = self.data_times()
        for per in per_links:
            for li, times in enumerate(per):
                if times is None:
                    for a in own[li]:
                        ts.update(map(float, a))
                else:
                    ts.update(map(float, times))
        return np.array(sorted(ts))

    def fim(self, d: Design) -> np.ndarray:
        """The information (p, p) on the estimation scales of the data's units under design
        ``d`` (not scaled to ``d.units``)."""
        per = self._per_link(d)
        grid = self.grid([per])
        run = self.runner(d.regimen, grid, d.covariates)
        return np.asarray(run(jnp.asarray(self.masks(per, grid))), float)

    def unmeasured(self, d: Design) -> list[str]:
        """The error-model quantities of the outputs design ``d`` does not measure."""
        per = self._per_link(d)
        out = []
        for lk, t in zip(self.cond._links, per, strict=True):
            if t is not None and not len(t):
                out += [n for n in self.names if n.startswith(lk["lhs"] + ".")]
        return out

    def errors(self, F: np.ndarray, skip=()) -> tuple[np.ndarray, float]:
        """Standard errors of the quantities (delta method from the estimation scales) and
        the smallest over the largest eigenvalue of F in correlation form, over the
        quantities not in ``skip`` (the error models of outputs the design does not
        measure: they get no information, and their rows are zero). A quantity with no
        information is decoupled from the rest (F is positive semi-definite), so the
        others' errors come from the rest of F; its own is inf."""
        from .optimize import to_x

        d = np.sqrt(np.clip(np.diag(F), 0, None))
        use = np.array([n not in skip for n in self.names])
        ok = (d > 0) & use
        ratio = 0.0
        se_u = np.full(len(F), np.inf)
        if ok.any():
            sub = F[np.ix_(ok, ok)]
            ev = np.linalg.eigvalsh(sub / np.outer(d[ok], d[ok]))
            r = float(max(ev[0], 0.0) / ev[-1]) if ev[-1] > 0 else 0.0
            if r > SINGULAR:
                se_u[ok] = np.sqrt(np.clip(np.diag(np.linalg.inv(sub)), 0, None))
            ratio = r if ok.sum() == use.sum() else 0.0
        se_u[~use] = np.nan
        jac = np.asarray(jax.jacfwd(lambda u: to_x(u, self.sc))(jnp.asarray(self.u)), float)
        dxdu = np.diag(jac) if jac.ndim == 2 else jac
        return np.abs(dxdu) * se_u, ratio


def _rse(names, x, se) -> list[float]:
    out = []
    for n, v, s in zip(names, x, se, strict=True):
        if n.startswith("corr("):
            out.append(float(s))  # an SE, not relative
        else:
            out.append(
                math.nan
                if math.isnan(s)
                else float(s / abs(v) * 100)
                if v != 0 and math.isfinite(s)
                else math.inf
            )
    return out


@dataclass
class DesignComparison:
    """``compare_designs``: per quantity, the expected RSE (%) by design (for a correlation,
    its SE), with the smallest eigenvalue ratio and the D-efficiency against the first."""

    table: pd.DataFrame
    designs: dict
    at: str
    population: bool
    unmeasured: list = field(default_factory=list)

    def __repr__(self) -> str:
        how = ("FO approximation of the population likelihood" if self.population
               else "measurements normal around the predictions")  # fmt: skip
        head = [f"expected standard errors by design (Fisher information at {self.at}; {how})"]
        for k, d in self.designs.items():
            head.append(f"  {k}: {d.describe()}")
        body = self.table.to_string(na_rep="-", float_format=lambda v: f"{v:.3g}")
        key = "RSE % (a correlation: its SE); inf: not determined"
        if self.unmeasured:
            key += (
                "; -: an output the design does not measure (D-efficiency without "
                f"{', '.join(self.unmeasured)})"
            )
        return "\n".join(head + [key] + ["  " + s for s in body.splitlines()])  # fmt: skip


def _setup(subject):
    """(problem, objective, x, scales, where) from a fit or a problem."""
    from .optimize import Result, fit_scales

    if isinstance(subject, Result):
        r = subject
        if r.problem._experiments or getattr(r.problem, "_groups", None):
            raise NotImplementedError("compare_designs: problems with experiments or groups "
                                      "are not covered yet.")  # fmt: skip
        obj = r.objective
        if getattr(obj, "_cond", obj) is not obj and not hasattr(obj, "_R"):
            obj = getattr(r, "posterior", obj)
        return r.problem, obj, np.asarray(r.x, float), r.scales, "the estimates"
    from .likelihood import objective

    problem = subject
    if problem._experiments or getattr(problem, "_groups", None):
        raise NotImplementedError("compare_designs: problems with experiments or groups are "
                                  "not covered yet.")  # fmt: skip
    problem.check()
    obj = objective(problem)
    x0 = np.asarray(obj.x0, float)
    sc = fit_scales(obj.names, x0, obj.bounds, obj.kinds)
    return problem, obj, x0, sc, "the starting values"


def _refuse_occasions(problem, cond):
    if getattr(problem, "_occasion", None) or getattr(cond, "n_occasions", 0):
        raise NotImplementedError("compare_designs: problems with occasions are not covered "
                                  "yet.")  # fmt: skip


def compare_designs(subject, designs: dict) -> DesignComparison:
    """See the module. ``subject``: a fit (at its estimates) or a problem (at its starting
    values); ``designs``: ``{name: tf.design(...)}``, None for the data's own design."""
    problem, obj, x, sc, at = _setup(subject)
    cond = getattr(obj, "_cond", obj)
    _refuse_occasions(problem, cond)
    if not isinstance(designs, dict) or not designs:
        raise TypeError("compare_designs: give a dict of designs, e.g. {'current': None, "
                        "'rich': tf.design(times=[...])}.")  # fmt: skip
    info = _Info(problem, obj, x, sc)
    n_data = len(cond.units)
    cols, fims, skipped = {}, {}, set()
    D = {k: (v if v is not None else Design()) for k, v in designs.items()}
    for k, d in D.items():
        if not isinstance(d, Design):
            raise TypeError(f"compare_designs: '{k}' is not a design (tf.design(...)).")
        F = info.fim(d) * ((d.units or n_data) / n_data)
        fims[k] = F
        skip = info.unmeasured(d)
        skipped |= set(skip)
        se, ratio = info.errors(F, skip)
        cols[k] = _rse(info.names, x, se) + [ratio]
    t = pd.DataFrame(cols, index=info.names + ["smallest eigenvalue ratio"])
    first = next(iter(fims.values()))
    # the D-efficiency over the quantities every design measures
    keep = [i for i, n in enumerate(info.names) if n not in skipped]
    p = len(keep)

    def logdet(F):
        s, v = np.linalg.slogdet(F[np.ix_(keep, keep)])
        return v if s > 0 else -np.inf

    l0 = logdet(first)
    t.loc["D-efficiency"] = [float(np.exp((logdet(F) - l0) / p)) if np.isfinite(l0) else math.nan
                             for F in fims.values()]  # fmt: skip
    return DesignComparison(t, D, at, bool(info.q), sorted(skipped, key=info.names.index))


# ----------------------------------------------------------------------------- remedies
PRIOR_SD = 0.5  # the prior a remedy tries: this SD on the estimation scale (sdlog for log)


def _rse_of(info, sc, x) -> np.ndarray:
    """RSE (%) of each quantity from the information ``info`` on the estimation scales (inf
    where it is singular); a correlation's SE."""
    from .optimize import to_u, to_x

    x = np.asarray(x, float)
    p = len(x)
    if p == 0:
        return np.zeros(0)
    d = np.sqrt(np.clip(np.diag(info), 0, None))
    if np.any(d <= 0):
        return np.full(p, np.inf)
    C = info / np.outer(d, d)
    ev = np.linalg.eigvalsh(0.5 * (C + C.T))
    if ev[-1] <= 0 or ev[0] / ev[-1] <= SINGULAR:
        return np.full(p, np.inf)
    se_u = np.sqrt(np.clip(np.diag(np.linalg.inv(info)), 0, None))
    u = jnp.asarray(to_u(x, sc))
    dxdu = np.diag(np.asarray(jax.jacfwd(lambda v: to_x(v, sc))(u), float).reshape(p, p))
    se = np.abs(dxdu) * se_u
    return np.where(np.abs(x) > 0, se / np.abs(x) * 100, np.inf)


def _fmt(v: float) -> str:
    return "not determined" if not math.isfinite(v) else f"{v:.3g} %"


def fix_and_prior(info, names, sc, x, who, prior_sd: float = PRIOR_SD) -> list[str]:
    """What fixing each quantity of a ridge, or giving it a prior, does to the expected RSE of
    the ridge's quantities (of every quantity, for a ridge of one), from the information
    ``info`` (estimation scales)."""
    idx = {n: k for k, n in enumerate(names)}
    shown = list(who) if len(who) > 1 else list(names)  # one quantity: what it does to all
    lines = []
    for q in who:
        k = idx[q]
        keep = [j for j in range(len(names)) if j != k]
        r = _rse_of(info[np.ix_(keep, keep)], [sc[j] for j in keep], np.asarray(x)[keep])
        rk = dict(zip([names[j] for j in keep], r, strict=True))
        txt = ", ".join(f"{o} {_fmt(rk[o])}" for o in shown if o != q)
        lines.append(f"fix {q}: {txt} (the value fixed carries its own error into them)")
        J = info.copy()
        J[k, k] += 1.0 / prior_sd**2
        r = dict(zip(names, _rse_of(J, sc, x), strict=True))
        unit = "sdlog" if sc[k][0] in ("log", "above", "below") else "SD on its scale"
        lines.append(f"a prior on {q} ({unit} {prior_sd:g}): "
                     + ", ".join(f"{o} {_fmt(r[o])}" for o in shown))  # fmt: skip
    return lines


@dataclass
class Remedies:
    """``result.remedies()``: per ridge the doctor found, what fixing a quantity, a prior on
    it, or one more sampling time would do to the expected RSEs."""

    ridges: list  # (quantities, lines)
    at: str

    def __repr__(self) -> str:
        if not self.ridges:
            return "remedies: the doctor found no ridge."
        out = [f"remedies for the ridges, with their expected consequences (Fisher information "
               f"at {self.at}):"]  # fmt: skip
        for who, lines in self.ridges:
            out.append(f"  {', '.join(who)}:")
            out += [f"    {s}" for s in lines]
        return "\n".join(out)


def remedies(result, *, prior_sd: float = PRIOR_SD, grid: int = GRID) -> Remedies:
    """For each ridge of the doctor: fixing each quantity, a prior on it, and the one added
    sampling time (every unit, every output; from ``grid`` times up to the last measurement)
    that helps most; the expected RSEs, from the Fisher information at the estimates."""
    problem, obj, x, sc, at = _setup(result)
    cond = getattr(obj, "_cond", obj)
    _refuse_occasions(problem, cond)
    ridges = [f for f in result.doctor().findings if f.check == "ridge"]
    info = _Info(problem, obj, x, sc)
    names = info.names
    if not ridges:
        return Remedies([], at)
    own = info.data_times()
    last = max(float(a.max()) for per in own for a in per if len(a))
    cands = np.linspace(last / grid, last, grid)
    per = [None] * len(cond._links)
    g = info.grid([per], cands)
    run = info.runner(None, g, None)
    base = np.asarray(run(jnp.asarray(info.masks(per, g))), float)
    out = []
    for f in ridges:
        who = [n for n in f.evidence.get("quantities", []) if n in names]
        lines = fix_and_prior(base, names, sc, x, who, prior_sd)
        shown = list(who) if len(who) > 1 else list(names)  # as fix_and_prior shows them
        pos = [names.index(n) for n in shown]
        best, best_t = math.inf, None
        for t in cands:
            F = np.asarray(run(jnp.asarray(info.masks(per, g, add=t))), float)
            r = _rse_of(F, sc, x)[pos]
            worst = float(np.max(r))
            if worst < best:
                best, best_t = worst, t
        if best_t is None or not math.isfinite(best):
            lines.append("one more sampling time (every unit) does not determine them: the "
                         "ridge is structural for this design; change what is measured or "
                         "dosed.")  # fmt: skip
        else:
            F = np.asarray(run(jnp.asarray(info.masks(per, g, add=best_t))), float)
            r = dict(zip(names, _rse_of(F, sc, x), strict=True))
            lines.append(f"one more sampling time at {best_t:.3g} (every unit, every output): "
                         + ", ".join(f"{o} {_fmt(r[o])}" for o in shown))  # fmt: skip
        out.append((who, lines))
    return Remedies(out, at)
