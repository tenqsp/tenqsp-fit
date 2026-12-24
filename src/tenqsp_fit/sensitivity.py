# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Prior and likelihood sensitivity by power scaling, after ``method nuts``.

The posterior draws are reweighted as if the prior, or the likelihood, were raised to a power
alpha near 1 (0.99 and 1.01), the weights smoothed by Pareto-smoothed importance sampling; no
refit. A quantity's sensitivity is how far its distribution moves, the cumulative
Jensen-Shannon distance between the reweighted and the original draws per unit of log2 alpha
(Kallioinen, Paananen, Buerkner & Vehtari 2024, Stat Comput 34:57; the R package priorsense;
computed with ``arviz_stats``). Above 0.05 a quantity is sensitive.

**What is scaled.** The prior: every quantity's prior (written or by default), the LKJ
priors of correlations and the prior factors. The likelihood: the data's, given the units'
values; the distribution of the units' values between units is neither, as in priorsense.

**Against the prior.** A quantity whose posterior is its prior (95 % width at least 80 % of
the prior's, median within a quarter of the prior's SD of its median) is reported as
following its prior, whatever its likelihood sensitivity: the data say little about it, and
for such a quantity the draws' autocorrelation inflates the likelihood sensitivity. One with
5 % of its draws beyond its prior's 0.5 % or 99.5 % quantile is reported as held at the edge
of its prior.

**The log densities per draw** come from the sampler's own log density, less the parts that
need no model run, so no draw is solved again for the quantities. Named predictions are solved
at up to ``draws`` of the draws.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

THRESHOLD = 0.05  # priorsense's: sensitivity above this is reported
ALPHAS = (0.99, 1.01)
EDGE = 0.005  # a draw beyond the prior's 0.5 % or 99.5 % quantile is at its edge
EDGE_SHARE = 0.05  # flagged when this share of the draws is there
DRAWS = 1000  # named predictions: at most this many draws are solved

CONFLICT = "prior-data conflict?"
PRIOR_DECIDES = "the prior decides it (weak likelihood)"


def k_limit(S: int) -> float:
    """The Pareto k above which PSIS is unreliable with S draws (Vehtari et al. 2024)."""
    return min(1.0 - 1.0 / math.log10(S), 0.7)


@dataclass
class PriorSensitivity:
    """``result.prior_sensitivity()``: per quantity and named prediction, its prior and
    likelihood sensitivity and the diagnosis; ``pareto_k`` of the two reweightings."""

    table: pd.DataFrame
    pareto_k: dict
    n: int
    n_predictions: int
    threshold: float = THRESHOLD
    notes: list = field(default_factory=list)

    def lines(self) -> list[str]:
        out = []
        for r in self.table.itertuples():
            what = [d for d in (r.diagnosis, r.edge) if d]
            out.append(f"{r.name}: prior {r.prior:.3f}, likelihood {r.likelihood:.3f}"
                       + (f"; {'; '.join(what)}" if what else ""))  # fmt: skip
        k = self.pareto_k
        lim = k_limit(self.n)
        ok = all(v <= lim for v in k.values())
        out.append(f"Pareto k {k['prior']:.2f} (prior), {k['likelihood']:.2f} (likelihood): "
                   + ("the reweighting is reliable" if ok else
                      f"above {lim:.2f}, the reweighting is unreliable; the values above are "
                      "rough"))  # fmt: skip
        return out + list(self.notes)

    def flagged(self) -> pd.DataFrame:
        """The rows with a diagnosis or at the prior's edge."""
        t = self.table
        return t[(t.diagnosis != "") | (t.edge != "")]

    def to_dict(self) -> dict:
        return {"table": self.table.to_dict(orient="records"), "pareto_k": dict(self.pareto_k),
                "draws": self.n, "threshold": self.threshold}  # fmt: skip

    def __repr__(self) -> str:
        head = (f"prior sensitivity: power scaling of the priors and of the likelihood, "
                f"{self.n} draws, no refit")  # fmt: skip
        if self.n_predictions:
            head += f" (named predictions: {self.n_predictions} draws)"
        return "\n".join([head] + ["  " + s for s in self.lines()])


def log_densities(result) -> tuple[np.ndarray, np.ndarray]:
    """Per kept draw (chains x draws, flattened): the log prior and the log likelihood (the
    data's, given the units' values). From the sampler's log density per draw: -potential =
    log lik - (score density) + log prior + log Jacobian (- 1/2 |groups' scores|^2)."""
    from .nuts import _log_jacobian
    from .optimize import to_x

    post = result.posterior
    flat = np.asarray(result.flat_draws, float)
    flat = flat.reshape(-1, flat.shape[-1])
    lp = result.sample_stats.get("lp") if result.sample_stats else None
    if lp is None:  # method vi: no sampler kept it, so run the potential at each draw
        U = jax.jit(jax.vmap(post.potential))
        lp_all = -np.concatenate(
            [np.asarray(U(jnp.asarray(flat[a : a + 500])), float) for a in range(0, len(flat), 500)]
        )
    else:
        lp_all = np.asarray(lp, float).ravel()

    def parts(f):
        u, W = post.split(f)
        x = to_x(u, post.sc)
        Z = post.scores(x, W)
        prior = post.log_prior(x)
        rest = post.score_density(x, W, Z) - _log_jacobian(u, post.sc)
        if post.r:
            rest = rest + 0.5 * jnp.sum(f[post.p + post.n * post.q :] ** 2)
        return prior, rest

    run = jax.jit(jax.vmap(parts))
    pri, rest = [], []
    for a in range(0, len(flat), 500):
        p_, r_ = run(jnp.asarray(flat[a : a + 500]))
        pri.append(np.asarray(p_, float))
        rest.append(np.asarray(r_, float))
    prior = np.concatenate(pri) if pri else np.zeros(0)
    loglik = lp_all + np.concatenate(rest) - prior if rest else np.zeros(0)
    return prior, loglik


# arviz-stats changed ``power_scale_lw`` in 1.4: ``prob`` (the tail probability of the
# relative effective sample size) became required, where 1.3 held it at 0.05 inside, and the
# return became (log weights, Pareto k) where 1.3 gave the log weights alone. Both versions are
# accepted here, with prob=0.05 so the numbers are the same either way.
PS_PROB = 0.05


def _power_scale_lw(array_stats, logdens, alpha) -> tuple[np.ndarray, float | None]:
    """The log weights of power scaling by ``alpha``, and their Pareto k where the installed
    arviz-stats returns it (None otherwise: ``_weights`` then computes it)."""
    try:
        out = array_stats.power_scale_lw(logdens, alpha=alpha, prob=PS_PROB)
    except TypeError:  # arviz-stats < 1.4: no prob= argument, 0.05 inside
        out = array_stats.power_scale_lw(logdens, alpha=alpha)
    if isinstance(out, tuple):  # >= 1.4: the Pareto k comes with them
        lw, k = out
        return np.asarray(lw, float), float(np.max(np.asarray(k, float)))
    return np.asarray(out, float), None


def _weights(logdens: np.ndarray) -> tuple[list[np.ndarray], float]:
    """Normalized PSIS weights of power scaling by each alpha, and the larger Pareto k."""
    from arviz_stats.base import array_stats

    ws, ks = [], []
    for a in ALPHAS:
        lw, k = _power_scale_lw(array_stats, logdens, a)
        w = np.exp(lw - np.max(lw))
        ws.append(w / w.sum())
        if k is None:  # arviz-stats < 1.4 does not return it
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _, k = array_stats.psislw(-(a - 1.0) * logdens)  # minus the log ratios
            k = float(np.asarray(k))
        ks.append(k)
    return ws, max(ks)


def _sense(values: np.ndarray, w: list[np.ndarray]) -> float:
    from arviz_stats.base import array_stats

    v = np.asarray(values, float)[None, :]
    return float(array_stats.power_scale_sense(v, w[0][None, :], w[1][None, :],
                                               ALPHAS[0], ALPHAS[1]))  # fmt: skip


def _diagnosis(prior: float, lik: float) -> str:
    if prior >= THRESHOLD and lik >= THRESHOLD:
        return CONFLICT
    if prior >= THRESHOLD:
        return PRIOR_DECIDES
    return ""


FOLLOWS = 0.8  # posterior 95 % width over the prior's above this: it follows its prior
SHIFT = 0.25  # ... and its median within this many prior SDs of the prior's


def _width(v: np.ndarray) -> float:
    lo, hi = np.quantile(v, [0.025, 0.975])
    if lo > 0:
        return float(np.log(hi) - np.log(lo))
    return float(hi - lo)


def _edge(prior, values: np.ndarray) -> str:
    """What the posterior does against the prior: it follows the prior (the data say nothing,
    so its reach is the prior's; F3.7's propriety check), or its draws reach into the
    prior's outer 1 % (the data push it to the edge of its prior, which holds it there)."""
    q = prior.draw(np.random.default_rng(0), 20000)
    log = bool(np.all(q > 0) and np.all(values > 0))
    a, b = (np.log(values), np.log(q)) if log else (values, q)
    shift = abs(np.median(a) - np.median(b)) / (_width(q) / 3.92)
    if _width(values) >= FOLLOWS * _width(q) and shift <= SHIFT:
        how = "a default prior: its reach is arbitrary" if not prior.written else "as written"
        return (
            f"follows its prior (95 % width {_width(values) / _width(q):.0%} of the "
            f"prior's): the data say little about it; its spread is the prior's, {how}"
        )
    lo, hi = np.quantile(q, [EDGE, 1 - EDGE])
    below, above = float(np.mean(values < lo)), float(np.mean(values > hi))
    if max(below, above) < EDGE_SHARE:
        return ""
    side = "lower" if below > above else "upper"
    return (f"at the {side} edge of its prior ({max(below, above):.0%} of the draws beyond its "
            f"{'0.5' if side == 'lower' else '99.5'} % quantile): the data push it there and "
            "the prior holds it")  # fmt: skip


def prior_sensitivity(result, *, summaries=None, draws: int = DRAWS, seed: int = 0,
                      covariates=None) -> PriorSensitivity:  # fmt: skip
    """See the module. ``summaries``: named predictions too (True for the problem's predict
    lines and named prior factors, or a list as ``predict`` takes); solved at up to ``draws``
    of the posterior draws."""
    if not result.draw_based:
        raise ValueError(f"prior_sensitivity reweights posterior draws: it is for methods nuts "
                         f"and vi; this fit is {result.method}. A fit with written priors shows "
                         "them against the estimates in the passport.")  # fmt: skip
    prior_ld, lik_ld = log_densities(result)
    ok = np.isfinite(prior_ld) & np.isfinite(lik_ld)
    names = list(result.names)
    kept = np.asarray(result.kept_draws, float).reshape(-1, len(names))
    X = kept[ok]
    wp, kp = _weights(prior_ld[ok])
    wl, kl = _weights(lik_ld[ok])
    by_name = {p.name: p for p in getattr(result, "priors", None) or []}
    rows = []
    for i, n in enumerate(names):
        v = X[:, i]
        if np.ptp(v) == 0:
            continue
        sp, sl = _sense(v, wp), _sense(v, wl)
        edge = _edge(by_name[n], v) if n in by_name else ""
        # a posterior as wide as its prior: the prior decides it, whatever the likelihood's
        # sensitivity (which the draws' autocorrelation inflates for such a quantity)
        diag = PRIOR_DECIDES if edge.startswith("follows") else _diagnosis(sp, sl)
        rows.append({"name": n, "kind": "quantity", "prior": sp, "likelihood": sl,
                     "diagnosis": diag, "edge": edge})  # fmt: skip
    n_pred, notes = 0, []
    from .predict import POSTERIOR

    if summaries is not None and summaries is not False:
        from . import summaries as SM

        problem = result.problem
        asked = SM.chosen(problem, summaries, "prior_sensitivity")
        SM.check_outputs(problem, asked, "prior_sensitivity")
        chosen = SM.resolved(problem, asked, "prior_sensitivity")
        idx = np.unique(np.linspace(0, len(X) - 1, min(draws, len(X))).round().astype(int))
        values, failed = SM.compute(problem, result.objective, X[idx], POSTERIOR,
                                    np.random.default_rng(seed), chosen,
                                    covariates=covariates, who="prior_sensitivity",
                                    last=SM.last_time(problem))  # fmt: skip
        sub_p, sub_l = prior_ld[ok][idx], lik_ld[ok][idx]
        for s in chosen:
            v = np.asarray(values[s.name], float)
            good = np.isfinite(v)
            if good.sum() < 10 or np.ptp(v[good]) == 0:
                notes.append(f"{s.name}: too few runs succeeded ({int(good.sum())}).")
                continue
            wps, _ = _weights(sub_p[good])
            wls, _ = _weights(sub_l[good])
            sp, sl = _sense(v[good], wps), _sense(v[good], wls)
            rows.append(
                {
                    "name": s.name,
                    "kind": "named prediction",
                    "prior": sp,
                    "likelihood": sl,
                    "diagnosis": _diagnosis(sp, sl),
                    "edge": "",
                }
            )
        n_pred = len(idx)
    if (~ok).any():
        notes.append(f"{int((~ok).sum())} draws without a finite log density were left out.")
    cols = ["name", "kind", "prior", "likelihood", "diagnosis", "edge"]
    return PriorSensitivity(pd.DataFrame(rows, columns=cols), {"prior": kp, "likelihood": kl},
                            int(ok.sum()), n_pred, notes=notes)  # fmt: skip
