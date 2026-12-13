# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Normalised prediction distribution errors (NPDE), as in the R package ``npde``.

The data are simulated ``n`` times from the fit with the same design (new units each time,
as for a VPC). For each measurement, ``pd`` is the fraction of its simulated values below
it: under the model, uniform on (0, 1). ``npd`` = Φ⁻¹(pd). For ``npde``, a unit's
measurements of one output are first decorrelated with the mean and covariance of their
simulated values (the inverse Cholesky factor, applied to the data and to every simulation
alike); the fraction below is then taken on the decorrelated values, so that under the model
the npde are independent standard normal, also within a unit (Brendel et al. 2006, Comets et
al. 2008). A fraction of 0 or 1 is set to 1/(2n) or 1 - 1/(2n).

A measurement below its limit (censored) has no value to compare (Nguyen et al. 2017, the R
package's ``cens.method = "cdf"``): its pd is drawn uniformly between 0 and the simulated
probability of being below its limit, and a value is imputed at that quantile of its
simulations; simulated values below the limit are imputed the same way, so that the
decorrelation sees no limit. ``blq="omit"`` leaves censored measurements out instead.
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pandas as pd
from scipy import linalg, stats

BLQ = ("cdf", "omit")


def discrepancies(yobs, ysim, *, censored=None, limit=None, blq: str = "cdf", rng=None):
    """pd, npd and npde of one unit's measurements of one output.

    ``yobs``: the measurements ``(k,)``; ``ysim``: their simulations ``(n, k)``;
    ``censored``: which are below their limit; ``limit``: each one's limit (NaN for none).
    Returns ``(pd, npde, mean)``: ``mean`` is that of the simulations (EPRED); ``npde`` is
    NaN where the simulations' covariance has no Cholesky factor (and for a censored
    measurement under ``blq="omit"``, where pd is NaN too)."""
    yobs = np.asarray(yobs, float)
    ysim = np.asarray(ysim, float)
    n, k = ysim.shape
    cens = np.zeros(k, bool) if censored is None else np.asarray(censored, bool)
    lim = np.full(k, np.nan) if limit is None else np.asarray(limit, float)
    mean = ysim.mean(axis=0)
    pd_ = np.mean(ysim < yobs[None], axis=0)
    yo, ys = yobs.copy(), ysim.copy()
    keep = np.ones(k, bool)
    if blq == "omit":
        keep = ~cens
        pd_[cens] = np.nan
    elif cens.any() or np.any(ysim < lim[None]):
        rng = np.random.default_rng() if rng is None else rng
        with np.errstate(invalid="ignore"):
            below = ysim < lim[None]  # NaN limit: never below
        ploq = below.mean(axis=0)
        srt = np.sort(ysim, axis=0)
        cols = np.flatnonzero(cens)
        pd_[cols] = rng.uniform(0.0, ploq[cols])
        yo[cols] = srt[np.minimum((pd_[cols] * n).astype(int), n - 1), cols]
        r, c = np.nonzero(below)
        at = np.minimum((rng.uniform(0.0, ploq[c]) * n).astype(int), n - 1)
        ys[r, c] = srt[at, c]
    pd_ = _clamp(pd_, n)
    npde = np.full(k, np.nan)
    if keep.any():
        o, s = yo[keep], ys[:, keep]
        m = s.mean(axis=0)
        try:
            if o.size == 1:
                do = (o - m) / s.std(ddof=1)
                ds = (s - m) / s.std(ddof=1)
            else:
                L = linalg.cholesky(np.cov(s, rowvar=False), lower=True)
                do = linalg.solve_triangular(L, o - m, lower=True)
                ds = linalg.solve_triangular(L, (s - m).T, lower=True).T
            npde[keep] = stats.norm.ppf(_clamp(np.mean(ds < do[None], axis=0), n))
        except (linalg.LinAlgError, ValueError):
            pass  # left NaN; counted by the caller
    return pd_, npde, mean


def _clamp(p, n):
    p = np.asarray(p, float).copy()
    p[p == 0] = 1 / (2 * n)
    p[p == 1] = 1 - 1 / (2 * n)
    return p


def tests(values) -> pd.DataFrame:
    """The R package's tests that values are standard normal: mean 0 (t-test), variance 1
    (chi-square, two-sided), normality (Shapiro–Wilk); and the global test, 3 × the
    smallest of the three p-values. As the R package reports them, the three p-values are
    Bonferroni-adjusted (× 3, at most 1)."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    m = len(v)
    if m < 3:
        raise ValueError(f"npde tests: need 3 values at least, got {m}.")
    p_mean = stats.ttest_1samp(v, 0.0).pvalue
    chi = v.var(ddof=1) * (m - 1)
    p_var = 2 * min(stats.chi2.cdf(chi, m - 1), stats.chi2.sf(chi, m - 1))
    with warnings.catch_warnings():  # scipy warns above 5000 values (p still computed)
        warnings.simplefilter("ignore", UserWarning)
        w, p_sw = stats.shapiro(v)
    raw = np.array([p_mean, p_var, p_sw], float)
    return pd.DataFrame(
        {
            "test": ["mean", "variance", "normality", "global"],
            "statistic": [float(v.mean()), float(v.var(ddof=1)), float(w), np.nan],
            "p": [*np.minimum(3 * raw, 1.0), min(1.0, 3 * raw.min())],
        }
    )


@dataclasses.dataclass
class NPDE:
    """Normalised prediction distribution errors: ``table`` (one row per measurement: the
    unit, TIME, link, DV, PRED, EPRED (the simulations' mean), pd, npd, npde, CENS),
    ``tests`` (per link and over all: mean, variance, normality and global p-values),
    ``plot()``."""

    table: pd.DataFrame
    tests: pd.DataFrame
    n: int
    blq: str = "cdf"
    failed: int = 0  # simulated studies whose model did not run, left out
    no_npde: int = 0  # units whose simulations had no Cholesky factor (npde NaN, npd kept)
    name: str = ""

    def __repr__(self) -> str:
        left = f", {self.failed} studies did not run (left out)" if self.failed else ""
        g = self.tests[self.tests.test == "global"]
        p = ", ".join(f"{r.link} {r.p:.3g}" for r in g.itertuples())
        return (f"<NPDE: {len(self.table)} measurements, {self.n} simulations{left}; "
                f"global test p: {p}; .table, .tests, .plot()>")  # fmt: skip

    def plot(self, fig=None):
        """npde against the standard normal: QQ plot, histogram, npde against TIME and
        against PRED (with 0 and ±1.96). Returns the figure."""
        from .results import _pyplot, _tight

        plt = _pyplot()
        t = self.table[np.isfinite(self.table.npde)]
        if fig is None:
            fig = plt.figure(figsize=(9.0, 7.0))
        ax = fig.subplots(2, 2).ravel()
        links = list(dict.fromkeys(t.link))
        v = np.sort(t.npde.to_numpy())
        q = stats.norm.ppf((np.arange(1, len(v) + 1) - 0.5) / len(v))
        ax[0].plot(q, v, "o", ms=3, alpha=0.7, color="#1f77b4")
        lo, hi = min(q.min(), v.min()), max(q.max(), v.max())
        ax[0].plot([lo, hi], [lo, hi], "-", color="0.4", lw=1)
        ax[0].set_xlabel("standard normal quantile")
        ax[0].set_ylabel("npde")
        ax[0].set_title("QQ plot", fontsize=9)
        ax[1].hist(v, bins="auto", density=True, color="#1f77b4", alpha=0.6)
        g = np.linspace(min(-4, v.min()), max(4, v.max()), 200)
        ax[1].plot(g, stats.norm.pdf(g), "-", color="0.3", lw=1.2)
        ax[1].set_xlabel("npde")
        ax[1].set_title("histogram, N(0, 1)", fontsize=9)
        for a, col in ((ax[2], "TIME"), (ax[3], "PRED")):
            for lhs in links:
                d = t[t.link == lhs]
                a.plot(d[col], d.npde, "o", ms=3, alpha=0.7, label=lhs)
            for h, style in ((0, "-"), (-1.96, "--"), (1.96, "--")):
                a.axhline(h, ls=style, color="0.4", lw=1)
            a.set_xlabel(col)
            a.set_ylabel("npde")
            a.set_title(f"npde against {col}", fontsize=9)
            if len(links) > 1:
                a.legend(fontsize=7)
        fig.suptitle(f"{self.name}: normalised prediction distribution errors", fontsize=11)
        _tight(fig)
        return fig


def npde(result, *, n: int = 1000, seed: int = 0, blq: str = "cdf",
         rtol: float | None = None, atol: float | None = None) -> NPDE:  # fmt: skip
    """NPDE of a fit (see the module): ``n`` simulated studies with new units, at the fit's
    solver tolerances unless ``rtol``/``atol`` say otherwise; after NUTS, each study takes
    the quantities of a different posterior draw. ``blq``: ``"cdf"`` (censored measurements
    imputed from the simulations) or ``"omit"``."""
    from .results import _vpc_tol, _vpc_xs, sdtab, simulate_studies

    if blq not in BLQ:
        raise ValueError(f"npde: blq is one of {', '.join(BLQ)}, got {blq!r}.")
    if isinstance(n, bool) or not isinstance(n, int) or n < 20:
        raise ValueError(f"npde: n is a whole number of simulations, 20 at least (1000 or "
                         f"more is usual), got {n!r}.")  # fmt: skip
    rng = np.random.default_rng(seed)
    obj = result.objective
    cond = getattr(obj, "_cond", obj)
    tol = _vpc_tol(obj, rtol, atol)
    xs = _vpc_xs(result, n, rng)
    ys, _ran, failed = simulate_studies(result.problem.name, obj, xs, rng, tol=tol)
    n_ran = n - failed
    base = sdtab(result)
    unit_col = base.columns[0]
    parts, no_npde = [], 0
    for lk in cond._links:
        lhs = lk["lhs"]
        for i, u in enumerate(cond._units):
            o = u.observations.get(lhs)
            if o is None:
                continue
            k = len(o.times)
            cens = np.zeros(k, bool) if o.censored is None else np.asarray(o.censored, bool)
            limit = np.full(k, np.nan) if o.below is None else np.asarray(o.below, float)
            yobs = np.where(cens, limit, np.asarray(o.values, float))
            pd_, nd, mean = discrepancies(yobs, ys[lhs][:, i, :k], censored=cens, limit=limit,
                                          blq=blq, rng=rng)  # fmt: skip
            if np.isnan(nd[~cens if blq == "omit" else slice(None)]).any():
                no_npde += 1
            parts.append(pd.DataFrame({"EPRED": mean, "pd": pd_, "npde": nd}))
    sim = pd.concat(parts, ignore_index=True)
    table = base[[unit_col, "TIME", "link", "DV", "PRED"]].copy()
    table["EPRED"] = sim.EPRED.to_numpy()
    table["pd"] = sim.pd.to_numpy()
    table["npd"] = stats.norm.ppf(table.pd)
    table["npde"] = sim.npde.to_numpy()
    table["CENS"] = base.CENS.to_numpy()
    if no_npde:
        warnings.warn(f"npde: for {no_npde} unit(s) the simulated measurements' covariance "
                      "has no Cholesky factor (simulations far from the data, or measurements "
                      "that repeat each other); their npde are NaN, their npd are given.",
                      stacklevel=2)  # fmt: skip
    rows = []
    links = list(dict.fromkeys(table.link))
    for lhs in links + (["all"] if len(links) > 1 else []):
        v = table.npde if lhs == "all" else table.npde[table.link == lhs]
        t = tests(v)
        t.insert(0, "link", lhs)
        rows.append(t)
    return NPDE(table=table, tests=pd.concat(rows, ignore_index=True), n=n_ran, blq=blq,
                failed=failed, no_npde=no_npde, name=result.problem.name)  # fmt: skip
