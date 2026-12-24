# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""What a fit gives after the table (the ``Result`` methods call these):

- **Tables** as NONMEM's: per measurement (sdtab: DV, PRED, IPRED, IWRES, censoring) and per
  unit (patab: scores, values, covariates).
- **Goodness of fit**: DV against PRED and IPRED, IWRES against time and IPRED; each unit's
  measurements with its curves.
- **VPC** (visual predictive check): the data's percentiles over time against those of
  data simulated from the fit with the same design (doses, times, limits), new units each
  time (marginal).
- **Profile likelihood**: one quantity held at values around its estimate, the others
  refitted; the 95 % interval is where -2LL is within 3.84 of its minimum.
- **save**: the problem, every table, the trace, plots and what reproduces the run.

Words: PRED is the prediction of the typical unit (normal scores 0); IPRED the unit's own
(its conditional modes, NONMEM's EBEs); IWRES = (DV - IPRED)/sd, sd from the error model at
IPRED. Without parameters that vary between units, PRED = IPRED. A censored measurement has
no DV; it is shown at its limit.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import platform
import re
import sys
import threading
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from .experiments import per_measurement, per_unit

CHI2_95 = 3.841458820694124  # chi-square, 1 degree of freedom, 95 %


# ----------------------------------------------------------------------------- helpers
def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        raise ImportError(
            "plots need matplotlib: pip install matplotlib (or tenqsp-fit[plot])."
        ) from None
    return plt


def _cond(result):
    """The likelihood given the units' values (for laplace, the Laplace objective's)."""
    obj = result.objective
    return getattr(obj, "_cond", obj)


def _modes(result):
    return getattr(result, "modes", None)


def _unit_column(result) -> str:
    return result.problem._unit or "unit"


def _xs(result):
    return jnp.asarray(result.x, dtype=jnp.float64)


# ----------------------------------------------------------------------------- tables
def sdtab(result, npde=None) -> pd.DataFrame:
    """One row per measurement: the unit, TIME, the link (``observe`` line), DV, PRED,
    IPRED, IWRES, CENS (1 if censored) and LIMIT (its limit, for a censored link); with
    ``npde`` (the result of ``npde()`` for this fit), also EPRED, pd, npd and npde."""
    cond, x = _cond(result), _xs(result)
    Z = _modes(result)
    ipred = cond._predictions(x, cond._fs(cond._model_params(x, None if Z is None else Z)))
    pred = cond._predictions(x, cond._fs(cond._model_params(x, None)))
    rows = []
    for lk in cond._links:
        lhs = lk["lhs"]
        for i, u in enumerate(cond._units):
            o = u.observations.get(lhs)
            if o is None:
                continue
            k = len(o.times)
            f = jnp.asarray(ipred[lhs])[i, :k]
            sd = np.asarray(cond._sd(lk, x, f)) if lk["error"] else np.full(k, np.nan)
            cens = np.zeros(k, bool) if o.censored is None else np.asarray(o.censored, bool)
            limit = np.full(k, np.nan) if o.below is None else np.asarray(o.below, float)
            dv = np.where(cens, np.nan, np.asarray(o.values, float))
            f = np.asarray(f)
            rows.append(
                pd.DataFrame(
                    {
                        "unit": u.id,
                        "TIME": np.asarray(o.times, float),
                        "link": lhs,
                        "DV": dv,
                        "PRED": np.asarray(pred[lhs])[i, :k],
                        "IPRED": f,
                        "IWRES": (dv - f) / sd,
                        "CENS": cens.astype(int),
                        "LIMIT": limit,
                    }
                )
            )
    out = pd.concat(rows, ignore_index=True)
    if npde is not None:
        t = npde.table
        if len(t) != len(out) or not np.array_equal(t.TIME.to_numpy(), out.TIME.to_numpy()):
            raise ValueError("sdtab: npde= is the result of npde() for this fit.")
        for col in ("EPRED", "pd", "npd", "npde"):
            out[col] = t[col].to_numpy()
    out = out.rename(columns={"unit": _unit_column(result)})
    return per_measurement(out, result.problem, _unit_column(result))


def patab(result) -> pd.DataFrame:
    """One row per unit: its normal scores (``z(CL)``, with parameters that vary), the
    varying quantities, the model parameters the fit sets, and the covariates the fit uses."""
    cond, x = _cond(result), _xs(result)
    Z = _modes(result)
    env = cond._unit_values(x, None if Z is None else jnp.asarray(Z))
    table = {"unit": list(cond.units)}
    varying = [name for name, _ in getattr(cond, "varying", ())]
    if Z is not None:
        table.update({f"z({name})": np.asarray(Z)[:, k] for k, name in enumerate(varying)})
    for n in [*varying, *getattr(cond, "_wrt_named", cond._wrt)]:
        if n not in table:
            table[n] = np.asarray(env[n])
    if Z is not None and getattr(cond, "iov", ()):
        table.update(cond.occasion_values(x, Z))
    if getattr(cond, "groups", None) is not None:
        from .groups import unit_columns

        table.update(unit_columns(cond, Z))
    for c in result.problem._covariates():
        table[c] = [u.covariates[c] for u in cond._units]
    out = pd.DataFrame(table)
    return per_unit(out, result.problem, cond).rename(columns={"unit": _unit_column(result)})


def write_tables(result, folder, npde=None) -> dict:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tables = {"sdtab": sdtab(result, npde=npde), "patab": patab(result)}
    for name, df in tables.items():
        df.to_csv(folder / f"{name}.csv", index=False)
    return tables


# ----------------------------------------------------------------------------- goodness of fit
def plot_gof(result, fig=None):
    """One row per link: DV against PRED (with parameters that vary) and IPRED, with the
    line of identity; IWRES against TIME and against IPRED, with 0 and +-2. Censored values
    are crosses at their limit (DV panels only). ``fig``: a figure (or subfigure) to draw in."""
    plt = _pyplot()
    tab = sdtab(result)
    links = list(dict.fromkeys(tab.link))
    population = _modes(result) is not None
    ncols = 4 if population else 3
    if fig is None:
        fig = plt.figure(figsize=(3.3 * ncols, 3.1 * len(links)))
    axes = fig.subplots(len(links), ncols, squeeze=False)
    for row, lhs in zip(axes, links, strict=True):
        d = tab[tab.link == lhs]
        meas, cens = d[d.CENS == 0], d[d.CENS == 1]
        panels = (["PRED"] if population else []) + ["IPRED"]
        for ax, col in zip(row, panels, strict=False):
            ax.plot(meas[col], meas.DV, "o", ms=3.5, alpha=0.7, color="#1f77b4")
            if len(cens):
                ax.plot(cens[col], cens.LIMIT, "x", ms=4, color="#d62728", label="censored")
            v = np.concatenate([meas[col], meas.DV, cens.LIMIT.dropna()])
            v = v[np.isfinite(v)]
            if len(v):
                lo, hi = float(v.min()), float(v.max())
                ax.plot([lo, hi], [lo, hi], "-", color="0.4", lw=1)
            ax.set_xlabel(col)
            ax.set_ylabel(f"DV ({lhs})")
        for ax, col in zip(row[len(panels) :], ["TIME", "IPRED"], strict=True):
            ax.plot(meas[col], meas.IWRES, "o", ms=3.5, alpha=0.7, color="#1f77b4")
            for h, style in ((0, "-"), (-2, "--"), (2, "--")):
                ax.axhline(h, ls=style, color="0.4", lw=1)
            ax.set_xlabel(col)
            ax.set_ylabel("IWRES")
        row[0].set_title(lhs, loc="left", fontsize=10)
    fig.suptitle(f"{result.problem.name}: goodness of fit", fontsize=11)
    _tight(fig)
    return fig


def _tight(fig):
    """Tight layout for a figure; a subfigure takes its parent's layout."""
    if hasattr(fig, "tight_layout"):
        fig.tight_layout()


def plot_individual(result, units=None, *, ncols: int = 4, points: int = 200):
    """Each unit's measurements with its own curve (IPRED, solid) and, with parameters that
    vary, the typical unit's (PRED, dashed); one panel per unit and link."""
    plt = _pyplot()
    cond, x = _cond(result), _xs(result)
    Z = _modes(result)
    ids = list(cond.units)
    pick = ids if units is None else list(units)
    unknown = [u for u in pick if u not in ids]
    if unknown:
        raise ValueError(f"plot_individual: no unit {unknown[0]!r}; units: {ids[:8]}...")
    t_end = max(float(np.max(o.times)) for u in cond._units for o in u.observations.values())
    grid = np.unique(np.concatenate([np.linspace(0.0, t_end, points),
                                     *[o.times for u in cond._units
                                       for o in u.observations.values()]]))  # fmt: skip
    ipred = cond.curves(x, grid, Z)
    pred = cond.curves(x, grid, None) if Z is not None else None
    links = [lk["lhs"] for lk in cond._links]
    panels = [(u, lhs) for u in pick for lhs in links]
    ncols = min(ncols, len(panels))
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 2.5 * nrows), squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(panels) :]:
        ax.set_visible(False)
    for ax, (uid, lhs) in zip(axes, panels, strict=False):
        i = ids.index(uid)
        u = cond._units[i]
        o = u.observations.get(lhs)
        ax.plot(grid, ipred[lhs][i], "-", color="#1f3b73", lw=1.4)
        if pred is not None:
            ax.plot(grid, pred[lhs][i], "--", color="0.5", lw=1)
        if o is not None:
            cens = np.zeros(len(o.times), bool) if o.censored is None else o.censored
            ax.plot(o.times[~cens], o.values[~cens], "o", ms=3.5, color="#1f77b4")
            if cens.any():
                ax.plot(o.times[cens], o.below[cens], "x", ms=4, color="#d62728")
        title = f"{uid}" if len(links) == 1 else f"{uid}: {lhs}"
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=7)
    dashed = ", dashed: typical unit)" if pred is not None else ")"
    fig.suptitle(f"{result.problem.name}: each unit (solid: own fit{dashed}", fontsize=10)
    fig.tight_layout()
    return fig


def plot_data(problem, *, log: bool = False, ncols: int = 3):
    """The data as the fit reads them, before fitting: one panel per link, each unit's
    measurements joined by a line, censored ones as red crosses at their limit, and the dose
    times as ticks along the bottom. ``log``: a log y axis."""
    from . import units as U

    plt = _pyplot()
    units = problem.units()
    links = list(dict.fromkeys(lhs for u in units for lhs in u.observations))
    if not links:
        raise ValueError(f"{problem.name}: no measurement is linked to the model, so there is "
                         "nothing to plot (observe <observable> = DV).")  # fmt: skip
    ncols = min(ncols, len(links))
    nrows = math.ceil(len(links) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 2.9 * nrows), squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(links) :]:
        ax.set_visible(False)
    doses = sorted({float(e["start"] if e["kind"] == "infusion" else e["time"])
                    for u in units for e in U.events(u.scenario)
                    if e["kind"] != "reset"})  # fmt: skip
    for ax, lhs in zip(axes, links, strict=False):
        n = 0
        for u in units:
            o = u.observations.get(lhs)
            if o is None:
                continue
            n += 1
            cens = np.zeros(len(o.times), bool) if o.censored is None else o.censored
            ax.plot(o.times[~cens], o.values[~cens], "o-", ms=3, lw=0.7, alpha=0.7)
            if cens.any():
                ax.plot(o.times[cens], o.below[cens], "x", ms=4, color="#d62728")
        if doses:
            ax.plot(doses, np.zeros(len(doses)), "|", ms=8, color="0.3",
                    transform=ax.get_xaxis_transform(), clip_on=False)  # fmt: skip
        if log:
            ax.set_yscale("log")
        ax.set_title(f"{lhs} ({n} unit{'s' if n != 1 else ''})", fontsize=9)
        ax.set_xlabel("time", fontsize=8)
        ax.tick_params(labelsize=7)
    fig.suptitle(f"{problem.name}: the data as the fit reads them", fontsize=10)
    fig.tight_layout()
    return fig


def plot_diagnostics(result):
    """Goodness of fit, the VPC and the path of the fit, one above the other in one figure."""
    plt = _pyplot()
    cond = _cond(result)
    n_links = len(cond._links)
    from .live import _figsize

    heights = [3.1 * n_links, 3.8, _figsize(result.names)[1]]
    fig = plt.figure(figsize=(13.2, sum(heights) + 0.6), layout="constrained")
    top, middle, bottom = fig.subfigures(3, 1, height_ratios=heights)
    plot_gof(result, fig=top)
    vpc(result, fig=middle)
    result._draw_trace(fig=bottom)
    return fig


# ----------------------------------------------------------------------------- VPC
@dataclasses.dataclass
class VPC:
    """A visual predictive check: ``table`` (per link, stratum and time bin: the data's
    percentiles and the simulated ones, median and interval over the simulations; for a
    censored link, the fraction below the limit), ``figure``."""

    table: pd.DataFrame
    figure: object
    n: int
    percentiles: tuple
    draws: pd.DataFrame | None = None  # the prior predictive check: the quantities drawn
    failed: int = 0  # simulated studies whose model did not run, left out
    ran: np.ndarray | None = None
    conditional: bool = False  # each unit's own parameters (True) or new units (False)
    corrected: bool = False  # prediction-corrected

    def __repr__(self) -> str:
        what = "conditional VPC" if self.conditional else "VPC"
        if self.corrected:
            what = "prediction-corrected " + what
        if self.draws is not None:
            what = "prior predictive check"
        more = ", .draws" if self.draws is not None else ""
        left = f" ({self.failed} did not run, left out)" if self.failed else ""
        return (f"<{what}: {self.n} simulations{left}, percentiles {list(self.percentiles)}, "
                f"{len(self.table)} bins; .table, .figure{more}>")  # fmt: skip


def _bins(t: np.ndarray, bins):
    """Time bins ``(which bin each time is in, number of bins)``. ``None``: the distinct
    times when there are 12 or fewer (a designed study), else 8 bins with equal numbers of
    measurements; a number: that many equal-count bins; ``"distinct"``: each distinct time
    its own bin; a list: the bin edges (a time on an edge is in the bin above it; times
    outside the edges in the first or last bin)."""
    distinct = np.unique(t)
    if isinstance(bins, str):
        return np.searchsorted(distinct, t), len(distinct)
    if bins is None and len(distinct) <= 12:
        return np.searchsorted(distinct, t), len(distinct)
    if bins is None or isinstance(bins, (int, np.integer)):
        edges = np.unique(np.quantile(t, np.linspace(0, 1, (bins or 8) + 1)))
    else:
        edges = np.asarray(bins, float)
    if len(edges) < 2:
        return np.zeros(len(t), int), 1
    which = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, len(edges) - 2)
    return which, len(edges) - 1


def _check_bins(bins):
    if bins is None or (isinstance(bins, str) and bins == "distinct"):
        return bins
    if isinstance(bins, (int, np.integer)) and not isinstance(bins, bool) and bins >= 1:
        return int(bins)
    if isinstance(bins, (list, tuple, np.ndarray)) and not isinstance(bins, str):
        e = np.asarray(bins, float)
        if e.ndim == 1 and len(e) >= 2 and np.all(np.isfinite(e)) and np.all(np.diff(e) > 0):
            return e
    raise ValueError(f"vpc: bins is a number of bins, \"distinct\", or increasing bin edges "
                     f"(two at least), got {bins!r}.")  # fmt: skip


def vpc(result, *, n: int = 200, seed: int = 0, bins=None,
        percentiles=(5, 50, 95), interval: float = 0.95, log: bool = False,
        rtol: float | None = None, atol: float | None = None, by=None,
        groups: int | None = None, corrected: bool = False, blq: bool | None = None,
        conditional: bool = False, fig=None) -> VPC:  # fmt: skip
    """Simulate the data ``n`` times from the fit (new units each time: scores drawn from
    their distribution and correlation; residual errors from the error model; the same
    doses, times and censoring limits), and compare the percentiles over time. After NUTS,
    each simulated study takes the quantities of a different posterior draw.

    ``conditional=True``: the data's own units, each with its own parameters. Each simulated
    study draws every unit's scores from their distribution given the unit's data: after
    laplace, a normal at the unit's conditional mode with the inverse of its FOCE-I
    curvature as covariance; after saem, the same at the conditional mean from its chains;
    after NUTS, the unit scores of the study's posterior draw. Holding each unit at its mode
    (its EBE) would leave out how uncertain its parameters are, and draw too narrow a band
    for a unit with few measurements. This checks the structural and error models given the
    units; the default (new units) also checks their distribution.

    ``corrected=True``: prediction-corrected (Bergstrand et al. 2011, as PsN and the R
    package vpc): each measurement and simulated value is scaled by PRED_bin / PRED, PRED the
    typical unit's prediction at the estimates and PRED_bin its median in the bin (on a link
    observed on a log scale, ``log(...)`` or ``log10(...)``, PRED_bin - PRED is added
    instead). A value whose PRED is 0 is left as it is.

    ``by``: a column of the data (a dose group, a study), a list of columns (every
    combination), or ``{column: cut points}``; ``groups``: a continuous column cut into that
    many groups with equal numbers of measurements. One row of panels per stratum, each with
    its own time bins and percentiles, read from each measurement's row (12 strata at most).

    ``bins``: see ``_bins`` (a number, ``"distinct"``, or the bin edges).

    A censored link (``censor``) is drawn as PsN and the R package vpc draw it: a data or
    simulated percentile that falls below the limit is not drawn (it is not known), and
    (``blq``, on by default for a censored link) a second panel shows the fraction of
    measurements below the limit per bin, the data's against the simulated interval. With
    prediction correction, a value is below its limit before the correction and is not
    corrected.

    The simulations run at the fit's solver tolerances (``options rtol``, ``atol``) unless
    ``rtol``/``atol`` say otherwise. Tolerances set tight for the last digits of -2LL can make
    the VPC the slowest step by far, while the simulated spread comes from the residual and
    between-unit variation, orders of magnitude above the solver's error: ``rtol=1e-6`` is
    usually plenty. No rebuild of the model is needed."""
    rng = np.random.default_rng(seed)
    tol = _vpc_tol(result.objective, rtol, atol)
    title = "visual predictive check"
    for key, v in (("conditional", conditional), ("corrected", corrected)):
        if not isinstance(v, bool):
            raise ValueError(f"vpc: {key} is True or False, got {v!r}.")
    if blq is not None and not isinstance(blq, bool):
        raise ValueError(f"vpc: blq is True, False or None (on for a censored link), got {blq!r}.")
    bins = _check_bins(bins)
    by = _by_column(result.problem, by, groups)
    pred = None
    if corrected:
        cond, x = _cond(result), _xs(result)
        pred = jax.tree.map(np.asarray, cond._predictions(x, cond._fs(cond._model_params(x, None))))
    if conditional:
        xs, Zs = _conditional(result, n, rng)
        title = "conditional VPC (each unit's own parameters)"
    else:
        xs, Zs = _vpc_xs(result, n, rng), None
    if corrected:
        title = "prediction-corrected " + title
    if rtol is not None or atol is not None:
        title += " (solver " + ", ".join(f"{k} {float(v):g}" for k, v in tol.items()) + ")"
    return simulate_vpc(result.problem.name, result.objective, xs, rng, bins=bins,
                        percentiles=percentiles, interval=interval, log=log, title=title,
                        fig=fig, tol=tol, by=by, scores=Zs, pred=pred, blq=blq)  # fmt: skip


MAX_STRATA = 12  # the most strata a VPC's ``by`` may give


def _by_column(problem, by, groups=None):
    """The data columns a VPC is stratified by: a list of ``(name, value per data row, cut)``
    with ``cut`` None (each value a stratum), a number of groups, or the cut points; None
    without ``by``."""
    if by is None:
        if groups is not None:
            raise ValueError("vpc: groups= cuts the column given by by=; give by= as well.")
        return None
    from .errors import nearest

    if groups is not None and (isinstance(groups, bool) or not isinstance(groups, int)
                               or groups < 2):  # fmt: skip
        raise ValueError(f"vpc: groups is a whole number of groups, 2 at least, got {groups!r}.")
    df = problem._data.table
    if isinstance(by, dict):
        if groups is not None:
            raise ValueError("vpc: give the cut points in by={column: [...]} or groups=, "
                             "not both.")  # fmt: skip
        items = list(by.items())
    elif isinstance(by, (list, tuple)):
        items = [(c, groups) for c in by]
    else:
        items = [(by, groups)]
    if not items or len({c for c, _ in items}) < len(items):
        raise ValueError(f"vpc: by= names columns of the data, each once, got {by!r}.")
    out = []
    for column, cut in items:
        if not isinstance(column, str) or column not in df.columns:
            raise ValueError(f"vpc: by= names a column of the data, got {column!r}."
                             f"{nearest(str(column), map(str, df.columns))} Columns: "
                             f"{', '.join(map(str, df.columns))}.")  # fmt: skip
        values = df[column].to_numpy()
        if cut is not None:
            if isinstance(cut, int) and not isinstance(cut, bool) and cut >= 2:
                pass
            elif isinstance(cut, (list, tuple, np.ndarray)) and len(cut) >= 1:
                cut = np.asarray(cut, float)
                if not (np.all(np.isfinite(cut)) and np.all(np.diff(cut) > 0)):
                    raise ValueError(f"vpc: the cut points of {column} are increasing "
                                     f"numbers, got {list(cut)}.")  # fmt: skip
            else:
                raise ValueError(f"vpc: by={{{column!r}: ...}} takes cut points (a list) or a "
                                 f"number of groups, got {cut!r}.")  # fmt: skip
            if not pd.api.types.is_numeric_dtype(df[column]):
                raise ValueError(f"vpc: {column} is not a column of numbers; it cannot be cut "
                                 "into groups (stratify by its values: by= without cut "
                                 "points).")  # fmt: skip
        out.append((column, values, cut))
    return out


def _vpc_tol(objective, rtol, atol) -> dict:
    """The fit's solver tolerances, with ``rtol``/``atol`` in place of its own where given."""
    cond = getattr(objective, "_cond", objective)
    tol = dict(cond._tol0)
    for k, v in (("rtol", rtol), ("atol", atol)):
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < 1:
            raise ValueError(f"vpc: {k} is a number between 0 and 1, got {v!r}.")
        tol[k] = jnp.asarray(float(v), dtype=jnp.float64)
    return tol


def _vpc_xs(result, n, rng):
    """The quantities of each simulated study: the estimates, or after NUTS a draw each."""
    draws = getattr(result, "draws", None)
    if draws is not None and len(draws):
        k = draws[list(result.names)].to_numpy()
        return k[rng.integers(0, len(k), n)]
    return np.tile(np.asarray(result.x, float), (n, 1))


def _conditional(result, n, rng):
    """A conditional VPC's studies: the quantities ``(n, p)`` and every unit's scores
    ``(n, units, q)``, drawn given each unit's data (see ``vpc``)."""
    method = getattr(result, "method", None)
    q = getattr(result.objective, "q", 0)
    if not q or getattr(result, "modes", None) is None:
        raise ValueError("vpc(conditional=True) is for parameters that vary between units; "
                         "here one set of values fits every unit, so result.vpc() already "
                         "simulates the data's own units.")  # fmt: skip
    if getattr(result, "draw_based", False):
        X = np.asarray(result.kept_draws, float).reshape(-1, len(result.names))
        Z = np.asarray(result.unit_scores, float)
        Z = Z.reshape(-1, *Z.shape[2:])
        k = rng.integers(0, len(X), n)
        return X[k], Z[k]
    if method not in ("laplace", "saem"):
        raise ValueError(f"vpc(conditional=True) is for methods laplace, saem, nuts and vi, "
                         f"not {method}.")  # fmt: skip
    obj = result.objective
    x = np.asarray(result.x, float)
    if hasattr(obj, "draws"):  # group levels: the units of a group drawn together
        Z, _ = obj.draws(obj._u(x), np.asarray(result.modes, float), n, rng)
        return np.tile(x, (n, 1)), Z
    centre = np.asarray(result.conditional_means if method == "saem" else result.modes, float)
    H = np.asarray(obj.curvature(obj._u(x), np.asarray(result.modes, float)))
    H = (H + np.swapaxes(H, 1, 2)) / 2
    w, V = np.linalg.eigh(H)  # a covariance from H^-1; a flat direction kept finite
    w = np.maximum(w, 1e-8 * np.maximum(w.max(axis=1, keepdims=True), 1.0))
    L = V / np.sqrt(w)[:, None, :]  # L L' = H^-1, per unit
    E = rng.standard_normal((n, *centre.shape))
    return np.tile(x, (n, 1)), centre[None] + np.einsum("uij,nuj->nui", L, E)


def simulate_studies(name, objective, xs, rng, *, tol=None, scores=None):
    """Simulate the data once per row of ``xs`` (the quantities) with the same design: the
    measurements ``{link: (studies, units, measurements)}`` with residual errors from the
    error model, not floored at censoring limits; which studies ran; how many did not (a
    study whose model did not run is left out of the measurements). ``scores``: every
    unit's scores per study ``(n, units, q)``, the data's own units; by default new units
    are drawn. At the solver tolerances ``tol`` (the fit's by default)."""
    cond = getattr(objective, "_cond", objective)
    tol = cond._tol0 if tol is None else tol
    if any(lk["error"] is None for lk in cond._links):
        raise NotImplementedError(f"{name}: a link with a written likelihood cannot be simulated.")
    n = len(xs)
    n_units = len(cond.units)
    q = getattr(objective, "q", 0)
    conditional = scores is not None
    if conditional:
        E = np.asarray(scores, float)
    elif hasattr(objective, "new_scores"):  # group levels: new groups, shared by their units
        E = objective.new_scores(rng, n)
    else:
        E = rng.standard_normal((n, n_units, q))
    X = jnp.asarray(xs, dtype=jnp.float64)

    def one(x, e):
        if conditional:
            Z = e
        else:
            Z = e @ jnp.linalg.cholesky(objective._R(x)).T if q else None
        return cond._predictions(x, cond._fs(cond._model_params(x, Z), **tol))

    batched = jax.jit(jax.vmap(one))
    preds = []
    for k in range(0, n, 50):  # in chunks: memory
        preds.append(jax.tree.map(np.asarray, batched(X[k : k + 50], jnp.asarray(E[k : k + 50]))))
    sims = {lhs: np.concatenate([p[lhs] for p in preds]) for lhs in preds[0]}
    # a study whose model did not run (values out of the model's range: wide priors, a
    # unit far in a distribution's tail) is left out, and counted
    ran = np.ones(n, bool)
    for lk in cond._links:
        at = np.asarray(lk["obs"]) | np.asarray(lk["cens"])
        ran &= np.all(np.isfinite(sims[lk["lhs"]][:, at]), axis=1)
    failed = int((~ran).sum())
    if failed == n:
        raise RuntimeError(f"{name}: none of the {n} simulated studies ran (the model fails at "
                           "every set of values drawn).")  # fmt: skip
    if failed:
        sims = {k: v[ran] for k, v in sims.items()}
        X = X[jnp.asarray(ran)]
    ys = {}
    for lk in cond._links:
        lhs = lk["lhs"]
        f = sims[lhs]
        sd = np.asarray(jax.vmap(lambda x, g, lk=lk: cond._sd(lk, x, g))(X, jnp.asarray(f)))
        ys[lhs] = f + sd * rng.standard_normal(f.shape)
    return ys, ran, failed


def _log_scale(lhs: str) -> bool:
    """A link observed on a log scale (``log(conc)``, ``log10(bact)``)."""
    return re.match(r"\s*(log|log10|log2|ln)\s*\(", lhs) is not None


def _quantile_cens(x, q, axis=-1):
    """Percentiles ``q`` (0-100) along ``axis`` as R's ``quantile`` (type 7), with values below
    a limit given as -inf: a percentile among them stays -inf (as the R package vpc's
    ``quantile_cens_inf``). A list ``q`` gives its percentiles along the first axis."""
    x = np.moveaxis(np.sort(np.asarray(x, float), axis=axis), axis, -1)
    m = x.shape[-1]
    out = []
    for p in np.atleast_1d(q):
        idx = (m - 1) * float(p) / 100.0
        lo = int(np.floor(idx))
        hi = min(lo + 1, m - 1)
        h = idx - lo
        xl, xh = x[..., lo], x[..., hi]
        out.append(xl if h == 0 else np.where(xh == xl, xl, (1 - h) * xl + h * xh))
    return out[0] if np.ndim(q) == 0 else np.stack(out)


def simulate_vpc(name, objective, xs, rng, *, bins=None, percentiles=(5, 50, 95),
                 interval=0.95, log=False, title="visual predictive check",
                 fig=None, tol=None, by=None, scores=None, pred=None, blq=None) -> VPC:  # fmt: skip
    """The VPC's simulations and plot, one study per row of ``xs`` (the quantities), at the
    solver tolerances ``tol`` (the fit's by default); ``by``: from ``_by_column``, a row of
    panels per stratum. ``scores``: every unit's scores per study ``(n, units, q)``, the
    data's own units (a conditional VPC); by default new units are drawn. ``pred``: the
    typical unit's predictions ``{link: (units, measurements)}``, for a prediction-corrected
    VPC. ``blq``: the panel of the fraction below the limit (None: for a censored link)."""
    cond = getattr(objective, "_cond", objective)
    strata = _strata(cond, by)  # checked before the simulations
    sims, ran, failed = simulate_studies(name, objective, xs, rng, tol=tol, scores=scores)
    n = len(xs)
    conditional = scores is not None
    if failed:
        title = f"{title} ({failed} of {n} studies did not run, left out)"

    rows, points = [], {}
    ptiles = tuple(float(p) for p in percentiles)
    a = (1 - interval) / 2
    blq_links, limits = [], {}
    for lk in cond._links:
        lhs = lk["lhs"]
        y = sims[lhs]  # (n, units, measurements), not floored at the limits
        valid = np.asarray(lk["obs"]) | np.asarray(lk["cens"])
        cens = np.asarray(lk["cens"])
        times = np.zeros(valid.shape)
        limit = np.full(valid.shape, np.nan)
        for i, u in enumerate(cond._units):
            o = u.observations.get(lhs)
            if o is not None:
                times[i, : len(o.times)] = o.times
                if o.below is not None:
                    limit[i, : len(o.times)] = o.below  # NaN where a row has no limit
        censored_link = bool(cens.any())
        with np.errstate(invalid="ignore"):
            below = y < limit[None]  # NaN limit: never below
        obs_v = np.where(cens, -np.inf, np.asarray(lk["dv"]))
        if pred is not None and censored_link:
            y = np.where(below, -np.inf, y)  # censored before the correction, not corrected
        show_blq = censored_link and blq is not False
        if show_blq:
            blq_links.append(lhs)
        if censored_link and pred is None:  # drawn as a line; corrected, it is not one
            limits[lhs] = np.unique(limit[cens & np.isfinite(limit)])
        groups = [(None, valid)]
        if strata is not None:
            columns, of_link, levels, _ = strata
            g_of = of_link[lhs]
            groups = [(g, valid & np.frompyfunc(lambda x, g=g: x == g, 1, 1)(g_of).astype(bool))
                      for g in levels]  # fmt: skip
        for g, in_g in groups:
            if not in_g.any():
                continue
            t, v = times[in_g], obs_v[in_g]
            ys = y[:, in_g]  # (n, measurements)
            which, nb = _bins(t, bins)
            if pred is not None:
                pr = np.asarray(pred[lhs])[in_g]
                v, ys = v.copy(), ys.copy()
                for b in range(nb):
                    sel = which == b
                    pb = np.median(pr[sel]) if sel.any() else np.nan
                    for arr in (v[None], ys):
                        part = arr[:, sel]
                        ok = np.isfinite(part) & (pr[sel] != 0)[None]
                        with np.errstate(divide="ignore", invalid="ignore"):
                            new = (part + (pb - pr[sel]) if _log_scale(lhs)
                                   else part * pb / pr[sel])  # fmt: skip
                        arr[:, sel] = np.where(ok, new, part)
                # a corrected value that is no longer finite (PRED 0 in a bin) is left out
                v = np.where(np.isfinite(v) | np.isneginf(obs_v[in_g]), v, np.nan)
                ys = np.where(np.isfinite(ys) | np.isneginf(y[:, in_g]), ys, np.nan)
            points[(lhs, g)] = (t[np.isfinite(v)], v[np.isfinite(v)])
            for b in range(nb):
                sel = which == b
                if not sel.any():
                    continue
                row = {"link": lhs}
                if strata is not None:
                    row.update(dict(zip(columns, g, strict=True)))
                row.update({"bin": b + 1, "time": float(np.median(t[sel])),
                            "n": int(sel.sum())})  # fmt: skip
                vb = v[sel]
                vb = vb[~np.isnan(vb)]
                sb = ys[:, sel]
                obs_p = (_quantile_cens(vb, ptiles) if len(vb)
                         else np.full(len(ptiles), np.nan))  # fmt: skip
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)  # a study with no values
                    sim_p = np.stack([_nan_quantile_cens(sb, p) for p in ptiles])  # (P, n)
                for j, p in enumerate(ptiles):
                    tag = f"p{p:g}"
                    row[f"obs {tag}"] = _finite(obs_p[j])
                    q3 = _quantile_cens(sim_p[j][~np.isnan(sim_p[j])],
                                        [50.0, 100 * a, 100 * (1 - a)])  # fmt: skip
                    row[f"sim {tag}"] = _finite(q3[0])
                    row[f"sim {tag} lo"] = _finite(q3[1])
                    row[f"sim {tag} hi"] = _finite(q3[2])
                if show_blq:
                    row["obs below"] = float(cens[in_g][sel].mean())
                    frac = below[:, in_g][:, sel].mean(axis=1)
                    row["sim below"] = float(np.quantile(frac, 0.5))
                    row["sim below lo"] = float(np.quantile(frac, a))
                    row["sim below hi"] = float(np.quantile(frac, 1 - a))
                rows.append(row)
    table = pd.DataFrame(rows)
    fig = _plot_vpc(name, table, cond, ptiles, interval, log, title, fig, strata, points,
                    blq_links, limits)  # fmt: skip
    return VPC(table=table, figure=fig, n=n, percentiles=ptiles, failed=failed, ran=ran,
               conditional=conditional, corrected=pred is not None)  # fmt: skip


def _nan_quantile_cens(x, p):
    """Each study's percentile ``p`` of its values ``x`` ``(studies, values)``: NaN values
    (left out) ignored, -inf (below a limit) kept."""
    if not np.isnan(x).any():
        return _quantile_cens(x, p, axis=1)
    return np.array([_quantile_cens(r[~np.isnan(r)], p) if (~np.isnan(r)).any() else np.nan
                     for r in x])  # fmt: skip


def _finite(q) -> float:
    """A percentile, NaN where it is below a limit (-inf: not known, not drawn)."""
    q = float(q)
    return q if np.isfinite(q) else float("nan")


def _strata(cond, by):
    """``(columns, {link: stratum of each measurement, (units, measurements) of tuples},
    strata in order, whether each column is cut into ranges)`` for a VPC by data columns,
    or None. Raises for a missing value at a
    measurement or more than ``MAX_STRATA`` strata."""
    if by is None:
        return None
    columns = [c for c, _, _ in by]
    # the values of each column at the measurements, for cuts into equal-count groups
    at = {c: [] for c in columns}
    for lk in cond._links:
        for u in cond._units:
            o = u.observations.get(lk["lhs"])
            if o is None:
                continue
            for c, per_row, _ in by:
                vals = per_row[np.asarray(o.rows) - 1]
                if any(pd.isna(x) for x in vals):
                    raise ValueError(f"vpc: the column {c} is empty on a measurement of "
                                     f"{lk['lhs']} (unit {u.id}); give every measurement a "
                                     "value.")  # fmt: skip
                at[c].extend(vals)
    labelers = []
    for c, _, cut in by:
        if cut is None:
            labelers.append(None)
            continue
        if not isinstance(cut, np.ndarray):  # a number of groups
            q = np.quantile(np.asarray(at[c], float), np.linspace(0, 1, cut + 1)[1:-1])
            cut = np.unique(q)
        labelers.append(cut)

    def label(c_cut, x):
        if c_cut is None:
            return _plain(x)
        k = int(np.searchsorted(c_cut, float(x), side="right"))
        if k == 0:
            return f"< {c_cut[0]:g}"
        if k == len(c_cut):
            return f">= {c_cut[-1]:g}"
        return f"{c_cut[k - 1]:g}-{c_cut[k]:g}"

    def order(c_cut, lab):
        if c_cut is None:
            return lab
        if lab.startswith("<"):
            return -1
        if lab.startswith(">="):
            return len(c_cut)
        return int(np.searchsorted(c_cut, float(lab.split("-")[0]), side="right"))

    of_link, seen = {}, []
    for lk in cond._links:
        lhs = lk["lhs"]
        g = np.full(np.shape(lk["dv"]), None, dtype=object)
        for i, u in enumerate(cond._units):
            o = u.observations.get(lhs)
            if o is None:
                continue
            r = np.asarray(o.rows) - 1
            for j in range(len(r)):
                key = tuple(label(cut, per_row[r[j]])
                            for (_, per_row, _), cut in zip(by, labelers, strict=True))  # fmt: skip
                g[i, j] = key
                if key not in seen:
                    seen.append(key)
        of_link[lhs] = g
    if len(seen) > MAX_STRATA:
        what = " and ".join(columns)
        raise ValueError(f"vpc: {what} give {len(seen)} strata on the measurements; by= takes "
                         f"{MAX_STRATA} at most. Group them in a column of their own (dose "
                         "groups, studies), or cut a continuous column (groups=).")  # fmt: skip
    try:
        seen = sorted(seen, key=lambda k: tuple(map(order, labelers, k)))
    except TypeError:  # values of mixed kinds: their order in the data
        pass
    return columns, of_link, seen, [c is not None for c in labelers]


def _plain(x):
    """A data value as a plain Python value (numpy numbers compare and print plainly)."""
    return x.item() if isinstance(x, np.generic) else x


def prior_predictive(problem, *, n: int = 200, seed: int = 0, bins=None,
                     percentiles=(5, 50, 95), interval: float = 0.95, log: bool = False,
                     by=None, groups: int | None = None, blq: bool | None = None,
                     regimen=None, times=None, outputs=None, covariates=None,
                     between_units: bool = False,
                     name: str | None = None, experiment: str | None = None,
                     summaries=None):  # fmt: skip
    """What the priors expect, before fitting. Each of ``n`` sets of quantities is drawn from
    the priors (written, or by default as under ``method nuts``).

    Without ``times``, the prior predictive check: ``n`` studies simulated with the data's
    doses, times and limits, new units from their distributions, and residual errors; the
    data's percentiles over the simulated ones' bands, as a VPC. Returns a ``VPC`` with
    ``.draws``, the quantities drawn (and whether the model ran with them; a study that did
    not run is left out of the bands and counted in ``.failed``). ``bins``, ``by``, ``groups``
    and ``blq`` as for ``result.vpc``.

    With ``times``, a prediction from the priors, as ``result.predict`` makes one from a fit:
    the model's outputs at ``times`` under ``regimen`` (a TenQSP regimen; None: the model's own
    doses) for the typical unit, the median and 95 % interval over the draws, labelled prior.
    ``outputs``, ``covariates`` and ``between_units`` as for ``result.predict``; ``name`` keeps
    the prediction in ``problem.prior_predictions``, and a fit of the problem lists it in its
    passport. Returns a ``Prediction`` (``.table``, ``.plot()``, ``.draws``). ``experiment``:
    with several experiments, the one whose own values the prediction's unit takes.

    With ``summaries`` (True: the problem's ``predict`` lines; or a list of their names and
    ``tf.summary(...)``), the named predictions from the priors instead
    (``tenqsp_fit.summaries``); returns ``Summaries``."""
    from .predict import PRIOR, _arguments, _run

    if summaries is not None:
        for key, value in (("times", times), ("regimen", regimen), ("outputs", outputs),
                           ("name", name), ("experiment", experiment), ("bins", bins),
                           ("by", by), ("groups", groups), ("blq", blq)):  # fmt: skip
            if value is not None:
                raise ValueError(
                    f"prior_predictive: {key}= is not for named predictions "
                    "(a named prediction carries its own window and regimen)."
                )
        from .summaries import from_priors

        return from_priors(problem, summaries, n=n, seed=seed, covariates=covariates)
    keep = problem
    problem = problem._lowered()  # several experiments: as one problem
    if times is None:
        for key, value in (("regimen", regimen), ("outputs", outputs),
                           ("covariates", covariates), ("name", name)):  # fmt: skip
            if value is not None:
                raise ValueError(f"prior_predictive: {key}= is for a prediction at times you "
                                 "choose; give times= as well (without times, the check "
                                 "against the data).")  # fmt: skip
        if between_units:
            raise ValueError("prior_predictive: between_units= is for a prediction at times "
                             "you choose; give times= as well (the check against the data "
                             "always draws new units).")  # fmt: skip
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError(f"prior_predictive: name is a text, got {name!r}.")
    problem.check()
    if times is None:
        bins = _check_bins(bins)
        by = _by_column(problem, by, groups)
        if blq is not None and not isinstance(blq, bool):
            raise ValueError(f"prior_predictive: blq is True, False or None, got {blq!r}.")
    objective, xs, rng = _prior_draws(problem, n, seed)
    names = list(objective.names)
    if times is not None:
        times, outputs, covariates = _arguments(problem, objective, "prior_predictive",
                                                "problem", regimen=regimen, times=times,
                                                outputs=outputs, n=n, seed=seed,
                                                covariates=covariates,
                                                between_units=between_units,
                                                experiment=experiment)  # fmt: skip
        pr = _run(problem, objective, xs, PRIOR, rng, regimen=regimen, times=times,
                  outputs=outputs, covariates=covariates, between_units=between_units,
                  name=name, who="prior_predictive", experiment=experiment)  # fmt: skip
        pr.draws = pd.DataFrame(xs, columns=names)
        if name is not None:
            keep.prior_predictions[name] = pr
        return pr
    vp = simulate_vpc(problem.name, objective, xs, rng, bins=bins, percentiles=percentiles,
                      interval=interval, log=log, by=by, blq=blq,
                      title=f"prior predictive check, {n} studies from the priors")  # fmt: skip
    vp.draws = pd.DataFrame(xs, columns=names)
    vp.draws["ran"] = vp.ran  # False: the model did not run with these values
    return vp


RESAMPLE = 10  # with prior factors: draws from the priors per draw kept (resampling)


def _prior_draws(problem, n, seed):
    """The problem's objective, ``n`` sets of its quantities drawn from the priors (one row
    each), and the random generator after the draws."""
    from .errors import ProblemError
    from .likelihood import Objective
    from .nested import laplace_objective
    from .optimize import scales
    from .priors import factor_log_density, factors, lkj_draw, priors

    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"prior_predictive: n is a positive whole number, got {n!r}.")
    if isinstance(seed, bool) or not isinstance(seed, int | np.integer):
        raise TypeError(f"prior_predictive: seed is a whole number, got {seed!r}.")
    objective = laplace_objective(problem) if problem._varying() else Objective(problem)
    names = list(objective.names)
    x0 = np.asarray(objective.x0, float)
    sc = scales(names, x0, objective.bounds, objective.kinds)
    found, problems = priors(problem, names, x0, sc, defaults=True)
    if problems:
        raise ProblemError(problems)
    rng = np.random.default_rng(seed)
    terms = factors(problem, names)
    m = n * RESAMPLE if terms else n  # with prior factors: resampled by their weights
    xs = np.tile(x0, (m, 1))
    index = {k: i for i, k in enumerate(names)}
    for p in found:
        xs[:, index[p.name]] = p.draw(rng, m)
    for c in problem._correlations:
        R = lkj_draw(rng, len(c.names), m)
        for i, a in enumerate(c.names):
            for j in range(i + 1, len(c.names)):
                xs[:, index[f"corr({a},{c.names[j]})"]] = R[:, i, j]
    if terms:
        logw = np.asarray(jax.vmap(lambda x: factor_log_density(terms, x))(jnp.asarray(xs)))
        logw = np.where(np.isfinite(logw), logw, -np.inf)
        if not np.any(np.isfinite(logw)):
            raise ValueError("the prior factors give no weight to any draw from the priors: "
                             "they contradict the priors of the quantities they read.")  # fmt: skip
        w = np.exp(logw - np.max(logw))
        w /= w.sum()
        ess = 1.0 / np.sum(w**2)
        if ess < n:
            warnings.warn(f"the prior factors leave {ess:.0f} effective draws of {m} from the "
                          f"priors ({ess / m:.1%}): the draws resampled by their weights "
                          "repeat; the factors and the priors of the quantities they read "
                          "disagree strongly.", stacklevel=3)  # fmt: skip
        xs = xs[rng.choice(m, size=n, replace=True, p=w)]
    return objective, xs, rng


def _plot_vpc(name, table, cond, ptiles, interval, log, title, fig=None, strata=None,
              points=None, blq_links=(), limits=None):  # fmt: skip
    plt = _pyplot()
    links = list(dict.fromkeys(table.link))
    panels = [(lhs, False) for lhs in links]
    for lhs in links:
        if lhs in blq_links:
            panels.insert(panels.index((lhs, False)) + 1, (lhs, True))
    levels = [None] if strata is None else strata[2]
    if fig is None:
        fig = plt.figure(figsize=(5.2 * len(panels), 3.8 * len(levels)))
    axes = fig.subplots(len(levels), len(panels), squeeze=False)
    for r, g in enumerate(levels):
        for ax, (lhs, frac) in zip(axes[r], panels, strict=True):
            d = table[table.link == lhs]
            if strata is not None:
                for c, x in zip(strata[0], g, strict=True):
                    d = d[d[c] == x]
            if frac:
                _plot_blq_panel(ax, d, lhs, interval)
            else:
                _plot_vpc_panel(ax, d, lhs, (points or {}).get((lhs, g)), ptiles, interval, log,
                                (limits or {}).get(lhs, ()))  # fmt: skip
            if strata is not None:
                ax.set_title(f"{_stratum_title(strata[0], g, strata[3])}\n{ax.get_title()}",
                             fontsize=8)  # fmt: skip
    fig.suptitle(f"{name}: {title}", fontsize=11)
    _tight(fig)
    return fig


def _stratum_title(columns, g, cut) -> str:
    """``Dose = 100``; for a column cut into ranges, ``WT 60-80``."""
    return ", ".join(f"{c} {x}" if k else f"{c} = {x}"
                     for c, x, k in zip(columns, g, cut, strict=True))  # fmt: skip


def _plot_vpc_panel(ax, d, lhs, pts, ptiles, interval, log, limits=()):
    """One panel: the data shown (``pts``: times and values, corrected for a
    prediction-corrected VPC; censored values not drawn), the data's percentiles over the
    simulated bands, the censoring limits (dotted)."""
    mid = ptiles[len(ptiles) // 2]
    for lim in limits[:3]:  # a few distinct limits at most; more would clutter
        ax.axhline(lim, ls=":", color="0.3", lw=1)
    if pts is not None:
        ax.plot(pts[0], pts[1], "o", ms=2.5, color="0.6", alpha=0.6)
    for p in ptiles:
        tag = f"p{p:g}"
        color = "#d62728" if p == mid else "#1f77b4"
        ax.fill_between(d.time, d[f"sim {tag} lo"], d[f"sim {tag} hi"], color=color,
                        alpha=0.18, lw=0)  # fmt: skip
        ax.plot(d.time, d[f"obs {tag}"], "-" if p == mid else "--", color=color, lw=1.4)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("TIME")
    ax.set_ylabel(lhs)
    ax.set_title(f"{lhs}: data percentiles {', '.join(f'{p:g}' for p in ptiles)} (lines), "
                 f"simulated {interval:.0%} intervals (bands)", fontsize=8)  # fmt: skip


def _plot_blq_panel(ax, d, lhs, interval):
    """The fraction of measurements below the limit per bin: the data's (line) against the
    simulated median (dashed) and interval (band)."""
    ax.fill_between(d.time, d["sim below lo"], d["sim below hi"], color="#1f77b4", alpha=0.18,
                    lw=0)  # fmt: skip
    ax.plot(d.time, d["sim below"], "--", color="#1f77b4", lw=1.0)
    ax.plot(d.time, d["obs below"], "-o", color="#d62728", lw=1.4, ms=3)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("TIME")
    ax.set_ylabel(f"fraction of {lhs} below the limit")
    ax.set_title(f"{lhs} below the limit: data (line), simulated {interval:.0%} interval "
                 "(band)", fontsize=8)  # fmt: skip


# ----------------------------------------------------------------------------- profile
@dataclasses.dataclass
class Profile:
    """The profile likelihood of one quantity: ``table`` (each value held, -2LL with the
    others refitted, and their estimates), ``pieces`` (each stretch of values where -2LL is
    within ``cut`` of its minimum, in order; NaN at an end the profile did not reach),
    ``interval`` (from the lowest to the highest value of the pieces), ``plot()``.

    The profile walks out from the estimate on each side until -2LL is past the cut-off,
    then (``scan``) goes on past each end, refitting the rest at each point from the
    neighbouring point and from the ends of the fit's other starts: where the likelihood
    has a second optimum beyond a hump higher than the cut-off, the set of values within
    the cut-off has two pieces, and the walk alone sees only the one around the estimate.
    ``one_sided``: for a quantity at a bound, the one-sided limit the data give ("words": at
    most or at least, "limit", the bound "at", and how far the profile went), else None.
    ``repaired``: points that were above the line between their neighbours and were
    refitted from the neighbours' fits, lowering -2LL (each value, -2LL before and after):
    their first fit had missed the optimum of its branch; the table has the refits (status
    "refit").
    ``better``: a point of the profile with -2LL lower than the fit's (by more than 0.01:
    the fit missed a better optimum), or None; the cut-off is then from that point.

    ``cut`` and ``rule``: the chi-square cut-off (1 degree of freedom; 3.84 at 95 %) holds
    for large data. When the residual SD is estimated from few measurements it gives
    intervals that are too narrow (90 % intervals covered the truth in 79-86 % of fits of
    one subject with 11 measurements). So for individual or pooled data (method optimize)
    with an error-model quantity estimated and no likelihood written by hand, the cut-off
    is the small-sample one, n log(1 + F/(n - p)) with F the ``level`` quantile of the F
    distribution with 1 and n - p degrees of freedom, n the measurements (not censored)
    and p the estimated quantities other than the error model's (Bates and Watts 1988,
    profile t; as R's ``confint`` for ``nls``). It approaches the chi-square one as n grows.

    With priors written (``prior`` lines), the fit minimized -2LL plus the priors' terms, so
    the profile does too: its "-2LL" column and ``m2ll`` are that quantity (``objective``
    says so), a profile of the posterior mode.

    Ctrl-C stops a profile: each side ends after the point it is computing, and the profile
    is made of the points so far (``stopped_by`` is "Ctrl-C"; an end not reached is NaN).
    """

    name: str
    estimate: float
    m2ll: float
    table: pd.DataFrame
    interval: tuple[float, float]
    level: float
    cut: float = float("nan")
    rule: str = ""
    pieces: list = dataclasses.field(default_factory=list)
    scanned: tuple = (float("nan"), float("nan"))
    better: dict | None = None
    objective: str = "-2LL"
    stopped_by: str | None = None
    one_sided: dict | None = None
    repaired: list = dataclasses.field(default_factory=list)

    def plot(self, ax=None):
        plt = _pyplot()
        if ax is None:
            _, ax = plt.subplots(figsize=(4.6, 3.3))
        d = self.table.sort_values("value")
        low = self._minimum()
        walk = d[d.status != "scan"] if "status" in d else d
        ax.plot(d.value, d["-2LL"] - low, "-", color="#1f3b73", lw=1)
        ax.plot(walk.value, walk["-2LL"] - low, "o", color="#1f3b73", ms=4, label="walk")
        scan = d[d.status == "scan"] if "status" in d else d.iloc[:0]
        if len(scan):
            ax.plot(scan.value, scan["-2LL"] - low, "o", mfc="white", color="#1f3b73", ms=4,
                    label="scan")  # fmt: skip
            ax.legend(fontsize=7, frameon=False)
        ax.axhline(self.cut, ls="--", color="#d62728", lw=1)
        for lo_, hi_ in self.pieces:
            a = lo_ if np.isfinite(lo_) else d.value.min()
            b = hi_ if np.isfinite(hi_) else d.value.max()
            ax.axvspan(a, b, color="#d62728", alpha=0.08, lw=0)
        ax.axvline(self.estimate, color="0.5", lw=1)
        if self.estimate > 0 and (d.value > 0).all() and d.value.max() / d.value.min() > 20:
            ax.set_xscale("log")
        ax.set_xlabel(self.name)
        ax.set_ylabel(f"{self.objective} above the minimum")
        ax.set_title(f"{self.name}: {self.level:.0%} {self._set_text()}", fontsize=9)
        ax.figure.tight_layout()
        return ax

    def _minimum(self) -> float:
        return self.m2ll if self.better is None else float(self.better["-2LL"])

    def _set_text(self) -> str:
        o = self.one_sided
        if o is not None:
            if np.isfinite(o["limit"]):
                return (f"one-sided limit: {self.name} {o['words']} {o['limit']:.4g} (at its "
                        f"{o['bound']} bound {o['at']:.4g})")  # fmt: skip
            return (f"one-sided: no limit up to {o['profiled to']:.4g} (at its {o['bound']} "
                    f"bound {o['at']:.4g})")  # fmt: skip

        def end(v):  # an end the profile did not reach is NaN in the data, said in words here
            return f"{v:.4g}" if np.isfinite(v) else "not reached"

        if len(self.pieces) > 1:
            parts = " and ".join(f"({end(lo)}, {end(hi)})" for lo, hi in self.pieces)
            return f"set in {len(self.pieces)} pieces {parts}"
        lo, hi = self.interval
        return f"interval ({end(lo)}, {end(hi)})"

    def __repr__(self) -> str:
        better = ""
        if self.better is not None:
            better = (f"; a better fit than the estimate at {self.name} = "
                      f"{self.better['value']:.4g} ({self.objective} lower by "
                      f"{self.m2ll - self.better['-2LL']:.3g})")  # fmt: skip
        stopped = f"; stopped by {self.stopped_by}" if self.stopped_by else ""
        return (f"<Profile of {self.name}: estimate {self.estimate:.4g}, {self.level:.0%} "
                f"{self._set_text()}, {len(self.table)} points; cut-off {self.cut:.3g} "
                f"({self.rule}){better}{stopped}>")  # fmt: skip


def _cut(level: float, result=None) -> tuple[float, str]:
    """The profile's cut-off on -2LL above the minimum, and the rule (see ``Profile``)."""
    from scipy.stats import chi2
    from scipy.stats import f as f_dist

    large = (float(chi2.ppf(level, 1)), "chi-square, 1 df")
    if result is None or getattr(result, "method", None) != "optimize":
        return large
    problem = result.problem
    if problem._likelihoods:
        return large
    errors = problem._error_names()
    if not any(n in errors for n in result.names):
        return large
    n = int(result.n_observations) - int(getattr(result, "n_censored", 0))
    p = sum(1 for name in result.names if name not in errors)
    df = n - p
    if df < 1:
        return large
    F = float(f_dist.ppf(level, 1, df))
    return float(n * np.log1p(F / df)), f"small sample: n {n}, p {p}, F(1, {df})"


def _copy(problem):
    import copy

    p = copy.copy(problem)
    for attr in ("_params", "_correlations", "_errors", "_defines", "_options"):
        setattr(p, attr, copy.copy(getattr(problem, attr)))
    return p


class _Stopped(Exception):
    """A profile stopped by Ctrl-C (raised in its threads before the next point)."""


def profile(result, name: str, *, points: int | None = None, step: float | None = None,
            level: float = 0.95, scan: bool | None = None, scan_range=None,
            scan_points: int = 8, values=None) -> Profile:  # fmt: skip
    """Hold ``name`` at values on each side of its estimate (on its estimation scale, in
    steps of ``step``: by default half its standard error there, else 0.2), refit the rest
    from the neighbouring point, and stop a side once -2LL is past the cut-off (or after
    ``points``). Then (``scan``) go on past each end of the walk to ``scan_range`` (by
    default 1/100 and 100 times the estimate, within its bounds; for a quantity of any sign,
    20 steps beyond the walk) in ``scan_points`` points a side, each refitted from the
    neighbouring point and from the ends of the fit's other starts (the best kept); the
    bottom of a dip there is found by golden section and each end of a piece by four
    halvings. The model is compiled once for every point (``tenqsp_fit.held``), the two sides
    run at the same time, and a line per point is printed (not with ``options
    progress=none``).

    ``values``: the values to hold ``name`` at (on its own scale), instead of the walk and the
    scan: each side of the estimate is visited outward from it, every fit starting from the
    neighbouring one, so the profile follows one branch of the likelihood (independent fits
    from fixed starts can jump between branches). All the values are fitted (no stop at the
    cut-off); ``points``, ``step``, ``scan`` and ``scan_range`` do not apply.

    A quantity that ended at a bound written for it (``result.near_bounds``; its standard
    error is not computed) is profiled away from the bound only, on distances from it that
    grow geometrically up to the other bound (or 100 times its start or estimate), the
    crossing of the cut-off found by halving: the data give a one-sided limit ("at most" for a
    lower bound), with the one-sided cut-off (the chi-square quantile at 2 level - 1, 2.71 for
    95 %; Self and Liang 1987). ``Profile.one_sided`` has it."""
    from concurrent.futures import ThreadPoolExecutor

    from .held import held_fitter
    from .optimize import to_u, to_x

    names = list(result.names)
    if name not in names:
        from .errors import nearest

        raise ValueError(f"profile: '{name}' is not estimated.{nearest(name, names)}")
    if scan is not None and not isinstance(scan, bool):
        raise TypeError("profile: scan= is True or False.")
    if values is not None:
        clash = [k for k, v in (("points", points), ("step", step), ("scan", scan),
                                ("scan_range", scan_range)) if v is not None]  # fmt: skip
        if clash:
            raise TypeError(f"profile: values= gives the values to profile at; "
                            f"{'=, '.join(clash)}= {'does' if len(clash) == 1 else 'do'} not "
                            "apply with it.")  # fmt: skip
    at_bound = (getattr(result, "near_bounds", None) or {}).get(name)  # (side, bound) or None
    points = 8 if points is None else points
    scan = values is None and at_bound is None if scan is None else scan
    j, sc = names.index(name), result.scales
    u_best = np.asarray(to_u(np.asarray(result.x, float), sc), float)
    u_hat = float(u_best[j])
    if step is None:
        se_u = np.sqrt(np.diag(getattr(result, "cov_u", np.full((len(names),) * 2, np.nan))))[j]
        step = 0.5 * float(se_u) if np.isfinite(se_u) and se_u > 0 else 0.2
    cut, rule = _cut(level if at_bound is None else 2 * level - 1, result)
    if at_bound is not None:
        rule += f"; one-sided, {name} is at its {at_bound[0]} bound"
    # the quantity the fit minimized: -2LL, plus the priors' terms when priors are written
    with_priors = getattr(result, "with_priors", None)
    ref = result.m2ll if with_priors is None else float(with_priors)
    objective = "-2LL" if with_priors is None else "-2LL plus the priors' terms"
    quiet = result.problem._options.get("progress") == "none"
    t0 = time.perf_counter()
    held = held_fitter(result, j)
    held(u_hat, u_best)  # compiles, at the estimate (a step or two), before the sides share it
    stop = threading.Event()  # Ctrl-C: each side ends after the point it is computing

    def fit(*args):
        if stop.is_set():
            raise _Stopped
        return held(*args)

    def row(u, m2ll, status):
        x = np.asarray(to_x(jnp.asarray(u), sc))
        return {"value": float(x[j]), "-2LL": m2ll, "status": status,
                **{n: float(x[i]) for i, n in enumerate(names) if i != j}}  # fmt: skip

    def say(r, sign, what):
        if not quiet:
            print(f"   profile {name} = {r['value']:.4g}: {objective} {r['-2LL'] - ref:+.3g} "
                  f"from the best ({'below' if sign < 0 else 'above'} the estimate, {what}; "
                  f"{time.perf_counter() - t0:.0f} s)", flush=True)  # fmt: skip

    kept = {-1: [], 1: []}  # every point computed, also when stopped

    def side(sign):
        try:
            _side(sign, kept[sign])
        except _Stopped:
            pass
        return kept[sign]

    from .optimize import box

    lo_box, hi_box = box(sc)[j]  # the profile stays within the quantity's bounds
    plan = _plan(result, name, j, sc, u_hat, values, at_bound, (lo_box, hi_box))
    if at_bound is not None and values is None and not quiet:
        print(f"   profile {name}: at its {at_bound[0]} bound {at_bound[1]:.6g}; profiling away "
              f"from it for a one-sided limit ({len(plan[1] or plan[-1])} values at most)",
              flush=True)  # fmt: skip

    def at_fn(sign, out):
        """Fit at ``h`` (estimation scale) from each of ``starts``, keep the best as a row."""

        def at(h, starts, what="refining"):
            got = best_of(h, starts)
            if got is None:
                return None, np.nan
            out.append(row(got[0], got[1], "scan" if plan[sign] is None else "value"))
            say(out[-1], sign, what)
            return got[0], got[1]

        return at

    def _side(sign, out):
        if plan[sign] is not None:
            return _planned(sign, out)
        start, warm, u_end = u_best, None, u_hat
        for k in range(1, points + 1):
            if u_end in (lo_box, hi_box):  # the bound was the last point
                break
            u_end = float(np.clip(u_hat + sign * k * step, lo_box, hi_box))
            u, m2ll, status, warm = fit(u_end, start, warm)
            if np.isfinite(m2ll):
                start = u
            r = row(u, m2ll, status)
            out.append(r)
            say(r, sign, f"point {k}")
            if not np.isfinite(m2ll) or m2ll - ref > cut:
                break
        if scan:
            scanned(sign, u_end, start, out[-1]["-2LL"] if out else np.nan, out)

    def _planned(sign, out):
        """The values of the plan on this side, outward from the estimate, each fit from the
        last; at a bound, stop past the cut-off and halve back to the crossing."""
        start, warm, last_in = u_best, None, (u_hat, u_best)
        targets = plan[sign]
        for k, h in enumerate(targets, start=1):
            u, m2ll, status, warm = fit(h, start, warm)
            if np.isfinite(m2ll):
                start = u
            out.append(row(u, m2ll, "value"))
            say(out[-1], sign, f"value {k} of {len(targets)}")
            if values is None and np.isfinite(m2ll):  # away from a bound
                if m2ll - ref > cut:
                    _halve(at_fn(sign, out), last_in[0], last_in[1], h,
                           lambda m: m - ref <= cut, others)  # fmt: skip
                    break
                last_in = (h, u)

    others = _other_ends(result, sc, u_best)
    lo_u, hi_u = _scan_range(result, j, sc, u_hat, step, scan_range)

    def best_of(h, starts):
        best = None
        for st in starts:
            u, m2ll, status, _ = fit(h, st)
            if np.isfinite(m2ll) and (best is None or m2ll < best[1]):
                best = (u, m2ll, status)
        return best

    def scanned(sign, u_from, start, f_from, out):
        """Adds the scan's points to ``out``."""
        far = float(np.clip(hi_u if sign > 0 else lo_u, lo_box, hi_box))
        if not np.isfinite(far) or (far - u_from) * sign <= 1e-9:
            return
        if sc[j][0] == "logit":  # the walk ended next to a bound: nothing left to scan
            frac = lambda u: 1 / (1 + np.exp(-u))  # noqa: E731
            if abs(frac(far) - frac(u_from)) < 1e-3:
                return

        at = at_fn(sign, out)
        grid = u_from + (far - u_from) * np.arange(1, scan_points + 1) / scan_points
        pts = [(u_from, start, f_from)]  # the walk's end
        for k, h in enumerate(grid, start=1):
            u, m2ll = at(h, [pts[-1][1], *others], f"scan {k} of {scan_points}")
            pts.append((h, start if u is None else u, m2ll))
        f = np.array([p_[2] for p_ in pts])
        inside = lambda m: m - ref <= cut  # noqa: E731
        for i in range(1, len(pts)):
            a, b = pts[i - 1], pts[i]
            # a dip between grid points: the bottom by golden section, then its piece's ends
            dip = (i + 1 < len(pts) and np.isfinite(f[i]) and not (f[i - 1] <= f[i])
                   and not (f[i + 1] <= f[i]))  # fmt: skip
            if dip and not inside(f[i]):
                best = _bottom(at, pts[i - 1][0], pts[i + 1][0], (b[0], b[1], f[i]), inside,
                               others)  # fmt: skip
                if inside(best[2]):
                    for edge in (pts[i - 1], pts[i + 1]):
                        _halve(at, best[0], best[1], edge[0], inside, others)
            elif np.isfinite(f[i]) and np.isfinite(f[i - 1]) and inside(f[i]) != inside(f[i - 1]):
                ins, outs = (b, a) if inside(f[i]) else (a, b)
                _halve(at, ins[0], ins[1], outs[0], inside, others)

    pool = ThreadPoolExecutor(2)
    futures = [pool.submit(side, sign) for sign in (-1, 1)]
    stopped_by = None
    try:  # waits here, so that Ctrl-C (or an error on either side) is seen at once
        while not all(f.done() for f in futures):
            time.sleep(0.1)
            for f in futures:
                if f.done() and f.exception() is not None:
                    f.result()
        lo_side, hi_side = (f.result() for f in futures)
    except KeyboardInterrupt:
        stop.set()
        stopped_by = "Ctrl-C"
        print(f"   profile {name}: stopped (Ctrl-C); ending after the points under way, keeping "
              "the points so far.", flush=True)  # fmt: skip
        for f in futures:
            f.exception()
        lo_side, hi_side = kept[-1], kept[1]
    except BaseException:
        stop.set()  # the other side ends after its point; then the error is raised
        pool.shutdown()
        raise
    pool.shutdown()
    centre = {"value": float(result.x[j]), "-2LL": ref, "status": "estimate",
              **result.estimates}  # fmt: skip
    table = pd.DataFrame([*lo_side, centre, *hi_side]).sort_values("value", kind="stable")
    table = table[["value", "-2LL", "status", *[n for n in names if n != name]]]
    table = table.reset_index(drop=True)
    repaired = [] if stopped_by is not None else _repair(table, j, names, sc, result, best_of,
                                                          row, quiet, name)  # fmt: skip
    low = float(np.nanmin(table["-2LL"]))
    better = None
    if low < ref - 0.01:
        better = table.loc[int(np.nanargmin(table["-2LL"].to_numpy()))].to_dict()
    floor = min(low, ref)
    pieces = _pieces(table, floor, cut)
    one_sided = None
    if at_bound is not None and values is None and pieces:
        side_, b = at_bound
        if side_ == "lower":  # the set starts at the bound itself
            pieces[0] = (b, pieces[0][1])
            limit, words = pieces[-1][1], "at most"
        else:
            pieces[-1] = (pieces[-1][0], b)
            limit, words = pieces[0][0], "at least"
        reached = float(table.value.max() if side_ == "lower" else table.value.min())
        one_sided = {"bound": side_, "at": b, "limit": limit, "words": words,
                     "profiled to": reached}  # fmt: skip
    interval = (pieces[0][0], pieces[-1][1]) if pieces else (float("nan"), float("nan"))

    def x_at(h):
        u = u_best.copy()
        u[j] = h
        return float(np.asarray(to_x(jnp.asarray(u), sc))[j])

    p = Profile(name=name, estimate=float(result.x[j]), m2ll=ref, table=table,
                interval=interval, level=level, cut=cut, rule=rule, pieces=pieces,
                scanned=(x_at(lo_u), x_at(hi_u)) if scan else (float("nan"),) * 2,
                better=better, objective=objective, stopped_by=stopped_by,
                one_sided=one_sided, repaired=repaired)  # fmt: skip
    p.seconds = time.perf_counter() - t0
    return p


RAGGED = 0.01  # -2LL above the line between the neighbours by more than this: refit


def _repair(table, j, names, sc, result, best_of, row, quiet, name, passes: int = 3) -> list:
    """Refit from the neighbours' fits each point (of the walk or of ``values``; scan points
    are already the best of several starts) whose -2LL is above the line between its
    neighbours by more than ``RAGGED``; replace it (status "refit") where that is lower by
    more than ``RAGGED``. A profile is the lowest -2LL at each value and curves upward around
    its minimum, so such a point is either where the likelihood itself bends the other way
    (a hump; refitting changes nothing) or a fit that missed the optimum its neighbours
    found. Returns the repairs (``table`` is changed in place)."""
    from .optimize import to_u

    def u_of(i):
        x = np.asarray(result.x, float).copy()
        for k, n in enumerate(names):
            x[k] = float(table.at[i, "value"]) if k == j else float(table.at[i, n])
        return np.asarray(to_u(jnp.asarray(x), sc), float)

    out = []
    v = table["value"].to_numpy(dtype=float)
    for _ in range(passes):
        f = np.array(table["-2LL"], dtype=float)  # a copy: changed below
        changed = False
        for i in range(1, len(table) - 1):
            if table.at[i, "status"] in ("estimate", "scan") or not np.isfinite(f[i]):
                continue
            if not v[i - 1] < v[i] < v[i + 1]:
                continue
            w = (v[i] - v[i - 1]) / (v[i + 1] - v[i - 1])
            if not f[i] > (1 - w) * f[i - 1] + w * f[i + 1] + RAGGED:  # NaN neighbours: no
                continue
            got = best_of(float(u_of(i)[j]), [u_of(i - 1), u_of(i + 1)])
            if got is None or not got[1] < f[i] - RAGGED:
                continue
            new = row(got[0], got[1], "refit")
            out.append({"value": new["value"], "before": float(f[i]), "after": float(got[1])})
            for col, val in new.items():
                table.at[i, col] = val
            f[i], changed = got[1], True
            if not quiet:
                print(f"   profile {name} = {new['value']:.4g}: refitted from its neighbours, "
                      f"-2LL lower by {out[-1]['before'] - got[1]:.3g}", flush=True)  # fmt: skip
        if not changed:
            break
    return out


def _plan(result, name, j, sc, u_hat, values, at_bound, u_box, n_away: int = 13) -> dict:
    """The values to hold ``name`` at on each side ({-1: below, 1: above}, estimation scale,
    outward from the estimate), or None for a side the walk and scan cover."""
    from .optimize import to_u, user_bounds

    x = np.asarray(result.x, float)

    def u_of(v):
        y = x.copy()
        y[j] = v
        try:
            with np.errstate(all="ignore"):
                return float(np.asarray(to_u(y, sc, strict=True))[j])
        except ValueError:
            return float("nan")

    if values is not None:
        v = np.atleast_1d(np.asarray(values, dtype=float))
        if v.ndim != 1 or not len(v) or not np.all(np.isfinite(v)):
            raise ValueError("profile: values= is a list of finite numbers.")
        u = np.array([u_of(a) for a in v])
        bad = v[~(np.isfinite(u) & (u >= u_box[0]) & (u <= u_box[1]))]
        if len(bad):
            raise ValueError(f"profile: {', '.join(f'{a:.6g}' for a in bad)} outside the range "
                             f"of {name} (its bounds or its scale).")  # fmt: skip
        return {-1: sorted(u[u < u_hat], reverse=True), 1: sorted(u[u > u_hat])}
    if at_bound is None:
        return {-1: None, 1: None}
    side, b = at_bound
    away = 1 if side == "lower" else -1
    lo, hi = user_bounds(result.problem, [name])[0]
    far = hi if side == "lower" else lo
    try:
        names0, x0, _ = result.problem._starts()
        start = float(x0[list(names0).index(name)])
    except (ValueError, AttributeError):
        start = float("nan")
    est = float(x[j])
    scale = max(abs(a) for a in (start, b, est, 1e-12) if np.isfinite(a))
    d_max = 0.999 * abs(far - b) if np.isfinite(far) else 100.0 * scale
    d0 = max(2.0 * abs(est - b), 1e-6 * d_max)
    if not d0 < d_max:
        d0 = d_max / 10.0
    u = [u_of(b + away * d) for d in np.geomspace(d0, d_max, n_away)]
    u = [a for a in u if np.isfinite(a) and (a - u_hat) * away > 0]
    return {away: u, -away: []}


def _bottom(at, lo, hi, best, inside, others, times: int = 8):
    """The bottom of a dip between ``lo`` and ``hi`` (estimation scale) by golden section,
    refitting from the best point so far; stops early once inside the cut-off. Returns the
    best (value, solution, -2LL)."""
    g = (3 - np.sqrt(5)) / 2
    val = lambda m: m if np.isfinite(m) else np.inf  # noqa: E731
    x1, x2 = lo + g * (hi - lo), hi - g * (hi - lo)
    u1, f1 = at(x1, [best[1], *others])
    u2, f2 = at(x2, [best[1], *others])
    for _ in range(times):
        for x, u, m in ((x1, u1, f1), (x2, u2, f2)):
            if val(m) < val(best[2]):
                best = (x, u, m)
        if inside(best[2]):
            break
        if val(f1) < val(f2):  # the bottom is in (lo, x2)
            hi, x2, u2, f2 = x2, x1, u1, f1
            x1 = lo + g * (hi - lo)
            u1, f1 = at(x1, [best[1], *others])
        else:  # in (x1, hi)
            lo, x1, u1, f1 = x1, x2, u2, f2
            x2 = hi - g * (hi - lo)
            u2, f2 = at(x2, [best[1], *others])
    for x, u, m in ((x1, u1, f1), (x2, u2, f2)):
        if val(m) < val(best[2]):
            best = (x, u, m)
    return best


def _halve(at, h_in, u_in, h_out, inside, others, times: int = 4) -> None:
    """Halve the stretch between a point inside the cut-off and one outside, ``times``
    times, refitting from the inside point: an end of a piece, more closely."""
    for _ in range(times):
        mid = 0.5 * (h_in + h_out)
        u, m = at(mid, [u_in, *others])
        if u is None:
            return
        if inside(m):
            h_in, u_in = mid, u
        else:
            h_out = mid


def _other_ends(result, sc, u_best, most: int = 3) -> list:
    """The ends of the fit's other starts (estimation scale), the lowest -2LL first, one per
    optimum: where the scan also starts, so that it can fall into another optimum."""
    from .optimize import to_u

    st = getattr(result, "starts", None)
    if st is None or not len(st):
        return []
    st = st[np.isfinite(st["-2LL"])].sort_values("-2LL")
    out, seen = [], [u_best]
    for _, r in st.iterrows():
        try:
            u = np.asarray(to_u(np.array([float(r[n]) for n in result.names]), sc), float)
        except (ValueError, KeyError):
            continue
        if not np.all(np.isfinite(u)) or any(np.max(np.abs(u - v)) < 1e-3 for v in seen):
            continue
        seen.append(u)
        out.append(u)
        if len(out) == most:
            break
    return out


def _scan_range(result, j, sc, u_hat, step, scan_range) -> tuple[float, float]:
    """Where the scan ends on each side (estimation scale)."""
    from .optimize import to_u

    if scan_range is not None:
        lo, hi = (float(v) for v in scan_range)
        if not lo < hi:
            raise ValueError("profile: scan_range is (low, high) with low < high.")
        x = np.asarray(result.x, float)

        def u_of(v):
            y = x.copy()
            y[j] = v
            try:
                return float(to_u(y, sc, strict=True)[j])
            except ValueError:
                return float("nan")

        return u_of(lo), u_of(hi)
    kind = sc[j][0]
    if kind in ("log", "above", "below"):
        return u_hat - np.log(100.0), u_hat + np.log(100.0)
    if kind == "logit":  # up to near the bounds
        return -10.0, 10.0
    return u_hat - 20 * step, u_hat + 20 * step


def _pieces(table, m2ll, cut) -> list[tuple[float, float]]:
    """Each stretch of values where -2LL - ``m2ll`` is within ``cut``, its ends found by
    linear interpolation between neighbouring points; NaN at an end that is within the
    cut-off at the last point."""
    d = table.sort_values("value")
    d = d[np.isfinite(d["-2LL"])]
    v, f = d.value.to_numpy(), d["-2LL"].to_numpy() - m2ll
    inside = f <= cut
    out, start = [], None
    for i in range(len(v)):
        if inside[i] and start is None:
            if i == 0:
                start = float("nan")
            else:
                w = (cut - f[i - 1]) / (f[i] - f[i - 1])
                start = float(v[i - 1] + w * (v[i] - v[i - 1]))
        if not inside[i] and start is not None:
            w = (cut - f[i - 1]) / (f[i] - f[i - 1])
            out.append((start, float(v[i - 1] + w * (v[i] - v[i - 1]))))
            start = None
    if start is not None:
        out.append((start, float("nan")))
    return out


# ----------------------------------------------------------------------------- save
def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_record(result, text: str | None = None, data_bytes: bytes | None = None) -> dict:
    """What reproduces a run: method, status, -2LL, estimates, options, the
    SHA-256 of the problem text (model and fit) and of the data as read, versions,
    platform."""
    import tenqsp as tq

    from . import __version__

    p = result.problem
    if text is None:
        text = p.to_text(model=True)
    if data_bytes is None:
        data_bytes = p._data.table.to_csv(index=False).encode() if p._data is not None else b""
    versions = {"tenqsp_fit": __version__, "tenqsp": tq.__version__, "jax": jax.__version__,
                "numpy": np.__version__, "pandas": pd.__version__,
                "python": platform.python_version()}  # fmt: skip
    from importlib.metadata import PackageNotFoundError, version

    for dist in ("scipy", "numpyro", "arviz-stats"):  # the optimizers, NUTS
        try:
            versions[dist.replace("-", "_")] = version(dist)
        except PackageNotFoundError:  # pragma: no cover
            pass
    return {
        "problem": p.name,
        "method": result.method,
        "optimizer": result.optimizer,
        "status": result.status,
        "m2ll": result.m2ll,
        "estimates": result.estimates,
        "covariance_status": getattr(result, "covariance_status", None),
        "seconds": round(float(result.seconds), 2),
        "options": {k: v for k, v in p._options.items()},
        "method options": dict(p._method.options) if p._method is not None else {},
        "hashes": {"problem.tq": _sha256(text.encode()), "data.csv": _sha256(data_bytes)},
        "versions": versions,
        "platform": f"{platform.system()} {platform.machine()}",
        "argv": sys.argv[:1],
        "provenance": p.provenance() if p._data is not None else None,
    }


def save(result, folder) -> Path:
    """Everything a run gives, in one folder: ``problem.tq`` (model and fit text),
    ``data.csv`` (the data as read), ``estimates.csv`` (the table), ``fitted_model.tq`` (the
    model with the fitted values in, ``result.model()``), ``starts.csv``,
    ``trace.csv``, ``sdtab.csv``, ``patab.csv``, ``result.txt`` (as printed), plots (trace,
    goodness of fit, each unit), ``passport.md`` and ``passport.json``, and ``run.json``
    (versions, hashes of the model, fit and data texts, options, status, -2LL, time)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    p = result.problem
    text = p.to_text(model=True)
    (folder / "problem.tq").write_text(text, encoding="utf-8")
    data_bytes = b""
    if p._data is not None:
        data_bytes = p._data.table.to_csv(index=False).encode()
        (folder / "data.csv").write_bytes(data_bytes)
    result.table().to_csv(folder / "estimates.csv", index=False)
    try:  # the model with the fitted values in (not when they differ between units)
        (folder / "fitted_model.tq").write_text(result.model().to_text(), encoding="utf-8")
    except (ValueError, AttributeError):
        pass
    result.starts.to_csv(folder / "starts.csv", index=False)
    result.trace.to_csv(folder / "trace.csv", index=False)
    if getattr(result, "draws", None) is not None:  # NUTS: every draw, and each chain's checks
        result.draws.to_csv(folder / "draws.csv", index=False)
        result.convergence().to_csv(folder / "convergence.csv", index=False)
    write_tables(result, folder)
    (folder / "result.txt").write_text(repr(result) + "\n", encoding="utf-8")
    plt = _pyplot()
    figures = {"trace.png": result.plot_trace, "gof.png": result.plot_gof,
               "individual.png": result.plot_individual}  # fmt: skip
    for fname, draw in figures.items():
        fig = draw()
        fig.savefig(folder / fname, dpi=110)
        plt.close(fig)
    if len(result.starts) > 1:
        ax = result.plot_waterfall()
        ax.figure.savefig(folder / "waterfall.png", dpi=110)
        plt.close(ax.figure)
    pp = result.passport()
    pp.save(folder / "passport.md")
    pp.save(folder / "passport.json")
    run = run_record(result, text, data_bytes)
    run["saved"] = datetime.now(UTC).isoformat(timespec="seconds")
    (folder / "run.json").write_text(json.dumps(run, indent=2, default=float) + "\n",
                                     encoding="utf-8")  # fmt: skip
    return folder
