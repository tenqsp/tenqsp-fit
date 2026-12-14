# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Residual patterns: where the fit misses the data systematically.

The residuals are grouped by time, time after dose, the prediction, the dose (also time
within each of up to 5 dose levels, each residual taken from the mean of its time bin over
all doses, so that only a misfit that differs between doses shows), the link,
the covariates (those the model uses and columns of the data it does not use that are
constant within a unit) and any columns given with ``by=``. For parameters that vary
between units, the units' normal scores (``z(CL)``) are also grouped by each covariate.

Residuals: IWRES for a fit without parameters varying between units (there it is the
weighted residual); otherwise npd (``npde()``, from ``n`` simulations), which do not depend
on how well each unit's own values are determined (shrinkage).

A group (a bin of a number, a level of a category) is a pattern when its mean is more than
``SIZE`` (0.5) away from 0, in standard deviations of the residuals, and its p-value,
after Holm's correction over every group tested, is below ``LEVEL`` (0.05). The p-value
comes from a t-test whose standard error is clustered by unit (a unit's measurements are
not independent of each other); groups with fewer than ``MIN_OBS`` measurements or
``MIN_UNITS`` units are not tested. For time and the prediction, the residuals' spread is
tested too: their SD (root mean square) beyond ``SPREAD`` (1.5) times 1, or below 1/1.5,
with a two-sided chi-square p-value on as many degrees of freedom as units.

What to do is said from what the fit itself knows: for a pattern in time, the phase (before
the peak of the predictions, at the peak, after it) and the parameters that the predictions
in that bin depend on most (their elasticities, ``p df/dp``, summed over the bin and
weighted by the residual error's sd); for the others, from the factor.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["Patterns", "patterns"]

SIZE = 0.5  # a group's mean residual, in SDs, beyond which it may be a pattern
SPREAD = 1.5  # a group's SD of the residuals above this, or below its inverse: may be one
LEVEL = 0.05  # Holm-corrected p-value below which it is one
MIN_OBS = 5  # measurements in a group, below which it is not tested
MIN_UNITS = 3  # units in a group, below which it is not tested
MAX_LEVELS = 12  # a category (or a number with few values) with more levels is binned
FEW_VALUES = 5  # a number with this many distinct values or fewer is read as levels
UNIT_BINS = 4  # equal-count bins of a number that is one value per unit
OBS_BINS = 8  # equal-count bins of a number that changes within units
SIM_N = 200  # simulations for the npd
SHARE = 0.1  # parameters named in a remedy: a share of the sensitivity at least this
RESERVED = {"ID", "TIME", "DV", "AMT", "RATE", "DUR", "ADDL", "II", "EVID", "MDV", "SS",
            "CMT", "BLQ", "LLOQ", "CENS", "LIMIT", "OCC"}  # fmt: skip


@dataclass
class Patterns:
    """Residual patterns of a fit (see the module): ``table`` (one row per group and
    statistic: factor, link, group, statistic ("mean"; "sd" also for time and the
    prediction), n, units, value, se, p, p_holm, pattern), ``data`` (one row per measurement:
    the residual and each factor's value), ``residual`` ("IWRES" or "npd"), ``findings``
    (the doctor's), ``checked`` (the factors); ``plot()``."""

    table: pd.DataFrame
    data: pd.DataFrame
    residual: str
    findings: list = field(default_factory=list)
    checked: list = field(default_factory=list)
    name: str = ""
    note: str = ""

    def __repr__(self) -> str:
        n = int(self.table.pattern.sum()) if len(self.table) else 0
        head = (f"<Patterns of {self.name}: {self.residual}, {len(self.checked)} factors, "
                f"{len(self.table)} groups tested, {n} pattern{'s' * (n != 1)}>")  # fmt: skip
        return "\n".join([head, *(str(f) for f in self.findings)])

    def plot(self, fig=None):
        """One panel per factor and link: the residuals (or scores) against the factor, each
        group's mean with its 95 % interval; patterns in red."""
        import matplotlib.pyplot as plt

        means = self.table[self.table.statistic == "mean"]
        keys = list(dict.fromkeys(zip(means.factor, means.link, strict=True)))
        if not keys:
            raise ValueError("plot: no group was tested.")
        ncol = min(3, len(keys))
        nrow = -(-len(keys) // ncol)
        if fig is None:
            fig = plt.figure(figsize=(4.2 * ncol, 3.0 * nrow))
        axes = fig.subplots(nrow, ncol, squeeze=False).ravel()
        for ax, (factor, link) in zip(axes, keys, strict=False):
            t = means[(means.factor == factor) & (means.link == link)]
            x = np.arange(len(t))
            col = self.residual if not factor.startswith("z(") else factor.split(" by ")[0]
            d = self._points(factor, link)
            if d is not None and len(d):
                g = pd.Categorical(d["group"], categories=list(t.group))
                jitter = np.random.default_rng(0).uniform(-0.2, 0.2, len(d))
                ax.plot(g.codes + jitter, d["value"], ".", color="0.7", ms=3, zorder=1)
            red = t.pattern.to_numpy()
            ax.errorbar(x, t["value"], yerr=1.96 * t["se"], fmt="o", color="k", ms=4, zorder=2)
            if red.any():
                ax.errorbar(x[red], t["value"][red], yerr=1.96 * t["se"][red], fmt="o",
                            color="tab:red", ms=5, zorder=3)  # fmt: skip
            ax.axhline(0, color="0.4", lw=0.8)
            for s in (-SIZE, SIZE):
                ax.axhline(s, color="0.6", lw=0.6, ls=":")
            ax.set_xticks(x, list(t.group), rotation=45 if len(t) > 4 else 0, ha="right"
                          if len(t) > 4 else "center", fontsize=7)  # fmt: skip
            ax.set_ylabel(col)
            ax.set_title(factor if link == "" else f"{link}: {factor}", fontsize=9)
        for ax in axes[len(keys) :]:
            ax.set_visible(False)
        fig.tight_layout()
        return fig

    def _points(self, factor, link):
        d = getattr(self, "_groups", {}).get((factor, link))
        return d


# ----------------------------------------------------------------------------- building
def _holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    adj = np.minimum(1.0, (m - np.arange(m)) * p[order])
    adj = np.maximum.accumulate(adj)
    out = np.empty(m)
    out[order] = adj
    return out


def _test(r: np.ndarray, units: np.ndarray):
    """Mean of ``r`` with its standard error clustered by unit and the two-sided p-value
    (t with units - 1 degrees of freedom); None if the group is too small."""
    keep = np.isfinite(r)
    r, units = r[keep], units[keep]
    n = len(r)
    codes, inv = np.unique(units, return_inverse=True)
    g = len(codes)
    if n < MIN_OBS or g < MIN_UNITS:
        return None
    m = float(r.mean())
    s = np.bincount(inv, weights=r - m)
    se = float(np.sqrt(g / (g - 1) * np.sum(s**2)) / n)
    if se <= 1e-12 * max(1.0, float(np.abs(r).max())):
        # every unit has the same residual (say, observations of 0 under a lag): the mean
        # is certain, a misfit unless it is 0
        return n, g, m, 0.0, 0.0 if abs(m) > 1e-12 else 1.0
    p = float(2 * stats.t.sf(abs(m) / se, g - 1))
    return n, g, m, se, p


def _spread(r: np.ndarray, units: np.ndarray):
    """The residuals' SD (root mean square: 1 under the model) with a two-sided chi-square
    p-value on as many degrees of freedom as units (conservative when a unit has several
    measurements in the group, which need not be independent); None if too small."""
    keep = np.isfinite(r)
    r, units = r[keep], units[keep]
    n, g = len(r), len(np.unique(units))
    if n < MIN_OBS or g < MIN_UNITS:
        return None
    ms = float(np.mean(r**2))
    chi = g * ms
    p = float(min(1.0, 2 * min(stats.chi2.cdf(chi, g), stats.chi2.sf(chi, g))))
    sd = float(np.sqrt(ms))
    return n, g, sd, sd / np.sqrt(2 * g), p


def _fmt(v) -> str:
    return f"{v:.3g}"


def _numeric(v) -> bool:
    return pd.api.types.is_numeric_dtype(pd.Series(v).dropna().infer_objects())


def _groups_of(values: np.ndarray, *, per_unit: np.ndarray | None, kind: str, bins=None):
    """``(labels per measurement, the group order)`` for a factor. ``per_unit``: the
    value of each measurement's unit when the factor is one value per unit (binned over the
    units), else None. ``kind``: "time" (the VPC's bins), "number" or "level"."""
    from .results import _bins

    v = np.asarray(values)
    ok = pd.notna(v)
    labels = np.full(len(v), None, dtype=object)
    if kind == "time":
        t = v[ok].astype(float)
        which, k = _bins(t, bins)
        edges = []
        for b in range(k):
            tb = t[which == b]
            if not len(tb):
                edges.append(None)
                continue
            lo, hi = tb.min(), tb.max()
            edges.append(_fmt(lo) if lo == hi else f"{_fmt(lo)}–{_fmt(hi)}")
        labels[ok] = [edges[b] for b in which]
        return labels, [e for e in edges if e is not None]
    if kind == "number":
        x = v[ok].astype(float)
        base = per_unit if per_unit is not None else x
        base = np.asarray(base, float)
        base = base[np.isfinite(base)]
        distinct = np.unique(base)
        if len(distinct) <= FEW_VALUES:
            order = [_fmt(d) for d in distinct]
            labels[ok] = [_fmt(d) for d in x]
            return labels, order
        k = UNIT_BINS if per_unit is not None else OBS_BINS
        edges = np.unique(np.quantile(base, np.linspace(0, 1, k + 1)))
        if len(edges) < 2:
            return labels, []
        which = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
        names = []
        for b in range(len(edges) - 1):
            if b == 0:
                names.append(f"< {_fmt(edges[1])}")
            elif b == len(edges) - 2:
                names.append(f">= {_fmt(edges[b])}")
            else:
                names.append(f"{_fmt(edges[b])}–{_fmt(edges[b + 1])}")
        if len(names) == 1:
            names = [f"{_fmt(edges[0])}–{_fmt(edges[1])}"]
        labels[ok] = [names[b] for b in which]
        return labels, names
    levels = list(dict.fromkeys(str(x) for x in v[ok]))
    try:
        levels = sorted(levels, key=float)
    except ValueError:
        levels = sorted(levels)
    if len(levels) > MAX_LEVELS:
        return labels, []
    labels[ok] = [str(x) for x in v[ok]]
    return labels, levels


def _dose_info(units):
    """Each unit's dose times and its first dose's amount (None without a regimen)."""
    import tenqsp as tq

    times, amounts, targets = [], [], set()
    for u in units:
        reg = u.scenario.regimen
        if not isinstance(reg, tq.Regimen):
            return None, None, None
        t, a = [], None
        for e in reg.events:
            amt = getattr(e, "amount", None)
            if amt is None and hasattr(e, "rate"):  # an infusion
                amt = e.total if e.total is not None else (
                    e.rate * e.duration if e.rate is not None and e.duration is not None
                    else None)  # fmt: skip
            if not hasattr(e, "target") or not (hasattr(e, "amount") or hasattr(e, "rate")):
                continue  # a reset
            t.append(float(e.time))
            targets.add(e.target)
            if a is None and amt is not None:
                a = float(amt)
        times.append(np.array(t))
        amounts.append(a)
    return times, amounts, targets


def _words(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", text))


def _candidates(problem, df, unit_col) -> list[str]:
    """Data columns not read by the problem, constant within every unit, with two values or
    more: possible covariates the model does not use."""
    try:
        written = _words(problem.to_text())
    except Exception:  # noqa: BLE001
        written = set()
    used = set(problem._covariates())
    out = []
    keys = df[unit_col] if unit_col in df.columns else pd.Series(1, index=df.index)
    for c in map(str, df.columns):
        if c in used or c in written or c.upper() in RESERVED or c == unit_col:
            continue
        col = df[c]
        if col.nunique(dropna=True) < 2:
            continue
        if (col.groupby(keys, sort=False).nunique(dropna=True) > 1).any():
            continue
        out.append(c)
    return out


def patterns(result, *, by=None, bins=None, residual: str = "auto", n: int = SIM_N,
             seed: int = 0) -> Patterns:  # fmt: skip
    """Residual patterns of ``result`` (see the module). ``by``: more data columns to group
    by (a name or a list); ``bins``: the time bins, as for the VPC; ``residual``: "auto",
    "iwres" or "npd"; ``n``, ``seed``: the simulations for the npd (a run of ``npde()``
    with at least ``n`` simulations and the same ``blq`` is reused)."""
    from .results import _check_bins, _cond, _modes, sdtab

    bins = _check_bins(bins)
    if residual not in ("auto", "iwres", "npd"):
        raise ValueError(f"patterns: residual is \"auto\", \"iwres\" or \"npd\", got "
                         f"{residual!r}.")  # fmt: skip
    if isinstance(by, str):
        by = [by]
    by = list(by or [])
    problem = result.problem
    df = problem._data.table
    for c in by:
        if c not in df.columns:
            raise ValueError(f"patterns: by= {c!r} is not a column of the data.")
    cond = _cond(result)
    units = cond._units
    varying = [name for name, _ in getattr(cond, "varying", ())]
    population = bool(varying) or result.method == "nuts"
    if residual == "auto":
        residual = "npd" if population else "iwres"
    base = sdtab(result)
    unit_col = base.columns[0]
    note = ""
    if residual == "npd":
        cached = getattr(result, "_npde", None)
        if cached is not None and cached.blq == "cdf" and cached.n + cached.failed >= n:
            nd = cached
        else:
            from .npde import npde

            nd = npde(result, n=n, seed=seed)
        r = nd.table.npd.to_numpy(float)
        prediction = base.PRED.to_numpy(float)
        rname = "npd"
    else:
        r = base.IWRES.to_numpy(float)
        prediction = base.IPRED.to_numpy(float)
        rname = "IWRES"
        if population:
            note = ("IWRES with parameters varying between units: shrinkage can make "
                    "patterns appear or hide them; residual=\"npd\" simulates")  # fmt: skip

    # each measurement's data row, its unit index and position (sdtab's order)
    rows, uidx, pos = [], [], []
    for lk in cond._links:
        for i, u in enumerate(units):
            o = u.observations.get(lk["lhs"])
            if o is None:
                continue
            rows.append(np.asarray(o.rows, int) - 1)
            uidx.append(np.full(len(o.times), i))
            pos.append(np.arange(len(o.times)))
    rows, uidx, pos = map(np.concatenate, (rows, uidx, pos))
    data = pd.DataFrame({unit_col: base[unit_col].to_numpy(), "link": base.link.to_numpy(),
                         "TIME": base.TIME.to_numpy(float), rname: r,
                         "prediction": prediction})  # fmt: skip
    data["_unit"] = uidx
    data["_pos"] = pos
    keyed = df.iloc[rows].reset_index(drop=True)

    factors = []  # (name, values, per_unit values or None, kind, role)
    factors.append(("time", data.TIME.to_numpy(), None, "time", "time"))
    times, amounts, targets = _dose_info(units)
    if times is not None and any(len(t) > 1 for t in times):
        tad = np.full(len(data), np.nan)
        for k, (i, t) in enumerate(zip(uidx, data.TIME.to_numpy(), strict=True)):
            before = times[i][times[i] <= t]
            if len(before):
                tad[k] = t - before.max()
        data["time after dose"] = tad
        factors.append(("time after dose", tad, None, "time", "time after dose"))
    factors.append(("prediction", prediction, None, "number", "prediction"))
    if amounts is not None and len({a for a in amounts if a is not None}) > 1:
        per = np.array([np.nan if a is None else a for a in amounts], float)
        name = "dose" if len(targets) <= 1 else "first dose"
        data[name] = per[uidx]
        factors.append((name, per[uidx], per, "number", "dose"))
        levels = np.unique(per[np.isfinite(per)])
        if len(levels) <= FEW_VALUES:  # a nonlinearity in dose shows at some times
            tt = data.TIME.to_numpy(float)
            for lv in levels:
                fname = f"{name} {_fmt(lv)}, time"
                vals = np.where(per[uidx] == lv, tt, np.nan)
                data[fname] = vals
                factors.append((fname, vals, None, "time", "dose time"))
    used = problem._covariates()
    changing = set(problem._changing()) if hasattr(problem, "_changing") else set()
    cands = _candidates(problem, df, problem._unit or unit_col)
    covs = [(c, "covariate") for c in used] + [(c, "unused") for c in cands]
    covs += [(c, "by") for c in by if c not in used and c not in cands]
    for c, role in covs:
        v = keyed[c].to_numpy()
        per_unit = None
        if c not in changing and keyed.groupby(uidx)[c].nunique(dropna=True).max() <= 1:
            first = pd.Series(v).groupby(uidx).first()
            per_unit = first.reindex(range(len(units))).to_numpy()
        kind = "number" if _numeric(v) else "level"
        data[c] = v
        factors.append((c, v, per_unit, kind, role))

    links = list(dict.fromkeys(data.link))
    rows_out, groups, labels_of = [], {}, {}
    rr = data[rname].to_numpy(float)
    ug = data[unit_col].to_numpy()
    for name, values, per_unit, kind, role in factors:
        try:
            labels, order = _groups_of(values, per_unit=per_unit if kind == "number" else None,
                                       kind=kind, bins=bins)  # fmt: skip
        except (TypeError, ValueError):
            continue
        if len(order) < 2 and role != "time":
            continue
        labels_of[name] = (labels, order)
        res = rr
        if role == "dose time":  # against the other doses at the same time
            tl = labels_of["time"][0]
            key = pd.Series(list(zip(data.link, tl, strict=True)))
            res = rr - pd.Series(rr).groupby(key).transform("mean").to_numpy()
        for lhs in links:
            sel = data.link.to_numpy() == lhs
            groups[(name, lhs if len(links) > 1 else "")] = pd.DataFrame(
                {"group": labels[sel], "value": res[sel]}
            )
            for g in order:
                m = sel & (labels == g)
                t = _test(res[m], ug[m])
                if t is None:
                    continue
                rows_out.append(dict(factor=name, link=lhs if len(links) > 1 else "",
                                     group=g, statistic="mean", n=t[0], units=t[1],
                                     value=t[2], se=t[3], p=t[4], role=role))  # fmt: skip
                if role not in ("time", "prediction"):
                    continue
                q = _spread(rr[m], ug[m])
                if q is not None:
                    rows_out.append(dict(factor=name, link=lhs if len(links) > 1 else "",
                                         group=g, statistic="sd", n=q[0], units=q[1],
                                         value=q[2], se=q[3], p=q[4], role=role))  # fmt: skip
    if len(links) > 1:
        labels = data.link.to_numpy().astype(object)
        groups[("link", "")] = pd.DataFrame({"group": labels, "value": rr})
        for lhs in links:
            m = labels == lhs
            t = _test(rr[m], ug[m])
            if t is not None:
                rows_out.append(dict(factor="link", link="", group=lhs, statistic="mean",
                                     n=t[0], units=t[1], value=t[2], se=t[3], p=t[4],
                                     role="link"))  # fmt: skip

    # the units' normal scores by covariate
    Z = _modes(result)
    zchecked = []
    if Z is not None and varying:
        Z = np.asarray(Z, float)
        for c, role in covs:
            v = df.groupby(df[problem._unit] if problem._unit in df.columns else 0,
                           sort=False)[c].first()  # fmt: skip
            v = v.reindex([u.id for u in units]).to_numpy()
            if c in changing or (
                role == "by" and keyed.groupby(uidx)[c].nunique(dropna=True).max() > 1
            ):
                continue  # fmt: skip
            kind = "number" if _numeric(v) else "level"
            try:
                labels, order = _groups_of(v, per_unit=v if kind == "number" else None,
                                           kind=kind)  # fmt: skip
            except (TypeError, ValueError):
                continue
            if len(order) < 2:
                continue
            for k, p in enumerate(varying):
                fname = f"z({p}) by {c}"
                zchecked.append(fname)
                groups[(fname, "")] = pd.DataFrame({"group": labels, "value": Z[:, k]})
                for g in order:
                    m = labels == g
                    zz = Z[m, k]
                    if len(zz) < MIN_UNITS:
                        continue
                    se = float(zz.std(ddof=1) / np.sqrt(len(zz)))
                    if se <= 0:
                        continue
                    mean = float(zz.mean())
                    pv = float(2 * stats.t.sf(abs(mean) / se, len(zz) - 1))
                    rows_out.append(dict(factor=fname, link="", group=g, statistic="mean",
                                         n=len(zz), units=len(zz), value=mean, se=se, p=pv,
                                         role="z " + role))  # fmt: skip

    table = pd.DataFrame(rows_out, columns=["factor", "link", "group", "statistic", "n",
                                            "units", "value", "se", "p", "role"])  # fmt: skip
    table["p_holm"] = _holm(table.p.to_numpy(float))
    v = table.value.to_numpy(float)
    big = np.where(table.statistic == "sd", (v > SPREAD) | (v < 1 / SPREAD), np.abs(v) > SIZE)
    table["pattern"] = big & (table.p_holm.to_numpy(float) < LEVEL)
    checked = list(dict.fromkeys(table.factor))
    out = Patterns(table=table.drop(columns="role"), data=data.drop(columns=["_unit", "_pos"]),
                   residual=rname, checked=checked, name=problem.name, note=note)  # fmt: skip
    out._groups = groups
    out.findings = _findings(result, table, data, labels_of, rname, used, note)
    return out


# ----------------------------------------------------------------------------- the findings
def _p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.2g}"


def _sd(m: float) -> str:
    return f"{abs(m):.1f} SD {'above' if m > 0 else 'below'}"


def _findings(result, table, data, labels_of, rname, used, note):
    from .doctor import Finding

    out = []
    for (factor, link, stat), t in table.groupby(["factor", "link", "statistic"], sort=False):
        if not t.pattern.any():
            continue
        role = t.role.iloc[0]
        where = f"{link}, " if link else ""
        ev = {"groups": t.drop(columns="role").to_dict("records")}
        if stat == "sd":
            f = t[t.pattern]
            bits = [f"{row.group} {row.value:.2g} ({row.n} obs, {_p(row.p_holm)})"
                    for _, row in f.head(3).iterrows()]  # fmt: skip
            more = f"; and {len(f) - 3} more group{'s' * (len(f) > 4)}" if len(f) > 3 else ""
            out.append(Finding("residual patterns", "warning",
                               f"{where}the residuals' SD by {factor} is not 1, as the model "
                               f"says it is: " + "; ".join(bits) + more + ".",
                               _spread_remedy(role), evidence=ev))  # fmt: skip
            continue
        if role in ("time", "time after dose", "dose time"):
            phases = dict(zip(labels_of[factor][1], _phases(data, labels_of[factor], link),
                              strict=False))  # fmt: skip
            for run in _runs(t):
                r = t.loc[run]
                lo, hi = r.group.iloc[0].split("–")[0], r.group.iloc[-1].split("–")[-1]
                span = lo if lo == hi else f"{lo}–{hi}"
                m = r["value"].abs()
                size = f"{m.min():.1f}" if f"{m.min():.1f}" == f"{m.max():.1f}" else \
                    f"{m.min():.1f}–{m.max():.1f}"  # fmt: skip
                side = "above" if r["value"].iloc[0] > 0 else "below"
                ph = _run_phase([phases[g] for g in r.group if g in phases])
                than = ("the predictions, compared with the other doses at the same times"
                        if role == "dose time" else "the predictions")  # fmt: skip
                if role == "dose time":
                    ph = ""
                msg = (f"{where}{factor} {span}: the observations lie {size} SD {side} {than} "
                       f"({int(r.n.sum())} obs, {int(r.units.max())} units, "
                       f"{_p(r.p_holm.min())}){f' ({ph})' if ph else ''}.")  # fmt: skip
                in_run = np.isin(labels_of[factor][0], list(r.group))
                todo = (_remedy("dose", factor, r, used) if role == "dose time" else
                        _time_remedy(result, link, in_run, data))  # fmt: skip
                out.append(Finding("residual patterns", "warning", msg, todo, evidence=ev))
            continue
        f = t[t.pattern]
        f = f.reindex(f["value"].abs().sort_values(ascending=False).index)
        if role.startswith("z "):
            parts = ", ".join(f"{g} {m:+.1f}" for g, m in zip(t.group, t["value"], strict=True))
            msg = f"{factor}: the units' scores average {parts} ({_p(f.p_holm.min())})."
        else:
            bits = [f"{factor} {row.group}: the observations lie {_sd(row.value)} the "
                    f"predictions ({row.n} obs, {row.units} units, {_p(row.p_holm)})"
                    for _, row in f.head(2).iterrows()]  # fmt: skip
            more = f"; and {len(f) - 2} more group{'s' * (len(f) > 3)}" if len(f) > 2 else ""
            msg = where + "; ".join(bits) + more + "."
        out.append(
            Finding(
                "residual patterns", "warning", msg, _remedy(role, factor, f, used), evidence=ev
            )
        )
    checked = list(dict.fromkeys(table.factor))
    if checked:
        text = (f"{rname}: checked {', '.join(_short(checked))}; "
                f"{'no other pattern' if out else 'no pattern'}.")  # fmt: skip
        if note:
            text = text[:-1] + f" ({note})."
        out.append(Finding("residual patterns", "note", text))
    return out


def _runs(t):
    """Runs of patterns in neighbouring groups with the same sign (index labels of ``t``)."""
    runs, cur, last = [], [], None
    for k, (idx, row) in enumerate(t.iterrows()):
        sign = np.sign(row["value"])
        if row.pattern and cur and last == (k - 1, sign):
            cur.append(idx)
        elif row.pattern:
            if cur:
                runs.append(cur)
            cur = [idx]
        last = (k, sign) if row.pattern else None
    if cur:
        runs.append(cur)
    return runs


def _short(names):
    """z(..) by c factors folded into one entry per covariate; time within each dose level
    into one."""
    out, zs = [], {}
    for n in names:
        if n.endswith(", time") and ("dose " in n):
            if "time within each dose" not in out:
                out.append("time within each dose")
        elif n.startswith("z(") and " by " in n:
            p, c = n[2:].split(") by ", 1)
            zs.setdefault(c, []).append(p)
        else:
            out.append(n)
    out += [f"z({', '.join(ps)}) by {c}" for c, ps in zs.items()]
    return out


def _phases(data, labelled, link):
    """For each group in order: before the peak of the predictions, at it, or after it
    (empty when there are fewer than 3 groups)."""
    labels, order = labelled
    if len(order) < 3:
        return []
    sel = (data.link.to_numpy() == link) if link else np.ones(len(data), bool)
    pr = data.prediction.to_numpy(float)
    med = np.array([np.nanmedian(pr[sel & (labels == g)]) if (sel & (labels == g)).any()
                    else np.nan for g in order])  # fmt: skip
    if not np.isfinite(med).any():
        return []
    peak = int(np.nanargmax(med))
    if peak == 0:
        return ["at the peak of the predictions"] + ["in their decline"] * (len(order) - 1)
    if peak == len(order) - 1:
        return ["while the predictions rise"] * (len(order) - 1) + ["at their highest"]
    return (
        ["before the peak of the predictions"] * peak
        + ["at the peak of the predictions"]
        + ["after the peak of the predictions"] * (len(order) - peak - 1)
    )


def _run_phase(phases):
    if not phases:
        return ""
    if phases[0] == phases[-1]:
        return phases[0]
    return "around the peak of the predictions"


def _time_remedy(result, link, in_run, data):
    s = _sensitivity_text(result, link, in_run, data)
    if not s:
        return "the model's time course is off there: its structure may be wrong."
    return s + "; the part of the model acting through them may be wrong."


def _spread_remedy(role):
    if role == "prediction":
        return ("the residual error changes with the prediction differently from the error "
                "model: try proportional or combined error.")  # fmt: skip
    return ("the scatter changes with time differently from the model: the error model, or "
            "the variability between units, may be wrong there.")  # fmt: skip


def _remedy(role, factor, f, used):
    if role == "prediction":
        return ("if the misfit shifts or spreads with the size of the prediction, the error "
                "model may be wrong (try proportional or combined); a shift only at high or "
                "low values can also come from the model's structure.")  # fmt: skip
    if role == "dose":
        return (
            "the model's response to the size of the dose differs from the data's (for "
            "example a saturable process the model treats as linear, or the reverse)."
        )
    if role == "link":
        return f"{f.group.iloc[0]} is misfit overall: look at its observe line and error model."
    c = factor.split(" by ")[-1]
    if role.startswith("z "):
        p = factor[2:].split(")")[0]
        if c in used:
            return f"{c} is in the model: its effect on {p} may have the wrong form."
        return f"try an effect of {c} on {p}."
    if c in used:
        return f"{c} is in the model: the form of its effect may be wrong."
    return f"the model may lack an effect of {c}."


def _sensitivity_text(result, link, in_run, data) -> str:
    """The parameters the predictions in a run of groups depend on most: shares of the
    summed elasticity (p df/dp over its measurements, weighted by 1/sd), and those whose
    share is at least twice what it is over the link's other measurements."""
    try:
        g, names = _sensitivity(result, link, in_run, data)
        rest, _ = _sensitivity(result, link, ~in_run, data)
    except Exception:  # noqa: BLE001
        return ""
    if g is None or not np.isfinite(g).all() or np.sum(np.abs(g)) == 0:
        return ""
    share = np.abs(g) / np.sum(np.abs(g))
    top = [k for k in np.argsort(-share) if share[k] >= SHARE][:3]
    if not top:
        return ""
    text = "the predictions there depend mostly on " + _and(
        [f"{names[k]} ({share[k]:.2f})" for k in top]
    )
    if rest is not None and np.isfinite(rest).all() and np.sum(np.abs(rest)) > 0:
        other = np.abs(rest) / np.sum(np.abs(rest))
        more = [k for k in top if share[k] >= 2 * other[k]]
        if more:
            text += ", and on " + _and([f"{names[k]} more than elsewhere ({share[k]:.2f} "
                                        f"against {other[k]:.2f})" for k in more])  # fmt: skip
    return text


def _and(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _base_name(n: str) -> str:
    return re.sub(r"__(occ|piece)\d+$", "", n)


def _sensitivity(result, link, in_group, data):
    from .results import _cond, _modes, _xs

    cond, x = _cond(result), _xs(result)
    lk = next(lk for lk in cond._links if not link or lk["lhs"] == link)
    lhs = lk["lhs"]
    m = in_group & (data.link.to_numpy() == lhs)
    if not m.any():
        return None, []
    I = jnp.asarray(data["_unit"].to_numpy()[m])  # noqa: E741
    J = jnp.asarray(data["_pos"].to_numpy()[m])
    Z = _modes(result)
    P = cond._model_params(x, None if Z is None else jnp.asarray(Z))
    pred0 = cond._predictions(x, cond._fs(P))[lhs]
    sd = cond._sd(lk, x, pred0) if lk["error"] else jnp.ones_like(pred0)
    w = 1.0 / jnp.asarray(sd)[I, J]

    def f(s):
        out = cond._fs(P * (1.0 + s)[None, :])
        return jnp.sum(cond._predictions(x, out)[lhs][I, J] * w)

    wrt = list(cond._wrt)
    s0 = jnp.zeros(len(wrt))
    try:
        g = np.asarray(jax.grad(f)(s0))
    except Exception:  # noqa: BLE001 - a backend without reverse mode: differences
        h = 1e-4
        f0 = float(f(s0))
        g = np.array([(float(f(s0.at[k].set(h))) - f0) / h for k in range(len(wrt))])
    names = list(dict.fromkeys(_base_name(n) for n in wrt))
    agg = np.zeros(len(names))
    for k, n in enumerate(wrt):
        agg[names.index(_base_name(n))] += g[k]
    return agg, names
