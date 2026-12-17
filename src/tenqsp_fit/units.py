# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""The data as the fit reads them: one unit per value of the unit column, each with a TenQSP
scenario (its doses and output times), its measurements per link and its covariates; checks
of the rows (with row numbers and what to change)."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import tenqsp as tq

from . import data as D
from .errors import nearest

__all__ = ["Observations", "Unit"]

# columns TenQSP's dose-table reader takes
_DOSE_COLUMNS = ("TIME", "AMT", "RATE", "DUR", "ADDL", "II", "EVID", "MDV", "SS")


@dataclass(frozen=True, eq=False)
class Observations:
    """The measurements of one link in one unit: ``times``, ``values``, the data ``rows``
    (counted from 1 after the header) and, for a censored link, the limit of each
    measurement (``below``) and which measurements are censored (``censored``; both None when
    the link is not censored), and a lower limit (``above``; None without one). A censored
    measurement's value is not read (NaN for text)."""

    link: str
    times: np.ndarray
    values: np.ndarray
    rows: np.ndarray
    below: np.ndarray | None = None
    censored: np.ndarray | None = None
    above: np.ndarray | None = None

    def __eq__(self, other) -> bool:  # the same data; row numbers aside
        if not isinstance(other, Observations):
            return NotImplemented
        same_below = (self.below is None) == (other.below is None) and (
            self.below is None
            or (
                np.array_equal(self.below, other.below, equal_nan=True)
                and np.array_equal(self.censored, other.censored)
                and (self.above is None) == (other.above is None)
                and (self.above is None or np.array_equal(self.above, other.above, equal_nan=True))
            )
        )
        return (
            self.link == other.link
            and np.array_equal(self.times, other.times)
            and np.array_equal(
                np.where(self.censored, np.nan, self.values)
                if self.censored is not None
                else self.values,
                np.where(other.censored, np.nan, other.values)
                if other.censored is not None
                else other.values,
                equal_nan=True,
            )
            and same_below
        )

    __hash__ = None

    def __repr__(self) -> str:
        return f"<{len(self.times)} observations of {self.link}>"


@dataclass(frozen=True, eq=False)
class Unit:
    """One experimental unit (a subject, an animal, a flask, a well) as the fit reads it:
    its ``id``, a TenQSP ``scenario`` (its doses as a regimen and the times of its
    measurements; no parameter values: those come from the fit), its ``observations`` by
    link, and its ``covariates`` (the data columns the fit's formulas use, one value per
    unit). A covariate whose value changes within the unit is NaN in ``covariates``, and
    ``changes`` holds its values and their times: ``{"WT": ((0.0, 24.0), (70.0, 75.0))}``.
    With an occasion column, ``occasions``: the occasions' labels in time order and the time
    each one after the first starts (``starts``, one fewer). Two units are equal when they
    hold the same data, whatever the rows they came from."""

    id: object
    scenario: tq.Scenario
    observations: dict
    covariates: dict
    occasions: tuple = ()
    starts: tuple = ()
    changes: dict = field(default_factory=dict)

    def __eq__(self, other) -> bool:
        if not isinstance(other, Unit):
            return NotImplemented
        return (
            self.id == other.id
            and self.scenario == other.scenario
            and _same_values(self.covariates, other.covariates)
            and self.observations == other.observations
            and self.occasions == other.occasions
            and self.starts == other.starts
            and self.changes == other.changes
        )

    __hash__ = None

    def __repr__(self) -> str:
        evs = events(self.scenario)
        n = sum(e["kind"] != "reset" for e in evs)
        resets = len(evs) - n
        obs = ", ".join(f"{k} {len(v.times)}" for k, v in self.observations.items())
        occ = f"; {len(self.occasions)} occasions" if len(self.occasions) > 1 else ""
        tv = f"; {', '.join(self.changes)} changing" if self.changes else ""
        rs = f", {resets} reset{'s' * (resets != 1)}" if resets else ""
        return (
            f"<unit {self.id}: {n} dose{'s' * (n != 1)}{rs}, {len(self.scenario.times)} times; "
            f"{obs}{occ}{tv}>"
        )


def _same_values(a: dict, b: dict) -> bool:
    """Two dicts of covariates are the same, NaN (a covariate that changes) equal to NaN."""

    def nan(v):
        return isinstance(v, float) and math.isnan(v)

    return a.keys() == b.keys() and all(a[k] == b[k] or (nan(a[k]) and nan(b[k])) for k in a)


INTERPOLATIONS = ("next", "previous", "linear")


def covariate_at(times, values, t: float, how: str = "next") -> float:
    """The value of a covariate that changes within a unit at time ``t``, from its values at
    ``times`` (sorted, distinct): ``next`` (NONMEM: a record's value holds over the time up
    to it), ``previous`` (Monolix: from the record on) or ``linear`` (straight lines between
    the records). At a record's time each gives that record's value; before the first time,
    the first value; after the last, the last."""
    T = np.asarray(times, float)
    V = np.asarray(values, float)
    if how == "linear":
        return float(np.interp(t, T, V))
    if how == "next":
        j = int(np.searchsorted(T, t, side="left"))
        return float(V[min(j, len(V) - 1)])
    j = int(np.searchsorted(T, t, side="right")) - 1
    return float(V[max(j, 0)])


# ----------------------------------------------------------------------------- helpers
def events(sc: tq.Scenario) -> list[dict]:
    """A scenario's doses as TenQSP lists them; none for the model's own doses."""
    return sc.regimen.to_list() if isinstance(sc.regimen, tq.Regimen) else []


def plain_id(v):
    """A unit's value as TenQSP gives it: a whole number as an int."""
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def rows_text(idx) -> str:
    """Data rows (0-based positions) as the user counts them: "row 3", "rows 3, 7 and 9",
    "rows 3, 7, 9, 12, 15 and 4 more"."""
    n = [int(i) + 1 for i in idx]
    if len(n) == 1:
        return f"row {n[0]}"
    if len(n) <= 5:
        return f"rows {', '.join(map(str, n[:-1]))} and {n[-1]}"
    return f"rows {', '.join(map(str, n[:5]))} and {len(n) - 5} more"


def _have(idx) -> str:
    return "has" if len(idx) == 1 else "have"


def measurement_rows(df: pd.DataFrame, column: str) -> np.ndarray:
    """The rows holding a measurement in ``column``: for DV, the observation records; for
    another column (a wide table, or ``LNDV``), rows with a value there that are observation
    records too (EVID 0 when there is an EVID column, else not MDV 1) and give no dose."""
    if column == "DV":
        return D.observation_rows(df)
    rows = df[column].notna().to_numpy() & ~D.dose_rows(df)
    if "EVID" in df.columns:
        rows &= (df["EVID"] == 0).to_numpy()
    elif "MDV" in df.columns:
        rows &= (df["MDV"].fillna(0) != 1).to_numpy()
    return rows


def ignored_rows(df: pd.DataFrame, column: str, ignored=()) -> np.ndarray:
    """The rows of ``column`` that ``ignore`` lines leave out (``ignored``: their
    ``(column, where)``)."""
    out = np.zeros(len(df), bool)
    for col, where in ignored:
        if col == column:
            out |= link_rows(df, col, where)
    return out


def link_rows(
    df: pd.DataFrame, column: str, where: str | None, censor_where: str | None = None,
    ignored=(),
) -> np.ndarray:  # fmt: skip
    """The rows a link (or an ``ignore`` line) reads: measurements in ``column``
    (``measurement_rows``), picked by ``where``. Rows its censor line's condition marks
    (``censor conc where CENS == 1 ...``) are measurements too, whatever their DV. Rows that
    ``ignore`` lines on the same column leave out (``ignored``) are not read."""
    rows = measurement_rows(df, column)
    if censor_where is not None:
        rows = rows | (D.evaluate_condition(censor_where, df) & ~D.dose_rows(df))
    if where is not None:
        rows = rows & D.evaluate_condition(where, df)
    if ignored:
        rows = rows & ~ignored_rows(df, column, ignored)
    return rows


def censored_rows(df: pd.DataFrame, column: str, below, where: str | None) -> np.ndarray:
    """The rows a censor line marks: those meeting its condition when it has one (a flag,
    ``CENS == 1``, or a text, ``DV == "BLQ"``); otherwise those whose value is strictly below
    the limit (a number or a column)."""
    if where is not None:
        return D.evaluate_condition(where, df)
    dv = pd.to_numeric(df[column], errors="coerce").to_numpy(float)
    lim = (
        pd.to_numeric(df[below], errors="coerce").to_numpy(float)
        if isinstance(below, str)
        else np.full(len(df), float(below))
    )
    with np.errstate(invalid="ignore"):
        return dv < lim


def _num_column(df, col, add, origin, what, exempt=None):
    """A column as numbers; text that is not a number is a problem with its rows (except the
    ``exempt`` rows: those a censor line marks)."""
    values = pd.to_numeric(df[col], errors="coerce")
    bad = values.isna().to_numpy() & df[col].notna().to_numpy()
    if exempt is not None:
        bad &= ~exempt
    bad = np.flatnonzero(bad)
    if len(bad):
        hint = "."
        if col == "DV":
            words = ", ".join(f'"{w}"' for w in pd.unique(df[col].iloc[bad])[:3])
            hint = (
                f": {words}. If a text marks values below the limit of quantification, say "
                'so: censor <observable> where DV == "BLQ" below <limit>.'
            )
        add(
            origin,
            f"{col}: {rows_text(bad)} {'is' if len(bad) == 1 else 'are'} not numbers "
            f"({what}){hint}",
        )
    return values


# ----------------------------------------------------------------------------- row checks
def row_problems(df: pd.DataFrame, unit: str | None, add, origin, censored=None, *,
                 records=None) -> None:  # fmt: skip
    """Pre-flight checks of the rows: each problem names its rows and what to change.
    ``censored``: rows a censor line's condition marks (their DV is not read); ``records``:
    the rows that are records of a unit (``data.record_rows``; default: observation records
    and doses)."""
    cols = set(df.columns)
    exempt = censored if censored is not None else np.zeros(len(df), bool)
    obs, dose = D.observation_rows(df), D.dose_rows(df)
    used = obs | dose if records is None else records
    if "TIME" not in cols:
        add(
            origin,
            f"the data have no TIME column.{nearest('TIME', cols)} Map it: data ... "
            "with TIME=<column>.",
        )
        return
    time = _num_column(df, "TIME", add, origin, "times")
    missing = np.flatnonzero(time.isna().to_numpy() & used)
    if len(missing):
        add(origin, f"TIME is missing on {rows_text(missing)}; give every record its time.")
    neg = np.flatnonzero((time < 0).to_numpy() & used)
    if len(neg):
        add(
            origin,
            f"TIME is below 0 on {rows_text(neg)}; the model starts at 0. Shift the times so the "
            "first record is at 0 or later.",
        )
    if unit is not None and unit in cols:
        no_unit = np.flatnonzero(df[unit].isna().to_numpy() & used)
        if len(no_unit):
            add(origin, f"{unit} (the unit) is missing on {rows_text(no_unit)}.")
    for c in ("AMT", "DV", "EVID", "MDV", "RATE", "SS", "ADDL", "II"):
        if c in cols:
            _num_column(
                df, c, add, origin, "a NONMEM column holds numbers", exempt if c == "DV" else None
            )
    if "EVID" in cols:
        evid = pd.to_numeric(df["EVID"], errors="coerce")
        no_evid = np.flatnonzero(df["EVID"].isna().to_numpy())
        if len(no_evid):  # neither a measurement nor a dose: it would be dropped unseen
            add(
                origin,
                f"EVID is missing on {rows_text(no_evid)}; give every row its EVID (0 a "
                "measurement, 1 a dose, 2 neither).",
            )
        bad = np.flatnonzero(~evid.isin([0, 1, 2, 3, 4]).to_numpy() & df["EVID"].notna())
        if len(bad):
            add(origin, f"EVID is 0, 1, 2, 3 or 4; {rows_text(bad)} {_have(bad)} other values.")
        amt = pd.to_numeric(df["AMT"], errors="coerce").fillna(0) if "AMT" in cols else None
        if amt is not None:
            r = np.flatnonzero(((evid == 0) & (amt != 0)).to_numpy())
            if len(r):
                add(
                    origin,
                    f"{rows_text(r)} {_have(r)} EVID 0 (a measurement) and a dose amount "
                    "(AMT); a dose has EVID 1. Give the dose and the measurement on separate rows.",
                )
            # a missing amount is refused; an amount of 0 is a dose of 0 (a placebo record)
            given = pd.to_numeric(df["AMT"], errors="coerce").notna()
            r = np.flatnonzero(((evid == 1) & ~given).to_numpy())
            if len(r):
                add(origin, f"{rows_text(r)} {_have(r)} EVID 1 (a dose) but no amount (AMT).")
        if "MDV" in cols:
            mdv = pd.to_numeric(df["MDV"], errors="coerce").fillna(0)
            r = np.flatnonzero(((evid == 0) & (mdv == 1)).to_numpy())
            if len(r):
                add(
                    origin,
                    f"{rows_text(r)} {_have(r)} EVID 0 (a measurement) and MDV 1 (no measurement); "
                    "set EVID 2 for a row that is not a measurement.",
                )
        if "DV" in cols:
            r = np.flatnonzero(((evid == 0) & df["DV"].isna()).to_numpy() & ~exempt)
            if len(r):
                add(
                    origin,
                    f"{rows_text(r)} {_have(r)} EVID 0 (a measurement) but no DV. Set EVID 2 for a "
                    "row that is not a measurement; a value below the limit of quantification "
                    "is written as the limit, with a censor line (censor <observable> below "
                    "LLOQ).",
                )
    # times go forward within a unit, in the order of the file
    groups = (
        df.groupby(df[unit], sort=False).indices if unit in cols else {None: np.arange(len(df))}
    )
    back = []
    t = time.to_numpy()
    for idx in groups.values():
        idx = idx[used[idx] & ~np.isnan(t[idx])]
        if len(idx) > 1:
            back += list(idx[1:][np.diff(t[idx]) < 0])
    if back:
        add(
            origin,
            f"times go back on {rows_text(back)} (earlier than the row before, in the same "
            "unit). Sort the data by unit, then time.",
        )
    dup = np.flatnonzero(df.duplicated(keep="first").to_numpy() & used)
    if len(dup):
        warnings.warn(
            f"the data repeat earlier rows exactly at {rows_text(dup)}; they are read as "
            "separate records. Remove them if they are copies.",
            stacklevel=4,
        )


def constant_problems(df, unit, column, what, add, origin) -> None:
    """A column read once per unit (a dose column, a covariate) has one value per unit."""
    if column not in df.columns:
        return
    keys = df[unit] if unit in df.columns else pd.Series(1, index=df.index)
    missing = np.flatnonzero(df[column].isna().to_numpy())
    if len(missing):
        add(origin, f"{column} ({what}) is missing on {rows_text(missing)}.")
    changing = [
        plain_id(k) for k, g in df[column].groupby(keys, sort=False) if g.dropna().nunique() > 1
    ]
    if changing:
        shown = ", ".join(map(str, changing[:5])) + (" ..." if len(changing) > 5 else "")
        add(
            origin,
            f"{column} ({what}) changes within units {shown}; it is read once per unit. "
            "Values that change with time are not supported yet.",
        )


def covariate_series(df, in_unit, column, time):
    """A covariate's values in one unit and their times, sorted by time: every row of the
    unit with a value and a time (dose rows and other records included, as NONMEM reads
    covariates). Returns ``(times, values, conflict)``: equal values at one time are one
    point; ``conflict`` is the first time with two different values (None if none)."""
    idx = np.flatnonzero(in_unit & df[column].notna().to_numpy() & ~np.isnan(time))
    idx = idx[np.argsort(time[idx], kind="stable")]
    times, values = [], []
    for i in idx:
        t, v = float(time[i]), _plain_value(df[column].iloc[i])
        if times and t == times[-1]:
            if v != values[-1]:
                return tuple(times), tuple(values), t
            continue
        times.append(t)
        values.append(v)
    return tuple(times), tuple(values), None


def covariate_problems(df, unit, column, add, origin) -> None:
    """A covariate has a value on every row; one that changes within a unit holds numbers,
    and one value at each time."""
    if column not in df.columns:
        return
    missing = np.flatnonzero(df[column].isna().to_numpy())
    if len(missing):
        add(origin, f"{column} (a covariate) is missing on {rows_text(missing)}.")
        return
    keys = df[unit].map(plain_id) if unit in df.columns else pd.Series(1, index=df.index)
    time = pd.to_numeric(df["TIME"], errors="coerce").to_numpy(float)
    for k, idx in df.groupby(keys, sort=False).indices.items():
        if df[column].iloc[idx].nunique() <= 1:
            continue
        in_unit = np.zeros(len(df), bool)
        in_unit[idx] = True
        values = pd.to_numeric(df[column].iloc[idx], errors="coerce")
        if values.isna().any():
            add(
                origin,
                f"{column} (a covariate) changes within unit {plain_id(k)} and is not a number "
                "there; a covariate that changes with time holds numbers.",
            )
            return
        _, _, conflict = covariate_series(df, in_unit, column, time)
        if conflict is not None:
            add(
                origin,
                f"{column} (a covariate) has two different values at t={D.value_text(conflict)} "
                f"in unit {plain_id(k)}; give one value at each time.",
            )
            return


def occasion_problems(df, unit, column, add, origin, records) -> None:
    """The occasion column: a value on every record, and within a unit each occasion one
    stretch of time (records in time order; an occasion does not come back after another)."""
    if column not in df.columns:
        return
    used = records
    missing = np.flatnonzero(df[column].isna().to_numpy() & used)
    if len(missing):
        add(
            origin,
            f"{column} (the occasion) is missing on {rows_text(missing)}; give every record its "
            "occasion.",
        )
        return
    keys = df[unit] if unit in df.columns else pd.Series(1, index=df.index)
    back = []
    for k, idx in df.groupby(keys, sort=False).indices.items():
        idx = idx[used[idx]]
        seen, last = set(), object()
        for i in idx:
            v = df[column].iloc[i]
            if v != last:
                if v in seen:
                    back.append((plain_id(k), plain_id(v), i))
                    break
                seen.add(v)
                last = v
    if back:
        u, v, i = back[0]
        more = f" (and in {len(back) - 1} more units)" if len(back) > 1 else ""
        add(
            origin,
            f"{column} (the occasion) comes back to {v} on row {i + 1} of unit {u}{more}, after "
            "another occasion. Each occasion is one stretch of time in a unit: number a later "
            "period as a new occasion.",
        )


def _occasions(df, column, in_unit, time, observed):
    """A unit's occasions in time order and the time each one after the first starts: the
    time of its first record. When a measurement of the occasion before is recorded at that
    same time (a trough sampled before the dose that opens the next occasion), it keeps the
    earlier occasion's values, as NONMEM reads the records: the switch is then set just after
    that time."""
    idx = np.flatnonzero(in_unit & (observed | D.observation_rows(df) | D.dose_rows(df)))
    labels, starts = [], []
    occ = df[column].to_numpy()
    for i in idx:
        v = _plain_value(occ[i])
        if not labels or v != labels[-1]:
            if labels:
                t = float(time[i])
                before = [j for j in idx if j < i and observed[j] and time[j] == t]
                starts.append(t + 1e-9 * max(1.0, abs(t)) if before else t)
            labels.append(v)
    return tuple(labels), tuple(starts)


# ----------------------------------------------------------------------------- building
@dataclass
class Plan:
    """What ``build`` needs from the problem."""

    unit: str | None
    doses: list  # the _Doses declarations (several only for doses given as columns)
    links: list  # (lhs, column, where) of each observe line
    ignored: list  # (column, where) of each ignore line
    censors: dict  # lhs key -> (limit: a number or a column, condition or None, lower limit)
    covariates: list  # data columns the fit's formulas use
    reads: dict  # observable -> compartments it reads directly
    occasion: str | None = None  # the occasion column
    set_by: dict | None = None  # "duration"/"rate" -> places where the model sets it


def build(df: pd.DataFrame, plan: Plan, add, origin_of) -> list[Unit]:
    """The units, in the order they first appear in the data. Problems found while
    building (TenQSP refusing a dose record, a measurement at a dose time) go to ``add``."""
    unit = plan.unit
    keys = df[unit].map(plain_id) if unit else pd.Series(1, index=df.index)
    order = list(pd.unique(keys[keys.notna()]))
    time = pd.to_numeric(df["TIME"], errors="coerce").to_numpy(float)
    regimens = _regimens(df, keys, order, plan, add, origin_of)
    link_masks = []
    for lhs, col, where in plan.links:
        limit, cwhere, lower = plan.censors.get("".join(lhs.split()), (None, None, None))
        cens = censored_rows(df, col, limit, cwhere) if limit is not None else None
        rows = link_rows(df, col, where, cwhere, plan.ignored)
        link_masks.append((lhs, col, rows, limit, cens, lower))
    observed = np.zeros(len(df), bool)
    for m in link_masks:
        observed |= m[2]
    units = []
    for k in order:
        in_unit = (keys == k).to_numpy()
        observations = {}
        for lhs, col, mask, limit, cens, lower in link_masks:
            rows = np.flatnonzero(mask & in_unit)
            if not len(rows):
                continue

            def per_row(v, rows=rows):
                if v is None or isinstance(v, str) and v not in df.columns:
                    return None  # a missing column is reported by the checks
                if isinstance(v, str):
                    return pd.to_numeric(df[v], errors="coerce").to_numpy(float)[rows]
                return np.full(len(rows), float(v))

            below, above = per_row(limit), per_row(lower)
            sort = np.argsort(time[rows], kind="stable")
            rows = rows[sort]
            observations[lhs] = Observations(
                lhs,
                time[rows],
                pd.to_numeric(df[col], errors="coerce").to_numpy(float)[rows],
                rows + 1,
                None if below is None else below[sort],
                None if cens is None else cens[rows],
                None if above is None else above[sort],
            )
        if not observations:
            continue  # no linked measurement: nothing to fit (reported in the summary)
        times = np.unique(np.concatenate([o.times for o in observations.values()]))
        cov, changes = {}, {}
        for c in plan.covariates:
            ts, vs, _ = covariate_series(df, in_unit, c, time)
            if len(set(vs)) > 1:
                cov[c], changes[c] = math.nan, (ts, tuple(float(v) for v in vs))
            else:
                cov[c] = _plain_value(df.loc[in_unit, c].dropna().iloc[0])
        if not plan.doses:  # no doses line: the model's own doses (if any)
            sc = tq.Scenario(name=str(k), times=times)
        else:
            sc = tq.Scenario(name=str(k), regimen=regimens.get(k, tq.Regimen()), times=times)
        occasions, starts = (
            _occasions(df, plan.occasion, in_unit, time, observed)
            if plan.occasion in df.columns  # a missing column is reported by the checks
            else ((), ())
        )
        units.append(Unit(k, sc, observations, cov, occasions, starts, changes))
        _dose_time_problems(df, units[-1], in_unit, time, plan, add, origin_of)
    return units


def _plain_value(v):
    v = plain_id(v)
    return float(v) if isinstance(v, int) else v


def _regimens(df, keys, order, plan, add, origin_of) -> dict:
    if not plan.doses:
        return {}
    d = plan.doses[0]
    if d.column is not None:  # one statement per place
        out = {}
        for k in order:
            unit = (keys == k).to_numpy()
            for d in plan.doses:
                amount = df.loc[unit, d.column].dropna()
                if len(amount):
                    reg = tq.bolus(d.into, float(amount.iloc[0]), times=[d.at])
                    out[k] = out[k] + reg if k in out else reg
        return out
    rows = D.dose_rows(df)
    if "EVID" in df.columns:  # a reset without a dose (EVID 3) goes to TenQSP's reader too
        rows = rows | (pd.to_numeric(df["EVID"], errors="coerce") == 3).to_numpy()
    if not rows.any():
        return {}
    table = df.loc[rows, [c for c in _DOSE_COLUMNS if c in df.columns]].copy()
    table.insert(0, "ID", keys[rows].to_numpy())
    if d.into is not None:
        table["CMT"] = d.into
        targets = None
    else:
        table["CMT"] = df.loc[rows, "CMT"].map(plain_id).to_numpy()
        targets = d.cmt
    try:
        out = {plain_id(k): r for k, r in tq.regimens_from_table(table, targets=targets).items()}
    except ValueError as e:  # TenQSP refuses a record: say so, do not read it differently
        add(origin_of("doses"), f"TenQSP cannot read the dose records: {e}")
        return {}
    _model_set_problems(df, rows, table, plan, add, origin_of)
    return out


def _model_set_problems(df, rows, table, plan, add, origin_of) -> None:
    """RATE -1 (-2) needs the model to set the infusion rate (duration) into that place, as
    NONMEM needs R1 (D1) in $PK; said here rather than when the fit first runs."""
    if "RATE" not in table.columns or plan.set_by is None:
        return
    rate = pd.to_numeric(table["RATE"], errors="coerce").to_numpy()
    where = np.flatnonzero(rows)
    for code, word, example in ((-2, "duration", "D1"), (-1, "rate", "R1")):
        for target in pd.unique(table["CMT"][rate == code]):
            if not isinstance(target, str) or target in plan.set_by[word]:
                continue  # a number without a mapping is TenQSP's message above
            r = where[(rate == code) & (table["CMT"] == target).to_numpy()]
            add(
                origin_of("doses"),
                f"{rows_text(r)}: RATE {code} (the infusion {word} set by the model) into "
                f"{target}, but the model sets no {word} there. Add '{word} {target} = "
                f"{example}' to the model, with {example} a parameter, as NONMEM needs "
                f"{example} in $PK; or give the {word} in the data.",
            )


def _dose_time_problems(df, u: Unit, in_unit, time, plan, add, origin_of) -> None:
    """A measurement at the time of a dose into a compartment it reads directly: TenQSP gives
    the value just after the dose, NONMEM the value just before when the measurement row
    comes first. Unambiguous only when the dose row comes first in the file. Only a bolus
    jumps the value; at the start of an infusion before and after are the same."""
    doses = [(e["time"], e["target"]) for e in events(u.scenario) if e["kind"] == "bolus"]
    if not doses:
        return
    dose_rows = np.flatnonzero(D.dose_rows(df) & in_unit) if plan.doses[0].column is None else []
    clash = []
    for lhs, o in u.observations.items():
        reads = set().union(*(plan.reads.get(n, set()) for n in tq.formula(lhs).names))
        for t_dose, target in doses:
            if target not in reads:
                continue
            for r, t in zip(o.rows - 1, o.times, strict=True):
                if t != t_dose:
                    continue
                before = [x for x in dose_rows if time[x] == t and x < r]
                if not before:
                    clash.append((r, t, target, lhs))
    if clash:
        r, t, target, lhs = clash[0]
        add(
            origin_of("data"),
            f"{rows_text(sorted({c[0] for c in clash}))}: a measurement of {lhs} at the time of "
            f"a dose into {target} (first: t={D.value_text(t)}, unit {u.id}), which {lhs} reads "
            "directly. TenQSP gives the value just after the dose; NONMEM reads a measurement "
            "recorded before the dose (or at a dose time set by ADDL) as the value just before "
            "it. Values just before a dose are not supported yet: if these are pre-dose "
            "samples, give them a time just before the dose; if they are after the dose, put "
            "the dose row first.",
        )
