# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Levels above the unit: ``group STUDY, SITE`` (outer to inner), sites within studies and
units within sites.

A quantity written with a spread at a level (``lognormal(median=0.13, sdlog=0.3,
sdlog_study=0.2, sdlog_site=0.1)``) has, on the scale where its family is normal, an effect
per group of that level on top of the unit's own: ``log CL = log median + study effect + site
effect + unit effect``. Each effect is shared by everything below it. The groups of a level
are numbered here, from the data: a unit belongs to one group of each level, and a group to
one group of the level above (nesting is checked; crossed levels are not supported).

``group experiment, SITE`` takes the experiments as the outer level (several experiments in
one problem); the sites of each experiment are its own, so they may be numbered alike in
different experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .units import plain_id, rows_text

EXPERIMENT = "experiment"


def level_name(column: str) -> str:
    """A level's name: its column in lower case (``sdlog_study`` for the column STUDY)."""
    return column.lower()


@dataclass
class Groups:
    """The groups of each level: ``levels`` (level name, column) outer to inner; ``index``
    (units, levels): each unit's group at each level, numbered from 0 within the level;
    ``labels``: per level, each group's label as the data give it; ``outer`` per level, each
    group's group at the level above (-1 for the outermost)."""

    levels: list[tuple[str, str]]
    index: np.ndarray
    labels: list[list]
    outer: list[np.ndarray]

    @property
    def names(self) -> list[str]:
        """Each level as written: its column, or experiment."""
        return [EXPERIMENT if lv == EXPERIMENT else col for lv, col in self.levels]

    @property
    def counts(self) -> list[int]:
        return [len(lab) for lab in self.labels]

    def label(self, j: int, g: int) -> str:
        return f"{self.names[j]}={self.labels[j][g]}"


def _keys(df, columns: list[str], j: int) -> pd.Series:
    """Each row's group at level j: its label, qualified by the experiment when the
    experiments are the outer level (their sites are their own)."""
    v = df[columns[j]].map(plain_id).astype(str)
    if j > 0 and columns[0] == "EXPERIMENT":
        v = df["EXPERIMENT"].astype(str) + "/" + v
    return v


def problems(df, unit: str | None, columns: list[str], add, origin, records) -> None:
    """The group columns: a value on every record of a unit, one per unit, and each group
    within one group of the level above. ``records``: the rows that are records of a unit
    (``data.record_rows`` with the problem's measured columns)."""
    used = records
    for c in columns:
        missing = np.flatnonzero(df[c].isna().to_numpy() & used)
        if len(missing):
            add(origin, f"{c} (a group level) is missing on {rows_text(missing)}; give every "
                "record its group.")  # fmt: skip
            return
    if unit is None or unit not in df.columns:
        return
    sub = df[used]
    for j, c in enumerate(columns):
        keys = _keys(sub, columns, j)
        per_unit = keys.groupby(sub[unit], sort=False).nunique()
        bad = per_unit[per_unit > 1]
        if len(bad):
            u = plain_id(bad.index[0])
            more = f" (and {len(bad) - 1} more units)" if len(bad) > 1 else ""
            seen = ", ".join(map(str, keys[sub[unit] == bad.index[0]].unique()[:3]))
            add(origin, f"{c}: unit {u} is in more than one group ({seen}){more}; a unit "
                "belongs to one group of each level.")  # fmt: skip
            return
        if j == 0:
            continue
        outer = _keys(sub, columns, j - 1)
        per_group = outer.groupby(keys, sort=False).nunique()
        bad = per_group[per_group > 1]
        if len(bad):
            g = bad.index[0]
            outs = ", ".join(map(str, outer[keys == g].unique()[:3]))
            more = f" (and {len(bad) - 1} more)" if len(bad) > 1 else ""
            add(origin, f"{c} {g} is in more than one {columns[j - 1]} ({outs}){more}: the "
                f"levels are nested, each {c} within one {columns[j - 1]}; give the groups "
                "labels of their own (crossed levels are not supported).")  # fmt: skip
            return


def membership(df, unit: str, unit_ids, columns: list[str], levels, records) -> Groups:
    """The groups of the units ``unit_ids`` (in that order) from the data table's
    ``records``."""
    sub = df[records]
    ids = sub[unit].map(plain_id)
    key_of = {}
    for j in range(len(columns)):
        keys = _keys(sub, columns, j)
        key_of[j] = keys.groupby(ids, sort=False).first()
    index = np.zeros((len(unit_ids), len(columns)), np.int64)
    labels, outer = [], []
    for j in range(len(columns)):
        seen: dict[str, int] = {}
        for i, uid in enumerate(unit_ids):
            k = key_of[j].get(uid)
            if k is None:
                raise ValueError(
                    f"group: unit {uid} has no record giving its "
                    f"{columns[j]}; give every record of a unit its group."
                )
            index[i, j] = seen.setdefault(k, len(seen))
        lab = [k.split("/", 1)[1] if j > 0 and columns[0] == "EXPERIMENT" else k for k in seen]
        labels.append(lab)
        if j == 0:
            outer.append(np.full(len(seen), -1, np.int64))
        else:
            o = np.zeros(len(seen), np.int64)
            o[index[:, j]] = index[:, j - 1]
            outer.append(o)
    return Groups(list(levels), index, labels, outer)


def _one_per_group(gr: Groups, j: int) -> np.ndarray:
    """A unit of each group of level j (its first), in group order."""
    first = np.full(gr.counts[j], -1, np.int64)
    for i in range(len(gr.index) - 1, -1, -1):
        first[gr.index[i, j]] = i
    return first


def unit_columns(cond, Z) -> dict:
    """Columns for a per-unit table: each unit's group at each level, and its groups'
    scores ``z(CL@STUDY)``."""
    gr = cond.groups
    if gr is None:
        return {}
    out = {name: [gr.labels[j][g] for g in gr.index[:, j]] for j, name in enumerate(gr.names)}
    if Z is not None and np.shape(Z)[1] > cond.n_scores:
        Z = np.asarray(Z)
        for c, name in enumerate(cond.group_names):
            out[f"z({name})"] = Z[:, cond.n_scores + c]
    return out


def effects(cond, x, Z) -> pd.DataFrame:
    """One row per group and quantity with a spread at its level: the level's column, the
    group, the quantity, its score and its effect (the score times the spread, on the scale
    where the family is normal: log for a lognormal), and the group's units."""
    from .distributions import occasion_sd

    gr, Z, x = cond.groups, np.asarray(Z, float), np.asarray(x, float)
    rows = []
    for c, k, j, key, kind, v in cond.group_spec:
        sd = float(occasion_sd(key, v if kind == "const" else x[v]))
        first = _one_per_group(gr, j)
        units = np.bincount(gr.index[:, j], minlength=gr.counts[j])
        for g, i in enumerate(first):
            z = float(Z[i, cond.n_scores + c])
            rows.append({"level": gr.names[j], "group": gr.labels[j][g],
                         "quantity": cond.varying[k][0], "z": z, "effect": sd * z,
                         "units": int(units[g])})  # fmt: skip
    return pd.DataFrame(rows)


def shrinkage(cond, Z) -> dict[str, float]:
    """Per level and quantity (``CL@STUDY``): 1 - SD of the groups' scores."""
    gr, Z = cond.groups, np.asarray(Z, float)
    out = {}
    for c, _, j, _, _, _ in cond.group_spec:
        z = Z[_one_per_group(gr, j), cond.n_scores + c]
        out[cond.group_names[c]] = float(1 - np.std(z, ddof=1)) if len(z) > 1 else float("nan")
    return out


def summary_line(gr: Groups) -> str:
    """The levels and their groups, outer to inner."""
    parts = []
    for j, (name, n) in enumerate(zip(gr.names, gr.counts, strict=True)):
        within = f" within {gr.names[j - 1]}" if j else ""
        parts.append(f"{name} {n} group{'s' if n != 1 else ''}{within}")
    return ", ".join(parts) + f"; units within {gr.names[-1]}"
