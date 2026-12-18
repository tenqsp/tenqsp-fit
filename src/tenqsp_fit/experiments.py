# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Several experiments in one problem.

``p.experiment("mice")`` (``experiment mice`` in the text) starts an experiment: its own
data, units, doses, observations, error models, and its own estimated, fixed or formula
values of any quantity. What is written above the first experiment is shared by all.

How it is fitted: the problem is *lowered* to one problem (``Lowered``) that the methods fit
as they fit any other:

- each experiment is checked and its units built as if it were the problem alone (its
  ``view``: the shared lines with its own), so doses, links, censoring and occasions work as
  they do for one data set;
- the units are merged (``mice/3``: unit 3 of mice), their links named by experiment
  (``log10(bact)@mice``), so each experiment has its own error model;
- an experiment's own quantity is a quantity of its own, ``kel@mice``; the model parameter
  ``kel`` then takes, unit by unit, its experiment's value (an ``entries.Select`` formula),
  or the shared one in an experiment without its own.
"""

from __future__ import annotations

import copy
import dataclasses
import re

import numpy as np
import pandas as pd

from . import entries as E
from . import units as U
from .problem import (
    _NAME,
    Problem,
    ProblemError,
    _Censor,
    _Data,
    _Define,
    _Error,
    _Estimate,
    _key,
    _Likelihood,
    _Observe,
    _Prior,
)

EXPERIMENT = "EXPERIMENT"  # the column of the merged table naming each row's experiment
UNIT = "UNIT"  # ... and its unit (mice/3)
OCCASION = "OCCASION"  # ... and its occasion, when an experiment names one


def bare(lhs: str) -> str:
    """A link's left side without its experiment (``log10(bact)@mice`` -> ``log10(bact)``)."""
    return lhs.rsplit("@", 1)[0] if "@" in lhs else lhs


def experiment_of(lhs: str) -> str | None:
    """A link's experiment (None for a problem without experiments)."""
    return lhs.rsplit("@", 1)[1] if "@" in lhs else None


class Experiment(Problem):
    """One experiment of a problem (``p.experiment("mice")``): its own lines, written with the
    same methods as the problem's. The method, options, correlations and what is held out
    are the whole problem's."""

    def __init__(self, parent: Problem, name: str):
        super().__init__(parent.model, name=parent.name)
        self._m = parent._m
        self._parent = parent
        self._exp = name

    def _whole(self, what: str):
        raise ValueError(
            f"{what} is for the whole problem; write it above the first experiment line "
            f"(here it is in experiment {self._exp})."
        )

    def method(self, name, **options):
        self._whole("method")

    def options(self, **options):
        self._whole("options")

    def correlate(self, *names, start=None):
        self._whole("correlate")

    def held_out(self, what):
        self._whole("held out")

    def group(self, *columns):
        self._whole("group")

    def experiment(self, name):
        raise ValueError("an experiment line starts a new experiment; it cannot be inside one.")

    # what reads the experiment's data reads it with the shared lines
    def check(self) -> None:
        self._parent.check()

    def units(self):
        return view(self._parent, self._exp).units()

    def table(self):
        return view(self._parent, self._exp).table()

    def summary(self):
        return self._parent.summary()

    def __repr__(self) -> str:
        return f"<tenqsp_fit experiment '{self._exp}' of problem '{self._parent.name}'>"


# ----------------------------------------------------------------------------- a view
def _formula_names(text) -> set[str]:
    return set(E.formula(text).names)


def _ordered(defines: list) -> list:
    """Formulas ordered so that each comes after those setting what it reads (stable)."""
    left = list(defines)
    out = []
    while left:
        targets = {d.name for d in left}
        for i, d in enumerate(left):
            reads = _formula_names(d.formula) - {d.name}
            if not (reads & (targets - {d.name})):
                out.append(left.pop(i))
                break
        else:  # a cycle: keep the order written (the checks report it)
            out += left
            break
    return out


def _prior_target(name: str) -> str:
    """The quantity a prior's name belongs to: ka for ka.median, conc for conc.additive."""
    return name.split(".")[0] if "." in name else name


def view(top: Problem, e: str) -> Problem:
    """Experiment ``e`` as a problem alone: its own lines, and the shared ones it does not
    replace."""
    ex = top._experiments[e]
    v = Problem(top.model, name=top.name)
    v._m = top._m
    v._view_of = e
    v._groups = list(top._groups)  # the levels its spreads may name (checked on the whole)
    # any experiment's own quantities, named after it (kel@mice): a formula may read them
    v._elsewhere = {f"{d.name}@{f}" for f, x in top._experiments.items()
                    for d in [*x._params, *x._defines]}  # fmt: skip
    for attr in ("_data", "_unit", "_unit_origin", "_occasion", "_occasion_origin",
                 "_interpolate", "_interpolate_origin"):  # fmt: skip
        setattr(v, attr, getattr(ex, attr))
    v._doses = list(ex._doses)
    v._links = list(ex._links)
    v._censors = list(ex._censors)
    own = {d.name for d in ex._params} | {d.name for d in ex._defines}
    v._params = [d for d in top._params if d.name not in own] + list(ex._params)
    v._defines = _ordered([d for d in top._defines if d.name not in own] + list(ex._defines))
    observed = {_key(x.lhs) for x in ex._links if isinstance(x, _Observe)}
    mine = {_key(x.lhs) for x in ex._errors} | {_key(x.lhs) for x in ex._likelihoods}
    v._errors = [x for x in top._errors if _key(x.lhs) in observed - mine] + list(ex._errors)
    v._likelihoods = [x for x in top._likelihoods if _key(x.lhs) in observed - mine] + list(
        ex._likelihoods
    )
    v._correlations = [c for c in top._correlations if not (set(c.names) & own)]
    v._priors = [p for p in top._priors if _prior_target(p.name) not in own] + list(ex._priors)
    v._factors = list(top._factors)
    v._method = top._method
    v._options = top._options
    return v


# ----------------------------------------------------------------------------- lowering
def _rename(text, names: set[str], e: str):
    """A formula with an experiment's own quantities named ``name@e``."""
    if not isinstance(text, str) or not names:
        return text
    pattern = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    return re.sub(rf"(?<![A-Za-z0-9_.@])({pattern})(?![A-Za-z0-9_@\[])", rf"\1@{e}", text)


def _renamed_dist(dist, names: set[str], e: str):
    if dist is None or not names:
        return dist
    args = tuple((k, _rename(v, names, e) if isinstance(v, str) else v) for k, v in dist.args)
    return dataclasses.replace(dist, args=args)


def _renamed_error(model, names: set[str], e: str):
    new = tuple(f"{a}@{e}" if isinstance(a, str) and a in names else a for a in model.args)
    return dataclasses.replace(model, args=new)


class Lowered(Problem):
    """A problem with experiments as one problem (see the module notes). Built by
    ``lower(problem)``; it prints as the problem it came from."""

    def __init__(self, top: Problem):
        super().__init__(top.model, name=top.name)
        self._m = top._m
        self._source = top
        self._views = {e: view(top, e) for e in top._experiments}
        self._names = list(top._experiments)
        self._units_cache = None
        own_of = {}  # "kel@mice" -> ("kel", experiment index)
        # held out experiment: whole experiments (the EXPERIMENT column of the merged data)
        self._held_out = EXPERIMENT if top._held_out == "experiment" else top._held_out
        self._groups = list(top._groups)
        self._groups_origin = top._groups_origin
        self._held_out_origin = top._held_out_origin
        self._method = top._method
        self._options = top._options
        shared = {d.name for d in top._params} | {d.name for d in top._defines}
        params = [copy.copy(d) for d in top._params]
        defines = list(top._defines)
        selected: dict[str, dict[int, str]] = {}
        priors = list(top._priors)
        links, errors, likelihoods, censors = [], [], [], []
        for i, e in enumerate(self._names):
            ex, v = top._experiments[e], self._views[e]
            own = {d.name for d in ex._params} | {d.name for d in ex._defines}
            for d in ex._params:
                d2 = copy.copy(d)
                d2.name = f"{d.name}@{e}"
                if isinstance(d2, _Estimate) and d2.dist is not None:
                    d2.dist = _renamed_dist(d2.dist, own, e)
                params.append(d2)
                own_of[d2.name] = (d.name, i)
                selected.setdefault(d.name, {})[i] = d2.name
            for d in ex._defines:
                defines.append(_Define(f"{d.name}@{e}", _rename(d.formula, own, e),
                                       origin=d.origin))  # fmt: skip
                own_of[f"{d.name}@{e}"] = (d.name, i)
                selected.setdefault(d.name, {})[i] = f"{d.name}@{e}"
            for x in v._links:
                if isinstance(x, _Observe):
                    links.append(_Observe(f"{x.lhs}@{e}", x.column, x.where, origin=x.origin))
            for x in v._errors:
                mine = x in ex._errors
                errors.append(_Error(f"{x.lhs}@{e}",
                                     _renamed_error(x.model, own, e) if mine else x.model,
                                     origin=x.origin))  # fmt: skip
            for x in v._likelihoods:
                dens = _rename(x.density, own, e) if x in ex._likelihoods else x.density
                likelihoods.append(_Likelihood(f"{x.lhs}@{e}", dens, origin=x.origin))
            for c in v._censors:
                censors.append(_Censor(f"{c.lhs}@{e}", c.below, c.where, c.above,
                                       origin=c.origin))  # fmt: skip
            for p in ex._priors:
                # its own quantity (kel@mice, imm@mice.median) or one of its error models'
                # (conc@mice.additive): the experiment's name goes after the first part
                head, dot, tail = p.name.partition(".")
                priors.append(_Prior(f"{head}@{e}{dot}{tail}", p.dist, origin=p.origin))
        sel = []
        self._selects = []
        for name, sources in selected.items():
            default = name if name in shared or name in self._m.params else None
            s = E.Select(name, sources, default, model_value=default is not None
                         and name not in shared)  # fmt: skip
            self._selects.append(s)
            sel.append(_Define(name, s))
        # the shared formulas of a quantity some experiments replace keep their name: they
        # give the value of the experiments without their own
        self._params = params
        self._defines = _ordered(defines + sel)
        self._links = links
        self._errors = errors
        self._likelihoods = likelihoods
        self._censors = censors
        self._priors = priors
        self._factors = list(top._factors)
        self._correlations = list(top._correlations)
        self._experiment_of = own_of
        self._unit = UNIT
        occ = [v._occasion for v in self._views.values() if v._occasion]
        self._occasion = OCCASION if occ else None
        how = {v._interpolate or "next" for v in self._views.values()}
        self._interpolate = how.pop() if len(how) == 1 else None
        self._data = self._merged_data()

    # ------------------------------------------------------------------ the data
    def _merged_data(self):
        parts = []
        for e, v in self._views.items():
            if v._data is None:
                return None
            df = v._data.table.copy()
            df.insert(0, EXPERIMENT, e)
            if v._unit is not None and v._unit in df.columns:
                ids = df[v._unit].map(U.plain_id)
                df.insert(1, UNIT, [f"{e}/{k}" for k in ids])
            else:
                df.insert(1, UNIT, e)
            if self._occasion is not None:
                df[OCCASION] = df[v._occasion] if v._occasion in df.columns else 1
            parts.append(df)
        table = pd.concat(parts, ignore_index=True, sort=False)
        return _Data(None, {}, table, "", None)

    def _offsets(self) -> dict[str, int]:
        out, n = {}, 0
        for e, v in self._views.items():
            out[e] = n
            n += len(v._data.table) if v._data is not None else 0
        return out

    # ------------------------------------------------------------------ checks
    def check(self) -> None:
        problems = self._problems()
        if problems:
            raise ProblemError(problems)

    def _problems(self) -> list[str]:
        out = []
        for e, v in self._views.items():
            if v._data is None:
                out.append(f"experiment {e}: no data; add a data line below 'experiment {e}'.")
                continue
            for msg in v._problems():
                out.append(f"experiment {e}: {msg}" if not msg.startswith("line ") else msg)
        if out:
            return out
        if not self.estimated():
            out.append("nothing is estimated; add an estimate line.")
        varying = self._varying()
        m = self._method
        if m is None:
            out.append(f"no method; add: method {'laplace' if varying else 'optimize'}")
        elif m.name in ("laplace", "saem") and not varying:
            out.append(f"method {m.name} is for parameters that vary between units, and none "
                       "does; use method optimize.")  # fmt: skip
        changing = {e for e, v in self._views.items() if v._changing()}
        how = {v._interpolate or "next" for e, v in self._views.items() if e in changing}
        if len(how) > 1:
            out.append("the experiments read covariates that change within a unit differently "
                       f"(interpolate {', '.join(sorted(how))}); give them the same.")  # fmt: skip
        # a new quantity must be used by some experiment
        used = set()
        for v in self._views.values():
            for d in v._defines:
                used |= _formula_names(d.formula)
            for d in v._varying():
                used |= {n for _, a in d.dist.args if isinstance(a, str)
                         for n in _formula_names(a)}  # fmt: skip
            for x in v._errors:
                used |= {a for a in x.model.args if isinstance(a, str)}
            for x in v._likelihoods:
                if isinstance(x.density, str):
                    used |= _formula_names(x.density)
        top = self._source
        for d in top._params:
            if d.name not in self._m.params and d.name not in used:
                where = f"{d.origin}\n" if d.origin else ""
                out.append(f"{where}'{d.name}' is not a parameter of the model, and no formula "
                           "of this fit uses it.")  # fmt: skip
        if self._groups:  # the group levels, on the merged data

            def add(decl, message: str) -> None:
                origin = decl if isinstance(decl, str) or decl is None else decl.origin
                out.append(f"{origin}\n{message}" if origin else message)

            df = self._data.table
            self._group_problems(add, df, set(map(str, df.columns)),
                                 {d.name: d for d in varying})  # fmt: skip
            if self._options.get("se", "hessian") == "sandwich":
                add(None, "options se=sandwich: not available with group levels yet (the "
                    "units of a group are not independent); leave it out for standard errors "
                    "from the Hessian.")  # fmt: skip
        return out

    # ------------------------------------------------------------------ the units
    def units(self):
        if self._units_cache is not None:
            return self._units_cache
        self._need_data()
        self.check()
        offsets = self._offsets()
        covs = self._covariates()
        merged, index = [], []
        for e, v in self._views.items():
            i = self._names.index(e)  # its place among all the experiments (a refit may lack one)
            for u in v.units():
                obs = {}
                for lhs, o in u.observations.items():
                    q = f"{lhs}@{e}"
                    obs[q] = U.Observations(q, o.times, o.values, o.rows + offsets[e], o.below,
                                            o.censored, o.above)  # fmt: skip
                uid = f"{e}/{u.id}" if v._unit is not None else e
                cv = {c: u.covariates.get(c, 1.0) for c in covs}
                merged.append(U.Unit(uid, u.scenario.replace(name=str(uid)), obs, cv,
                                     u.occasions, u.starts, dict(u.changes)))  # fmt: skip
                index.append(i)
        self._units_cache = tuple(merged)
        self._experiment_index = np.asarray(index, np.int64)
        for s in self._selects:
            s.index = self._experiment_index
        return self._units_cache

    def provenance(self) -> dict:
        """Each experiment's provenance (its file and SHA-256, column map, rows), then the
        units, the model and the versions of the whole problem."""
        out = {"experiments": {}}
        for e, v in self._views.items():
            pr = v.provenance()
            out["experiments"][e] = {"data": pr["data"], "rows": pr["rows"], "units": pr["units"]}
        whole = {k: v for k, v in pr.items() if k in ("model", "versions")}
        out["units"] = {"column": UNIT, "with measurements": len(self.units())}
        return {**out, **whole}

    def _build(self, add):  # pragma: no cover (units() merges the experiments' builds)
        return list(self.units())

    def _plan(self):
        return U.Plan(
            unit=UNIT,
            doses=[],
            links=[(x.lhs, x.column, x.where) for x in self._links],
            ignored=[],
            censors={_key(c.lhs): (c.below, c.where, c.above) for c in self._censors},
            covariates=self._covariates(),
            reads={},
            occasion=self._occasion,
        )

    def _outputs(self):
        names = set()
        for v in self._views.values():
            names |= set(v._outputs())
        return tuple(o for o in self._m.observables if o in names)

    def _covariates(self, experiment=None):
        """The covariates of every experiment, or of one named experiment (a prediction is
        for a unit of one experiment, so only its own covariates have to be given)."""
        if experiment is not None:
            if experiment not in self._views:
                return []
            return sorted(self._views[experiment]._covariates())
        out = set()
        for v in self._views.values():
            out |= set(v._covariates())
        return sorted(out)

    def _changing(self):
        out = set()
        for v in self._views.values():
            out |= set(v._changing())
        return sorted(out)

    @property
    def prior_predictions(self) -> dict:
        return self._source.prior_predictions

    # ------------------------------------------------------------------ as written
    def to_text(self, *, model: bool = False) -> str:
        return self._source.to_text(model=model)

    def summary(self):
        return self._source.summary()

    def _state(self):
        return self._source._state()

    def __repr__(self) -> str:
        return repr(self._source)


def per_unit(df: pd.DataFrame, problem, cond) -> pd.DataFrame:
    """A table with a row per unit (in the units' order), for a problem with experiments:
    an EXPERIMENT column after the unit's, and an experiment's own varying quantity (its
    score and value) left blank for the other experiments' units."""
    names = getattr(problem, "_names", None)
    if names is None or getattr(problem, "_experiment_index", None) is None:
        return df
    df = df.copy()
    df.insert(1, EXPERIMENT, [names[i] for i in problem._experiment_index])
    for k, (name, _) in enumerate(getattr(cond, "varying", ())):
        if name in problem._experiment_of:
            off = ~np.asarray(cond.active[:, k], bool)
            for col in (name, f"z({name})"):
                if col in df.columns:
                    df.loc[off, col] = np.nan
    return df


def per_measurement(df: pd.DataFrame, problem, unit_column: str) -> pd.DataFrame:
    """A table with a row per measurement, for a problem with experiments: an EXPERIMENT
    column after the unit's (read from the link, conc@mice)."""
    if getattr(problem, "_names", None) is None or "link" not in df.columns:
        return df
    df = df.copy()
    df.insert(list(df.columns).index(unit_column) + 1, EXPERIMENT,
              [experiment_of(lk) for lk in df["link"]])  # fmt: skip
    return df


def summary(top: Problem) -> str:
    """``summary()`` of a problem with experiments: each experiment's data, links, doses,
    error models and own quantities, then what is estimated for the whole problem."""
    low = top._lowered()
    units = low.units()
    m = top._m
    n_obs = sum(len(o.times) for u in units for o in u.observations.values())
    states = (f"({m.n_states} state{'' if m.n_states == 1 else 's'})" if m.n_states
              else "(given by formulas of t: no states, no solver)")  # fmt: skip
    out = [f"{top.name}: model {m.name} {states}, {len(low._views)} experiments: "
           f"{len(units)} units, {n_obs} observations"]  # fmt: skip
    for e, v in low._views.items():
        lines = v._summary_data()
        data = lines[0].split(", data ", 1)[1] if ", data " in lines[0] else "no data yet"
        out.append(f"experiment {e}: data {data}")
        out += ["  " + line for line in lines[1:]]
        own = [line for line in top._experiments[e]._fit_lines()
               if line and not line.startswith(("error ", "likelihood ", "censor "))]  # fmt: skip
        for i, line in enumerate(own):
            out.append("  " + f"{'its own' if i == 0 else '':<11}{line}")
    if low._groups:
        from .groups import summary_line

        out.append(f"{'groups':<11}{summary_line(low._group_index(units))}")
    out += low._summary_fit()
    return "\n".join(out)


def own_quantities(names, experiment: str) -> list[str]:
    """The estimated quantities that belong to one experiment only: its own (kel@mice,
    imm@mice.median) and its links' error models (conc@mice.additive)."""
    return [n for n in names if n.split(".", 1)[0].rsplit("@", 1)[-1] == experiment
            and "@" in n.split(".", 1)[0]]  # fmt: skip


def without(low: Lowered, rows_drop=None, meas_rows=None, held_column: str = "") -> Lowered:
    """The problem with experiments rebuilt without the merged table's rows ``rows_drop``
    (whole units), or with the measurements in its rows ``meas_rows`` left out (an ignore line
    on a marker column, ``held_column``): each experiment's own table changes, as its units
    are built from it."""
    from .problem import _Data, _Ignore, _Observe

    new = Lowered(low._source)
    offsets = low._offsets()
    for e, v in list(new._views.items()):
        a = offsets[e]
        n = len(v._data.table)
        df = v._data.table.copy()
        if meas_rows is not None:
            local = [r - a for r in np.asarray(meas_rows, int) if a <= r < a + n]
            df[held_column] = 0
            if local:
                df.loc[df.index[local], held_column] = 1
            cols = list(dict.fromkeys(x.column for x in v._links if isinstance(x, _Observe)))
            v._links = [*v._links, *(_Ignore(c, f"{held_column} == 1") for c in cols)]
        if rows_drop is not None:
            local = [r - a for r in np.asarray(rows_drop, int) if a <= r < a + n]
            df = df.drop(index=df.index[local]).reset_index(drop=True)
        if len(df) == 0 or (v._unit is None and rows_drop is not None and len(df) < n):
            # a whole experiment held out: it is not in the refit
            del new._views[e]
            continue
        v._data = _Data(None, {}, df, "", None, origin=v._data.origin)
    new._data = new._merged_data()
    new._units_cache = None
    return new


def lower(problem: Problem) -> Problem:
    """The problem to fit: itself without experiments, else its ``Lowered`` form."""
    if not getattr(problem, "_experiments", None) or isinstance(problem, Lowered):
        return problem
    return Lowered(problem)


def check_name(name) -> str:
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError(f"experiment: give one word as its name, e.g. experiment mice; got "
                         f"{name!r}.")  # fmt: skip
    return name
