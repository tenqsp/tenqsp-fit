# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Named predictions: one number from the model's curves, with what the fit (or the priors)
say about it. Written in the fit part as ``predict nadir = min(ANC) from 0 to 672``, in
Python as ``p.predict("nadir", "min(ANC)", times=(0, 672))``, or made apart with
``tf.summary("nadir", "min(ANC)", times=(0, 672), regimen=...)``.

The expression reads the model's observables through these functions, over the window
``from ... to ...`` (default: from 0 to the data's last measurement):

======================  ===========================================================
``min(X)``, ``max(X)``  the lowest and highest value
``tmin(X)``, ``tmax(X)``  the time of the lowest and highest value
``auc(X)``              the area under the curve (trapezoids)
``mean(X)``             the area over the window's length
``at(X, t)``            the value at time ``t`` (which may lie outside the window)
``time_below(X, c)``    the time spent below ``c`` (crossings found by straight lines)
``time_above(X, c)``    the time spent above ``c``
======================  ===========================================================

combined with numbers, ``+ - * / ^`` (or ``**``) and ``exp``, ``log``, ``log10``, ``sqrt``,
``abs``: ``max(Cc) / min(Cc)``. The curves are the typical unit's (normal scores 0), on a grid
of ``GRID`` (1001) times over the window plus every ``at`` time.

``result.predict(summaries=True)`` gives the problem's named predictions after a fit:
posterior after ``nuts``, approximate (from the standard errors) after ``optimize`` and
``laplace``; with each, the same from the priors and how much the data narrowed it
(``contraction``, 1 minus the width of the 95 % interval over the prior's; widths on the
log scale when every value is positive). ``bounds="profile"`` gives confidence bounds
instead: the lowest and highest value along the profiles, at every profile point within the
cut-off, with no median and no quantiles. ``tf.prior_predictive(problem, summaries=True)``
gives them from the priors alone.
"""

from __future__ import annotations

import ast
import dataclasses
import math

import numpy as np
import pandas as pd

__all__ = ["Summaries", "Summary", "summary"]

GRID = 1001  # times of a window
OF_OUTPUT = ("min", "max", "tmin", "tmax", "auc", "mean")
WITH_NUMBER = ("at", "time_below", "time_above")
MATH = {"exp": np.exp, "log": np.log, "log10": np.log10, "sqrt": np.sqrt, "abs": np.abs}
PROFILE = "confidence bounds (along the profiles)"
HOW = ("write it as a function of the model's observables: min(X), max(X), tmin(X), tmax(X), "
       "auc(X), mean(X), at(X, t), time_below(X, c) or time_above(X, c), with numbers, "
       "+ - * / ^ and exp, log, log10, sqrt, abs.")  # fmt: skip


class _Bad(ValueError):
    pass


def _parse(expression: str):
    """The expression's tree, the outputs it reads and the ``at`` times."""
    text = str(expression).strip().replace("^", "**")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        raise _Bad(f"cannot read '{expression}'; {HOW}") from None
    outputs, ats = [], []

    def number(node) -> float:
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
            v = number(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, int | float)
            and not (isinstance(node.value, bool))
        ):
            return float(node.value)
        raise _Bad(f"'{ast.unparse(node)}' in '{expression}' is not a number; " + HOW)

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, ast.Add | ast.Sub | ast.Mult | ast.Div | ast.Pow
        ):
            walk(node.left)
            walk(node.right)
            return None
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
            return walk(node.operand)
        if isinstance(node, ast.Constant):
            number(node)
            return None
        if isinstance(node, ast.Name):
            raise _Bad(
                f"'{node.id}' in '{expression}' stands alone: an observable is read "
                f"through a function (min({node.id}), at({node.id}, 24), ...); " + HOW
            )
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            f, args = node.func.id, node.args
            if f in MATH:
                if len(args) != 1:
                    raise _Bad(f"{f} takes one argument, in '{expression}'.")
                return walk(args[0])
            if f in OF_OUTPUT + WITH_NUMBER:
                want = 1 if f in OF_OUTPUT else 2
                if len(args) != want or not isinstance(args[0], ast.Name):
                    form = f"{f}(X)" if want == 1 else f"{f}(X, {'t' if f == 'at' else 'c'})"
                    raise _Bad(f"write {form} with X an observable, in '{expression}'.")
                outputs.append(args[0].id)
                if want == 2:
                    v = number(args[1])
                    if f == "at":
                        ats.append(v)
                return None
        raise _Bad(f"cannot read '{ast.unparse(node)}' in '{expression}'; " + HOW)

    walk(tree)
    if not outputs:
        raise _Bad(f"'{expression}' reads no observable; " + HOW)
    return tree, list(dict.fromkeys(outputs)), ats


@dataclasses.dataclass
class Summary:
    """A named prediction (see the module notes): ``name``, ``expression``, the window
    ``start``, ``end`` (None: from 0 to the data's last measurement), and for one made in
    Python a ``regimen`` (None: the model's own doses), ``covariates`` and ``experiment``."""

    name: str
    expression: str
    start: float | None = None
    end: float | None = None
    regimen: object = None
    covariates: dict | None = None
    experiment: str | None = None
    origin: str | None = None
    dose: float | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.isidentifier():
            raise ValueError(f"predict: the name is one word (letters, digits, _), got "
                             f"{self.name!r}.")  # fmt: skip
        self._tree, self.outputs, self.ats = _parse(self.expression)
        for key in ("start", "end"):
            v = getattr(self, key)
            if v is not None:
                if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
                    raise ValueError(f"predict {self.name}: the window is two numbers, "
                                     f"got {key} {v!r}.")  # fmt: skip
                setattr(self, key, float(v))
        if self.dose is not None:
            if (
                isinstance(self.dose, bool)
                or not isinstance(self.dose, int | float)
                or not (math.isfinite(self.dose) and self.dose >= 0)
            ):
                raise ValueError(f"predict {self.name}: the dose is a number, 0 or more, got "
                                 f"{self.dose!r}.")  # fmt: skip
            if self.regimen is not None:
                raise ValueError(f"predict {self.name}: a dose or a regimen, not both.")
            self.dose = float(self.dose)
        if self.start is not None and self.end is not None and self.end <= self.start:
            raise ValueError(f"predict {self.name}: the window ends ({self.end:g}) before it "
                             f"starts ({self.start:g}).")  # fmt: skip

    def text(self) -> str:
        """As a ``predict`` line (the window when written)."""
        w = ""
        if self.start is not None or self.end is not None:
            w = f" from {_num(self.start or 0.0)} to {_num(self.end)}"
        d = "" if self.dose is None else f" with dose {_num(self.dose)}"
        return f"predict {self.name} = {self.expression}{w}{d}"

    def window(self, last: float) -> tuple[float, float]:
        start = 0.0 if self.start is None else self.start
        end = last if self.end is None else self.end
        if end <= start:
            raise ValueError(f"predict {self.name}: the window from {start:g} to {end:g} is "
                             "empty; give it: from ... to ....")  # fmt: skip
        return start, end

    def evaluate(self, curves: dict, times: np.ndarray, window) -> np.ndarray:
        """One value per draw, from ``curves`` (``{observable: (draws, times)}``)."""
        times = np.asarray(times, float)
        a, b = window
        inside = (times >= a - 1e-12 * max(1.0, abs(a))) & (times <= b + 1e-12 * max(1.0, abs(b)))
        t_in = times[inside]

        def number(node):
            if isinstance(node, ast.UnaryOp):
                v = number(node.operand)
                return -v if isinstance(node.op, ast.USub) else v
            return float(node.value)

        def ev(node):
            if isinstance(node, ast.Expression):
                return ev(node.body)
            if isinstance(node, ast.Constant):
                return float(node.value)
            if isinstance(node, ast.UnaryOp):
                v = ev(node.operand)
                return -v if isinstance(node.op, ast.USub) else v
            if isinstance(node, ast.BinOp):
                left, right = ev(node.left), ev(node.right)
                with np.errstate(all="ignore"):
                    if isinstance(node.op, ast.Add):
                        return left + right
                    if isinstance(node.op, ast.Sub):
                        return left - right
                    if isinstance(node.op, ast.Mult):
                        return left * right
                    if isinstance(node.op, ast.Div):
                        return left / right
                    return left**right
            f = node.func.id
            if f in MATH:
                with np.errstate(all="ignore"):
                    return MATH[f](ev(node.args[0]))
            y = np.asarray(curves[node.args[0].id], float)
            if f == "at":
                t = number(node.args[1])
                j = int(np.argmin(np.abs(times - t)))
                return y[:, j]
            w = y[:, inside]
            if f == "min":
                return w.min(axis=1)
            if f == "max":
                return w.max(axis=1)
            if f == "tmin":
                return t_in[np.argmin(w, axis=1)]
            if f == "tmax":
                return t_in[np.argmax(w, axis=1)]
            if f in ("auc", "mean"):
                area = np.sum(0.5 * (w[:, 1:] + w[:, :-1]) * np.diff(t_in), axis=1)
                return area if f == "auc" else area / (t_in[-1] - t_in[0])
            c = number(node.args[1])
            below = _time_below(w, t_in, c)
            return below if f == "time_below" else (t_in[-1] - t_in[0]) - below

        return np.broadcast_to(np.asarray(ev(self._tree), float), (len(next(iter(
            curves.values()))),)).copy()  # fmt: skip


@dataclasses.dataclass
class FactorSummary:
    """A named prior factor (``prior t_half = log(2)/ke ~ ...``) as a named prediction: its
    formula of the estimated quantities, computed from each draw without running the model;
    beside it the factor as written."""

    factor: object  # priors.Factor

    @property
    def name(self) -> str:
        return self.factor.name

    @property
    def expression(self) -> str:
        return self.factor.expression

    outputs: tuple = ()

    def text(self) -> str:
        return f"prior {self.factor}"


def _time_below(y, t, c):
    """The time each row of ``y`` (at times ``t``) spends below ``c``: whole intervals, and
    the part of an interval that crosses ``c`` found by a straight line."""
    a, b = y[:, :-1] - c, y[:, 1:] - c
    dt = np.diff(t)
    both = (a < 0) & (b < 0)
    part = np.zeros_like(a)
    cross = (a < 0) != (b < 0)
    with np.errstate(all="ignore"):
        frac = np.where(a < 0, a / (a - b), b / (b - a))
    part[cross] = frac[cross]
    return np.sum(np.where(both, 1.0, part) * dt, axis=1)


def _num(v) -> str:
    return f"{v:g}" if v is not None else "?"


def summary(name: str, expression: str, *, times=None, regimen=None, dose=None,
            covariates=None, experiment=None) -> Summary:  # fmt: skip
    """A named prediction made in Python (see the module notes): ``times=(start, end)``, the
    window (None: from 0 to the data's last measurement); ``regimen``: a TenQSP regimen
    (None: the model's own doses); ``dose``: instead, one dose at time 0 into the
    compartment of the problem's ``doses`` line; ``covariates``: their values
    (``{"WT": 70}``); ``experiment``: with several experiments, the one whose unit it is for."""
    start = end = None
    if times is not None:
        if not isinstance(times, list | tuple) or len(times) != 2:
            raise ValueError(f"summary: times is the window (start, end), got {times!r}.")
        start, end = times
    return Summary(name, expression, start, end, regimen, covariates, experiment, dose=dose)


def resolved(problem, summaries: list[Summary], who: str) -> list[Summary]:
    """Each named prediction with its regimen: written, the dose it gives into the
    compartment of the ``doses`` line, or the model's own doses. A prediction without either
    in a problem whose doses come from the data is refused (its curves would have no dose)."""
    import tenqsp as tq

    out = []
    for s in summaries:
        if isinstance(s, FactorSummary):
            out.append(s)
            continue
        owner = problem._experiments.get(s.experiment, problem) if s.experiment else problem
        doses = list(owner._doses) or list(problem._doses)
        if s.regimen is None and s.dose is not None:
            targets = [d.into for d in doses if d.into]
            if len(doses) != 1 or len(targets) != 1:
                raise ValueError(
                    f"{who}: predict {s.name}: 'with dose' gives one dose into the "
                    "compartment of the doses line, and the problem has "
                    f"{'no' if not doses else 'more than one'} such line; give "
                    "the regimen in Python: tf.summary(..., regimen=...)."
                )
            reg = tq.bolus(targets[0], s.dose, times=[0.0])
            s = dataclasses.replace(s, regimen=reg, dose=None)
        elif s.regimen is None and doses:
            raise ValueError(f"{who}: predict {s.name}: the doses come from the data, so the "
                             f"model alone gives none; add the dose: {s.text()} with dose "
                             "<amount> (into the compartment of the doses line), or give a "
                             "regimen in Python: tf.summary(..., regimen=...).")  # fmt: skip
        out.append(s)
    return out


# ----------------------------------------------------------------------------- results
class Summaries:
    """Named predictions computed: ``table``, one row per prediction; ``kind`` (posterior,
    approximate, prior, or confidence bounds along the profiles); ``draws`` (one column per
    prediction; not for confidence bounds, which are not a distribution); ``print`` shows
    it."""

    def __init__(self, table: pd.DataFrame, kind: str, draws: pd.DataFrame | None, n: int,
                 note: str = ""):  # fmt: skip
        self.table, self.kind, self.draws, self.n, self.note = table, kind, draws, n, note

    def lines(self) -> list[str]:
        out = [f"named predictions: {self.kind}" + (f", {self.n} draws" if self.draws is not
                                                     None else "")]  # fmt: skip
        for _, r in self.table.iterrows():
            if self.kind == PROFILE:
                out.append(f"  {r['name']} = {r['expression']}: estimate {r['estimate']:.4g}; "
                           f"bounds {r['lower']:.4g} to {r['upper']:.4g} "
                           f"({r['profile points']} profile points)")  # fmt: skip
                continue
            line = (f"  {r['name']} = {r['expression']}: median {r['median']:.4g}, 95 % "
                    f"{r['2.5 %']:.4g} to {r['97.5 %']:.4g}")  # fmt: skip
            if pd.notna(r.get("as written 2.5 %", math.nan)):
                line += (f"; the factor as written 95 % {r['as written 2.5 %']:.4g} to "
                         f"{r['as written 97.5 %']:.4g}")  # fmt: skip
            if "contraction" in r and pd.notna(r.get("prior 2.5 %")):
                line += (f"; prior 95 % {r['prior 2.5 %']:.4g} to {r['prior 97.5 %']:.4g}, "
                         f"contraction {r['contraction']:.2f}")  # fmt: skip
            if r.get("failed"):
                line += f"; {int(r['failed'])} runs failed, left out"
            out.append(line)
        if self.note:
            out.append(f"  {self.note}")
        return out

    def __str__(self) -> str:
        return "\n".join(self.lines())

    def __repr__(self) -> str:
        return f"<Summaries: {self.kind}, {len(self.table)} predictions>"

    def to_dict(self) -> dict:
        return dict(kind=self.kind, n=self.n, note=self.note,
                    table=self.table.to_dict("records"))  # fmt: skip


def chosen(problem, summaries, who: str) -> list[Summary]:
    """The named predictions asked for: True (the problem's), a list of names (the
    problem's) and ``Summary`` objects."""
    own = {s.name: s for s in getattr(problem, "_summaries", [])}
    for f in getattr(problem, "_factors", []):
        if f.factor.named:
            own[f.name] = FactorSummary(f.factor)
    if summaries is True:
        if not own:
            raise ValueError(f"{who}: the problem has no predict lines; write one (predict "
                             "nadir = min(ANC) from 0 to 672) or give summaries=[tf.summary(...)]"
                             ".")  # fmt: skip
        return list(own.values())
    if isinstance(summaries, Summary | str):
        summaries = [summaries]
    if not isinstance(summaries, list | tuple) or not summaries:
        raise TypeError(f"{who}: summaries is True (the problem's predict lines) or a list of "
                        f"names and tf.summary(...), got {summaries!r}.")  # fmt: skip
    out = []
    for s in summaries:
        if isinstance(s, str):
            if s not in own:
                from .errors import nearest

                raise ValueError(f"{who}: no predict line named '{s}'.{nearest(s, list(own))}")
            out.append(own[s])
        elif isinstance(s, Summary):
            out.append(s)
        else:
            raise TypeError(f"{who}: a named prediction is a name or tf.summary(...), got "
                            f"{type(s).__name__}.")  # fmt: skip
    names = [s.name for s in out]
    if len(set(names)) < len(names):
        raise ValueError(f"{who}: two named predictions share a name.")
    return out


def check_outputs(problem, summaries: list[Summary], who: str) -> None:
    from .errors import nearest

    known = list(problem._m.observables)
    for s in summaries:
        for o in s.outputs:  # a prior factor reads no output
            if o not in known:
                raise ValueError(
                    f"{who}: predict {s.name}: '{o}' is not an observable of the "
                    f"model.{nearest(o, known)} Observables: {', '.join(known)}."
                )


def last_time(problem) -> float:
    """The data's last measurement time (1 without data)."""
    try:
        units = problem._lowered().units()
    except Exception:  # noqa: BLE001 - no data: a window must be written
        return 1.0
    t = [float(np.max(u.scenario.times)) for u in units if len(u.scenario.times)]
    return max(t) if t and max(t) > 0 else 1.0


def compute(problem, obj, X, kind, rng, summaries, *, covariates, who, last) -> tuple:
    """Each named prediction's value per row of ``X`` (the quantities): ``{name: values}``
    and how many runs failed per prediction. The predictions sharing a regimen, covariates
    and experiment share one run."""
    from .predict import _covariates, _curves

    values, failed = {}, {}
    groups: dict = {}
    quantity = [s for s in summaries if isinstance(s, FactorSummary)]
    if quantity:
        import jax
        import jax.numpy as jnp

        from .priors import factors

        terms = {f.name: (fn, idx) for f, fn, idx in factors(problem, list(obj.names))}
        for s in quantity:
            fn, idx = terms[s.name]
            v = np.asarray(jax.vmap(lambda x, fn=fn, idx=idx: fn(*[x[i] for i in idx]))(
                jnp.asarray(X, dtype=jnp.float64)), float)  # fmt: skip
            values[s.name], failed[s.name] = v, int(np.sum(~np.isfinite(v)))
    for s in summaries:
        if isinstance(s, FactorSummary):
            continue
        key = (id(s.regimen), repr(s.covariates), s.experiment)
        groups.setdefault(key, []).append(s)
    for group in groups.values():
        s0 = group[0]
        cov = _covariates(problem, s0.covariates if s0.covariates is not None else covariates,
                          who=who, whose="fit" if kind != "prior" else "problem")  # fmt: skip
        windows = {s.name: s.window(last) for s in group}
        grid = set()
        for s in group:
            a, b = windows[s.name]
            grid.update(np.linspace(a, b, GRID).tolist())
            grid.update(s.ats)
        times = np.array(sorted(t for t in grid if t >= 0.0))
        outputs = list(dict.fromkeys(o for s in group for o in s.outputs))
        curves, ran = _curves(problem, obj, X, rng, regimen=s0.regimen, times=times,
                              outputs=outputs, covariates=cov, between_units=False, who=who,
                              experiment=s0.experiment)  # fmt: skip
        typical = {o: v for o, v in curves["typical"].items()}
        for s in group:
            v = s.evaluate(typical, times, windows[s.name])
            v = np.where(ran, v, np.nan)
            values[s.name] = v
            failed[s.name] = int(np.sum(~np.isfinite(v)))
    return values, failed


def _width(v: np.ndarray, log: bool) -> float:
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return math.nan
    if log:
        v = np.log(v)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(hi - lo)


def table(summaries, values, failed, kind, prior=None) -> pd.DataFrame:
    rows = []
    for s in summaries:
        v = values[s.name]
        ok = v[np.isfinite(v)]
        row = {"name": s.name, "expression": s.expression, "kind": kind,
               "median": float(np.median(ok)) if len(ok) else math.nan,
               "2.5 %": float(np.percentile(ok, 2.5)) if len(ok) else math.nan,
               "97.5 %": float(np.percentile(ok, 97.5)) if len(ok) else math.nan,
               "failed": failed[s.name]}  # fmt: skip
        if prior is not None:
            p = prior[s.name]
            pk = p[np.isfinite(p)]
            row["prior 2.5 %"] = float(np.percentile(pk, 2.5)) if len(pk) else math.nan
            row["prior 97.5 %"] = float(np.percentile(pk, 97.5)) if len(pk) else math.nan
            log = len(ok) > 1 and len(pk) > 1 and np.all(ok > 0) and np.all(pk > 0)
            wp, wq = _width(ok, log), _width(pk, log)
            row["contraction"] = 1.0 - wp / wq if wq and math.isfinite(wq) and wq > 0 else math.nan
        if isinstance(s, FactorSummary):  # the factor as written, beside the prior it gives
            from .priors import draw

            w = draw(s.factor.dist, np.random.default_rng(0), 4000)
            row["as written 2.5 %"], row["as written 97.5 %"] = np.percentile(w, [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- entry points
def from_fit(result, summaries, *, n, seed, covariates, bounds) -> Summaries:
    """``result.predict(summaries=...)``: the named predictions from a fit, with the same
    from the priors and the contraction; or, with ``bounds="profile"``, confidence bounds
    along the profiles."""
    from .errors import ProblemError
    from .predict import _fit_draws
    from .results import _prior_draws

    problem = result.problem
    asked = chosen(problem, summaries, "predict")
    check_outputs(problem, asked, "predict")
    chosen_ = resolved(problem, asked, "predict")
    last = last_time(problem)
    rng = np.random.default_rng(seed)
    if bounds is not None:
        if bounds != "profile":
            raise ValueError(f"predict: bounds is 'profile' (confidence bounds along the "
                             f"profiles) or None, got {bounds!r}.")  # fmt: skip
        if result.draw_based:
            raise ValueError(f"predict: bounds='profile' is for optimize and laplace; after "
                             f"{result.method} the posterior gives the intervals.")  # fmt: skip
        X, used = _profile_points(result)
        values, failed = compute(problem, result.objective, X, PROFILE, rng, chosen_,
                                 covariates=covariates, who="predict", last=last)  # fmt: skip
        rows = []
        for s in chosen_:
            v = values[s.name]
            ok = v[np.isfinite(v)]
            rows.append({"name": s.name, "expression": s.expression, "kind": PROFILE,
                         "estimate": float(v[0]),
                         "lower": float(ok.min()) if len(ok) else math.nan,
                         "upper": float(ok.max()) if len(ok) else math.nan,
                         "profile points": len(X) - 1, "failed": failed[s.name]})  # fmt: skip
        note = (f"along the profiles of {', '.join(used)}: the lowest and highest value at "
                "the points within the cut-off; bounds, not quantiles")  # fmt: skip
        out = Summaries(pd.DataFrame(rows), PROFILE, None, len(X), note)
    else:
        X, kind = _fit_draws(result, n, rng)
        values, failed = compute(problem, result.objective, X, kind, rng, chosen_,
                                 covariates=covariates, who="predict", last=last)  # fmt: skip
        prior, note = None, ""
        try:
            low = problem._lowered()
            pobj, Xp, prng = _prior_draws(low, n, seed)
            prior, _ = compute(low, pobj, Xp, "prior", prng, chosen_,
                               covariates=covariates, who="predict", last=last)  # fmt: skip
        except ProblemError as e:
            note = f"no prior to compare with: {str(e).splitlines()[0]}"
        draws = pd.DataFrame(values)
        out = Summaries(table(chosen_, values, failed, kind, prior), kind, draws, len(X), note)
    result.__dict__.setdefault("_summaries", {}).update({s.name: out for s in chosen_})
    return out


def from_priors(problem, summaries, *, n, seed, covariates) -> Summaries:
    """``tf.prior_predictive(problem, summaries=...)``: the named predictions from the
    priors."""
    from .predict import PRIOR
    from .results import _prior_draws

    asked = chosen(problem, summaries, "prior_predictive")
    check_outputs(problem, asked, "prior_predictive")
    chosen_ = resolved(problem, asked, "prior_predictive")
    last = last_time(problem)
    low = problem._lowered()  # several experiments: as one problem
    obj, X, rng = _prior_draws(low, n, seed)
    values, failed = compute(low, obj, X, "prior", rng, chosen_, covariates=covariates,
                             who="prior_predictive", last=last)  # fmt: skip
    return Summaries(table(chosen_, values, failed, PRIOR), PRIOR, pd.DataFrame(values), len(X))


def _profile_points(result):
    """The estimates and every profile point within its profile's cut-off (rows of the
    quantities), and the quantities profiled. Without profiles, the quantities that set the
    typical unit's curves are profiled first."""
    from .identifiability import checked_names

    names = list(result.names)
    profiles = dict(getattr(result, "_profiles", {}) or {})
    if not profiles:
        for name in checked_names(result.problem._lowered(), names):
            profiles[name] = result.profile(name)
    rows = [np.asarray(result.x, float)]
    for name, prof in profiles.items():
        d = prof.table
        low = prof._minimum()
        keep = d[np.isfinite(d["-2LL"]) & (d["-2LL"] <= low + prof.cut + 1e-9)]
        for _, r in keep.iterrows():
            x = np.array([r["value"] if n == name else r[n] for n in names], float)
            rows.append(x)
    return np.array(rows), list(profiles)
