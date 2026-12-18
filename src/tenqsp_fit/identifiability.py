# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""The numerical rank check: could any data of this design, however dense and exact, tell
the quantities apart? ``tf.identifiability(problem)``, before fitting; after a fit,
``result.identifiability()``, at the estimates as well.

What is checked: the typical unit's curves (normal scores 0) of every observed link, at
``times`` times from 0 to the last measurement, for units of the data (each regimen, and
the spread of the covariates: a covariate's coefficient does nothing at its reference
value), as functions of the quantities that set them: every estimated quantity but the
error models', the correlations and, of a quantity that varies between units, all but its
first argument (its median or mean; its spreads and shape do not move the typical unit
apart from it).

At each of ``points`` sets of values drawn from the priors (written, or the defaults of
``method nuts``; each value within its prior's central 95 %), the curves' sensitivities to
the quantities on their estimation scale (log for a positive quantity), each link's rows
divided by the link's root mean square, are split into singular values. A direction whose
singular value is below ``THRESHOLD`` (1e-8) of the largest, or ``RTOL_FACTOR`` (10) times
the solver's relative tolerance when that is larger, is weak at that point. It is reported
as **not determined by any data of this design** when, at every point, it is weak, it stays
weak on a grid of twice as many times, its singular value falls when the tolerances are
divided by 10 (a true zero is solver error, and shrinks with it; a sloppy direction does
not), and a step of ``STEP`` (0.1) along it changes no output by more than the threshold
(relative to the link's size). Other weak directions are reported as weak at some points.

This is numerical evidence of structural non-identifiability, not a proof: a direction
the check finds may be determined by a design it does not try (other doses, other
outputs), and an exact symmetry that is discrete (ka and ke swapping in an oral model) is
not a direction at all.
"""

from __future__ import annotations

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

__all__ = ["Identifiability", "identifiability"]

THRESHOLD = 1e-8  # singular-value ratio below which a direction is not determined
RTOL_FACTOR = 10.0  # ... or this times the solver's rtol, when larger
TIGHTER = 10.0  # the tolerances of the confirming run: divided by this
SHRINK = 3.0  # a true zero: its ratio falls by at least this at the tighter tolerances
STEP = 0.1  # the step along a direction (estimation scale) that must not change the outputs
MOST_UNITS = 24  # units of the data the design takes, at most
DRAWS = 400  # prior draws to choose the points from (each value within its central 95 %)


@dataclasses.dataclass
class Direction:
    """A direction of the quantities (estimation scale) that the curves do not determine:
    ``text`` (how it reads), ``quantities``, ``loadings`` (by name), ``ratio`` (its singular
    value over the largest at each point), ``confirmed`` (every confirming check passed),
    and the checks' numbers: ``tighter`` (the ratio at tighter tolerances), ``finer`` (on a
    finer grid), ``change`` (the largest change of an output along it, relative)."""

    text: str
    quantities: list
    loadings: dict
    ratio: list
    confirmed: bool
    tighter: list
    finer: list
    change: list


class Identifiability:
    """The rank check's result: ``rank`` and ``q`` (the quantities checked, ``names``),
    ``directions`` (not determined; ``Direction``), ``weak`` (weak at some points, not
    confirmed), ``ratios`` (each point's singular values over its largest), ``points``
    (the values checked), ``threshold``, ``design`` (what was simulated); ``print`` shows it,
    ``to_dict()`` as plain data; ``status(name)`` for one quantity."""

    def __init__(self, *, names, points, ratios, threshold, directions, weak, design,
                 at_estimates=False):  # fmt: skip
        self.names = list(names)
        self.points = points
        self.ratios = np.asarray(ratios)
        self.threshold = threshold
        self.directions = directions
        self.weak = weak
        self.design = design
        self.at_estimates = at_estimates
        self.q = len(self.names)
        self.rank = self.q - len(directions)

    def status(self, name: str) -> str:
        """How one quantity stands: not determined (with what), weak at some points, or
        determined."""
        for d in self.directions:
            if name in d.quantities:
                return "not determined by any data of this design: " + d.text
        for d in self.weak:
            if name in d.quantities:
                if not d.tighter:
                    return f"weak at {len(d.ratio)} of {len(self.points)} points only: " + d.text
                return "weak, but not confirmed as structural (sloppy): " + d.text
        if name in self.names:
            return "determined"
        return "not checked (it does not set the typical unit's curves)"

    def lines(self) -> list[str]:
        where = "the estimates and " if self.at_estimates else ""
        n = len(self.points) - (1 if self.at_estimates else 0)
        out = [f"numerical rank check: {where}{n} points drawn from the priors; {self.design}",
               f"  rank {self.rank} of {self.q} ({', '.join(self.names)}); a direction counts "
               f"below {self.threshold:.0e} of the strongest"]  # fmt: skip
        if not self.directions:
            out.append("  no direction is structurally undetermined: dense, exact data of this "
                       "design would determine every quantity checked")  # fmt: skip
        for d in self.directions:
            out.append(f"  not determined by any data of this design: {d.text}")
            out.append(f"    ratio {_range(d.ratio)}; at tolerances / {TIGHTER:g} "
                       f"{_range(d.tighter)}; on a grid twice as fine {_range(d.finer)}; a "
                       f"step of {STEP:g} along it changes the outputs by at most "
                       f"{max(d.change):.1e}")  # fmt: skip
        for d in self.weak:
            if d.tighter:
                out.append(f"  weak, but not confirmed as structural (sloppy): "
                           f"{d.text} (ratio {_range(d.ratio)})")  # fmt: skip
            else:
                m = len(d.ratio)
                n = len(self.points)
                out.append(f"  weak at {m} of {n} point{'' if n == 1 else 's'} "
                           f"only, so not structural: there {d.text} (ratio "
                           f"{_range(d.ratio)})")  # fmt: skip
        if self.directions:
            out.append("  This is numerical evidence of structural non-identifiability, not "
                       "a proof.")  # fmt: skip
        return out

    def __str__(self) -> str:
        return "\n".join(self.lines())

    def __repr__(self) -> str:
        return f"<Identifiability: rank {self.rank} of {self.q}>"

    def to_dict(self) -> dict:
        def one(d):
            return {k: v for k, v in dataclasses.asdict(d).items()}

        return dict(names=self.names, rank=self.rank, q=self.q, threshold=self.threshold,
                    design=self.design, at_estimates=self.at_estimates,
                    points=self.points.to_dict("records"),
                    ratios=self.ratios.tolist(),
                    directions=[one(d) for d in self.directions],
                    weak=[one(d) for d in self.weak])  # fmt: skip


def _range(v) -> str:
    v = [float(a) for a in v]
    lo, hi = min(v), max(v)
    return f"{lo:.1e}" if math.isclose(lo, hi, rel_tol=0.05) else f"{lo:.1e} to {hi:.1e}"


# ----------------------------------------------------------------------------- the check
def checked_names(problem, names) -> list[str]:
    """The quantities that set the typical unit's curves (see the module notes)."""
    errors = problem._error_names()
    out = set(names) - errors
    for d in problem._varying():
        args = [k for k, _ in d.dist.args]
        for k in args[1:]:
            out.discard(f"{d.name}.{k}")
    return [n for n in names if n in out and not n.startswith("corr(")]


def _design_units(units, measured, most: int = MOST_UNITS) -> list[int]:
    """Units of the data for the idealized design: one per regimen, set of links measured
    (``measured``: one tuple per unit) and set of covariate values, at most ``most``, spread
    over them (every regimen and set of links first)."""
    key_of, first = {}, {}
    for i, u in enumerate(units):
        reg = (repr(getattr(u.scenario, "regimen", None)), measured[i])
        cov = tuple(sorted((k, round(float(v), 12) if v == v else "varies")
                           for k, v in u.covariates.items()))  # fmt: skip
        key_of.setdefault((reg, cov), i)
        first.setdefault(reg, i)
    regimens = list(first.values())
    if len(regimens) >= most:
        pick = np.linspace(0, len(regimens) - 1, most).round().astype(int)
        return sorted({regimens[k] for k in pick})
    rest = [i for i in key_of.values() if i not in set(regimens)]
    room = most - len(regimens)
    if len(rest) > room:
        order = sorted(rest, key=lambda i: tuple(_num(v) for v in units[i].covariates.values()))
        pick = np.linspace(0, len(order) - 1, room).round().astype(int)
        rest = [order[k] for k in sorted(set(pick))]
    return sorted(set(regimens) | set(rest))


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _last_time(units, sel) -> float:
    t = [float(np.max(u.scenario.times)) for i, u in enumerate(units) if i in sel
         and len(u.scenario.times)]  # fmt: skip
    return max(t) if t and max(t) > 0 else 1.0


class _Curves:
    """The typical unit's curves of the chosen units at a grid of times, and their
    sensitivities to the checked quantities on their estimation scale."""

    def __init__(self, cond, sel, times, sc, idx, measured):
        self.cond, self.sel, self.sc, self.idx = cond, np.asarray(sel), sc, list(idx)
        # each link's rows: the chosen units that measure it
        self.rows = [np.flatnonzero([lk["lhs"] in measured[i] for i in sel])
                     for lk in cond._links]  # fmt: skip
        self.times = tuple(float(t) for t in times)
        scen = [cond._scenarios[i].replace(times=self.times) for i in sel]
        self.fs = cond._sim.function(scen, wrt=cond._wrt_arg)
        index = jnp.asarray(self.idx)

        def both(u0, tol):
            def f(v):
                return self.values(u0.at[index].set(v), tol)

            v0 = u0[index]
            return f(v0), jax.jacfwd(f)(v0)

        self._both = jax.jit(both)
        self._values = jax.jit(self.values)

    def values(self, u, tol):
        from .optimize import to_x

        cond = self.cond
        x = to_x(u, self.sc)
        P = cond._model_params(x)[self.sel]
        out = self.fs(P, **tol)
        from .likelihood import _floor

        rows = []
        for lk, mine in zip(cond._links, self.rows, strict=True):
            if not len(mine):
                continue
            vals = [out[n][mine] for n in lk["names"]]
            if lk["transformed"]:
                vals = [_floor(v, cond.floor) for v in vals]
            rows.append(jnp.reshape(lk["fn"](*vals), (-1,)))
        return rows

    def jacobian(self, u0, tol):
        """(values by link, their Jacobian by link) at ``u0`` (all quantities)."""
        return self._both(jnp.asarray(u0, dtype=jnp.float64), tol)


def _scaled(vals, jacs, floor):
    """The stacked Jacobian, each link's rows over the link's root mean square, and the
    scales."""
    scales = [float(np.sqrt(np.mean(np.square(np.asarray(v)))) + floor) for v in vals]
    J = np.concatenate([np.asarray(j) / s for j, s in zip(jacs, scales, strict=True)], axis=0)
    return J, scales


def _svd(J):
    J = np.where(np.isfinite(J), J, np.nan)
    if not np.all(np.isfinite(J)):
        return None, None
    _, s, Vt = np.linalg.svd(J, full_matrices=False)
    top = s[0] if len(s) and s[0] > 0 else 1.0
    return s / top, Vt


def identifiability(problem, *, points: int = 5, seed: int = 0, times: int = 200,
                    at=None, _result=None) -> Identifiability:  # fmt: skip
    """The numerical rank check of a problem (see the module notes): ``points`` sets of
    values drawn from the priors (``seed``), the typical unit's curves at ``times`` times.
    ``at``: values of the quantities to check as well (after a fit, the estimates; first)."""
    from .optimize import scales, to_u
    from .results import _prior_draws

    for key, v, lo in (("points", points, 1), ("times", times, 10)):
        if isinstance(v, bool) or not isinstance(v, int) or v < lo:
            raise ValueError(f"identifiability: {key} is a whole number of at least {lo}, "
                             f"got {v!r}.")  # fmt: skip
    keep = problem
    low = problem._lowered()
    objective, X, rng = _prior_draws(low, DRAWS, seed)
    cond = getattr(objective, "_cond", objective)
    names = list(objective.names)
    sc = scales(names, np.asarray(objective.x0, float), objective.bounds, objective.kinds)
    checked = checked_names(low, names)
    idx = [names.index(n) for n in checked]
    if not idx:
        raise ValueError("identifiability: no estimated quantity sets the model's curves.")
    # the points: draws with every checked value within its prior's central 95 %
    U = np.array([np.asarray(to_u(x, sc), float) for x in np.asarray(X, float)])
    lo, hi = np.percentile(U[:, idx], [2.5, 97.5], axis=0)
    inside = np.all((U[:, idx] >= lo) & (U[:, idx] <= hi), axis=1)
    order = [i for i in range(len(U)) if inside[i]] + [i for i in range(len(U)) if not inside[i]]
    starts = [] if at is None else [np.asarray(to_u(np.asarray(at, float), sc), float)]
    units = cond._units if hasattr(cond, "_units") else low.units()
    measured = [tuple(lk["lhs"] for lk in cond._links
                      if bool(np.any(np.asarray(lk["obs"][i]) | np.asarray(lk["cens"][i]))))
                for i in range(len(units))]  # fmt: skip
    sel = _design_units(units, measured)
    t_end = _last_time(units, sel)
    grid = np.linspace(0.0, t_end, times)
    fine = np.linspace(0.0, t_end, 2 * times - 1)
    base = _Curves(cond, sel, grid, sc, idx, measured)
    finer = _Curves(cond, sel, fine, sc, idx, measured)
    tol = {k: v for k, v in cond._tol0.items() if k != "max_steps"}
    tight = {k: v / TIGHTER for k, v in tol.items()}
    rtol = float(tol["rtol"])
    thr = max(THRESHOLD, RTOL_FACTOR * rtol)

    at_points = []
    candidates = starts + [U[i] for i in order]
    for u in candidates:
        if len(at_points) >= points + len(starts):
            break
        vals, jacs = base.jacobian(u, tol)
        J, link_scales = _scaled(vals, jacs, cond.floor)
        r, Vt = _svd(J)
        if r is None:
            if starts and u is starts[0]:
                raise ValueError("identifiability: the model does not run at the estimates.")
            continue  # the model does not run there: another draw
        at_points.append(dict(u=u, ratio=(r, Vt), scales=link_scales))

    if len(at_points) < len(starts) + min(points, 1):
        raise ValueError("identifiability: the model ran at none of the prior draws.")

    weak_count = [int(np.sum(p["ratio"][0] < thr)) for p in at_points]
    k = min(weak_count)
    directions, weak = [], []
    from .doctor import _combination

    if k:
        # the directions of the first point, followed at the others (their null spaces)
        for p in at_points:
            p["null"] = p["ratio"][1][-k:].T  # (q, k)
            v_vals, v_jacs = finer.jacobian(p["u"], tol)
            p["finer"] = _svd(_scaled(v_vals, v_jacs, cond.floor)[0])
            t_vals, t_jacs = base.jacobian(p["u"], tight)
            p["tighter"] = _svd(_scaled(t_vals, t_jacs, cond.floor)[0])
        N0 = at_points[0]["null"]
        for j in range(k):
            v = N0[:, -(j + 1)]
            v = v / np.linalg.norm(v)
            ratio, tighter, finer_r, change = [], [], [], []
            for p in at_points:
                # this direction's place at the point: its projection on the point's null space
                proj = p["null"] @ (p["null"].T @ v)
                w = proj / max(np.linalg.norm(proj), 1e-300)
                ratio.append(float(_ratio_along(p, w, "ratio")))
                tighter.append(float(_ratio_along(p, w, "tighter")))
                finer_r.append(float(_ratio_along(p, w, "finer")))
                change.append(_change(base, p, w, tight, cond.floor))
            confirmed = all(
                r < thr and f < thr and (t <= r / SHRINK or t < THRESHOLD) and c < thr
                for r, t, f, c in zip(ratio, tighter, finer_r, change, strict=True)
            )
            sc_c = [sc[i] for i in idx]
            text, who = _combination(v, checked, sc_c)
            text = text.replace(" (the fit does not change along it)", "")
            text = text.replace("the fit does not change", "the curves do not change")
            load = {checked[i]: float(v[i]) for i in range(len(v)) if abs(v[i]) >= 1e-3}
            d = Direction(text, who, load, ratio, confirmed, tighter, finer_r, change)
            (directions if confirmed else weak).append(d)
    # weak at some points only
    for p in at_points:
        r, Vt = p["ratio"]
        for j in range(k, int(np.sum(r < thr))):
            v = Vt[-(j + 1)]
            text, who = _combination(v, checked, [sc[i] for i in idx])
            same = [d for d in weak + directions if set(who) == set(d.quantities)]
            if same:
                if not same[0].tighter:  # weak at some points: one more point
                    same[0].ratio.append(float(r[-(j + 1)]))
                continue
            load = {checked[i]: float(v[i]) for i in range(len(v)) if abs(v[i]) >= 1e-3}
            text = text.replace(" (the fit does not change along it)", "")
            weak.append(Direction(text.replace("is not determined", "has no effect"), who,
                                  load, [float(r[-(j + 1)])], False, [], [], []))  # fmt: skip
    pts = pd.DataFrame([np.asarray(_x_of(p["u"], sc))[idx] for p in at_points], columns=checked)
    regimens = len({repr(getattr(units[i].scenario, "regimen", None)) for i in sel})
    links = ", ".join(lk["lhs"] for lk, r in zip(cond._links, base.rows, strict=True) if len(r))
    design = (f"{links} at {times} times from 0 to {t_end:.4g}, {len(sel)} unit"
              f"{'' if len(sel) == 1 else 's'} of the data ({regimens} regimen"
              f"{'' if regimens == 1 else 's'})")  # fmt: skip
    out = Identifiability(names=checked, points=pts, ratios=[p["ratio"][0] for p in at_points],
                          threshold=thr, directions=directions, weak=weak, design=design,
                          at_estimates=at is not None)  # fmt: skip
    if _result is None:
        keep.__dict__["_identifiability"] = out
    return out


def _x_of(u, sc):
    from .optimize import to_x

    return to_x(jnp.asarray(u, dtype=jnp.float64), sc)


def _ratio_along(p, w, which):
    """|J w| / s_1 for the point's Jacobian (``which``: as checked, at tighter tolerances,
    on the finer grid), from its SVD (s / s_1 and V)."""
    s, Vt = p[which]
    if s is None:
        return math.nan
    return float(np.sqrt(np.sum((s * (Vt @ w)) ** 2)))


def _change(curves, p, w, tol, floor):
    """The largest change of an output, relative to its link's size, after a step of
    ``STEP`` along ``w`` (the checked quantities' estimation scale)."""
    u = jnp.asarray(p["u"], dtype=jnp.float64)
    idx = jnp.asarray(curves.idx)
    a = curves._values(u, tol)
    b = curves._values(u.at[idx].add(STEP * jnp.asarray(w)), tol)
    worst = 0.0
    for va, vb, s in zip(a, b, p["scales"], strict=True):
        worst = max(worst, float(np.max(np.abs(np.asarray(vb) - np.asarray(va)))) / s)
    return worst
