# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""The doctor: what a fit can and cannot tell, run at the end of every ``tf.fit``.
``result.doctor()`` returns its findings; ``print(result)`` ends with them.

Each finding has a ``check``, a ``severity`` ("problem": the results are wrong or
meaningless as they stand; "warning": read them with care; "note": for the record), what was
found with its numbers, and what to do.

- **ridge**: the curvature of -2LL on the estimation scale (log for a positive
  quantity; the Hessian the standard errors come from) has a direction weaker than
  ``RIDGE`` (1e-3) of its strongest, as a ratio of singular values (square roots of the
  eigenvalues): along it the fit does not change. Named by the quantities whose loading is at
  least ``LOADING`` (0.3); for two of them, the product that is determined (``k x beta``).
- **weakly determined**: a 95 % interval spanning more than a factor 10 (a quantity on the
  log scale), covering more than half of its range (within bounds, e.g. a correlation), or
  an RSE above 50 % (others); partners with a correlation above 0.9 named.
- **several optima**: starts ending more than 0.1 apart in -2LL.
- **at a bound, a spread near 0**; **shrinkage** above 30 %.
- **few groups**: a spread between the groups of a level (``group STUDY, SITE``) with fewer
  than ``FEW_GROUPS`` (5) groups: it rests on that many values.
- **few occasions**: a spread between occasions with fewer than ``FEW_OCCASIONS`` (10) units
  observed on two occasions or more: the data hardly tell it from the spread between units
  and the residual error.
- **tolerance check**: -2LL again at rtol / 100 (and atol / 100 when set): a problem
  if it changes by more than 0.1, or if the change of its gradient would move the estimates
  by more than 0.1 SE (one Newton step). NUTS: minus the log posterior at 20 draws.
- **gradient check**: the exact directional derivative against central differences
  at rtol / 100, along 3 random directions, at 3 points drawn from the estimates' normal
  approximation where -2LL is within the 99 % chi-square bound of the best (NUTS: at 3
  draws); a warning above 1 %. ``laplace``: the fit's gradient (by the implicit function
  theorem; on the native backend, or with many model parameters, its terms are differences at
  fixed modes at the fit's rtol) against differences of -2LL at rtol / 100 with the modes
  found again at each point.
- **jumps in the model**: extinction groups, lag times, and the jumps TenQSP's
  ``validate`` notes (``floor``, ``ceil``, ``rem``, conditions switching cell by cell).
- **failed runs**: counted with their causes; a warning above 1 % of the fit's runs, unless
  every failed run checked was far from the estimates.
- **scales**: a quantity held above 0 by the log scale (chosen by a positive start) whose
  written prior puts more than 5 % below 0, or which shares its prior, or its table
  (``k[S]``, ``k[R]``), with quantities that may be negative: a note.
- **residual patterns** (``tenqsp_fit.patterns``): the residuals grouped by time, time
  after dose, the prediction, the dose, the link and the covariates, and the units' normal
  scores by covariate; a group whose mean is more than 0.5 SD from 0 with a Holm-corrected
  p-value below 0.05 is a warning. IWRES without parameters varying between units, npd
  from 200 simulations with them (IWRES under ``options checks=quick``).
- for NUTS, the convergence checks and how much the data narrowed each prior (posterior SD
  over prior SD, on the estimation scale).

The tolerance and gradient checks solve the model again (theophylline: about 8 s; an
infection-age model: about 100 s); ``options checks=quick`` leaves them out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

__all__ = ["Doctor", "Finding", "examine"]

RIDGE = 1e-3  # singular-value ratio below which a direction is a ridge
# A negative eigenvalue of the Hessian is checked by measuring that one direction's
# curvature on its own (ADR 0008). The step: a quadratic of that eigenvalue would change -2LL
# by CURV_SIGNAL times the -2LL's own evaluation error, which puts the second difference's
# error (about 4 e / t^2) at 2/CURV_SIGNAL of the eigenvalue being tested.
CURV_SIGNAL = 100.0
CURV_MARGIN = 3.0  # how many times that error the curvature must clear to count as downward
LOADING = 0.3  # loadings named in a ridge
WEAK_FACTOR = 10.0  # a log-scale quantity whose 95 % interval spans more than this factor
WEAK_RANGE = 0.5  # within bounds: a 95 % interval covering more than this part of the range
WEAK_RSE = 50.0  # others: RSE % above this
PARTNER = 0.9  # |correlation| that names a partner
OPTIMA_GAP = 0.1  # -2LL apart: different optima
LOW_ESS = 50  # importance sampling: a unit with fewer effective draws is uncertain
DF_NORMAL = 100.0  # a Student-t's df interval past this: the data do not ask for heavy tails
DF_ABOUT_NORMAL = 1000.0  # the df that stands for the normal limit (within 0.1 %)
SHAPE_SHORT = 0.01  # -2LL lower at the simpler shape by more than this: stopped short
SPREAD_ZERO = 0.01  # a spread (sd, sdlog, cv, sdlogit) below this; a var below its square
SHRINKAGE = 0.30
CENTRED_SHRINKAGE = 0.20  # below this, a parameter's units are well determined: centred
FEW_OCCASIONS = 10  # units with two occasions or more, below which a spread between them is weak
FEW_GROUPS = 5  # groups of a level, below which a spread between them is weak
FAILED_SHARE = 0.01  # failed runs above this share of the fit's runs: a warning
TIGHTEN = 100.0  # the tolerance and gradient checks run at rtol / TIGHTEN
TOL_M2LL = 0.1  # tolerance check: largest change of -2LL
TOL_SHIFT = 0.1  # tolerance check: largest move of an estimate, in SEs
GRAD_DIRECTIONS = 3
GRAD_STEP = 1e-3  # central differences on the estimation scale
GRAD_REL = 0.01
NUTS_POINTS = 20  # draws for the NUTS tolerance check
CONTRACTION = 0.5  # NUTS: posterior SD above this fraction of the prior SD
_ORDER = {"problem": 0, "warning": 1, "note": 2}
_LOG = ("log", "above", "below")


@dataclass
class Finding:
    """One finding: ``check``, ``severity`` ("problem", "warning", "note"), ``message``,
    ``remedy`` (what to do; may be empty) and ``evidence`` (the numbers, by name)."""

    check: str
    severity: str
    message: str
    remedy: str = ""
    evidence: dict = field(default_factory=dict)

    def __str__(self) -> str:
        text = f"{self.severity:<8} {self.check}: {self.message}"
        if self.remedy:
            text += f"\n         what to do: {self.remedy}"
        return text


class Doctor:
    """The doctor's findings on a fit (most severe first): ``findings`` (a list of
    ``Finding``), ``table()``; ``print`` lists them."""

    def __init__(self, findings, *, quick: bool = False):
        self.findings = sorted(findings, key=lambda f: _ORDER[f.severity])
        self.quick = quick

    def table(self) -> pd.DataFrame:
        """One row per finding: check, severity, finding, what to do."""
        return pd.DataFrame(
            {
                "check": [f.check for f in self.findings],
                "severity": [f.severity for f in self.findings],
                "finding": [f.message for f in self.findings],
                "what to do": [f.remedy for f in self.findings],
            }
        )

    def count(self, severity: str) -> int:
        return sum(f.severity == severity for f in self.findings)

    def headline(self) -> str:
        parts = []
        for s in ("problem", "warning", "note"):
            n = self.count(s)
            if n:
                parts.append(f"{n} {s}{'s' * (n != 1)}")
        return "doctor: " + (", ".join(parts) if parts else "nothing to report")

    def __repr__(self) -> str:
        return "\n".join([self.headline(), *(str(f) for f in self.findings)])


# ----------------------------------------------------------------------------- the checks
def examine(result, *, quick: bool | None = None, say=None) -> Doctor:
    """Run every check on ``result``; ``quick`` (default: ``options checks=quick``) leaves
    out the tolerance and gradient checks. ``say``: a function for progress text."""
    if quick is None:
        quick = result.problem._options.get("checks", "full") == "quick"
    say = say or (lambda text: None)
    out: list[Finding] = []
    nuts = result.method == "nuts"
    vi = result.method == "vi"
    smc = result.method == "smc"
    saem = result.method == "saem"
    if result.status == "stopped":
        by = getattr(result, "stopped_by", None)
        out.append(Finding("stopped", "note", "the fit was stopped before it ended"
                           + (f", by {by}" if by else "") + ": the findings are about where "
                           "it stopped."))  # fmt: skip
    if nuts or vi or smc:
        if nuts:
            out += _convergence(result)
        elif vi:
            out += _approximation(result)
        else:
            out += _particles(result)
        out += _contraction(result)
        out += _weak_posterior(result)
        out += _shapes(result)
        if nuts:
            out += _centring(result)
    else:
        out += _converged(result)
        out += _determination(result)
        out += _replicates(result) if saem else _optima(result)
        out += _exact(result)
        out += _bounds(result)
        out += _spreads(result)
        out += _shapes(result)
        out += _occasions(result)
        out += _few_groups(result)
        out += _shrinkage(result)
        out += _failed(result)
        out += profile_findings(getattr(result, "_profiles", {}) or {})
    out += _jumps(result)
    out += _scales(result)
    if result.status != "stopped":  # misfit where a fit stopped says little
        out += _patterns(result, quick, say)
    if quick:
        out.append(Finding("tolerance and gradient checks", "note", "left out "
                           "(options checks=quick)."))  # fmt: skip
    elif saem:
        out.append(
            Finding(
                "tolerance and gradient checks",
                "note",
                "not done for method saem, "
                "which uses no gradient; the replicates' agreement checks the fit.",
            )
        )
    elif result.status != "stopped":
        try:
            say("checking the fit: the solver tolerance and the gradients ...")
            if result.problem._m.n_states == 0:  # a model given by formulas of t
                out.append(Finding("tolerance check", "note", "not needed: the model is given "
                                   "by formulas of t, so no solver runs."))  # fmt: skip
            else:
                out += _tolerance_nuts(result) if nuts or vi else _tolerance(result)
            out += _gradients_nuts(result) if nuts or vi else _gradients(result)
        except KeyboardInterrupt:
            out.append(Finding("tolerance and gradient checks", "note", "stopped (Ctrl-C) "
                               "before they ended."))  # fmt: skip
    return Doctor(out, quick=quick)


def _patterns(result, quick: bool, say) -> list[Finding]:
    """Residual patterns (``tenqsp_fit.patterns``); with ``checks=quick``, by IWRES (no
    simulations)."""
    from .patterns import patterns

    try:
        say("checking the residuals for patterns ...")
        return patterns(result, residual="iwres" if quick else "auto").findings
    except KeyboardInterrupt:
        return [Finding("residual patterns", "note", "stopped (Ctrl-C) before it ended.")]
    except Exception as e:  # noqa: BLE001 - the other findings still stand
        return [Finding("residual patterns", "note", f"not checked: {e}")]


def _label(name: str, s: tuple) -> str:
    return f"log {name}" if s[0] in _LOG else f"logit {name}" if s[0] == "logit" else name


def _power(e: float) -> str:
    e = abs(e)
    return "" if abs(e - 1) < 0.05 else f"^{e:.2g}"


def _combination(v, names, sc) -> tuple[str, list[str]]:
    """How a ridge direction ``v`` (estimation scale) reads: the text and the quantities."""
    idx = [i for i in np.argsort(-np.abs(v)) if abs(v[i]) >= LOADING]
    who = [names[i] for i in idx]
    if len(idx) == 1:
        return f"{who[0]} is not determined (the fit does not change along it)", who
    if len(idx) == 2 and all(sc[i][0] in _LOG for i in idx):
        i, j = idx
        c = np.array([-v[j], v[i]])  # the combination orthogonal to v: determined
        c = c / np.max(np.abs(c))
        if c[0] < 0:
            c = -c
        top = [f"{names[k]}{_power(e)}" for k, e in zip(idx, c, strict=True) if e > 0]
        bottom = [f"{names[k]}{_power(e)}" for k, e in zip(idx, c, strict=True) if e < 0]
        prod = " x ".join(top) + (" / " + " x ".join(bottom) if bottom else "")
        return f"{who[0]} and {who[1]} are not determined apart, only {prod} is", who
    w = v[idx] / np.max(np.abs(v[idx]))
    move = " : ".join(f"{c:+.2f}" for c in w)
    labels = ", ".join(_label(names[i], sc[i]) for i in idx)
    return (f"{', '.join(who[:-1])} and {who[-1]} are not determined apart: the fit does not "
            f"change when {labels} move together as {move}"), who  # fmt: skip


def _m2ll_at(result):
    """``f(u)``, -2LL at ``u`` on the estimation scale, and ``f(u, tight)`` at the tighter
    tolerances; None when the fit carries nothing that can be evaluated again."""
    from .laplace import Laplace
    from .optimize import to_x

    obj = getattr(result, "objective", None)
    if obj is None:
        return None
    vg = getattr(result, "value_and_gradient", None)
    if vg is not None:  # the fit's own compiled function (no new compile)

        def value(u, tol=None):
            u = np.asarray(u, float)
            return float(vg(u)[0] if tol is None else vg(u, tol)[0])

    elif isinstance(obj, Laplace):  # laplace and saem: FOCE-I at the conditional modes

        def value(u, tol=None):
            return float(obj.evaluate(np.asarray(u, float), gradient=False, tol=tol)[0])

    elif getattr(obj, "_jit", None) is not None:
        sc = result.scales

        def value(u, tol=None):
            x = to_x(jnp.asarray(u, float), sc)
            return float(obj._jit(x) if tol is None else obj._jit(x, tol))

    else:
        return None  # pragma: no cover - every method has one of the three
    return value


def _probe(result):
    """What is needed to measure a curvature again: ``(f, u0, v0, eps)`` -- -2LL at ``u`` on
    the estimation scale, the estimates there, its value, and its own evaluation error (the
    change between the problem's tolerances and tighter ones). None if it cannot be had."""
    from .optimize import to_u

    f = _m2ll_at(result)
    if f is None:
        return None
    try:
        u0 = np.asarray(to_u(np.asarray(result.x), result.scales), float)
        v0 = f(u0)
        cond = getattr(result.objective, "_cond", result.objective)
        eps = abs(f(u0, cond.tighter(TIGHTEN)) - v0)
    except Exception:  # noqa: BLE001 - a diagnostic never breaks the fit it describes
        return None
    return (f, u0, v0, eps) if np.isfinite(v0) and np.isfinite(eps) else None


def _one_direction(ctx, free, p, v, w) -> dict | None:
    """-2LL's curvature along one eigen-direction, measured on its own by a central difference
    at a step the eigenvalue ``w`` makes visible above the evaluation error.

    A nearly flat direction's eigenvalue is not measured accurately by either way of getting
    the Hessian -- central differences along each axis (error about 4e/h^2 an entry, summed
    over them) or Louis' formula over saem's draws (Monte Carlo) -- so its sign can be noise:
    on tutorial 06's fit an eigenvalue of -0.199 (against a largest of 4.2e4) belongs to a
    direction whose own curvature measures +1.78, with -2LL rising both ways along it.
    Measuring the one direction costs two model runs, against the p^2 the Hessian cost."""
    if ctx is None:
        return None
    f, u0, v0, eps = ctx
    d = np.zeros(p)
    d[list(free)] = v  # the Hessian is over the free quantities; the model wants all of them
    t = math.sqrt(2 * CURV_SIGNAL * max(eps, 1e-12) / abs(w))
    for _ in range(4):  # a shorter step if the model cannot be run out there
        try:
            vp, vm = f(u0 + t * d), f(u0 - t * d)
        except Exception:  # noqa: BLE001
            return None
        if np.isfinite(vp) and np.isfinite(vm):
            return {"step": t, "curvature": (vp + vm - 2 * v0) / t**2,
                    "error": 4 * eps / t**2,  # of a second difference at this step
                    "-2LL forward": vp - v0, "-2LL back": vm - v0}  # fmt: skip
        t /= 4
    return None


def _fall_of_one(ctx, free, p, v, curvature) -> float:
    """How far -2LL actually falls where a quadratic of that curvature would put it 1 lower:
    the evidence for a saddle, in the unit the user reads -2LL in."""
    f, u0, _, _ = ctx
    d = np.zeros(p)
    d[list(free)] = v
    t = math.sqrt(2 / abs(curvature))
    try:
        return float(min(f(u0 + t * d), f(u0 - t * d)) - ctx[2])
    except Exception:  # noqa: BLE001
        return math.nan


def _measured(said: dict | None) -> str:
    """The sentence that reports a measured curvature, where there is one."""
    if said is None:
        return ""
    return (f" Measured along that direction alone, the curvature is {said['curvature']:.3g} "
            f"(at a step of {said['step']:.2g}, where the measurement's own error is "
            f"{said['error']:.2g}).")  # fmt: skip


def _determination(result) -> list[Finding]:
    """Ridges, and quantities weakly determined (from the curvature of the standard errors)."""
    H = np.asarray(getattr(result, "hessian_u", np.nan), float)
    out = []
    status = getattr(result, "covariance_status", "ok")
    if status.startswith("failed"):
        out.append(Finding("standard errors", "problem", status + ".",
                           "see the ridge below, if any; otherwise check that the fit "
                           "converged (result.plot_trace())."))  # fmt: skip
    elif status.startswith("conditional"):
        # held because it is not determined apart from others: the ridge below says which
        # combination, and what to do is the ridge's remedy, not a bound's
        apart = bool(getattr(result, "not_determined", []) or [])
        out.append(Finding("standard errors", "note", status + ".",
                           "see the ridge below for what tells them apart."
                           if apart else
                           "if the bound is not part of the model, widen it, or fix the "
                           "quantity and say so."))  # fmt: skip
    if H.ndim != 2:
        return out
    names, sc = list(result.names), list(result.scales)
    # a quantity at its bound is a result (reported as such), not a measurement gap: it is held
    # there, so its curvature says nothing, and a ridge through it would call for the opposite
    # action (in one fit a fraction at its upper bound 1 was
    # reported as "not determined, curvature ratio 0" where -2LL rose by 10 over its last 30 %)
    # so is a spread near 0 that the data give no information on: its curvature is Monte
    # Carlo noise (saem's standard errors), which could read as a saddle
    out_of = set(getattr(result, "near_bounds", {}) or {})
    out_of |= set(getattr(result, "no_information", []) or [])
    free = [i for i, n in enumerate(names) if n not in out_of]
    if len(free) < len(names):
        H = H[np.ix_(free, free)]
        names, sc = [names[i] for i in free], [sc[i] for i in free]
    if not free or not np.all(np.isfinite(H)):
        return out
    w, V = np.linalg.eigh(0.5 * (H + H.T))
    top = float(np.max(w))
    if top <= 0:
        return out + [Finding(
            "not at a minimum", "problem",
            "-2LL does not curve upward in any direction at the estimates: the fit did not "
            "reach a minimum, and nothing can be said about what the data determine.",
            "better starts (values from an earlier fit, or more starts), or bounds.",
        )]  # fmt: skip
    in_ridge: set[str] = set()
    flat = []  # (ratio, direction, its quantities)
    at_hand: list = []  # the probe's (f, u0, v0, eps), set up at the first negative eigenvalue
    for k in range(len(w)):
        if w[k] < -(RIDGE**2) * top:  # curves down -- or the round-off of a flat direction
            who = sorted(_combination(V[:, k], names, sc)[1], key=names.index)
            ev = {"quantities": who, "eigenvalue": float(w[k]), "largest eigenvalue": top,
                  "direction": dict(zip(names, map(float, V[:, k]), strict=True))}  # fmt: skip
            if not at_hand:
                at_hand.append(_probe(result))
            said = _one_direction(at_hand[0], free, len(result.names), V[:, k], w[k])
            if said is not None:
                ev |= {key: float(x) for key, x in said.items()}
                if said["curvature"] >= -CURV_MARGIN * said["error"]:
                    # measured on its own, the direction does not curve downward: the negative
                    # eigenvalue is the error of the Hessian's own estimate, and it is
                    # flat (reported below with the other ridges), not a saddle
                    flat.append((0.0, V[:, k], _combination(V[:, k], names, sc)[1]))
                    continue
                ev["-2LL at a step that would fall by 1"] = _fall_of_one(at_hand[0], free,
                    len(result.names), V[:, k], said["curvature"])  # fmt: skip
            out.append(Finding(
                "not at a minimum", "problem",
                f"-2LL curves downward at the estimates along a direction of {_and_names(who)}: "
                "the fit stopped at a saddle or before the minimum, not at a minimum."
                + _measured(said),
                "refit from the estimates (or with more starts) and check the trace "
                "(result.plot_trace()).",
                ev,
            ))  # fmt: skip
            continue
        ratio = math.sqrt(max(w[k], 0.0) / top)
        if ratio < RIDGE:
            flat.append((ratio, V[:, k], _combination(V[:, k], names, sc)[1]))
    for group in _groups(flat):
        who = sorted({n for _, _, q in group for n in q}, key=names.index)
        in_ridge.update(who)
        ratio = min(r for r, _, _ in group)
        if len(group) == 1:
            text = _combination(group[0][1], names, sc)[0]
        elif len(group) >= len(who):
            text = (
                f"none of {_and_names(who)} is determined, nor any combination of them "
                f"(the fit does not change in {len(group)} directions among them)"
            )
        else:
            text = (
                f"{_and_names(who)} are not determined apart: the fit does not change in "
                f"{len(group)} directions among them"
            )
        remedy = (
            f"measure what informs {who[0]}, write a prior on it, or fix it and say so."
            if len(who) == 1
            else "measure what tells them apart, write a prior on some of them, or estimate "
            "the determined combination (a formula after fit)."
            if len(group) < len(who)
            else "measure what informs them, write priors, or fix them and say so."
        )
        consequences = []
        try:  # what fixing each, or a prior on it, would give (from the fit's curvature)
            from .designs import fix_and_prior

            xs = np.asarray(result.x, float)[[list(result.names).index(n) for n in names]]
            then = fix_and_prior(0.5 * H, names, sc, xs, who)
            consequences = then
            remedy += (" Expected RSEs: " + "; ".join(then)
                       + ". One more sampling time: result.remedies().")  # fmt: skip
        except Exception:  # noqa: BLE001 - the finding stands without them
            pass
        out.append(Finding(
            "ridge", "problem", f"{text} (curvature ratio {ratio:.1e}).", remedy,
            {"ratio": ratio, "quantities": who, "remedies": consequences,
             "directions": [dict(zip(names, map(float, v), strict=True)) for _, v, _ in group]},
        ))  # fmt: skip
    C = np.asarray(getattr(result, "cov_u", np.nan), float)
    if status != "ok" or C.ndim != 2 or not np.all(np.isfinite(C)):
        return out
    names, sc = list(result.names), list(result.scales)
    se_u = np.sqrt(np.diag(C))
    R = C / np.outer(se_u, se_u)
    table = result.table()
    weak = []
    for i, n in enumerate(names):
        if n in in_ridge:
            continue
        row = table.iloc[i]
        what = _weakness(
            n, sc[i], float(row["CI 2.5 %"]), float(row["CI 97.5 %"]), se_u[i], float(row["RSE %"])
        )
        if what is None:
            continue
        partners = [f"{names[j]} (correlation {R[i, j]:.2f})" for j in range(len(names))
                    if j != i and abs(R[i, j]) > PARTNER]  # fmt: skip
        if partners:
            what += ", which moves with " + " and ".join(partners)
        weak.append((n, what))
    if weak:
        out.append(Finding(
            "weakly determined", "warning",
            _and([w for _, w in weak]) + ".",
            "a written prior, or fix the quantity and say so; or measurements that inform it.",
            {"quantities": [n for n, _ in weak]},
        ))  # fmt: skip
    cond = top / float(np.min(w)) if np.min(w) > 0 else math.inf
    out.append(Finding("determination", "note", f"condition number of the curvature "
                       f"{cond:.3g}" + ("" if out else "; no ridge, every quantity determined "
                                        "within a factor 10") + ".",
                       evidence={"condition number": cond}))  # fmt: skip
    return out


def _weakness(name, s, lo, hi, spread_u, rse) -> str | None:
    """How a weakly determined quantity reads (None when it is not): ``lo``, ``hi`` its 95 %
    interval, ``spread_u`` its SE (or posterior SD) on the estimation scale."""
    if s[0] in _LOG:
        factor = math.exp(2 * 1.96 * spread_u)
        if factor <= WEAK_FACTOR:
            return None
        return f"{name} (its 95 % interval spans a factor {factor:.3g})"
    if s[0] == "logit":
        part = (hi - lo) / (s[2] - s[1])
        if not part > WEAK_RANGE:
            return None
        return f"{name} (95 % interval {lo:.3g} to {hi:.3g}, {100 * part:.0f} % of its range)"
    if not rse > WEAK_RSE:
        return None
    return f"{name} (95 % interval {lo:.3g} to {hi:.3g})"


def _groups(flat):
    """Flat directions sharing a quantity, together (each group one finding)."""
    groups: list[list] = []
    for item in flat:
        joined = [g for g in groups if set(item[2]) & {n for _, _, q in g for n in q}]
        merged = [item] + [x for g in joined for x in g]
        # by identity: a group holds arrays (the directions), which == compares entrywise
        groups = [g for g in groups if not any(g is j for j in joined)] + [merged]
    return groups


def _and_names(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else "; ".join(items[:-1]) + "; and " + items[-1]


def _converged(result) -> list[Finding]:
    if result.status in ("converged", "stopped"):
        return []
    return [Finding(
        "convergence", "problem",
        f"the fit ended with status '{result.status}': the estimates are where it stopped, "
        "not a minimum.",
        "more iterations (options maxiter=), better starts, or bounds; check "
        "result.plot_trace().",
    )]  # fmt: skip


def _optima(result) -> list[Finding]:
    v = result.starts["-2LL"].to_numpy(float)
    n = len(v)
    ok = np.sort(v[np.isfinite(v)])
    failed = n - len(ok)
    if n == 1:
        return [Finding("optima", "note", "one start: other optima were not looked for.",
                        "options starts=8 looks from 8 starts.")]  # fmt: skip
    if not len(ok):
        return []
    groups = [[ok[0]]]
    for a in ok[1:]:
        if a - groups[-1][0] > OPTIMA_GAP:  # within 0.1 of the group's best
            groups.append([a])
        else:
            groups[-1].append(a)
    lost = f"; {failed} failed" if failed else ""
    if len(groups) == 1:
        return [Finding("optima", "note", f"all {len(ok)} starts reached the same fit{lost}.")]
    parts = [f"-2LL {g[0]:.4f} ({len(g)} start{'s' * (len(g) != 1)})" for g in groups]
    from .results import CHI2_95

    what = (
        f"the next fit is within {CHI2_95:.2f} of the best, so the data hardly prefer one: the "
        "standard errors describe the best fit only, while a profile (result.profile(name)) "
        "gives an interval that covers the values of both fits. "
        if groups[1][0] - groups[0][0] < CHI2_95
        else ""
    )
    return [Finding(
        "several optima", "warning",
        f"the starts ended at {len(groups)} different fits: {', '.join(parts)}{lost}; the "
        "best is reported.",
        f"{what}if few starts reached the best, run more starts (options starts=); compare "
        "the fits in result.starts.",
        {"optima": [float(g[0]) for g in groups], "starts": [len(g) for g in groups]},
    )]  # fmt: skip


def _replicates(result) -> list[Finding]:
    """method saem: did the replicates reach the same fit, and do those that did agree (within
    the standard errors)? Is the importance-sampling -2LL precise (each unit's effective
    sample size)? A replicate whose -2LL is more than CHI2_95 above the best has not reached
    it: SAEM converges slowly from some starts (seen on warfarin with combined1, along the
    split of the error between its two parts; FOCE-I from there goes straight to the best).
    Running longer seldom helps such a replicate; the replicates that reached the best check
    it."""
    from .results import CHI2_95

    out = []
    tab = result.starts
    names = list(result.names)
    se = np.asarray(getattr(result, "se", np.full(len(names), np.nan)), float)
    vals = tab[names].to_numpy(float)
    if len(tab) > 1:
        v = tab["-2LL"].to_numpy(float)
        best = int(np.nanargmin(v))
        at = np.isfinite(v) & (v - v[best] <= CHI2_95)
        d = float(np.nanmax(v[at]) - v[best])
        spread = vals[at].max(0) - vals[at].min(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = spread / np.where(se > 0, se, np.nan)
            apart = np.abs(vals - vals[best]) / np.where(se > 0, se, np.nan)
            rel = spread / np.abs(vals[best])  # the fallback when there is no SE
        checked = np.isfinite(ratio)  # a quantity whose agreement can be measured in SEs
        ev = {
            "-2LL": [float(a) for a in v],
            "reached the best": [bool(a) for a in at],
            "spread / SE": {n: float(r) for n, r in zip(names, ratio, strict=True)},
        }
        if not checked.all():
            ev["no standard error"] = [n for n, c in zip(names, checked, strict=True) if not c]
        behind = [i for i in range(len(v)) if not at[i]]
        if behind:
            col = next((c for c in ("replicate", "start") if c in tab), None)  # SAEM: replicate
            label = [int(x) for x in tab[col]] if col else list(range(1, len(v) + 1))
            reps = ", ".join(f"{label[i]} (+{v[i] - v[best]:.2f})" for i in behind)
            far = np.nanmax(apart[behind], axis=0)
            most = [(names[k], float(far[k])) for k in np.argsort(-np.nan_to_num(far))[:3]
                    if np.isfinite(far[k]) and far[k] > 1]  # fmt: skip
            how = (", most in " + ", ".join(f"{n} ({r:.1f} SE)" for n, r in most)) if most else ""
            n_at = int(at.sum())
            s, its = ("s", "their") if len(behind) > 1 else ("", "its")
            out.append(Finding(
                "replicates", "warning" if n_at < 2 else "note",
                f"{n_at} of {len(tab)} replicates reached the best fit; replicate{s} {reps} "
                f"ended above it, -2LL more than {CHI2_95:.2f} higher{how}: SAEM had not "
                f"reached the best from {its} start{s} (or found another optimum). The best is "
                "reported.",
                ("one replicate alone reached the best: run more replicates (method saem "
                 "replicates=6) to check it, or method laplace from these estimates to check "
                 "that it is a minimum." if n_at < 2 else ""),
                ev))  # fmt: skip
        bad = [(names[k], float(ratio[k])) for k in np.argsort(-np.nan_to_num(ratio))
               if np.isfinite(ratio[k]) and ratio[k] > 1]  # fmt: skip
        widest = ", ".join(
            f"{names[k]} ({rel[k] * 100:.0f} %)"
            for k in np.argsort(-np.nan_to_num(rel))[:3]
            if np.isfinite(rel[k]) and rel[k] > 0
        )
        missing = int((~checked).sum())
        if at.sum() < 2:
            pass
        elif not checked.any():
            # Every SE is missing, so spread/SE is NaN for every quantity: the agreement
            # cannot be measured at all. Saying the replicates "agree within the standard
            # errors" here would be a reassurance about a comparison that never happened.
            out.append(Finding(
                "replicates", "warning",
                f"the {int(at.sum())} replicates that reached the best fit cannot be compared: "
                f"no quantity has a standard error, so there is nothing to measure their "
                f"agreement against. Their -2LL differ by up to {d:.2f}, and the widest spread "
                f"in the estimates themselves is "
                f"{widest if widest else 'zero (the replicates are identical)'}. The one with "
                "the lowest -2LL is reported.",
                "the standard errors are missing because the information matrix was not "
                "positive definite at the estimates — see the finding about it. Compare the "
                "replicates by hand in result.starts, and refit with method laplace from these "
                "estimates to find out which quantities the curvature cannot resolve.",
                ev))  # fmt: skip
        elif bad:
            which = ", ".join(f"{n} ({r:.1f} SE)" for n, r in bad[:4])
            out.append(Finding(
                "replicates", "warning",
                f"the {int(at.sum())} replicates that reached the best fit disagree by more "
                f"than a standard error: {which}; their -2LL differ by up to {d:.2f}. The one "
                "with the lowest -2LL is reported."
                + (f" A further {missing} quantit{'y has' if missing == 1 else 'ies have'} no "
                   f"standard error, so {'it is' if missing == 1 else 'they are'} not checked: "
                   f"{', '.join(ev['no standard error'])}." if missing else ""),
                "run longer (method saem explore=600 smooth=400) or more replicates; a "
                "quantity that stays apart may not be determined by the data (result.profile "
                "is not available after saem: refit with method laplace and profile it).",
                ev))  # fmt: skip
        else:
            uncovered = ", ".join(ev["no standard error"]) if missing else ""
            some = (f" {missing} of {len(names)} quantities have no standard error and are "
                    f"not covered by that: {uncovered}." if missing else "")  # fmt: skip
            out.append(Finding(
                "replicates", "note" if not missing else "warning",
                f"the {int(at.sum())} replicates that reached the best fit agree within the "
                f"standard errors; -2LL within {d:.2f}.{some}",
                ("compare those in result.starts; a quantity with no standard error is at a "
                 "bound or not resolved by the curvature." if missing else ""),
                ev))  # fmt: skip
    ess = np.asarray(getattr(result, "ess_units", []), float)
    if ess.size and np.nanmin(ess) < LOW_ESS:
        low = int(np.sum(ess < LOW_ESS))
        out.append(Finding(
            "importance sampling", "warning",
            f"the -2LL by importance sampling is uncertain for {low} unit(s) (effective sample "
            f"size below {LOW_ESS}, lowest {np.nanmin(ess):.0f}); its SE "
            f"{result.m2ll_se:.2f} may understate the error.",
            "more draws (method saem samples=4000); compare models by differences larger "
            "than a few SE.", {"ESS": [float(e) for e in ess]}))  # fmt: skip
    return out


def _exact(result) -> list[Finding]:
    """FOCE-I against the exact -2LL by importance sampling, when there is one."""
    if result.method == "saem":
        exact, se, foce = result.m2ll, result.m2ll_se, result.foce_m2ll
    elif getattr(result, "exact", None) is not None:
        exact, se, _ = result.exact
        foce = result.m2ll
    else:
        return []
    gap = foce - exact
    ev = {"FOCE-I": float(foce), "importance sampling": float(exact), "SE": float(se)}
    text = (f"FOCE-I's -2LL at these estimates is {foce:.2f}, the exact one (importance "
            f"sampling) {exact:.2f} \u00b1 {se:.2f}")  # fmt: skip
    if abs(gap) > 3 * se + 1:
        return [Finding("FOCE-I approximation", "note",
                        f"{text}: FOCE-I is off by {gap:+.2f} here.",
                        "compare models by the exact -2LL (both fitted the same way), not by "
                        "FOCE-I's against an exact one.", ev)]  # fmt: skip
    return [Finding("FOCE-I approximation", "note", f"{text}: they agree.", evidence=ev)]


def _bounds(result) -> list[Finding]:
    from .optimize import near_bound_text

    return [Finding("at a bound", "warning", t) for t in near_bound_text(result)]


def _spreads(result) -> list[Finding]:
    from .distributions import SPREADS, level_of

    out = []
    for vname, _ in getattr(getattr(result, "objective", None), "varying", ()) or ():
        for key in SPREADS:
            name = f"{vname}.{key}"
            for full, v in result.estimates.items():  # between occasions, or groups
                level = level_of(full[len(vname) + 1 :]) if full.startswith(f"{name}_") else None
                if level is None or not v < (SPREAD_ZERO**2 if key == "var" else SPREAD_ZERO):
                    continue
                where = "occasions" if level == "occasion" else f"the groups of {level}"
                same = ("on every occasion of a unit" if level == "occasion"
                        else f"in every group of {level}")  # fmt: skip
                out.append(Finding(
                    "spread near 0", "warning",
                    f"{full} is {v:.3g}: {vname} hardly varies between {where}; its interval "
                    "is unreliable this close to 0 (a boundary).",
                    f"consider leaving out {key}_{level} ({vname} the same {same}).",
                ))  # fmt: skip
            if name not in result.estimates:
                continue
            v = result.estimates[name]
            limit = SPREAD_ZERO**2 if key == "var" else SPREAD_ZERO
            if v < limit:
                out.append(Finding(
                    "spread near 0", "warning",
                    f"{name} is {v:.3g}: {vname} hardly varies between units; its interval "
                    "is unreliable this close to 0 (a boundary).",
                    f"consider a spread of 0 ({key}=0: {vname} the same in every unit).",
                ))  # fmt: skip
    return out


def _shapes(result) -> list[Finding]:
    """A shape estimated with a distribution between units (a Box-Cox power, a Student-t's
    degrees of freedom): whether the data determine it (its 95 % interval against the
    simpler family it contains: power 0, the lognormal; many degrees of freedom, the normal
    or lognormal) and, after method laplace, -2LL with the shape at that simpler value and
    the other estimates held: at most what estimating the shape gained (below the fit's
    -2LL: the fit stopped short)."""
    from .distributions import SHAPES

    obj = getattr(result, "objective", None)
    varying = getattr(obj, "varying", ()) or ()
    names = list(getattr(result, "names", ()))
    if not varying or not names:
        return []
    try:
        table = result.table().set_index("quantity")
    except Exception:  # no table (a failed fit)
        return []
    out = []
    for vname, dist in varying:
        key = SHAPES.get(dist.name)
        name = f"{vname}.{key}"
        if key is None or name not in names or name not in table.index:
            continue
        v = result.estimates[name]
        lo, hi = float(table.at[name, "CI 2.5 %"]), float(table.at[name, "CI 97.5 %"])
        simple = 0.0 if key == "power" else DF_ABOUT_NORMAL
        family = "the lognormal" if dist.name != "student" else "the normal"
        undetermined = (
            (lo <= 0.0 <= hi) if key == "power" else (not math.isfinite(hi) or hi > DF_NORMAL)
        )
        if undetermined:
            what = "covers 0" if key == "power" else f"reaches past {DF_NORMAL:g}"
            out.append(Finding(
                "shape not determined", "note",
                f"{name} is {v:.3g} (95 % interval {lo:.3g} to {hi:.3g}), which {what}: the "
                f"data do not tell {vname}'s distribution from {family}.",
                f"{family} is the simpler model ({key}=fix({simple:g}), or the family "
                "itself).",
            ))  # fmt: skip
        gained = _shape_gain(result, names.index(name), simple)
        if gained is None:
            continue
        ev = {"-2LL": float(result.m2ll), f"-2LL at {key} {simple:g}": gained + result.m2ll}
        if gained < -SHAPE_SHORT:
            out.append(Finding(
                "shape: stopped short", "warning",
                f"-2LL with {name} at {simple:g} (the other estimates held) is "
                f"{-gained:.3g} below the fit's: the fit stopped short of the simpler model.",
                f"refit with {key}=fix({simple:g}), and compare.", ev,
            ))  # fmt: skip
        else:
            out.append(Finding(
                "shape", "note",
                f"-2LL with {name} at {simple:g} ({family}; the other estimates held) is "
                f"{gained:.3g} above the fit's: estimating {key} gains at most that much.",
                evidence=ev,
            ))  # fmt: skip
    return out


def _shape_gain(result, i: int, simple: float) -> float | None:
    """-2LL with estimate ``i`` at ``simple`` (the others held) minus the fit's, after method
    laplace (its one compiled function, from the fit's modes); None otherwise."""
    from .laplace import Laplace
    from .optimize import to_u

    obj = result.objective
    if not isinstance(obj, Laplace) or getattr(result, "modes", None) is None:
        return None
    x = np.array(result.x, dtype=float)
    x[i] = simple
    try:
        v = float(obj.evaluate(jnp.asarray(to_u(x, result.scales)), result.modes,
                               gradient=False)[0])  # fmt: skip
    except Exception:  # a failed run: no comparison
        return None
    return v - float(result.m2ll) if math.isfinite(v) else None


def _occasions(result) -> list[Finding]:
    obj = getattr(result, "objective", None)
    cond = getattr(obj, "_cond", obj)
    iov = getattr(cond, "iov", ())
    if not iov:
        return []
    several = sum(len(u.occasions) > 1 for u in cond._units)
    if several >= FEW_OCCASIONS:
        return []
    return [Finding(
        "few occasions", "warning",
        f"{', '.join(iov)} {'varies' if len(iov) == 1 else 'vary'} between occasions, but "
        f"only {several} of {len(cond._units)} units have two occasions or more: the data "
        "hardly tell the spread between occasions from the spread between units and the "
        "residual error.",
        "check the occasion column, or leave out the spread between occasions.",
    )]  # fmt: skip


def _few_groups(result) -> list[Finding]:
    """A level whose spread rests on few groups (fewer than FEW_GROUPS)."""
    obj = getattr(result, "objective", None)
    cond = getattr(obj, "_cond", obj)
    gr = getattr(cond, "groups", None)
    if gr is None:
        return []
    out = []
    for j, (col, count) in enumerate(zip(gr.names, gr.counts, strict=True)):
        if count >= FEW_GROUPS:
            continue
        names = [f"{cond.varying[k][0]}.{key}" for _, k, jj, key, kind, _ in cond.group_spec
                 if jj == j and kind == "x"]  # fmt: skip
        if not names:
            continue
        out.append(Finding(
            "few groups", "warning",
            f"{', '.join(names)}: the spread between the groups of {col} rests on "
            f"{count} group{'s' if count != 1 else ''}; with fewer than {FEW_GROUPS} the data "
            "say little about it, and its estimate and interval are unreliable.",
            f"a written prior on it (prior {names[0]} ~ lognormal(median=..., sdlog=...)), or "
            "fix it at a value you can defend and say so.",
        ))  # fmt: skip
    return out


def _may_be_negative(s: tuple) -> bool:
    """Whether a quantity on the estimation scale ``s`` can take a value below 0."""
    return s[0] in ("as is", "below") or (s[0] in ("logit", "above") and s[1] < 0)


def _prior_below_zero(dist) -> float:
    """The weight a written prior puts below 0 (0 for a family on positive values)."""
    from scipy.stats import norm

    a = {k: (v.value if hasattr(v, "value") else v) for k, v in dist.args}
    if not all(isinstance(v, int | float) for v in a.values()):
        return 0.0
    if dist.name == "normal":
        sd = (
            a["sd"]
            if "sd" in a
            else math.sqrt(a["var"])
            if "var" in a
            else a["cv"] * abs(a["mean"])
        )
        return float(norm.cdf(-a["mean"] / sd)) if sd > 0 else float(a["mean"] < 0)
    if dist.name == "uniform":
        lo, hi = a["lower"], a["upper"]
        return min(1.0, max(0.0, -lo / (hi - lo))) if hi > lo else 0.0
    return 0.0


def _scales(result) -> list[Finding]:
    """A quantity held above 0 by its scale (log, from a positive start) although its prior
    allows negative values, or although quantities sharing its prior (or its table, k[S] and
    k[R]) may be negative: the sign of the start chose the scale, a common slip."""
    names, sc = list(result.names), getattr(result, "scales", None)
    if sc is None:
        return []
    neg = {n: _may_be_negative(s) for n, s in zip(names, sc, strict=True)}
    # on the log scale by its start alone: no bounds, no family that sets the scale
    by_start = {
        n
        for n, s, k in zip(names, sc, result.problem._kinds(names), strict=True)
        if s[0] == "log" and k is None
    }
    priors = {p.name: p.dist for p in result.problem._priors if p.name in neg}
    groups: dict[str, list[str]] = {}
    for n, d in priors.items():
        groups.setdefault(f"prior {d}", []).append(n)
    for n in names:
        if "[" in n and "." not in n:
            groups.setdefault(f"table {n.split('[')[0]}", []).append(n)
    out = []
    for key, members in groups.items():
        held = [n for n in members if n in by_start]
        free = [n for n in members if neg[n]]
        if not held:
            continue
        what = key.split(" ", 1)[1]
        weight = _prior_below_zero(priors[members[0]]) if key.startswith("prior") else 0.0
        if free:
            why = (
                f"while {_and_names(free)}, with the same prior {what}, "
                if key.startswith("prior")
                else f"while {_and_names(free)} of the same table {what}, "
            ) + f"{'is' if len(free) == 1 else 'are'} estimated as is"
        elif weight > 0.05:
            its = "its" if len(held) == 1 else "their"
            why = f"but {its} prior {what} puts {weight:.0%} of its weight below 0"
        else:
            continue
        out.append(Finding(
            "scales", "note",
            f"{_and_names(held)} {'is' if len(held) == 1 else 'are'} estimated on the log "
            f"scale (a positive start and no bounds), so {'it' if len(held) == 1 else 'they'} "
            f"cannot become negative, {why}.",
            f"if {'it' if len(held) == 1 else 'they'} may be negative, give bounds spanning "
            f"zero (estimate {held[0]} = <start> in (-1, 1)) or a start of 0.",
            {"held above 0": held, "may be negative": free},
        ))  # fmt: skip
    return out


def _shrinkage(result) -> list[Finding]:
    sh = getattr(result, "shrinkage", {}) or {}
    high = {k: v for k, v in sh.items() if v > SHRINKAGE}
    if not high:
        return []
    items = ", ".join(f"{k} {100 * v:.0f} %" for k, v in high.items())
    return [Finding(
        "shrinkage", "warning",
        f"shrinkage above {100 * SHRINKAGE:.0f} %: {items}. The units' own values of "
        f"{'these' if len(high) > 1 else 'it'} are pulled towards the typical value, so plots "
        "of them (and of their relation to covariates) are unreliable.",
        "judge the model by the VPC, not by the units' values.",
    )]  # fmt: skip


def _centring(result) -> list[Finding]:
    """After NUTS: which varying parameters would likely sample better the other way, by
    their shrinkage at the fast fit. Well-determined units (low shrinkage) tie the normal
    scores to the population values, which NUTS crosses in many small steps; units the data
    say little about (high shrinkage) make a funnel for the centred values."""
    from .nuts import _NORMAL_SCALE

    start = getattr(result, "start", None)
    sh = getattr(start, "shrinkage", {}) or {}
    cond = getattr(result.objective, "_cond", result.objective)
    varying = dict(getattr(cond, "varying", ()))
    if not sh or not varying:
        return []
    centred = getattr(getattr(result, "posterior", None), "centred", []) or []
    names = [n for n, _ in cond.varying]
    is_centred = {names[k] for k in centred}
    out = []
    low = [n for n in names if n not in is_centred and sh.get(n, 1.0) < CENTRED_SHRINKAGE
           and varying[n].name in _NORMAL_SCALE]  # fmt: skip
    for c in result.problem._correlations:  # a correlation block goes together
        if set(c.names) & set(low) and not all(sh.get(a, 1.0) < CENTRED_SHRINKAGE
                                               and varying[a].name in _NORMAL_SCALE
                                               for a in c.names):  # fmt: skip
            low = [n for n in low if n not in c.names]
    if low:
        items = ", ".join(f"{n} {100 * sh[n]:.0f} %" for n in low)
        suggest = ",".join(sorted(is_centred | set(low), key=names.index))
        out.append(Finding(
            "centring", "note",
            f"shrinkage below {100 * CENTRED_SHRINKAGE:.0f} % at the fast fit: {items}. The "
            "data determine each unit's value well, so NUTS may need fewer steps per draw "
            "sampling the values themselves than their normal scores.",
            f"method nuts centred={suggest}",
            {"shrinkage": {n: sh[n] for n in low}},
        ))  # fmt: skip
    high = [n for n in names if n in is_centred and sh.get(n, 0.0) > SHRINKAGE]
    if high:
        items = ", ".join(f"{n} {100 * sh[n]:.0f} %" for n in high)
        out.append(Finding(
            "centring", "note",
            f"sampled centred with shrinkage above {100 * SHRINKAGE:.0f} % at the fast fit: "
            f"{items}. The data say little about each unit's value, which makes a funnel for "
            "the centred values (divergences, a low ESS of the spread).",
            "leave " + ", ".join(high) + " out of centred= (sampled from normal scores).",
            {"shrinkage": {n: sh[n] for n in high}},
        ))  # fmt: skip
    return out


def failed_text(result) -> str:
    """The line "failed runs during the fit: n of m (p %); causes ...", as the passport has it."""
    n = int(getattr(result, "failed_runs", 0) or 0)
    m = int(getattr(result, "evaluations", 0) or 0)
    text = f"failed runs during the fit: {n}"
    if m:
        text += f" of {m} ({100 * n / m:.3g} %)"
    causes = getattr(result, "failure_causes", {}) or {}
    if causes:
        seen = sum(causes.values())
        of = f" (the first {seen})" if seen < n else ""
        text += f"; causes{of}: " + "; ".join(f"{k} ({v})" for k, v in causes.items())
    return text


def _failed(result) -> list[Finding]:
    n = int(getattr(result, "failed_runs", 0) or 0)
    if not n:
        return []
    m = int(getattr(result, "evaluations", 0) or 0)
    near = getattr(result, "failures_near", None)  # None: a result saved before it was kept
    seen = sum((getattr(result, "failure_causes", {}) or {}).values())
    if m and n > FAILED_SHARE * m and near != 0:
        where = ""
        if near is not None and seen:
            where = f" ({near} of the {seen} checked near the estimates)"
        return [Finding(
            "failed runs", "warning",
            f"{failed_text(result)}{where}: more than {100 * FAILED_SHARE:.0f} % of the fit's "
            "runs failed, so the fit spent much of its work outside the region where the "
            "model runs, and may have stopped at the edge of it.",
            "check the start values and bounds; obj.status(x) at the estimates says why a run "
            "fails; a tighter rtol or bounds that keep the parameters where the model runs "
            "may help.",
        )]  # fmt: skip
    far = ""
    if near == 0 and seen:
        far = (
            f"; {'all ' if seen > 1 else ''}{seen} checked {'were' if seen > 1 else 'was'} "
            "far from the estimates (a factor over 100 away in some quantity)"
        )
    return [Finding("failed runs", "note", f"{failed_text(result)}{far}; the fit went "
                    "around them (refused steps).")]  # fmt: skip


def _jumps(result) -> list[Finding]:
    model = result.problem.model
    ir = model.to_ir()
    out = []
    safe = (
        "gradient methods (all three) are safe only if it does not switch near the "
        "estimate: check a profile of the quantities involved (result.profile)."
    )
    for e in ir.extinctions:
        out.append(Finding(
            "jumps in the model", "warning",
            f"extinction group {e.name} (threshold {e.threshold:g}): where a population "
            "crosses it, the run changes abruptly and -2LL jumps.", safe,
        ))  # fmt: skip
    for lag in ir.lags:
        out.append(Finding(
            "jumps in the model", "warning",
            f"lag time {lag.value} on the doses into {lag.target}: -2LL jumps where a dose's "
            "time plus the lag passes a measurement time.", safe,
        ))  # fmt: skip
    report = model.validate(raise_on_error=False)
    for issue in report.issues:
        text = issue.message
        if "jumps" in text or "switches cell by cell" in text:
            out.append(Finding("jumps in the model", "warning", f"{issue.where}: {text}", safe))
    return out


# ----------------------------------------------------------------------------- tolerance
def _tighter(cond, problem):
    """The tolerances of the checks (the problem's / ``TIGHTEN``; atol only when set) and
    that rtol. The compiled functions take the tolerances as an input
    (``Objective._tolerant``), so the checks rerun them without a new compile."""
    return cond.tighter(TIGHTEN), float(problem._options.get("rtol") or 1e-6) / TIGHTEN


def _tolerance(result) -> list[Finding]:
    from .laplace import Laplace
    from .optimize import to_u, to_x

    obj = result.objective
    cond = getattr(obj, "_cond", obj)
    tight, rtol2 = _tighter(cond, result.problem)
    rtol = float(result.problem._options.get("rtol") or 1e-6)
    sc = result.scales
    x = jnp.asarray(result.x)
    u = jnp.asarray(to_u(np.asarray(result.x), sc))
    if isinstance(obj, Laplace):  # its one compiled function, at the tighter tolerances
        v1, Z1, g1, _ = obj.evaluate(u, result.modes)
        v2, _, g2, _ = obj.evaluate(u, Z1, tol=tight)
        dg = g2 - g1
    elif getattr(result, "value_and_gradient", None) is not None:  # the fit's own function
        vg = result.value_and_gradient
        (v1, g1), (v2, g2) = vg(np.asarray(u)), vg(np.asarray(u), tight)
        dg = g2 - g1
    else:
        v1, v2 = float(obj._jit(x)), float(obj._jit(x, tight))
        grad = jax.jit(cond._tolerant(jax.grad(lambda w: obj._minus2ll(to_x(w, sc)))))
        dg = np.asarray(grad(u, tol=tight)) - np.asarray(grad(u, tol=cond._tol0))
    d = abs(v2 - v1)
    H = np.asarray(getattr(result, "hessian_u", np.nan), float)
    C = np.asarray(getattr(result, "cov_u", np.nan), float)
    shift = math.nan
    if H.ndim == 2 and np.all(np.isfinite(H)) and np.all(np.isfinite(C)):
        step = -np.linalg.lstsq(H, dg, rcond=None)[0]
        shift = float(np.max(np.abs(step) / np.sqrt(np.diag(C))))
    ev = {"rtol": rtol, "tighter rtol": rtol2, "change of -2LL": d, "shift in SE": shift}
    moved = (
        f"the estimates by {_se(shift)}"
        if np.isfinite(shift)
        else "the estimates: not computed (no standard errors)"
    )
    text = f"at rtol {rtol2:g} the -2LL changes by {d:.2g} and {moved}"
    if d > TOL_M2LL or (np.isfinite(shift) and shift > TOL_SHIFT):
        return [
            Finding(
                "tolerance check",
                "problem",
                text + f": rtol {rtol:g} is too loose.",
                f"fit again with a tighter rtol (options rtol={rtol / 100:g}).",
                ev,
            )
        ]
    return [Finding("tolerance check", "note", text + f"; rtol {rtol:g} is enough.",
                    evidence=ev)]  # fmt: skip


def _se(shift: float) -> str:
    return "less than 0.001 SE" if shift < 1e-3 else f"{shift:.2g} SE"


def _gradients(result) -> list[Finding]:
    from .laplace import Laplace
    from .optimize import to_u, to_x

    obj, sc = result.objective, result.scales
    if isinstance(obj, Laplace):
        return _gradients_laplace(result)
    tight, rtol2 = _tighter(obj, result.problem)
    u0 = np.asarray(to_u(np.asarray(result.x), sc))
    C = np.asarray(getattr(result, "cov_u", np.nan), float)
    try:
        L = np.linalg.cholesky(C)
    except np.linalg.LinAlgError:  # no standard errors: a small spread on every scale
        L = 0.1 * np.eye(len(u0))
    rng = np.random.default_rng(int(result.problem._options.get("seed", 0)))

    vg = getattr(result, "value_and_gradient", None)
    if vg is not None:  # the fit's one compiled function, at either tolerance (with the
        # written priors' terms, which are exact: they change neither side of the comparison)
        f1_jit = lambda w: vg(np.asarray(w))[0]  # noqa: E731
        f2 = lambda w: vg(np.asarray(w), tight)[0]  # noqa: E731
        slope = lambda w, d: float(vg(np.asarray(w))[1] @ d)  # noqa: E731
    else:
        f1 = lambda w: obj._minus2ll(to_x(w, sc))  # noqa: E731
        # the fit's own compiled -2LL, at either tolerance: no new compile
        f1_jit = lambda w: obj._jit(to_x(w, sc))  # noqa: E731
        f2 = lambda w: obj._jit(to_x(w, sc), tight)  # noqa: E731
        slope = lambda w, d: float(jax.jvp(f1, (w,), (jnp.asarray(d),))[1])  # noqa: E731
    rel = []
    for u in _plausible(f1_jit, u0, L, float(f1_jit(jnp.asarray(u0))), rng):
        d = rng.normal(size=len(u0))
        d /= np.linalg.norm(d)
        exact = slope(u, d)
        h = GRAD_STEP
        fd = (float(f2(u + h * d)) - float(f2(u - h * d))) / (2 * h)
        rel.append(abs(fd - exact) / max(abs(fd), abs(exact), 1e-2))
    return [_gradient_finding(rel, rtol2, result.problem)]


def _gradients_laplace(result) -> list[Finding]:
    """The Laplace gradient (implicit function theorem) against central differences of -2LL
    at the tighter tolerances, each with the modes found again from the best fit's. Also
    where the fit's gradient is itself made of differences (``obj._quadratic`` False: the
    native backend gives no second derivatives): those are at the fit's rtol with the modes
    held, so the check finds their noise and any error in how the modes move."""
    from .optimize import to_u

    obj = result.objective
    tight, rtol2 = _tighter(obj._cond, result.problem)
    Z = np.asarray(result.modes)
    u0 = np.asarray(to_u(np.asarray(result.x), result.scales))
    C = np.asarray(getattr(result, "cov_u", np.nan), float)
    try:
        L = np.linalg.cholesky(C)
    except np.linalg.LinAlgError:
        L = 0.1 * np.eye(len(u0))
    rng = np.random.default_rng(int(result.problem._options.get("seed", 0)))
    f1 = lambda w: obj.evaluate(w, Z, gradient=False)[0]  # noqa: E731
    f2 = lambda w: obj.evaluate(w, Z, gradient=False, tol=tight)[0]  # noqa: E731
    rel = []
    for u in _plausible(f1, u0, L, f1(u0), rng):
        u = np.asarray(u)
        d = rng.normal(size=len(u0))
        d /= np.linalg.norm(d)
        exact = float(obj.evaluate(u, Z)[2] @ d)
        h = GRAD_STEP
        fd = (f2(u + h * d) - f2(u - h * d)) / (2 * h)
        rel.append(abs(fd - exact) / max(abs(fd), abs(exact), 1e-2))
    what = None if obj._quadratic else "the fit's gradients (differences at fixed modes)"
    return [_gradient_finding(rel, rtol2, result.problem, "laplace", what)]


def _plausible(f, u0, L, best, rng):
    """``GRAD_DIRECTIONS`` points drawn from the estimates' normal approximation (with their
    correlations) where -2LL is within the 99 % chi-square bound of the best: the region the
    data allow, and the only one NUTS visits. Far outside it the model can be extreme and
    differences noisy (an infection-age model: -2LL 10^4 against -30 at the best). Draws
    outside are redrawn, then drawn closer."""
    from scipy.stats import chi2

    bound = float(chi2.ppf(0.99, len(u0)))
    out, scale = [], 1.0
    for k in range(10 * GRAD_DIRECTIONS):
        if k and k % GRAD_DIRECTIONS == 0 and len(out) < k // GRAD_DIRECTIONS:
            scale /= 2  # few draws inside: draw closer
        u = jnp.asarray(u0 + scale * (L @ rng.normal(size=len(u0))))
        if float(f(u)) - best <= bound:
            out.append(u)
            if len(out) == GRAD_DIRECTIONS:
                break
    return out or [jnp.asarray(u0)]


def _gradient_finding(rel, rtol2, problem, method=None, what=None) -> Finding:
    worst = float(np.max(rel))
    ev = {"relative differences": [float(r) for r in rel], "rtol of the differences": rtol2}
    text = (
        f"{what or 'exact gradients'} agree with differences (at rtol {rtol2:g}) to "
        f"{100 * worst:.2g} %"
        f" ({len(rel)} directions)"
    )
    if worst > GRAD_REL:
        rtol = float(problem._options.get("rtol") or 1e-6)
        if method == "laplace":
            return Finding("gradient check", "warning",
                           text + ": the fit may have stopped short of the minimum.",
                           f"a tighter rtol (options rtol={rtol / 10:g}); if the difference "
                           "stays, report it: the gradient is wrong.", ev)  # fmt: skip
        return Finding("gradient check", "warning",
                       text + ": not consistent enough for NUTS, which needs exact gradients.",
                       f"a tighter rtol (options rtol={rtol / 10:g}).", ev)  # fmt: skip
    return Finding("gradient check", "note", text + ".", evidence=ev)


# ----------------------------------------------------------------------------- NUTS
def _some_draws(result, n):
    flat = result.flat_draws.reshape(-1, result.flat_draws.shape[-1])
    if not len(flat):
        return flat
    return flat[np.unique(np.linspace(0, len(flat) - 1, min(n, len(flat))).astype(int))]


def _tolerance_nuts(result) -> list[Finding]:
    post = result.posterior
    tight, rtol2 = _tighter(post.cond, result.problem)
    rtol = float(result.problem._options.get("rtol") or 1e-6)
    pts = _some_draws(result, NUTS_POINTS)
    if not len(pts):
        return []
    at = post.cond._tolerant(post.potential)
    U = jax.jit(jax.vmap(lambda f, tol: at(f, tol=tol), in_axes=(0, None)))
    U1 = np.asarray(U(jnp.asarray(pts), post.cond._tol0))
    U2 = np.asarray(U(jnp.asarray(pts), tight))
    d = float(np.max(np.abs(2.0 * (U2 - U1))))  # as -2 log posterior
    ev = {"rtol": rtol, "tighter rtol": rtol2, "largest change of -2 log posterior": d}
    text = f"at rtol {rtol2:g}, -2 log posterior changes by at most {d:.2g} over {len(pts)} draws"
    if d > TOL_M2LL:
        return [Finding("tolerance check", "problem", text + f": rtol {rtol:g} is too loose.",
                        f"sample again with a tighter rtol (options rtol={rtol / 100:g}).",
                        ev)]  # fmt: skip
    return [Finding("tolerance check", "note", text + f"; rtol {rtol:g} is enough.",
                    evidence=ev)]  # fmt: skip


def _gradients_nuts(result) -> list[Finding]:
    post = result.posterior
    tight, rtol2 = _tighter(post.cond, result.problem)
    pts = _some_draws(result, GRAD_DIRECTIONS)
    if not len(pts):
        return []
    U1 = post.potential
    at = jax.jit(post.cond._tolerant(post.potential))
    U2 = lambda f: at(f, tol=tight)  # noqa: E731
    rng = np.random.default_rng(int(result.problem._options.get("seed", 0)))
    rel = []
    for f in pts:
        d = rng.normal(size=f.size)
        d /= np.linalg.norm(d)
        _, exact = jax.jvp(U1, (jnp.asarray(f),), (jnp.asarray(d),))
        h = GRAD_STEP
        fd = (float(U2(jnp.asarray(f + h * d))) - float(U2(jnp.asarray(f - h * d)))) / (2 * h)
        rel.append(abs(fd - float(exact)) / max(abs(fd), abs(float(exact)), 1e-2))
    return [_gradient_finding(rel, rtol2, result.problem)]


def _particles(result) -> list[Finding]:
    """After ``method smc``: whether the replicates agreed on the evidence, whether the cloud
    survived the ladder, and the modes the particles found."""
    out = []
    for w in result.warnings():
        if w.startswith("the particles found"):
            severity = "problem"  # more than one mode: a median over them describes none
        elif w.startswith("one replicate"):
            severity = "note"
        else:
            severity = "warning"
        out.append(Finding("particles", severity, w))
    ev = {"log evidence": result.log_evidence, "modes": len(result.clusters),
          "replicates": len(result.evidence_per_replicate)}  # fmt: skip
    if not out:
        se = result.log_evidence_se
        spread = "" if np.isnan(se) else f" +/- {se:.3f} between replicates"
        out.append(Finding("particles", "note",
                           f"the replicates agreed: log evidence {result.log_evidence:.3f}"
                           f"{spread}, one mode. The evidence compares this model with "
                           "another fitted to the same data, not with nothing.",
                           evidence=ev))  # fmt: skip
    else:
        out[0].evidence = out[0].evidence or ev
    return out


def _approximation(result) -> list[Finding]:
    """After ``method vi``: how good the fitted shape is (the Pareto k of the importance
    weights against the true posterior) and whether the starts found one mode."""
    from .vi import K_BAD

    out = []
    for w in result.warnings():
        severity = "problem" if "Pareto k" in w else "warning"
        out.append(Finding("approximation", severity, w, evidence={"Pareto k": result.pareto_k}))
    if not out:
        text = (f"Pareto k {result.pareto_k:.2f}, at most {K_BAD}: the fitted shape is close "
                "enough to the posterior for its intervals to be read, but it is still an "
                "approximation (method nuts is exact up to sampling error).")  # fmt: skip
        ev = {"Pareto k": result.pareto_k, "ELBO": result.elbo}
        out.append(Finding("approximation", "note", text, evidence=ev))
    return out


def _convergence(result) -> list[Finding]:
    out = []
    for w in result.warnings():
        severity = "problem" if "divergent" in w or "R-hat" in w else "warning"
        out.append(Finding("convergence", severity, w))
    if not out:
        out.append(Finding("convergence", "note", "R-hat, effective sample sizes, divergences, "
                           "BFMI and tree depth: all within their limits."))  # fmt: skip
    return out


def _u_of(v: np.ndarray, s: tuple) -> np.ndarray:
    """Values on the estimation scale ``s`` (NumPy, many at once)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        if s[0] == "logit":
            p = (v - s[1]) / (s[2] - s[1])
            return np.log(p / (1 - p))
        if s[0] == "above":
            return np.log(v - s[1])
        if s[0] == "below":
            return np.log(s[1] - v)
        if s[0] == "log":
            return np.log(v)
    return np.asarray(v, float)


def _contraction(result) -> list[Finding]:
    rng = np.random.default_rng(0)
    names, sc = list(result.names), result.scales
    wide = []
    ev = {}
    for p in result.priors:
        if p.name not in names:
            continue
        i = names.index(p.name)
        prior_u = _u_of(p.draw(rng, 4000), sc[i])
        prior_u = prior_u[np.isfinite(prior_u)]
        post_u = _u_of(result.draws[p.name].to_numpy(), sc[i])
        if len(prior_u) < 2 or len(post_u) < 2:
            continue
        ratio = float(np.std(post_u, ddof=1) / np.std(prior_u, ddof=1))
        ev[p.name] = ratio
        if ratio > CONTRACTION:
            wide.append(f"{p.name} (posterior SD {100 * ratio:.0f} % of the prior's; prior "
                        f"{p})")  # fmt: skip
    if not wide:
        return [Finding("prior and data", "note", "the data narrowed every prior to less than "
                        f"{100 * CONTRACTION:.0f} % of its width.", evidence=ev)]  # fmt: skip
    return [Finding(
        "prior and data", "warning",
        "the data say little about " + _and(wide) + ": the prior decides it.",
        "write a prior you can defend (from earlier studies or the literature), or fix the "
        "quantity and say so.", ev,
    )]  # fmt: skip


def _weak_posterior(result) -> list[Finding]:
    names, sc = list(result.names), result.scales
    if not len(result.draws):
        return []
    U = np.column_stack(
        [_u_of(result.draws[n].to_numpy(), s) for n, s in zip(names, sc, strict=True)]
    )
    sd = U.std(axis=0, ddof=1)
    R = np.corrcoef(U, rowvar=False) if len(names) > 1 else np.ones((1, 1))
    t = result.table()
    weak = []
    for i, n in enumerate(names):
        row = t.iloc[i]
        rel = 100 * float(row["SD"]) / abs(float(row["median"]))
        what = _weakness(n, sc[i], float(row["CI 2.5 %"]), float(row["CI 97.5 %"]), sd[i], rel)
        if what is None:
            continue
        partners = [f"{names[j]} (correlation {R[i, j]:.2f})" for j in range(len(names))
                    if j != i and abs(R[i, j]) > PARTNER]  # fmt: skip
        if partners:
            what += ", which moves with " + " and ".join(partners)
        weak.append(what)
    if not weak:
        return []
    return [Finding("weakly determined", "warning", _and(weak) + ".",
                    "a written prior, or fix the quantity and say so; or measurements that "
                    "inform it.")]  # fmt: skip


def profile_findings(profiles) -> list[Finding]:
    """Findings from the profiles computed so far: a set in more than one piece (optima the
    data cannot tell apart), and a profile point better than the fit (an optimum it
    missed)."""
    out = []
    for name, prof in profiles.items():
        pieces = getattr(prof, "pieces", None) or []
        if len(pieces) > 1:
            parts = " and ".join(f"({lo:.4g}, {hi:.4g})" for lo, hi in pieces)
            out.append(Finding(
                "profile in pieces", "warning",
                f"the {prof.level:.0%} profile set of {name} has {len(pieces)} pieces, {parts}: "
                "the likelihood has optima the data cannot tell apart.",
                "report the whole set (profile.interval spans the pieces), not one optimum's "
                "standard error; to separate the optima, more informative data (a design "
                "that tells them apart) or prior knowledge.",
                {"pieces": pieces}))  # fmt: skip
        fixed = getattr(prof, "repaired", None) or []
        if fixed:
            worst = max(r["before"] - r["after"] for r in fixed)
            out.append(Finding(
                "ragged profile", "warning",
                f"the profile of {name} had {len(fixed)} point{'s' if len(fixed) > 1 else ''} "
                f"above the line between its neighbours; refitted from the neighbours' fits, "
                f"-2LL fell by up "
                f"to {worst:.3g}: the first fit there had missed the optimum its neighbours "
                "found (the profile now has the refits).",
                "if you computed a profile yourself by refitting at each value from fixed "
                "starts, use result.profile() or result.profile(name, values=[...]) instead: "
                "each fit starts from its neighbour, so the profile follows one branch of the "
                "likelihood; more starts do not stop a loop from jumping between branches.",
                {"points": [r["value"] for r in fixed], "largest drop": worst}))  # fmt: skip
        o = getattr(prof, "one_sided", None)
        if o is not None:
            if np.isfinite(o["limit"]):
                msg = (
                    f"{name} is at its {o['bound']} bound {o['at']:.4g}; the data give "
                    f"{name} {o['words']} {o['limit']:.4g} ({prof.level:.0%}, one-sided)."
                )
            else:
                msg = (f"{name} is at its {o['bound']} bound {o['at']:.4g}, and -2LL stays "
                       f"within the one-sided cut-off up to {o['profiled to']:.4g}: the data do "
                       f"not limit {name} over that range.")  # fmt: skip
            out.append(Finding(
                "one-sided limit", "note", msg,
                f"report {name} as this inequality, not as an estimate with a standard error.",
                {"limit": o["limit"], "bound": o["at"]}))  # fmt: skip
        better = getattr(prof, "better", None)
        if better is not None:
            out.append(Finding(
                "better fit in the profile", "problem",
                f"the profile of {name} found a fit better than the estimate by "
                f"{prof.m2ll - better['-2LL']:.3g} in {getattr(prof, 'objective', '-2LL')}, "
                f"at {name} = {better['value']:.4g}: "
                "the fit missed an optimum.",
                "refit with more starts, or from the profile's best point "
                "(profile.better has its values).",
                {"value": better["value"], "-2LL": better["-2LL"]}))  # fmt: skip
    return out


# ----------------------------------------------------------------------------- loo, ppc
def _checks(result) -> list[Finding]:
    """The findings of ``result.loo()`` and ``result.ppc()``, once they have run."""
    out = []
    lo = getattr(result, "_loo", None)
    if lo is not None:
        out += _loo_findings(lo)
    pp = getattr(result, "_ppc", None)
    if pp is not None:
        out += _ppc_findings(pp)
    return out


def _loo_findings(lo) -> list[Finding]:
    out = []
    what = {"unit": "units", "column": f"groups of {lo.held}", "occasion": "occasions",
            "observation": "observations"}[lo.held_kind]  # fmt: skip
    bad = lo.bad
    ev = {"elpd": lo.elpd, "SE": lo.se, "p_loo": lo.p_loo, "groups": len(lo.table)}
    if len(bad):
        names = ", ".join(map(str, bad.group[:6])) + (" ..." if len(bad) > 6 else "")
        how = (f"their elpd comes from grouped {lo.kfold}-fold cross-validation"
               if lo.kfold else "their elpd comes from exact refits without them"
               if lo.refitted else "their elpd is unreliable (not refitted)")  # fmt: skip
        out.append(Finding(
            "leave-one-out", "warning",
            f"Pareto k > 0.7 for {len(bad)} of {len(lo.table)} {what} ({names}): the fit "
            f"changes much without each of them; {how}.",
            "look at their data and fits (result.plot_individual()): such a group differs "
            "from the others (an outlier, a data error, or something the model leaves out).",
            {**ev, "k > 0.7": len(bad)}))  # fmt: skip
    out.append(Finding(
        "leave-one-out", "note",
        f"held out {lo.held} ({len(lo.table)} {what}): elpd {lo.elpd:.1f} (SE {lo.se:.1f}), "
        f"p_loo {lo.p_loo:.1f}; {lo.source}.", "", ev))  # fmt: skip
    v = lo.pit.pit.dropna().to_numpy()
    if len(v) >= 20:
        dist, p = lo.pit_test()
        if p < 0.05:
            m, var = float(v.mean()), float(v.var())
            parts = []
            if abs(m - 0.5) > 0.05:
                side = "above" if m > 0.5 else "below"
                parts.append(f"the observations lie {side} the predictions (mean PIT {m:.2f})")
            if var < 1 / 12 * 0.8:
                parts.append(f"the predictions are too wide (PIT variance {var:.3f}, uniform "
                             "0.083)")  # fmt: skip
            elif var > 1 / 12 * 1.2:
                parts.append(f"the predictions are too narrow (PIT variance {var:.3f}, "
                             "uniform 0.083)")  # fmt: skip
            out.append(Finding(
                "leave-one-out", "warning",
                f"LOO-PIT is not uniform (KS distance {dist:.3f}, p = {p:.2g}): "
                + ("; ".join(parts) or "its shape departs from the uniform") + ".",
                "look at loo.plot_pit(); predictions too narrow or too wide point to the "
                "error model or the spread between units, a shift to the structural model.",
                {"KS": dist, "p": p}))  # fmt: skip
    return out


def _ppc_findings(pp) -> list[Finding]:
    t = pp.table
    m = len(t)
    ph = np.minimum(1.0, np.sort(t.p.to_numpy()) * (m - np.arange(m)))  # Holm
    ph = np.maximum.accumulate(ph)
    order = np.argsort(t.p.to_numpy())
    holm = np.empty(m)
    holm[order] = ph
    flagged = t[holm < 0.05]
    out = []
    for r, h in zip(flagged.itertuples(), holm[holm < 0.05], strict=True):
        side = "above" if r.observed > r.replicated else "below"
        out.append(Finding(
            "predictive checks", "warning",
            f"{r.statistic}: the data's median over groups, {r.observed:.4g}, lies {side} its "
            f"replicates (median {r.replicated:.4g}, 90 % {r.lo90:.4g} to {r.hi90:.4g}; "
            f"p = {r.p:.2g}, Holm {h:.2g}).",
            "the model does not reproduce this feature of the data; result.ppc(...).plot() "
            "shows which groups differ.",
            {"observed": r.observed, "replicated": r.replicated, "p": r.p}))  # fmt: skip
    if not len(flagged):
        out.append(Finding(
            "predictive checks", "note",
            f"held out {pp.held}: {', '.join(t.statistic)} within their replicates "
            f"({pp.n} replicates; smallest p = {t.p.min():.2g}).", "", {}))  # fmt: skip
    return out
