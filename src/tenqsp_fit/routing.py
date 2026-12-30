"""`method auto`: a cheap fit, the evidence it leaves, and a recommendation.

The point of this method is that it does **not** run the expensive one. It fits the cheap
method that suits the data, reads what that fit already says about the problem, and comes
back with a recommendation and an estimate of what following it would cost. `result.proceed()`
is what acts on it, so the choice stays with the person at the keyboard.

Nothing here re-derives a diagnostic. Every signal it routes on is one the doctor already
computes -- the spread of the starts, the condition number of the curvature, the shrinkage,
FOCE-I against importance sampling, the residual patterns -- read off `examine(result)`. What
this module adds is the cost model, the optional pilot chains, and the decision between them.

Abstaining is a real outcome, not a failure to decide. "Insufficient evidence to recommend",
with the failing checks named, is more use than a confident route that is wrong.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = ["Routing", "fit_auto"]

# the four checks of "stage 1 sufficient", with the thresholds the proposal sets
ONE_OPTIMUM = 10.0  # -2LL within which a second optimum counts as a rival
CONDITION = 1e4  # condition number of the curvature above which the fit is sloppy
SHRINKAGE = 0.30  # shrinkage above which the units' own values are not determined
APART = 0.25  # end positions this far apart, in standard errors, are different places
BARRIER = 10.0  # -2LL rise at the midpoint that makes two places separate hills, not a ridge
# the cost model: gradients a method needs, where the run itself cannot be asked in advance
NOMINAL_STEPS_PER_DRAW = 30  # NUTS leapfrog steps per draw, without pilot chains to measure it
NOMINAL_RUNGS = 15  # SMC temperatures, not knowable before the ladder runs
NOMINAL_SETTLING = 3  # SMC settling passes at the posterior
PILOT_CHAINS = 4
PILOT_WARMUP = 150
PILOT_DRAWS = 150
PILOT_APART = 0.25  # pilot chains whose medians differ by more than this (in SDs) sit apart
BUDGET = 10.0  # minutes; the pilot chains run only if their estimate is under it


@dataclass
class Routing:
    """What `method auto` concluded.

    ``recommend`` is one of ``"stage 1 sufficient"``, ``"nuts"``, ``"saem"``, ``"smc"``,
    ``"misspecification"`` or ``"abstain"``; ``how`` is ``"recommended"`` (this routing chose
    it), ``"forced"`` (the user wrote a method) or ``"auto"`` (chosen and run in one call).
    ``checks`` is the evidence as a table, ``estimate`` the seconds each candidate method is
    expected to take, and ``why`` the one-line reason.
    """

    recommend: str
    how: str
    stage1: str
    why: str
    checks: pd.DataFrame
    estimate: dict = field(default_factory=dict)
    remedies: list = field(default_factory=list)
    nominal: set = field(default_factory=set)
    pilot: dict | None = None
    seconds_per_gradient: float = math.nan

    @property
    def method(self) -> str | None:
        """The method to run next, or ``None`` when there is nothing to run."""
        return self.recommend if self.recommend in ("nuts", "saem", "smc") else None

    def __repr__(self) -> str:
        lines = [f"routing: {self.recommend} ({self.how}; stage 1 was {self.stage1})", self.why]
        if self.method:
            lines.append(f"estimated time for method {self.method}: {_about(self.estimate.get(self.method))}"  # noqa: E501
                         + (" (nominal: the run's length is not knowable in advance)"
                            if self.method in self.nominal else ""))  # fmt: skip
        for r in self.remedies:
            lines.append(f"  what to do: {r}")
        if len(self.checks):
            lines.append(self.checks.to_string(index=False))
        if self.pilot:
            lines.append(f"pilot: {PILOT_CHAINS} chains x {PILOT_DRAWS} draws, "
                         f"{self.pilot['apart']:.2f} SD apart at most")  # fmt: skip
        return "\n".join(lines)


def _about(seconds) -> str:
    """An order of magnitude, never a precise figure: the number of rungs a ladder will take
    and the depth of a NUTS tree are not knowable before the run."""
    if seconds is None or not np.isfinite(seconds):
        return "unknown"
    if seconds < 90:
        return "under two minutes"
    minutes = seconds / 60
    if minutes < 90:
        return f"about {_round(minutes)} minutes"
    hours = minutes / 60
    if hours < 36:
        return f"about {_round(hours)} hours"
    return f"about {_round(hours / 24)} days"


def _round(v: float) -> str:
    """One significant figure above 10, two below: an estimate, not a measurement."""
    return f"{v:.0f}" if v >= 10 else f"{v:.1f}"


def _rows(checks: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"check": n, "passed": p, "value": v, "threshold": t} for n, p, v, t in checks]
    )


def fit_auto(problem, *, progress=None):
    """Fit the cheap method, diagnose it, and recommend what to do next."""
    from .doctor import examine
    from .fit import _fit, _with_method

    say = _sayer(progress, problem)
    varying = [d.name for d in problem._varying()]
    stage1 = "laplace" if varying else "optimize"
    say(f"auto: stage 1 is method {stage1}")

    t0 = time.perf_counter()
    result = _fit(_with_method(problem, stage1), method=stage1, progress=progress)
    elapsed = time.perf_counter() - t0
    result._doctor = examine(result, say=say)

    # FOCE-I against importance sampling, which only a hierarchical fit has
    if stage1 == "laplace":
        try:
            result.exact_m2ll()
        except Exception as e:  # the check is evidence, not the fit: never fatal
            say(f"auto: the importance-sampling check did not run ({e})")

    findings = {f.check: f for f in result._doctor.findings}
    per_gradient = _per_gradient(result, elapsed)
    structure = _structure(result)  # one model run: computed once, read twice
    checks, failing = _checks(result, findings, stage1, structure)
    estimate = _estimate(problem, per_gradient, varying)
    nominal = {"nuts", "smc"}  # lengths no one can know before the run

    pilot, note = _maybe_pilot(problem, estimate, per_gradient, say)
    if pilot is not None:
        estimate["nuts"] = per_gradient * _nuts_gradients(problem, pilot["steps_per_draw"])
        nominal.discard("nuts")  # measured now, not nominal
    if note:
        say(note)

    recommend, why, remedies = _decide(findings, checks, failing, pilot, stage1, varying,
                                       structure[0])  # fmt: skip
    result.routing = Routing(
        recommend=recommend, how="recommended", stage1=stage1, why=why, checks=checks,
        estimate=estimate, remedies=remedies, nominal=nominal, pilot=pilot,
        seconds_per_gradient=per_gradient,
    )  # fmt: skip
    result._auto_problem = problem
    say(f"auto: {recommend}")
    return result


def for_method(problem, method: str):
    """``problem`` with the options the recommended method cannot take left behind.

    ``options starts=`` is the case this exists for, and it is not an edge case: finding
    several optima is what multi-start does, and several optima is what recommends ``smc``
    -- which starts from a cloud over the priors and refuses ``starts=``. The option
    belonged to stage 1, so proceeding drops it rather than failing on the one route that
    needed it most. The routing says what it did, because an option silently disappearing
    is its own kind of wrong."""
    from .problem import METHODS

    drop = {"smc": ("starts",)}.get(method, ())
    gone = [k for k in drop if k in problem._options]
    if not gone or method not in METHODS:
        return problem
    out = copy.copy(problem)
    out._options = {k: v for k, v in problem._options.items() if k not in gone}
    out._notes = [*getattr(problem, "_notes", []),
                  f"options {', '.join(gone)} belonged to stage 1; method {method} does not "
                  "take it, so it was left behind."]  # fmt: skip
    return out


def _sayer(progress, problem):
    shown = progress or problem._options.get("progress")
    return (lambda text: None) if shown == "none" else (lambda text: print(text, flush=True))


def _per_gradient(result, elapsed: float) -> float:
    """Seconds per gradient on this machine for this model, measured in stage 1: its own time
    over the steps its starts took. An optimizer step is a gradient and a little else, so this
    is the right unit to the order of magnitude the estimate is printed to."""
    steps = result.starts["steps"].to_numpy(float)
    steps = float(np.nansum(steps[np.isfinite(steps)]))
    seconds = float(getattr(result, "seconds", elapsed) or elapsed)
    return seconds / steps if steps > 0 else math.nan


def _checks(result, findings, stage1: str, structure):
    """The four cheap checks, as a table and as the set of those that failed."""
    rows, failing = [], set()

    v = result.starts["-2LL"].to_numpy(float)
    v = np.sort(v[np.isfinite(v)])
    places, separated = structure
    # one start cannot speak to this: it is unknown, not passed
    one_optimum = None if len(v) <= 1 else not (places > 1 and separated)
    if len(v) <= 1:
        said = "1 start: not looked for"
    elif places == 1:
        said = f"{len(v)} starts, all in one place"
    elif separated:
        said = f"{places} places, a barrier between them"
    else:
        said = f"{places} places, no barrier between them (one ridge)"
    rows.append(("one optimum", one_optimum, said, "one hill"))
    if one_optimum is False:
        failing.add("one optimum")
    ridge = places > 1 and not separated

    cond = _evidence(findings, "determination", "condition number")
    se = findings.get("standard errors")
    singular = se is not None and se.severity == "problem"
    if cond is not None:
        ok, said = bool(cond < CONDITION), f"{cond:.3g}"
    elif singular:
        # no condition number because the curvature is singular: the check has failed, and
        # saying "unknown" here would let the worst-conditioned fits pass as sufficient
        ok, said = False, "singular (no standard errors)"
    else:
        ok, said = None, "unknown"
    rows.append(("condition number", ok, said, f"< {CONDITION:.0g}"))
    if ok is False:
        failing.add("condition number")

    sh = getattr(result, "shrinkage", {}) or {}
    worst = max(sh.values()) if sh else None
    ok = True if not sh else bool(worst < SHRINKAGE)
    rows.append(("shrinkage", ok, "none varying" if not sh else f"{100 * worst:.0f} %",
                 f"< {100 * SHRINKAGE:.0f} %"))  # fmt: skip
    if ok is False:
        failing.add("shrinkage")

    f = findings.get("FOCE-I approximation")
    if stage1 != "laplace":
        rows.append(("FOCE-I against exact", True, "not applicable", "agree"))
    else:
        agrees = None if f is None else ("off by" not in f.message)
        rows.append(
            (
                "FOCE-I against exact",
                agrees,
                "unknown" if f is None else ("off" if not agrees else "agree"),
                "agree",
            )
        )
        if agrees is False:
            failing.add("FOCE-I against exact")
    if ridge:
        failing.add("a ridge between the starts")
    return _rows(rows), failing


def _structure(result):
    """Where the starts ended, and whether those places are one hill or several.

    Grouping by -2LL alone is not enough, and gets wrong both of the cases that matter. A
    symmetric pair of modes has the *same* -2LL at each -- ``(A-5)^2`` observed at 4 puts A
    at 3 or at 7, equally well -- so starts in different hills look like one fit. A ridge
    also has nearly the same -2LL all along it, with the starts spread out, and that is one
    hill, not many.

    So: look at where the starts ended, and where they sit in different places, ask the
    model. -2LL at the midpoint between the two furthest of them separates the cases in a
    single run -- along a ridge it hardly rises, between two hills it rises steeply.

    Returns ``(places, separated)``: how many distinct places the starts found within
    ONE_OPTIMUM of the best, and whether a barrier stands between them."""
    from .optimize import to_u

    names = list(result.names)
    df = result.starts
    ok = df[np.isfinite(df["-2LL"].to_numpy(float))]
    if len(ok) <= 1 or not set(names) <= set(df.columns):
        return len(ok), False
    v = ok["-2LL"].to_numpy(float)
    near = ok[v - v.min() <= ONE_OPTIMUM]
    if len(near) <= 1:
        return 1, False
    U = np.array([to_u(x, result.scales) for x in near[names].to_numpy(float)])
    scale = _scale(result, U.shape[1])
    places = []  # a new place when none of the kept ones is close
    for u in U:
        if not any(np.max(np.abs(u - w) / scale) < APART for w in places):
            places.append(u)
    if len(places) <= 1:
        return 1, False
    a, b = max(
        ((i, j) for i in range(len(places)) for j in range(i + 1, len(places))),
        key=lambda ij: float(np.max(np.abs(places[ij[0]] - places[ij[1]]) / scale)),
    )
    return len(places), _barrier(result, places[a], places[b])


def _scale(result, p: int) -> np.ndarray:
    """What counts as far apart, per coordinate, on the estimation scale.

    The standard error, where the fit has one: two places are different when they differ by
    a worthwhile part of what the data can resolve. **Not** the spread of the end positions
    -- when the starts all converge to the same point that spread is numerical noise, and
    dividing by it makes every start its own place, which turns a well-determined fit into
    a ridge. Where there is no standard error the curvature is singular, and 1 on the
    estimation scale (a factor of e, for a log-scaled quantity) is the honest unit.
    """
    cov = np.asarray(getattr(result, "cov_u", np.nan), float)
    if cov.ndim == 2 and cov.shape == (p, p):
        se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
        if np.isfinite(se).all() and (se > 0).all():
            return se
    return np.ones(p)


def _barrier(result, u_a, u_b) -> bool:
    """Is the midpoint between two end positions much worse than either? One model run."""
    from .doctor import _m2ll_at

    value = _m2ll_at(result)
    if value is None:
        return True  # it cannot be asked: the safer reading is that they are separate
    try:
        ends = [value(u_a), value(u_b)]
        middle = value(0.5 * (np.asarray(u_a) + np.asarray(u_b)))
    except Exception:
        return True
    if not np.isfinite(middle) or not np.isfinite(ends).all():
        return True
    return bool(middle - min(ends) > BARRIER)


def _evidence(findings, check: str, key: str):
    f = findings.get(check)
    if f is None:
        return None
    v = f.evidence.get(key)
    return None if v is None else float(v)


def _estimate(problem, per_gradient: float, varying) -> dict:
    """Seconds per candidate method, from the measured cost of one gradient."""
    from .problem import METHOD_DEFAULTS

    if not np.isfinite(per_gradient):
        return {}
    out = {"nuts": per_gradient * _nuts_gradients(problem, NOMINAL_STEPS_PER_DRAW)}
    smc = METHOD_DEFAULTS["smc"]
    out["smc"] = per_gradient * (
        smc["particles"] * smc["steps"] * (NOMINAL_RUNGS + NOMINAL_SETTLING) * smc["replicates"]
    )
    if varying:
        saem = METHOD_DEFAULTS["saem"]
        units = max(1, len(getattr(problem, "_units", ()) or ()))
        out["saem"] = per_gradient * (saem["explore"] + saem["smooth"]) * units * saem["replicates"]
    return out


def _nuts_gradients(problem, steps_per_draw: float) -> float:
    from .problem import METHOD_DEFAULTS

    n = METHOD_DEFAULTS["nuts"]
    return n["chains"] * (n["warmup"] + n["samples"]) * steps_per_draw


def _maybe_pilot(problem, estimate, per_gradient, say):
    """Four short chains, run only when their estimated cost is under the budget.

    They answer the one question the cheap evidence cannot: whether chains that start apart
    settle in the same place. That is the difference between a sloppy posterior, where NUTS
    is the answer, and several modes, where it is not."""
    opt = problem._options
    want = opt.get("pilot")
    budget = float(opt.get("budget", BUDGET)) * 60.0
    if want is False:
        return None, "auto: pilot chains skipped (options pilot=false)"
    if not np.isfinite(per_gradient):
        return None, "auto: pilot chains skipped (the cost of a gradient was not measured)"
    cost = per_gradient * PILOT_CHAINS * (PILOT_WARMUP + PILOT_DRAWS) * NOMINAL_STEPS_PER_DRAW
    if want is not True and cost > budget:
        return None, (
            f"auto: pilot chains skipped, estimated {_about(cost)} against a budget "
            f"of {_about(budget)} (options budget= in minutes, pilot=true forces them)"
        )
    say(f"auto: pilot chains, estimated {_about(cost)}")
    try:
        pilot = _pilot(problem)
    except Exception as e:  # evidence, not the fit
        return None, f"auto: the pilot chains did not run ({e})"
    return pilot, None


def _pilot(problem) -> dict:
    """Short NUTS: how far apart the chains ended, in posterior SDs, and the steps a draw took
    (which replaces the nominal figure in the cost estimate)."""
    from .fit import _fit, _with_method

    p = _with_method(problem, "nuts")
    p._method.options.update(chains=PILOT_CHAINS, warmup=PILOT_WARMUP, samples=PILOT_DRAWS)
    p._options = {**p._options, "progress": "none", "checks": "quick"}
    r = _fit(p, method="nuts")
    draws = np.asarray(r.flat_draws[0], float)
    n = len(draws) // PILOT_CHAINS
    per = [draws[k * n : (k + 1) * n] for k in range(PILOT_CHAINS)]
    sd = np.std(draws, axis=0, ddof=1)
    sd = np.where(sd > 0, sd, 1.0)
    medians = np.array([np.median(c, axis=0) for c in per])
    apart = float(np.max((medians.max(axis=0) - medians.min(axis=0)) / sd))
    steps = float(np.nanmean(np.asarray(getattr(r, "steps_per_draw", NOMINAL_STEPS_PER_DRAW),
                                       float)))  # fmt: skip
    return {"apart": apart, "together": apart <= PILOT_APART,
            "steps_per_draw": steps if np.isfinite(steps) else NOMINAL_STEPS_PER_DRAW}  # fmt: skip


def _decide(findings, checks, failing, pilot, stage1, varying, places=2):
    """The recommendation, in the proposal's order: first match wins."""
    patterns = findings.get("residual patterns")
    misfit = patterns is not None and patterns.severity in ("problem", "warning")
    if misfit:
        return ("misspecification",
                "the fit does not describe the data: " + patterns.message.rstrip(".")
                + ". No method choice fixes that, so none is recommended.",
                [patterns.remedy] if patterns.remedy else [])  # fmt: skip

    several = "one optimum" in failing or (pilot is not None and not pilot["together"])
    if several:
        why = (f"the starts ended in {places} places with a barrier between them"
               if "one optimum" in failing
               else f"the pilot chains settled {pilot['apart']:.2f} SD apart")  # fmt: skip
        return ("smc", f"{why}: the posterior has more than one hill, which smc reports with "
                       "each mode's weight and nuts cannot.", [])  # fmt: skip

    if varying and "FOCE-I against exact" in failing:
        return ("saem", "FOCE-I disagrees with the exact -2LL by importance sampling, so the "
                        "approximation this fit rests on does not hold here; saem does not "
                        "make it.", [])  # fmt: skip

    sloppy = ("condition number" in failing or "weakly determined" in findings
              or "a ridge between the starts" in failing)  # fmt: skip
    if sloppy:
        what = ("the curvature is ill-conditioned" if "condition number" in failing
                else "the starts ended spread along a ridge with no barrier between them"
                if "a ridge between the starts" in failing
                else "some quantities are weakly determined")  # fmt: skip
        return ("nuts", f"{what}, and nothing suggests more than one optimum: the uncertainty "
                        "is real and nuts reports it honestly, where a standard error from the "
                        "curvature would not.", [])  # fmt: skip

    # read the column, not the row: iterrows() makes a mixed row into one Series and turns
    # None into NaN on the way, which silently empties this list
    unknown = [c for c, ok in zip(checks["check"], checks["passed"], strict=True)
               if ok is None or (isinstance(ok, float) and math.isnan(ok))]  # fmt: skip
    if unknown:
        return ("abstain", "insufficient evidence to recommend: "
                + ", ".join(f"{c} is unknown" for c in unknown) + ".",
                ["options starts=8 looks for other optima." if "one optimum" in unknown else
                 "run the checks in full (options checks=full)."])  # fmt: skip
    failing = failing - {"a ridge between the starts"}
    if failing:
        return ("abstain", "insufficient evidence to recommend: "
                + ", ".join(sorted(failing)) + " did not pass.",
                ["reparameterize, write priors, or fit a simpler model."])  # fmt: skip
    return ("stage 1 sufficient",
            f"every check passed: method {stage1} answers this problem, and a sampler would "
            "cost more without telling you more.", [])  # fmt: skip
