# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""The likelihood of a problem: ``tf.objective(problem)``, the JAX function of the estimated
quantities whose value is -2 log-likelihood of all the data.

Every unit is one TenQSP scenario, and all units run as one function (``sim.function`` over
the list of scenarios: one build, one ``jax.vmap`` call). For each link, the prediction is the
link's left side (``conc``, ``log10(bact)``) at the times of its measurements, and each
measurement adds

- ``((DV - f)/sd)^2 + 2 log(sd) + log(2 pi)``, with ``sd`` from the error model (``f`` the
  prediction on the link's scale), or
- for a censored measurement (M3, Beal 2001; which are censored: ``Problem.censor``):
  ``-2 log Phi((limit - f)/sd)``, the probability that the value is below the limit; with a
  lower limit too, ``-2 log (Phi((limit - f)/sd) - Phi((lower - f)/sd))``, the probability
  that it lies between the two (Monolix's censoring with a ``LIMIT`` column).

So -2LL = sum over measured values of ``((DV - f)/sd)^2 + 2 log(sd)``, plus
``n log(2 pi)`` with ``n`` the number of measured (not censored) values, plus the M3 terms.
``n log(2 pi)`` is a constant of the data: it does not depend on the parameters, so it changes
no estimate, standard error or likelihood-ratio test on the same data. Monolix reports -2LL
with it; NONMEM's objective function value (OFV) leaves it out: OFV = -2LL - n log(2 pi).

**Predictions near zero.** A population driven extinct, or solver round-off below
``atol`` (which can be slightly negative), would make ``log10(bact)`` NaN or minus infinity.
In a link whose formula needs its observables above 0 (a log, a root, logit, a power that
is not a whole number of 0 or more, a division by them; ``needs_floor``) they are taken
through the smooth floor
``(v + sqrt(v^2 + 4 eps^2))/2`` (``v`` for ``v >> eps``, ``eps`` at 0, above 0 and rising
with ``v`` everywhere, so the residual stays finite and its gradient points back), with
``eps`` the solver's absolute tolerance: below it a prediction is round-off. The prediction
``f`` in a proportional, combined, combined1 or power error model is taken as
``sqrt(f^2 + eps^2)``, so ``sd`` stays above 0.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import tenqsp as tq
from jax.scipy.stats import norm

from . import entries as E
from ._jax_setup import use_cache
from .distributions import Fixed, level_args, level_of, occasion_arg, occasion_sd, quantile
from .errors import ProblemError
from .experiments import bare
from .units import covariate_at

__all__ = ["Objective", "objective"]


def _batch_function(sim, scenarios, wrt, backend, derivatives="auto"):
    """The units' batched simulation (``check=False``: the fit's own compiled functions run
    it first) and the backend it uses: TenQSP's native CPU solver (ADR 0011 of TenQSP) where
    the model allows it and numba is installed, for ``auto``; JAX otherwise.
    ``derivatives=False``: values only, without the sensitivities (a few times faster)."""
    kw = dict(wrt=wrt, check=False, derivatives=derivatives)
    if backend in ("auto", "native"):
        try:
            return sim.function(scenarios, backend="native", **kw), "native"
        except (ValueError, TypeError, NotImplementedError) as e:
            if backend == "native":
                raise ValueError(f"options backend=native: {e}") from None
    return sim.function(scenarios, **kw), "jax"


ATOL = 1e-6  # TenQSP's default absolute tolerance
# a limit on each solve's steps between two doses or events (TenQSP's max_steps): this many
# times the most a unit takes at the starts, but not below STEP_FLOOR; TenQSP's own 100 000
# above that
STEP_FACTOR, STEP_FLOOR, STEP_MAX = 50, 5000, 100_000
_LOG_2PI = math.log(2 * math.pi)


def _floor(v, eps):
    return 0.5 * (v + jnp.sqrt(v * v + 4.0 * eps * eps))


_NEEDS_POSITIVE = {"log", "log10", "log2", "sqrt", "logit"}


def needs_floor(lhs: str) -> bool:
    """Whether a link's formula needs its observables above 0: it takes a log, a root or a
    logit of them, a power that is not a whole number of 0 or more, or divides by them. Other
    formulas (``2*E``, ``conc*1e9``, ``E - E0``) read the observables as they are, negative
    values included."""
    import ast

    tree = ast.parse(lhs.replace("^", "**"), mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) in _NEEDS_POSITIVE:
            return True
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            e = node.right
            whole = isinstance(e, ast.Constant) and float(e.value).is_integer() and e.value >= 0
            if not whole:
                return True
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            if any(isinstance(n, ast.Name) for n in ast.walk(node.right)):
                return True
    return False


def _censored_term(lk, f, sd):
    """-2 log of the probability that a censored value lies below its limit (M3) or, with a
    lower limit, between the two: log(Phi(u) - Phi(l)) = log Phi(u) + log(1 - exp(log Phi(l) -
    log Phi(u))), accurate in both tails. Without a lower limit, exp(...) = 0. The exponent is
    capped before exp: on the rows that are not censored (masked later), exp could overflow,
    and an infinite derivative there would make the gradient NaN through the mask."""
    u = norm.logcdf((lk["limit"] - f) / sd)
    d = jnp.where(lk["has_lower"], norm.logcdf((lk["lower"] - f) / sd) - u, -jnp.inf)
    ratio = jnp.exp(jnp.minimum(d, math.log1p(-1e-16)))
    return -2.0 * (u + jnp.log1p(-ratio))


NEVER = 1e300  # the start of an occasion a unit does not have (TenQSP takes finite numbers)


def _occasion_model(model, names, n_occ, values):
    """The model with each parameter of ``names`` read per occasion: the parameter becomes
    the formula ``p = p__occ1 if t < occasion__start2 else (p__occ2 if ...)``, with new
    parameters ``p__occ1`` ... (one per occasion, set by the fit; ``values``: those to build
    with) and ``occasion__start2`` ... (each unit's occasion starts, from its data). TenQSP
    solves a condition on time and parameters for its switch time, a segment boundary like a
    dose, so the value changes exactly at the start and the state carries over. Returns the
    model and the names of the starts."""
    model, switches, _ = _piece_model(model, names, n_occ, values, tag="occ",
                                      switch="occasion__start")  # fmt: skip
    return model, switches


def _piece_model(model, names, n, values, *, tag="piece", switch="piece__start", op="<",
                 linear=False):  # fmt: skip
    """The model with each parameter of ``names`` read piece by piece in time: ``p = p__piece1
    if t < piece__start2 else (p__piece2 if ...)`` (``op``: ``<`` or ``<=``, which side of a
    switch time its value belongs to), with new parameters ``p__piece1`` ... (one per piece,
    set by the fit; ``values``: those to build with) and ``piece__start2`` ... (each unit's
    switch times, from its data). ``linear``: each piece after the first is a straight line,
    ``p__pieceK + (p__pieceKe - p__pieceK)*(t - piece__startK)*piece__invK`` from its value at
    its start to its value at its end (``p__pieceKe``), ``piece__invK`` one over its length
    (0 for the last). Returns the model and the names of the switch times and of the inverse
    lengths."""
    import dataclasses

    from tenqsp.ir import DefinitionSpec, ParamSpec

    ir = model.to_ir()
    switches = [f"{switch}{j + 1}" for j in range(1, n)]
    invs = [f"piece__inv{j + 1}" for j in range(1, n)] if linear else []
    ends = {p: [f"{p}__{tag}{j + 1}e" for j in range(1, n)] if linear else [] for p in names}
    taken = {p.name for p in ir.params} | {d.name for d in ir.definitions}
    new = [*switches, *invs, *(f"{p}__{tag}{j + 1}" for p in names for j in range(n))]
    for n_ in new + [e for p in names for e in ends[p]]:
        if n_ in taken:  # pragma: no cover - a name a model would hardly use
            raise ValueError(f"the model already has a name {n_}, which the fit needs.")
    params = []
    for p in ir.params:
        if p.name in names:
            params += [
                ParamSpec(f"{p.name}__{tag}{j + 1}", values[p.name], units=p.units)
                for j in range(n)
            ]
            params += [ParamSpec(e, values[p.name], units=p.units) for e in ends[p.name]]
        else:
            params.append(p)
    params += [ParamSpec(s, NEVER) for s in switches]
    params += [ParamSpec(s, 0.0) for s in invs]
    defs = []
    for p in names:

        def piece(j, p=p):  # j counted from 1
            v = f"{p}__{tag}{j}"
            if not linear or j == 1:
                return v
            return f"({v} + ({v}e - {v})*(t - {switches[j - 2]})*{invs[j - 2]})"

        expr = piece(n)
        for j in range(n - 1, 0, -1):
            expr = f"({piece(j)} if t {op} {switches[j - 1]} else {expr})"
        defs.append(DefinitionSpec(p, expr))
    ir = dataclasses.replace(ir, params=tuple(params), definitions=(*defs, *ir.definitions))
    return type(model).from_ir(ir), switches, invs


def _unit_pieces(u, columns, how, constant):
    """One unit's pieces of time for covariates that change within it (``columns``: those
    the fit's parameters read) and its occasions: ``(switch times, occasion of each piece,
    {covariate: value at each piece's start}, {covariate: value at its end}, one over each
    piece's length)``. ``constant``: the unit's values of the covariates that do not change.

    - ``next``: a record's value holds over (previous record, record]; a switch at time s
      is read ``t <= s``, so the value at a record's time is its own. An occasion still
      starts at its first record (``t < s``, as without covariates that change): its start
      is taken one floating-point step earlier.
    - ``previous``: [record, next record), read ``t < s``.
    - ``linear``: the pieces run between the records (and occasion starts), the value at
      each end from straight lines between the records, flat outside them.
    """
    changes = {c: u.changes[c] for c in columns if c in u.changes}
    occ = [float(s) for s in u.starts]
    if how == "next":
        occ = [float(np.nextafter(s, -np.inf)) for s in occ]
    if how == "linear":
        nodes = set()
        for T, V in changes.values():
            for i in range(len(T)):  # a record between two of the same value changes nothing
                if not (0 < i < len(T) - 1 and V[i - 1] == V[i] == V[i + 1]):
                    nodes.add(float(T[i]))
        bounds = sorted(nodes | set(occ))
    else:
        bounds = set(occ)
        for T, V in changes.values():
            for i in range(1, len(T)):
                if V[i] != V[i - 1]:
                    bounds.add(float(T[i - 1] if how == "next" else T[i]))
        bounds = sorted(bounds)
    k = len(bounds) + 1
    occ_arr = np.asarray(occ)

    def value(c, t):
        if c not in changes:
            return constant[c]
        T, V = changes[c]
        if math.isinf(t):
            return float(V[0] if t < 0 else V[-1])
        return covariate_at(T, V, t, how)

    if how == "linear":
        # piece j starts at bounds[j - 1] (piece 0: before the first); its occasion counts the
        # starts up to its start
        start_t = [-math.inf, *bounds]
        end_t = [*bounds, math.inf]
        occ_of = [0] + [int(np.sum(occ_arr <= b)) for b in bounds]
        first = {c: [value(c, bounds[0] if bounds else -math.inf)] for c in columns}
        start = {c: first[c] + [value(c, t) for t in start_t[1:]] for c in columns}
        end = {
            c: [start[c][0]] + [value(c, t) if math.isfinite(t) else start[c][j + 1]
                                for j, t in enumerate(end_t[1:])]
            for c in columns
        }  # fmt: skip
        inv = [0.0] + [1.0 / (b - a) if math.isfinite(b) else 0.0
                       for a, b in zip(start_t[1:], end_t[1:], strict=True)]  # fmt: skip
        return bounds, occ_of, start, end, inv
    # a time inside each piece: the value is the same all through it
    mids = (
        [-math.inf, *((a + b) / 2 for a, b in zip(bounds[:-1], bounds[1:], strict=True)), math.inf]
        if bounds
        else [-math.inf]
    )
    occ_of = [int(np.sum(occ_arr < m)) for m in mids]
    start = {c: [value(c, m) for m in mids] for c in columns}
    return bounds, occ_of, start, start, [0.0] * k


class Objective:
    """-2 log-likelihood of a problem as a JAX function of its estimated quantities:
    ``obj = tf.objective(problem)``, then ``obj(x)`` with ``x`` in ``obj.names`` order
    (``obj.x0``: the starts). ``jax.grad``, ``jax.jit`` and ``jax.jacfwd`` work on it. A run
    that fails gives NaN; ``obj.status(x)`` gives one status per unit. ``obj.bounds``: the
    bounds of each quantity (``(-inf, inf)`` when none is given); ``obj.floor``: the level
    below which predictions are floored (see the module notes); ``obj.max_steps``: the limit
    on each solve's steps between two doses or events, 50 times the most a unit takes at
    the starts (at least 5000, at most TenQSP's 100 000): a run that needs more fails."""

    def __init__(self, problem, *, _population: bool = False):
        from .problem import _Estimate, _Fix, _key

        problem.check()
        use_cache(problem._options.get("cache", "on"))
        varying = problem._varying()
        if varying and not _population:
            raise TypeError(  # pragma: no cover (tf.objective gives the Laplace objective)
                "this problem has parameters that vary between units; use tf.objective."
            )
        m = problem._m
        self.problem = problem
        self.names = tuple(problem.estimated())
        index = {n: i for i, n in enumerate(self.names)}
        units = problem.units()
        self.units = tuple(u.id for u in units)
        opts = problem._options
        self.floor = float(opts.get("atol") or ATOL)

        # ---- model parameters: estimated, fixed, or set by a formula of the fit
        params = [d for d in problem._params if isinstance(d, _Fix) or d.dist is None]
        fixed = {d.name: d.value for d in params if isinstance(d, _Fix)}
        starts = {d.name: d.start for d in params if isinstance(d, _Estimate)}
        _, self.x0, bounds = problem._starts()
        self.bounds = tuple(bounds)
        self.kinds = problem._kinds(self.names)
        defined = {d.name: d.formula for d in problem._defines}
        vary = {d.name for d in varying}
        wrt = [n for n in m.params if (n in starts) or (n in defined) or (n in vary)]
        missing = [
            n for n, p in m.params.items() if p.value is None and n not in wrt and n not in fixed
        ]
        if missing:
            raise ProblemError(
                [
                    f"the model gives no value to {', '.join(missing)}; estimate or fix "
                    f"{'it' if len(missing) == 1 else 'them'} (estimate {missing[0]} = <start>)."
                ]
            )
        model_fixed = E.to_tenqsp({n: v for n, v in fixed.items() if n in m.params}, m.tables)
        scenarios = [
            u.scenario.replace(params=model_fixed) if model_fixed else u.scenario for u in units
        ]
        covs = {
            c: jnp.asarray([float(u.covariates[c]) for u in units]) for c in problem._covariates()
        }
        base = {n: p.value for n, p in m.params.items() if isinstance(p.value, int | float)}
        self._wrt = tuple(wrt)

        # values of a model parameter for every unit, from x: (units,)
        fit_values = {**{n: ("x", index[n]) for n in starts if n in index}, **fixed}
        formulas = []  # (target, jax function, names) in declaration order
        for d in problem._defines:
            f = E.formula(d.formula)
            formulas.append((d.name, f.jax(list(f.names)), f.names))
        n_units = len(units)
        # parameters that vary between units: a unit's value is the distribution's quantile
        # at its normal score z (one column of Z per parameter)
        self.varying = tuple((d.name, d.dist) for d in varying)
        # ... and between occasions: one more score per occasion and such parameter, after
        # those (occasion 1's for each, then occasion 2's, ...), its effect s_occ * z added on
        # the scale where the family is normal; a unit with fewer occasions than the most
        # leaves its last scores unused (inactive: no data reach them)
        q = len(varying)
        iov = [(k, d.name, occasion_arg(d.dist)) for k, d in enumerate(varying)
               if occasion_arg(d.dist) is not None]  # fmt: skip
        n_occ = max((len(u.occasions) for u in units), default=1) if iov else 0
        n_occ = max(n_occ, 1) if iov else 0
        self.iov = tuple(name for _, name, _ in iov)
        self.n_occasions = n_occ
        self.n_scores = q + n_occ * len(iov)
        self.score_names = tuple(
            [d.name for d in varying]
            + [f"{name}@{j + 1}" for j in range(n_occ) for _, name, _ in iov]
        )
        active = np.ones((len(units), self.n_scores), bool)
        # an experiment's own varying quantity (imm@mice): only its units have its score
        own = getattr(problem, "_experiment_of", {})
        exp_index = getattr(problem, "_experiment_index", None)
        for k, d in enumerate(varying):
            if d.name in own and exp_index is not None:
                active[:, k] = exp_index == own[d.name][1]
        for i, u in enumerate(units):
            for j in range(max(len(u.occasions), 1), n_occ):
                active[i, q + j * len(iov) : q + (j + 1) * len(iov)] = False
        self.active = active
        # ... and between the groups of each level above the unit (group STUDY, SITE): one
        # more score column per level and quantity with a spread there, after all those; a
        # unit's entry is its group's score (methods that know the groups fill them; without
        # them the effects are 0, the typical group)
        self.groups = problem._group_index(units) if hasattr(problem, "_group_index") else None
        grp_spec = []  # (column after n_scores, varying position, level, kind, value)
        for j, (lv, _) in enumerate(problem._levels() if self.groups else []):
            for k, d in enumerate(varying):
                for level, key, v in level_args(d.dist):
                    if level != lv:
                        continue
                    kind, val = ("const", float(v.value)) if isinstance(v, Fixed) else (
                        "x", index[f"{d.name}.{key}"])  # fmt: skip
                    grp_spec.append((len(grp_spec), k, j, key, kind, val))
        self.group_spec = tuple(grp_spec)
        self.n_group_cols = len(grp_spec)
        self.group_names = tuple(
            f"{varying[k].name}@{self.groups.names[j]}" for _, k, j, _, _, _ in grp_spec
        )
        occ_spec = []  # (position among the varying, how its SD between occasions is given)
        for k, name, (key, v) in iov:
            if isinstance(v, Fixed):
                occ_spec.append((k, key, "const", float(v.value)))
            else:
                occ_spec.append((k, key, "x", index[f"{name}.{key}"]))
        spec = []
        for d in varying:
            args = []
            for k, v in d.dist.args:
                if level_of(k) is not None:  # between occasions or groups: below
                    continue
                if isinstance(v, Fixed):
                    args.append((k, "const", float(v.value)))
                elif isinstance(v, str):
                    f = E.formula(v)
                    args.append((k, "formula", (f.jax(list(f.names)), f.names)))
                else:
                    args.append((k, "x", index[f"{d.name}.{k}"]))
            spec.append((d.name, d.dist.name, args))

        occ_of = {k: (key, kind, v) for k, key, kind, v in occ_spec}
        grp_of: dict[int, list] = {}
        for c, k, _, key, kind, v in grp_spec:
            grp_of.setdefault(k, []).append((c, key, kind, v))
        n_scores = self.n_scores
        iov_pos = {k: j for j, (k, _, _, _) in enumerate(occ_spec)}

        def values(x, Z=None, covariates=None, occasion=None):
            """Every quantity per unit: model parameters, one-value and varying quantities,
            covariates (the data's, or ``covariates``: {name: (units,)}), formulas.
            ``occasion`` (counted from 0): with that occasion's effects (None: without
            them, the unit's own values)."""
            env = {}
            for n, v in base.items():
                env[n] = jnp.full(n_units, float(v))
            for n, v in fit_values.items():
                env[n] = jnp.full(n_units, x[v[1]] if isinstance(v, tuple) else float(v))
            env.update(covs if covariates is None else covariates)
            for k, (name, dist, args) in enumerate(spec):
                a = {}
                for key, kind, v in args:
                    if kind == "const":
                        a[key] = v
                    elif kind == "x":
                        a[key] = x[v]
                    else:
                        fn, names = v
                        a[key] = fn(*(env[n] for n in names))
                z = jnp.zeros(n_units) if Z is None else Z[:, k]
                shift = None
                if occasion is not None and k in occ_of and Z is not None:
                    key, kind, v = occ_of[k]
                    sd = occasion_sd(key, v if kind == "const" else x[v])
                    col = q + occasion * len(occ_spec) + iov_pos[k]
                    if np.ndim(col):  # an occasion per unit
                        shift = sd * Z[np.arange(n_units), col]
                    else:
                        shift = sd * Z[:, col]
                if Z is not None and Z.shape[1] > n_scores and k in grp_of:
                    for c, key, kind, v in grp_of[k]:  # the unit's groups' effects
                        sd = occasion_sd(key, v if kind == "const" else x[v])
                        eff = sd * Z[:, n_scores + c]
                        shift = eff if shift is None else shift + eff
                env[name] = jnp.broadcast_to(quantile(dist, a, z, shift), (n_units,))
            for target, fn, names in formulas:
                env[target] = jnp.broadcast_to(fn(*(env[k] for k in names)), (n_units,))
            return env

        # model parameters that differ between occasions: those varying between occasions and
        # those a formula of the fit sets from them; the model then reads each through
        # ``p = p__occ1 if t < occasion__start2 else p__occ2 ...`` (see _occasion_model)
        dependent = set(self.iov)
        for target, _, names in formulas:
            if dependent & set(names):
                dependent.add(target)
        # ... and those that read covariates changing within a unit (directly, through a
        # distribution, or through a formula of the fit): read piece by piece in time
        changing = set(problem._changing())
        timed = set()
        for name, _, args in spec:
            for _, kind, v in args:
                if kind == "formula" and (changing | timed) & set(v[1]):
                    timed.add(name)
        for target, _, names in formulas:
            if (changing | timed) & set(names):
                timed.add(target)
        self.interpolation = problem._interpolation()
        self.changing = tuple(sorted(changing))
        per_piece = [n for n in wrt if n in (dependent | timed)] if timed & set(wrt) else []
        self._pieces = None
        if per_piece:
            how = self.interpolation
            used = sorted(changing)
            parts = [_unit_pieces(u, used, how, {c: u.covariates[c] for c in used})
                     for u in units]  # fmt: skip
            n_pc = max(len(pt[1]) for pt in parts)
            bounds = np.full((n_units, n_pc - 1), NEVER)
            occ_idx = np.zeros((n_units, n_pc), np.int64)
            inv = np.zeros((n_units, n_pc))
            cstart = {c: np.zeros((n_units, n_pc)) for c in used}
            cend = {c: np.zeros((n_units, n_pc)) for c in used}
            for i, (b, o, st, en, iv) in enumerate(parts):
                k = len(o)
                bounds[i, : k - 1] = b
                occ_idx[i, :k], occ_idx[i, k:] = o, o[-1]
                inv[i, :k] = iv
                for c in used:
                    cstart[c][i, :k], cstart[c][i, k:] = st[c], st[c][-1]
                    cend[c][i, :k], cend[c][i, k:] = en[c], en[c][-1]
            occ_idx = np.minimum(occ_idx, max(n_occ - 1, 0))
            self._pieces = dict(bounds=bounds, inv=inv, occasion=occ_idx, n=n_pc)
            linear = how == "linear"
            per_occ = per_piece
            sim_wrt, column = [], {}
            for n in wrt:
                if n not in per_piece:
                    sim_wrt.append(n)
                    continue
                for j in range(n_pc):
                    sim_wrt.append(f"{n}__piece{j + 1}")
                    column[f"{n}__piece{j + 1}"] = ("start", j, n)
                for j in range(1, n_pc if linear else 0):
                    sim_wrt.append(f"{n}__piece{j + 1}e")
                    column[f"{n}__piece{j + 1}e"] = ("end", j, n)
            cstart = {c: jnp.asarray(v) for c, v in cstart.items()}
            cend = {c: jnp.asarray(v) for c, v in cend.items()}

            def model_params(x, Z=None, covariates=None):
                # covariates given (a prediction for a new unit): the same in every piece
                given = covs if covariates is None else covariates

                def env_at(table, j):
                    cv = dict(given)
                    if covariates is None:
                        cv.update({c: table[c][:, j] for c in used})
                    return values(x, Z, cv, occ_idx[:, j] if iov else None)

                envs = {"start": [env_at(cstart, j) for j in range(n_pc)]}
                if linear:
                    envs["end"] = [env_at(cend, j) for j in range(n_pc)]
                cols = []
                for n in sim_wrt:
                    if n in column:
                        side, j, name = column[n]
                        cols.append(envs[side][j][name])
                    else:
                        cols.append(envs["start"][0][n])
                return jnp.stack(cols, axis=1)

        else:
            per_occ = [n for n in wrt if n in dependent] if n_occ > 1 else []
            sim_wrt = []
            for n in wrt:
                sim_wrt += [f"{n}__occ{j + 1}" for j in range(n_occ)] if n in per_occ else [n]
            column = {n: (0, n) for n in wrt}
            for n in per_occ:
                column.update({f"{n}__occ{j + 1}": (j, n) for j in range(n_occ)})

            def model_params(x, Z=None, covariates=None):
                if not iov:
                    env = values(x, Z, covariates)
                    return jnp.stack([env[n] for n in wrt], axis=1)
                envs = [values(x, Z, covariates, j) for j in range(n_occ if per_occ else 1)]
                return jnp.stack([envs[column[n][0]][column[n][1]] for n in sim_wrt], axis=1)

        self._unit_values = values
        self._wrt_named = tuple(wrt)  # the model's own names (sim_wrt: the run's)

        self._model_params = model_params

        # a parameter the model declares without a value (``param k``; the fit gives its
        # start) takes its value at the starts, so the simulation can be built
        unvalued = [n for n in wrt if m.params[n].value is None and n not in per_occ]
        model = problem.model
        if per_piece:
            P0 = np.asarray(model_params(jnp.asarray(self.x0, dtype=jnp.float64)))
            first = {n: float(P0[0, sim_wrt.index(f"{n}__piece1")]) for n in per_piece}
            pc = self._pieces
            model, switches, invs = _piece_model(
                model,
                per_piece,
                pc["n"],
                first,
                op="<=" if self.interpolation == "next" else "<",
                linear=self.interpolation == "linear",
            )
            scenarios = [
                sc.replace(params=E.merged(sc.params, {
                    **{s: float(pc["bounds"][i, j]) for j, s in enumerate(switches)},
                    **{s: float(pc["inv"][i, j + 1]) for j, s in enumerate(invs)},
                }, m.tables))
                for i, sc in enumerate(scenarios)
            ]  # fmt: skip
            # a new unit: one piece, its covariates the same throughout
            self._occasion_params = {**{s: NEVER for s in switches}, **{s: 0.0 for s in invs}}
        elif per_occ:
            env0 = values(jnp.asarray(self.x0, dtype=jnp.float64))
            model, switches = _occasion_model(
                model, per_occ, n_occ, {n: float(env0[n][0]) for n in per_occ}
            )
            scenarios = [
                sc.replace(params=E.merged(sc.params, {
                    s: float(u.starts[j]) if j < len(u.starts) else NEVER
                    for j, s in enumerate(switches)
                }, m.tables))
                for sc, u in zip(scenarios, units, strict=True)
            ]  # fmt: skip
            self._occasion_params = {s: NEVER for s in switches}  # a new unit: one occasion
        else:
            self._occasion_params = {}
        self._model = model
        wrt = sim_wrt
        self._wrt = tuple(wrt)
        if unvalued:
            env0 = values(jnp.asarray(self.x0, dtype=jnp.float64))
            scenarios = [
                sc.replace(params=E.merged(
                    sc.params, {n: float(env0[n][i]) for n in unvalued}, m.tables
                ))
                for i, sc in enumerate(scenarios)
            ]  # fmt: skip

        # ---- experiments where some dose and others do not: TenQSP wants every scenario
        # to say what it doses, so an undosed experiment gets an empty regimen. A scenario
        # without one means "the model's own doses", which only differs when the model
        # declares doses itself; then the undosed experiment must say so.
        from tenqsp.simulate import MODEL_DOSES

        if any(sc.regimen is not MODEL_DOSES for sc in scenarios):
            plain = [sc for sc in scenarios if sc.regimen is MODEL_DOSES]
            if plain and getattr(model, "_doses", ()):
                who = sorted({str(u.experiment) for u, sc in zip(units, scenarios, strict=True)
                              if sc.regimen is MODEL_DOSES})  # fmt: skip
                raise ProblemError(
                    [
                        (
                            f"the model doses itself, and experiment{'' if len(who) == 1 else 's'} "
                            f"{', '.join(who)} give{'s' if len(who) == 1 else ''} no doses line while "
                            f"others do: a fit cannot mix the model's own doses with the data's. Add a "
                            f"doses line to every experiment, or take the model's doses out."
                        )
                    ]
                )
            scenarios = [sc if sc.regimen is not MODEL_DOSES
                         else sc.replace(regimen=tq.Regimen()) for sc in scenarios]  # fmt: skip

        # ---- the batched simulation
        outputs = problem._outputs()
        sim_opts = {"rtol": float(opts.get("rtol", 1e-6))}
        if opts.get("atol") is not None:
            sim_opts["atol"] = float(opts["atol"])
        sim = model.simulator(outputs=list(outputs), **sim_opts)
        self._sim, self._scenarios, self._units = sim, scenarios, units
        # the tolerances of every compiled call, as an input (so the doctor reruns a compiled
        # function at tighter ones without a new compile): the problem's, and ``_tol`` those
        # of the call being traced (``_tolerant``)
        self._tol0 = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in sim_opts.items()}
        # the step limit is an input too: STEP_MAX until a run at the starts has been counted
        # (``limit_steps``, from the fit's first evaluation: no run or compile of its own)
        self.max_steps = STEP_MAX
        self._tol0["max_steps"] = jnp.asarray(STEP_MAX, dtype=jnp.int64)
        self._tol = None
        self._values_only = False  # the call being traced is not differentiated (``_tolerant``)
        self._fs_values = None  # the units' simulation without derivatives (``values_only``)
        self._steps = None  # the steps of the run being traced (``_run``)
        self._wrt_arg = list(wrt) or [next(iter(m.params))]
        # check=False: the fit's own compiled functions run the units (a check at build time
        # would compile the batch a second time); a start that does not run is drawn again
        self._fs, self.backend = _batch_function(
            sim, scenarios, self._wrt_arg, opts.get("backend", "auto")
        )
        if not wrt:  # nothing reaches the model: still one function, at its own values
            self._model_params = lambda x, Z=None, covariates=None: jnp.asarray(self._fs.x0)

        # ---- links: predictions at the measurements, data, censoring, error model
        errors = {_key(e.lhs): e.model for e in problem._errors}
        written = {_key(w.lhs): w.density for w in problem._likelihoods}
        self.written = bool(written)
        self._fixed = {k: float(v) for k, v in fixed.items()}
        self._base = {k: float(v) for k, v in base.items()}
        self._index = index
        links = []
        for lhs, _, _ in problem._plan().links:
            f = tq.formula(bare(lhs))  # without its experiment: log10(bact)@mice
            names = list(f.names)
            transformed = "".join(bare(lhs).split()) not in outputs and needs_floor(bare(lhs))
            n_max = max((len(u.observations[lhs].times) for u in units if lhs in u.observations),
                        default=0)  # fmt: skip
            idx = np.zeros((n_units, n_max), np.int64)
            dv = np.zeros((n_units, n_max))
            valid = np.zeros((n_units, n_max), bool)
            limit = np.full((n_units, n_max), np.nan)
            lower = np.full((n_units, n_max), np.nan)  # NaN: no lower limit (M3)
            cens = np.zeros((n_units, n_max), bool)
            for i, u in enumerate(units):
                o = u.observations.get(lhs)
                if o is None:
                    continue
                k = len(o.times)
                idx[i, :k] = np.searchsorted(np.asarray(u.scenario.times), o.times)
                dv[i, :k] = o.values
                valid[i, :k] = True
                if o.below is not None:
                    limit[i, :k] = o.below
                    cens[i, :k] = o.censored
                    if o.above is not None:
                        lower[i, :k] = o.above
            censored = valid & cens
            dv = np.where(censored, 0.0, dv)  # a censored value is not read (NaN for text)
            density = written.get(_key(lhs))
            model = errors.get(_key(lhs))
            sd_args = (
                []
                if model is None
                else [
                    ("const", float(a.value))
                    if isinstance(a, Fixed)
                    else ("const", float(fixed[a]))
                    if isinstance(a, str) and a in fixed
                    else ("x", index[a if isinstance(a, str) else f"{lhs}.{q}"])
                    for q, a in zip(model.quantities, model.args, strict=True)
                ]
            )
            dens = None
            if isinstance(density, str):
                df_ = E.formula(density)
                dens = ("formula", df_.jax(list(df_.names)), df_.names)
            elif density is not None:
                dens = ("function", density, ())
            links.append(
                dict(
                    lhs=lhs,
                    fn=f.jax(names),
                    names=names,
                    transformed=transformed and dens is None,
                    density=dens,
                    idx=jnp.asarray(idx),
                    dv=jnp.asarray(dv),
                    obs=jnp.asarray(valid & ~censored),
                    cens=jnp.asarray(censored),
                    limit=jnp.asarray(np.where(censored, limit, 0.0)),
                    has_lower=jnp.asarray(censored & np.isfinite(lower)),
                    lower=jnp.asarray(np.where(censored & np.isfinite(lower), lower, 0.0)),
                    error=None if model is None else model.name,
                    sd_args=sd_args,
                    n=int(valid.sum()),
                    n_censored=int(censored.sum()),
                )
            )
        self._links = links
        self.n_observations = sum(lk["n"] for lk in links)
        self.n_censored = sum(lk["n_censored"] for lk in links)
        jitted = jax.jit(self._tolerant(self._minus2ll))
        self._jit = lambda x, tol=None: jitted(x, tol=self._tol0 if tol is None else tol)

    # ------------------------------------------------------------------ the function
    def _run(self, P):
        """The batched simulation at the units' model parameters ``P``, at the tolerances of
        the call being traced (the problem's outside ``_tolerant``). The run's steps are kept
        in ``_steps`` for the function being traced to return (``steps_of``)."""
        # nothing differentiates this call: the solves without derivatives (``values_only``)
        fs = self._fs_values if self._values_only and self._fs_values is not None else self._fs
        out, self._steps = fs(P, **(self._tol or {}), with_steps=True)
        return out

    def values_only(self) -> None:
        """Build the units' simulation without derivatives, which calls traced with
        ``_tolerant(..., values=True)`` use (built here, outside any trace)."""
        if self._fs_values is None:
            self._fs_values, _ = _batch_function(
                self._sim, self._scenarios, self._wrt_arg, self.backend, derivatives=False
            )

    def steps_of(self, fn):
        """``fn`` returning ``(its value, the most steps any unit's run took)``, for a
        function whose value runs the units once (as -2LL does)."""

        def both(*args):
            v = fn(*args)
            return v, jnp.max(self._steps)

        return both

    def compiled_u(self, sc, *, residuals: bool = False):
        """The one compiled function of a fit on the scales ``sc`` (built once per scales):
        ``f(u, tol=None)`` -> ``(-2LL, its gradient, the most steps of the run)`` (or, with
        ``residuals``, ``(the residuals, their Jacobian, steps)``), ``tol`` the tolerances
        and step limit (the problem's by default). The fit, its final values, the standard
        errors and the doctor's checks all call it: each separate ``jax.jit`` of the model
        traces the solver again (seconds), even when the compiled code comes from the
        cache."""
        from .optimize import to_x

        key = (tuple(tuple(s) for s in sc), residuals)
        cache = self.__dict__.setdefault("_compiled_u", {})
        if key not in cache:
            if residuals:

                def res(u):
                    return self._residuals(to_x(u, sc))

                def fn(u):
                    r, most = self.steps_of(res)(u)
                    return r, jax.jacfwd(res)(u), most
            else:
                vg = jax.value_and_grad(
                    self.steps_of(lambda u: self._minus2ll(to_x(u, sc))), has_aux=True
                )

                def fn(u):
                    (v, most), g = vg(u)
                    return v, g, most

            jitted = jax.jit(self._tolerant(fn))
            cache[key] = lambda u, tol=None: jitted(
                jnp.asarray(u, dtype=jnp.float64), tol=self._tol0 if tol is None else tol
            )
        return cache[key]

    def limit_steps(self, most) -> None:
        """Limit each solve to STEP_FACTOR times ``most`` steps (the most a unit took at the
        starts), at least STEP_FLOOR and at most STEP_MAX: a trial point far out of range
        (an optimizer's k = 1e133) can need millions of steps, and such a run then fails (NaN,
        a rejected point) in seconds instead of running for hours. An input of every compiled
        function: nothing is compiled again."""
        self.max_steps = int(min(STEP_MAX, max(STEP_FLOOR, STEP_FACTOR * int(most))))
        self._tol0["max_steps"] = jnp.asarray(self.max_steps, dtype=jnp.int64)

    def _tolerant(self, fn, values: bool = False):
        """``fn`` with one more keyword input, ``tol`` ({"rtol": ..., "atol": ...} as
        arrays): every simulation inside runs at those tolerances. For ``jax.jit``: a call
        at other tolerances reuses the compiled function. ``values=True``: ``fn`` is never
        differentiated, so its simulations run without derivatives (values agree with the
        derivative-carrying runs to the solver's tolerance)."""

        def at(*args, tol):
            before = self._tol, self._values_only
            self._tol, self._values_only = tol, values
            try:
                return fn(*args)
            finally:
                self._tol, self._values_only = before

        return at

    def tighter(self, factor: float) -> dict:
        """The problem's tolerances divided by ``factor`` (atol only when the problem sets
        it), in the form ``tol`` takes."""
        return {k: (v / factor if k in ("rtol", "atol") else v) for k, v in self._tol0.items()}

    def predictions(self, x) -> dict:
        """Each link's prediction at its measurements: ``{lhs: (units, measurements)}``, on
        the link's scale (0 where a unit has fewer measurements)."""
        return self._predictions(x, self._run(self._model_params(x)))

    def _predictions(self, x, out) -> dict:
        result = {}
        for lk in self._links:
            vals = [out[n] for n in lk["names"]]
            if lk["transformed"]:
                vals = [_floor(v, self.floor) for v in vals]
            pred = lk["fn"](*vals)  # (units, times)
            safe = jnp.where(jnp.asarray(self._fs.mask), pred, 0.0)
            result[lk["lhs"]] = jnp.take_along_axis(safe, lk["idx"], axis=1)
        return result

    def curves(self, x, times, Z=None) -> dict:
        """Each link's prediction at ``times`` (one grid, the same for every unit), for
        every unit: ``{lhs: (units, times)}``, on the link's scale; ``Z``: the units' normal
        scores (None: the typical unit, scores 0). One more build of the model (the times
        are new)."""
        times = tuple(float(t) for t in np.asarray(times))
        fs = self._sim.function([s.replace(times=times) for s in self._scenarios],
                                wrt=self._wrt_arg)  # fmt: skip
        x = jnp.asarray(x, dtype=jnp.float64)
        P = self._model_params(x, None if Z is None else jnp.asarray(Z))
        out = fs(P)
        result = {}
        for lk in self._links:
            vals = [out[n] for n in lk["names"]]
            if lk["transformed"]:
                vals = [_floor(v, self.floor) for v in vals]
            result[lk["lhs"]] = np.asarray(lk["fn"](*vals))
        return result

    def _sd(self, lk, x, f):
        a = [v if kind == "const" else x[v] for kind, v in lk["sd_args"]]
        g = jnp.sqrt(f * f + self.floor**2)
        if lk["error"] == "additive":
            return jnp.broadcast_to(a[0], f.shape)
        if lk["error"] == "proportional":
            return a[0] * g
        if lk["error"] == "combined":
            return jnp.sqrt(a[0] ** 2 + (a[1] * g) ** 2)
        if lk["error"] == "combined1":
            return a[0] + a[1] * g
        return a[0] * g ** a[1]  # power

    def _values(self, x) -> dict:
        """Every estimated and fixed quantity and model parameter by name (for a written
        likelihood)."""
        return {**self._base, **self._fixed, **{n: x[i] for n, i in self._index.items()}}

    def terms(self, x) -> dict:
        """Each measurement's contribution to -2 log-likelihood: ``{lhs: (units,
        measurements)}`` (0 for padding)."""
        x = jnp.asarray(x, dtype=jnp.float64)
        return self._terms(x, self._run(self._model_params(x)))

    def _link_terms(self, lk, x, f):
        """-2 log-density of each measurement of a link given its prediction ``f`` (an error
        model; 0 for padding)."""
        sd = self._sd(lk, x, f)
        z = (lk["dv"] - f) / sd
        normal = z * z + 2.0 * jnp.log(sd) + _LOG_2PI
        m3 = _censored_term(lk, f, sd)
        return jnp.where(lk["obs"], normal, 0.0) + jnp.where(lk["cens"], m3, 0.0)

    def _link_local(self, lk, x, f):
        """For the Laplace approximation, per measurement: -2 log-density, its derivative by
        the prediction, and the Fisher information of the prediction in -log-density
        (measured: 1/sd^2 + 2 (d log sd/df)^2; censored: the Gauss-Newton term of
        sqrt(-2 log Phi))."""
        ones = jnp.ones_like(f)
        term, dterm = jax.jvp(lambda g: self._link_terms(lk, x, g), (f,), (ones,))
        _, dlogsd = jax.jvp(lambda g: jnp.log(self._sd(lk, x, g)), (f,), (ones,))
        sd = self._sd(lk, x, f)
        r = jnp.sqrt(jnp.maximum(term, 1e-300))
        info = jnp.where(lk["obs"], 1.0 / sd**2 + 2.0 * dlogsd**2, 0.0) + jnp.where(
            lk["cens"], (dterm / (2.0 * r)) ** 2, 0.0
        )
        return term, dterm, info

    def _terms(self, x, sim) -> dict:
        preds = self._predictions(x, sim)
        out = {}
        mask = jnp.asarray(self._fs.mask)
        for lk in self._links:
            f = preds[lk["lhs"]]
            if lk["density"] is not None:
                kind, fn, names = lk["density"]
                values = self._values(x)
                if kind == "formula":
                    at = {
                        n: jnp.take_along_axis(jnp.where(mask, sim[n], 0.0), lk["idx"], axis=1)
                        for n in lk["names"]
                    }
                    args = [
                        lk["dv"] if n == "DV" else at[n] if n in at else values[n] for n in names
                    ]
                    logd = fn(*args)
                else:
                    logd = fn(lk["dv"], f, values)
                out[lk["lhs"]] = jnp.where(lk["obs"], -2.0 * logd, 0.0)
                continue
            out[lk["lhs"]] = self._link_terms(lk, x, f)
        return out

    @property
    def sum_of_squares(self) -> bool:
        """Whether -2LL is a sum of squares up to a constant of the data: every link has an
        additive error of known sd. An estimated sd, an sd that changes with the prediction
        (proportional, combined, power: ``2 log sd`` changes with the parameters) or a
        written likelihood make it not one."""
        return all(
            lk["density"] is None
            and lk["error"] == "additive"
            and all(kind == "const" for kind, _ in lk["sd_args"])
            for lk in self._links
        )

    def _residuals(self, x):
        """-2LL as a sum of squares, up to a constant of the data, when ``sum_of_squares``:
        ``(DV - f)/sd`` per measured value, ``sqrt(-2 log Phi(...))`` per censored one.
        Flat, padding 0."""
        x = jnp.asarray(x, dtype=jnp.float64)
        preds = self.predictions(x)
        parts = []
        for lk in self._links:
            f = preds[lk["lhs"]]
            sd = self._sd(lk, x, f)
            z = jnp.where(lk["obs"], (lk["dv"] - f) / sd, 0.0)
            m3 = _censored_term(lk, f, sd)
            m3 = jnp.where(lk["cens"], jnp.sqrt(jnp.maximum(m3, 1e-300)), 0.0)
            parts += [z.ravel(), m3.ravel()]
        return jnp.concatenate(parts)

    def m2ll_from_residuals(self, x) -> float:
        """With ``sum_of_squares``: -2LL minus the sum of the squared residuals, a constant of
        the data (each measured value's ``2 log sd + log 2 pi``; a censored one's term is its
        squared residual). No solver runs."""
        out = 0.0
        for lk in self._links:
            sd = float(np.asarray(self._sd(lk, jnp.asarray(x), jnp.zeros(()))))
            out += float(lk["n"] - lk["n_censored"]) * (2.0 * math.log(sd) + _LOG_2PI)
        return out

    def _minus2ll(self, x):
        return sum(jnp.sum(t) for t in self.terms(x).values())

    def __call__(self, x):
        x = jnp.asarray(x, dtype=jnp.float64)
        if x.shape != (len(self.names),):
            raise ValueError(f"x has {len(self.names)} entries ({list(self.names)}).")
        return self._jit(x)

    def status(self, x) -> dict:
        """``{unit: "ok" or why its run failed}``."""
        st = self._fs.status(
            self._model_params(jnp.asarray(x, dtype=jnp.float64)), **self._tol0
        )  # the fit's tolerances and step limit
        return dict(zip(self.units, st, strict=True))

    def shrinkage(self, Z) -> dict[str, float]:
        """1 - SD of the units' scores (n - 1), per varying quantity; for one that varies
        between occasions also ``"CL between occasions"``: 1 - SD of the occasions' scores
        (those the units have, pooled; NONMEM's shrinkage of an IOV ETA with SAME)."""
        Z = np.asarray(Z, float)
        out = {}
        for k, (name, _) in enumerate(self.varying):
            z = Z[self.active[:, k], k]
            out[name] = float(1.0 - np.std(z, ddof=1)) if len(z) > 1 else float("nan")
        q, m = len(self.varying), len(self.iov)
        for j, name in enumerate(self.iov):
            cols = [q + o * m + j for o in range(self.n_occasions)]
            z = Z[:, cols][self.active[:, cols]]
            out[f"{name} between occasions"] = (
                float(1.0 - np.std(z, ddof=1)) if len(z) > 1 else float("nan")
            )
        if self.groups is not None and Z.shape[1] > self.n_scores:
            from .groups import shrinkage

            out.update(shrinkage(self, Z))  # per level: CL@STUDY
        return out

    def occasion_values(self, x, Z) -> dict:
        """With occasions: each unit's value of each quantity that varies between occasions,
        per occasion, ``{"CL@1": (units,), ...}`` (NaN where a unit has fewer occasions)."""
        out = {}
        x = jnp.asarray(x, dtype=jnp.float64)
        Z = jnp.asarray(Z, dtype=jnp.float64)
        q, m = len(self.varying), len(self.iov)
        for o in range(self.n_occasions):
            env = self._unit_values(x, Z, None, o)
            for j, name in enumerate(self.iov):
                on = self.active[:, q + o * m + j]
                out[f"{name}@{o + 1}"] = np.where(on, np.asarray(env[name]), np.nan)
        return out

    def unpack(self, x) -> dict[str, float]:
        """``x`` by name."""
        return dict(zip(self.names, (float(v) for v in np.asarray(x)), strict=True))

    def __repr__(self) -> str:
        cens = f", {self.n_censored} censored" if self.n_censored else ""
        return (
            f"<tenqsp_fit objective (-2 log-likelihood) of {list(self.names)}: "
            f"{len(self.units)} unit{'s' * (len(self.units) != 1)}, "
            f"{self.n_observations} measurements{cens}>"
        )


def objective(problem):
    """-2 log-likelihood of ``problem`` as a JAX function of its estimated quantities (see
    ``Objective``): for an optimizer or sampler of your own. When parameters vary between
    units, the Laplace approximation of it (see ``tenqsp_fit.laplace.Laplace``)."""
    problem = problem._lowered()  # several experiments: as one problem
    if problem._varying():
        from .nested import laplace_objective

        return laplace_objective(problem)
    return Objective(problem)
