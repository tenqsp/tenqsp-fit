# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""The grid audit of a model with continuous axes (a PDE): ``result.grid_audit()``.

A field on an axis is solved on cells; a coarse grid gives slightly wrong predictions, and a
fit absorbs the error into the estimates (as a misspecified model would). The audit solves the
model again on a grid ``factor`` times finer in every continuous axis, at the estimates and at
``draws`` points from what the fit knows (posterior draws after ``nuts``, the estimates'
normal approximation otherwise), and reports:

- **the predictions:** per link, the largest change at a measurement over the residual SD
  there, over the estimates and the draws (and at the estimates alone); above 0.2 the grid is
  too coarse for the data;
- **named predictions** (the problem's ``predict`` lines): the largest relative change, above
  ``tolerance``;
- **-2LL** at the estimates on each grid, a change above 0.2 (0.1 in log-density) flagged,
  and, for one set of parameters, the change of the gradient at the estimates, as the move of
  the estimates it implies (one Newton step with the fit's curvature, in standard errors;
  0.2 or more flagged): a relative change of a gradient that is near 0 at the estimates says
  little, the move it implies says what it does to the answer;
- with ``refit=True``, the estimates refitted on the refined grid, each one's move in
  standard errors (one or more is flagged); when other checks flag the grid but no estimate
  moves by one SE, the report says the estimates stand;
- TenQSP's accuracy notes for the working grid (``m.diagnostics()``).

The refined model is the working one written out (``m.to_text()``) and read back with more
cells; a model that cannot be (cells given by ``faces=``, or built in Python from pieces the
text cannot hold) needs a builder: ``problem.refine(lambda cells: build(cells))``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

PRED_LIMIT = 0.2  # change in a prediction over the residual SD
M2LL_LIMIT = 0.2  # change in -2LL (0.1 in log-density)
GRAD_LIMIT = 0.2  # the move of the estimates the gradient's change implies, in SEs
SE_LIMIT = 1.0  # a refitted estimate moving this many standard errors


def continuous_axes(model) -> dict[str, int]:
    """The continuous axes of a TenQSP model and their cell counts."""
    return {a.name: len(a.faces) - 1 for a in model.to_ir().axes if a.type == "continuous"}


def refined_model(problem, cells: dict[str, int]):
    builder = getattr(problem, "_refine", None)
    if builder is not None:
        return builder(dict(cells))
    import tenqsp as tq

    try:
        return tq.Model.from_text(problem.model.to_text(), cells=dict(cells))
    except Exception as e:  # noqa: BLE001 - say what to do instead
        raise ValueError(f"grid_audit: the model could not be rebuilt with more cells ({e}); "
                         "give a builder: problem.refine(lambda cells: build(cells)), cells "
                         "a dict of cell counts by axis.") from None  # fmt: skip


def _with_model(problem, model):
    from .problem import _ModelInfo
    from .results import _copy

    p = _copy(problem)
    p.model = model
    p._m = _ModelInfo(model)
    return p


@dataclass
class GridAudit:
    """``result.grid_audit()``: see the module. ``flagged``: the findings over a limit."""

    cells: dict
    refined: dict
    points: int
    links: list = field(default_factory=list)  # (link, max change / SD, where, at estimates)
    summaries: list = field(default_factory=list)  # (name, max relative change)
    m2ll: tuple = ()  # (working, refined)
    gradient: float | None = None
    moves: list = field(default_factory=list)  # (name, estimate, refitted, move in SE)
    notes: list = field(default_factory=list)
    tolerance: float = 0.01

    @property
    def flagged(self) -> list[str]:
        out = [f"{k}: predictions move by up to {v:.2g} residual SD ({w})"
               for k, v, w, _ in self.links if v > PRED_LIMIT]  # fmt: skip
        out += [f"{k}: moves by up to {v:.2%}" for k, v in self.summaries if v > self.tolerance]
        if self.m2ll and abs(self.m2ll[1] - self.m2ll[0]) > M2LL_LIMIT:
            out.append(f"-2LL changes by {self.m2ll[1] - self.m2ll[0]:+.3g}")
        if self.gradient is not None and self.gradient >= GRAD_LIMIT:
            out.append(f"the gradient's change would move an estimate by {self.gradient:.2g} SE")
        out += [f"{n} moves by {m:.2g} SE when refitted" for n, _, _, m in self.moves
                if abs(m) >= SE_LIMIT]  # fmt: skip
        return out

    def lines(self) -> list[str]:
        grid = ", ".join(f"{a} {self.cells[a]} -> {self.refined[a]} cells" for a in self.cells)
        out = [f"grid audit: {grid}; at the estimates and {self.points - 1} draws"]
        for k, v, w, e in self.links:
            out.append(f"{k}: largest change {v:.2g} residual SD ({w}); at the estimates "
                       f"{e:.2g}" + ("  <- too coarse" if v > PRED_LIMIT else ""))  # fmt: skip
        for k, v in self.summaries:
            out.append(f"{k}: largest relative change {v:.2%}"
                       + ("  <- over the tolerance" if v > self.tolerance else ""))  # fmt: skip
        if self.m2ll:
            a, b = self.m2ll
            over = "  <- over 0.2" if abs(b - a) > M2LL_LIMIT else ""
            out.append(f"-2LL at the estimates: {a:.6g} (working), {b:.6g} (refined), change "
                       f"{b - a:+.3g}{over}")  # fmt: skip
        if self.gradient is not None:
            out.append(f"gradient at the estimates: its change would move an estimate by up to "
                       f"{self.gradient:.2g} SE (one Newton step)"
                       + ("  <- 0.2 or more" if self.gradient >= GRAD_LIMIT else ""))  # fmt: skip
        for n, a, b, m in self.moves:
            out.append(f"refitted {n}: {a:.5g} -> {b:.5g} ({m:+.2g} SE)")
        verdict = ("the working grid is fine for these data" if not self.flagged
                   else "the working grid is too coarse: " + "; ".join(self.flagged))  # fmt: skip
        out.append(verdict)
        if self.flagged and self.moves and all(abs(m) < SE_LIMIT for *_, m in self.moves):
            worst = max(abs(m) for *_, m in self.moves)
            out.append(f"the refitted estimates move by at most {worst:.2g} SE: the estimates "
                       "stand; predictions away from them, or the -2LL, need the finer "
                       "grid")  # fmt: skip
        return out + [f"TenQSP: {s}" for s in self.notes]

    def to_dict(self) -> dict:
        return {"cells": dict(self.cells), "refined": dict(self.refined), "points": self.points,
                "links": [list(x) for x in self.links], "summaries": [list(x) for x in
                                                                      self.summaries],
                "m2ll": list(self.m2ll), "gradient": self.gradient,
                "moves": [list(x) for x in self.moves], "flagged": self.flagged}  # fmt: skip

    def __repr__(self) -> str:
        return "\n".join(self.lines())


def _preds_and_sd(obj, x, Z):
    cond = getattr(obj, "_cond", obj)
    xj = jnp.asarray(x, dtype=jnp.float64)
    P = cond._model_params(xj, None if Z is None else jnp.asarray(Z))
    out = cond._predictions(xj, cond._run(P))
    res = {}
    for lk in cond._links:
        f = np.asarray(out[lk["lhs"]], float)
        m = np.asarray(lk["obs"], bool) | np.asarray(lk["cens"], bool)
        sd = np.asarray(cond._sd(lk, xj, jnp.asarray(f)), float) if lk["error"] else np.ones_like(f)
        res[lk["lhs"]] = (f, sd, m)
    return res


def grid_audit(result, *, factor: int = 2, draws: int = 20, tolerance: float = 0.01,
               refit: bool = False, seed: int = 0) -> GridAudit:  # fmt: skip
    """See the module."""
    from .likelihood import objective
    from .predict import _fit_draws

    if not isinstance(factor, int) or isinstance(factor, bool) or factor < 2:
        raise ValueError(f"grid_audit: factor is a whole number from 2, got {factor!r}.")
    problem = result.problem
    cells = continuous_axes(problem.model)
    if not cells:
        raise ValueError(f"grid_audit: {problem.name}'s model has no continuous axis; the "
                         "grid audit is for models with fields on axes (PDEs).")  # fmt: skip
    finer = {a: factor * n for a, n in cells.items()}
    p2 = _with_model(problem, refined_model(problem, finer))
    obj0 = result.objective
    obj2 = objective(p2)
    rng = np.random.default_rng(seed)
    X, _ = _fit_draws(result, draws + 1, rng)
    X = np.asarray(X, float)
    q = int(getattr(obj0, "q", 0) or 0)
    Z = np.asarray(result.modes, float) if q and getattr(result, "modes", None) is not None \
        else None  # fmt: skip
    audit = GridAudit(cells, finer, len(X), tolerance=tolerance)

    worst: dict = {}
    at_est: dict = {}
    for i, x in enumerate(X):
        a, b = _preds_and_sd(obj0, x, Z), _preds_and_sd(obj2, x, Z)
        for k in a:
            f0, sd, m = a[k]
            d = np.where(m, np.abs(b[k][0] - f0) / sd, 0.0)
            v = float(np.nanmax(d)) if d.size else 0.0
            if not math.isfinite(v):
                v = math.inf
            if i == 0:
                at_est[k] = v
            if v > worst.get(k, (-1.0, ""))[0]:
                u, j = np.unravel_index(int(np.nanargmax(d)), d.shape)
                units = getattr(obj0, "_cond", obj0).units
                where = (f"unit {getattr(units[u], 'id', u)}, " if len(units) > 1 else "") + (
                    f"measurement {j + 1}"
                )
                worst[k] = (v, ("the estimates" if i == 0 else f"draw {i}") + ", " + where)
    audit.links = [(k, v, w, at_est.get(k, math.nan)) for k, (v, w) in worst.items()]

    own = getattr(problem, "_summaries", [])
    if own:
        from . import summaries as SM

        chosen = SM.resolved(problem, list(own), "grid_audit")
        last = SM.last_time(problem)
        v0, _ = SM.compute(problem, obj0, X, "estimates", np.random.default_rng(seed), chosen,
                           covariates=None, who="grid_audit", last=last)  # fmt: skip
        v2, _ = SM.compute(p2, obj2, X, "estimates", np.random.default_rng(seed), chosen,
                           covariates=None, who="grid_audit", last=last)  # fmt: skip
        for s in chosen:
            a, b = np.asarray(v0[s.name], float), np.asarray(v2[s.name], float)
            rel = np.abs(b - a) / np.maximum(np.abs(a), 1e-300)
            audit.summaries.append((s.name, float(np.nanmax(rel)) if rel.size else 0.0))

    x0 = np.asarray(result.x, float)
    try:
        audit.m2ll = (float(obj0(x0)), float(obj2(x0)))
    except Exception as e:  # noqa: BLE001 - reported, the rest stands
        audit.notes.append(f"-2LL not compared: {e}")
    H = np.asarray(getattr(result, "hessian_u", np.nan), float)
    C = np.asarray(getattr(result, "cov_u", np.nan), float)
    if not q and H.ndim == 2 and C.ndim == 2 and np.all(np.isfinite(H)) and np.all(np.isfinite(C)):
        from .optimize import to_u, to_x

        sc = result.scales
        u0 = jnp.asarray(to_u(x0, sc))
        g0 = np.asarray(jax.grad(lambda u: obj0._minus2ll(to_x(u, sc)))(u0), float)
        g2 = np.asarray(jax.grad(lambda u: obj2._minus2ll(to_x(u, sc)))(u0), float)
        move = np.linalg.solve(H, g2 - g0) / np.sqrt(np.diag(C))
        audit.gradient = float(np.max(np.abs(move)))

    if refit:
        from .fit import fit
        from .loo import _with_starts

        names = list(result.names)
        p3 = _with_starts(p2, dict(zip(names, x0, strict=True)))
        p3._options = {**p3._options, "progress": "none", "starts": 1}
        r2 = fit(p3)
        se = result.table().set_index("quantity")["SE"]
        for n, a, b in zip(names, x0, np.asarray(r2.x, float), strict=True):
            s = float(se.get(n, math.nan))
            audit.moves.append((n, float(a), float(b), (b - a) / s if s > 0 else math.nan))
    try:
        rep = problem.model.diagnostics()
        audit.notes += [str(n) for n in list(getattr(rep, "notes", []))
                        + list(getattr(rep, "warnings", []))]  # fmt: skip
    except Exception:  # noqa: BLE001 - optional
        pass
    return audit
