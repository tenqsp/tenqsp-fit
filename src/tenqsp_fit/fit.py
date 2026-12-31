# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""``tf.fit(problem)``: fit a problem by its method (``method optimize`` in the text, or
``method=`` here to override)."""

from __future__ import annotations

from .errors import nearest
from .likelihood import Objective
from .problem import METHODS

__all__ = ["fit"]


def fit(problem, *, method: str | None = None, progress: str | None = None,
        auto: bool = False):  # fmt: skip
    """Fit ``problem``: ``result = tf.fit(problem)``. ``method`` overrides the problem's
    (``"optimize"``, ``"laplace"``, ``"saem"``, ``"nuts"``, ``"vi"``, ``"smc"``, ``"auto"``);
    ``progress``
    (``"text"``, ``"plot"`` or ``"none"``) the problem's ``options progress`` (default: the
    live plot in a notebook, the text elsewhere). Returns a ``Result``; the doctor's
    findings (``result.doctor()``) end its printout.

    ``auto=True`` routes and then runs what the routing recommends, in one call -- the same
    as ``tf.fit(problem, method="auto").proceed()``. The recommendation is still on the
    result, as ``result.routing``, so what was chosen and why is never lost."""
    from .doctor import examine

    if auto:
        routed = fit(problem, method="auto", progress=progress)
        return routed.proceed() if routed.routing.method else routed
    result = _fit(problem, method=method, progress=progress)
    if getattr(result, "routing", None) is not None:
        return result  # method auto has examined its own stage-1 fit already
    shown = progress or problem._options.get("progress")
    say = (lambda text: None) if shown == "none" else (lambda text: print(text, flush=True))
    result._doctor = examine(result, say=say)
    return result


def _fit(problem, *, method=None, progress=None, with_se: bool = True):
    problem = problem._lowered()  # several experiments: as one problem
    if method is not None and method not in METHODS:
        raise ValueError(f"unknown method '{method}'.{nearest(method, METHODS)} Methods: "
                         f"{', '.join(METHODS)}.")  # fmt: skip
    if method is not None and problem._method is None:  # method= stands for the method line
        problem = _with_method(problem, method)
    problem.check()
    name = method or problem._method.name
    if name not in METHODS:
        raise ValueError(f"unknown method '{name}'.{nearest(name, METHODS)} Methods: "
                         f"{', '.join(METHODS)}.")  # fmt: skip
    if progress is not None and progress not in ("text", "plot", "none"):
        raise ValueError(f"progress is 'text', 'plot' or 'none', got {progress!r}.")
    varying = [d.name for d in problem._varying()]
    if name == "auto":
        from .routing import fit_auto

        return fit_auto(problem, progress=progress)
    if name == "optimize" and varying:
        raise ValueError(
            f"method optimize fits one set of parameters, but {', '.join(varying)} vary "
            "between units; use method laplace."
        )
    if name in ("laplace", "saem") and not varying:
        raise ValueError(f"method {name} is for parameters that vary between units, and none "
                         "does; use method optimize.")  # fmt: skip
    if name == "nuts":
        from .nuts import fit_nuts

        if method is not None and method != problem._method.name:
            problem = _with_method(problem, "nuts")
        return fit_nuts(problem, progress=progress)
    if name == "vi":
        from .vi import fit_vi

        if method is not None and method != problem._method.name:
            problem = _with_method(problem, "vi")
        return fit_vi(problem, progress=progress)
    if name == "smc":
        from .smc import fit_smc

        if method is not None and method != problem._method.name:
            problem = _with_method(problem, "smc")
        return fit_smc(problem, progress=progress)
    if name == "laplace":
        from .laplace import fit_laplace
        from .nested import laplace_objective

        return fit_laplace(problem, laplace_objective(problem), progress=progress, with_se=with_se)
    if name == "saem":
        from .nested import laplace_objective
        from .saem import fit_saem

        if method is not None and method != problem._method.name:
            problem = _with_method(problem, "saem")
        return fit_saem(problem, laplace_objective(problem), progress=progress,
                        with_se=with_se)  # fmt: skip
    if name != "optimize":
        raise NotImplementedError(f"method {name} is not available yet.")
    from .optimize import fit_optimize

    return fit_optimize(problem, Objective(problem), progress=progress, with_se=with_se)


def _with_method(problem, name):
    """A copy of ``problem`` whose method is ``name`` (its own options dropped)."""
    from .results import _copy

    p = _copy(problem)
    p._method = None
    p.method(name)
    p.check()
    return p
