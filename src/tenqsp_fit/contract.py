# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""The likelihood contract: what each observed output's likelihood assumes, declared so that it
can be read, and later checked, before sources are combined.

For each link (``observe lhs = column``) it declares

- (a) its sampling unit: what one term of the likelihood is (today an observation, one row of
  the data; summary records come later);
- (b) the dependence it assumes: residuals independent, and within a unit correlated only
  through the unit's values when parameters vary between units (and between occasions);
- (c) the likelihood itself: the error model, on which scale, censoring, the smooth floor, and
  whether it is exact given the units' values;
- (d) the effective sample size: the measurements it uses (censored ones counted, those left
  out by ``ignore`` not), in how many units.

``problem.likelihood_contract()`` gives the declarations; the passport adds the method's line:
how the whole likelihood is computed (exact, or which approximation). The declarations are
recorded only: nothing is refused on their account yet."""

from __future__ import annotations

import dataclasses

METHODS = {
    "optimize": "-2LL exact: one set of values for all the data, no values of units to "
    "integrate over",
    "laplace": "-2LL by the Laplace approximation (FOCE-I) over the units' values: approximate",
    "saem": "estimates by stochastic approximation EM (the exact likelihood, by Monte Carlo); "
    "-2LL by importance sampling: approximate, with Monte Carlo error",
    "nuts": "the joint posterior of the quantities and the units' values, exact up to the "
    "solver's tolerance, sampled by NUTS",
    "vi": "the same joint posterior as nuts, approximated by one fitted normal shape "
    "(variational inference): approximate, and running longer does not make it exact; "
    "result.pareto_k says how good the approximation is",
    "smc": "the same joint posterior as nuts, carried from the quantities' priors to the "
    "posterior by sequential Monte Carlo: exact up to Monte Carlo error, with the modes "
    "(result.clusters) and the evidence (result.log_evidence) the others do not give",
    "auto": "whatever the cheap method that suits the data answers -- method optimize, or "
    "method laplace where parameters vary -- together with a recommendation of what to run "
    "next (result.routing). The recommendation is evidence about the fit, not a fit",
}


@dataclasses.dataclass
class LikelihoodContract:
    """The likelihood contract: ``links``, one dict per observed output (``link``,
    ``sampling unit``, ``dependence``, ``likelihood``, ``measurements``, ``censored``,
    ``units``, ``effective sample size``), and ``whole``, how the whole likelihood is computed
    (after a fit; None before). ``lines()`` gives it as text, as the passport shows it."""

    links: list
    whole: str | None = None

    def lines(self) -> list[str]:
        out = []
        for d in self.links:
            out.append(f"{d['link']}: sampling unit {d['sampling unit']}; "
                       f"effective sample size {d['effective sample size']}")  # fmt: skip
            out.append(f"  dependence: {d['dependence']}")
            out.append(f"  likelihood: {d['likelihood']}")
        if self.whole:
            out.append(f"whole problem: {self.whole}")
        return out

    def to_dict(self) -> dict:
        return {"links": [dict(d) for d in self.links], "whole problem": self.whole}

    def __repr__(self) -> str:
        return "\n".join(["Likelihood contract", *self.lines()])


def contract(problem, method: str | None = None) -> LikelihoodContract:
    """The likelihood contract of ``problem``; with ``method``, also the whole problem's line."""
    from .distributions import ERROR_FORMS
    from .problem import _key, _Observe

    units = problem.units()
    observables = set(problem._m.observables)
    errors = {_key(e.lhs): e.model for e in problem._errors}
    written = {_key(e.lhs) for e in problem._likelihoods}
    censors = {_key(c.lhs): c for c in problem._censors}
    floored = (problem._near_zero() or "") != ""
    varying = [d.name for d in problem._varying()]
    occasions = [d.name for d in problem._between_occasions()]
    if varying:
        dependence = ("residuals independent given the unit's values; within a unit, correlated "
                      f"through its values ({', '.join(varying)})")  # fmt: skip
        if occasions:
            dependence += f", and within an occasion through ({', '.join(occasions)})"
    else:
        dependence = "residuals independent"
    links = []
    for x in problem._links:
        if not isinstance(x, _Observe):
            continue
        key = _key(x.lhs)
        obs = [u.observations[x.lhs] for u in units if x.lhs in u.observations]
        n = int(sum(len(o.times) for o in obs))
        cens = int(sum(int(o.censored.sum()) for o in obs if o.censored is not None))
        scale = "" if key in observables else f" on the scale of {x.lhs}"
        if key in written:
            what = (f"the log-density written (likelihood {x.lhs}){scale}; exact or not as "
                    "written (not checked)")  # fmt: skip
            link_dependence = "as the written log-density assumes (not checked)"
        else:
            e = errors.get(key)
            err = f"normal residuals{scale}, {e.name} ({ERROR_FORMS[e.name]})" if e else "none"
            c = censors.get(key)
            if c is not None:
                err += "; censored measurements " + (
                    "between two limits by the normal CDF"
                    if c.above is not None
                    else "below the limit by the normal CDF (M3)"
                )
            uses_f = e is not None and e.name != "additive"
            if floored and (scale or uses_f):
                err += "; predictions kept above 0 by a smooth floor"
            what = err + "; exact given the units' values" if varying else err + "; exact"
            link_dependence = dependence
        ids = sum(1 for o in obs if len(o.times))
        size = f"{n} measurements" + (f" in {ids} units" if problem._unit else "")
        links.append({
            "link": f"{x.lhs} = {x.column}" + (f" where {x.where}" if x.where else ""),
            "sampling unit": "observation (one row of the data)",
            "dependence": link_dependence,
            "likelihood": what,
            "measurements": n,
            "censored": cens,
            "units": ids,
            "effective sample size": size + (f", {cens} censored" if cens else ""),
        })  # fmt: skip
    whole = None if method is None else METHODS.get(method, method)
    return LikelihoodContract(links, whole)
