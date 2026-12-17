# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""The passport: one document per fit saying what the data determine and
what they do not, with every default, the checks and how the run can be repeated.
``result.passport()``; ``print`` shows it as text, ``.markdown()`` as Markdown,
``.to_dict()`` as plain data (JSON); ``result.save(folder)`` writes ``passport.md`` and
``passport.json``.

Sections, in order: (1) the run, and the likelihood contract (each observed output's
sampling unit, dependence, likelihood and effective sample size, and how the whole likelihood
is computed); (2) each quantity: estimate, uncertainty, how
well it is determined, its profile's shape when one was computed, its prior and, for NUTS,
how much the data narrowed it; (3) ridges and the condition number; (4) the
doctor's findings; (5) the numerical checks; (6) named predictions, and the named prior
predictions of the problem when there are any;
(7) TenQSP's own reports: ``validate()``, ``diagnostics()`` at the estimate with how
well the ledger closed, and ``explain()`` with its numerical safeguards.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

__all__ = ["Passport", "passport"]

_NUMERICAL = ("tolerance check", "gradient check", "failed runs", "jumps in the model",
              "convergence", "tolerance and gradient checks")  # fmt: skip


def _data_lines(prov) -> list[str]:
    """The data file, its column map and the rows left out, from ``problem.provenance()``."""
    if not prov:
        return []
    if "experiments" in prov:  # several experiments: each one's data
        out = []
        for e, pr in prov["experiments"].items():
            out += [f"experiment {e}: {line}" for line in _data_lines(pr)]
        return out
    d, rows = prov["data"], prov["rows"]
    out = [f"data file {d['as written']} SHA-256 {d['sha256']}"]
    if d["column map"]:
        out.append("columns: " + ", ".join(f"{k}={v}" for k, v in d["column map"].items()))
    out.append(f"rows: {d['rows']}; measurements {rows['measurements']}, linked "
               f"{rows['linked']}; doses {rows['doses']}")  # fmt: skip
    for r in rows["left out"]:
        out.append(f"left out: {r['rows']} row(s) by {r['rule']}")
    return out


class Passport:
    """A fit's passport: ``sections`` (title, content) in order, ``data`` (the same as plain
    values); ``markdown()``, ``to_dict()``, ``save(path)``; ``print`` shows it as text."""

    def __init__(self, title: str, sections: list[tuple[str, object]], data: dict):
        self.title, self.sections, self.data = title, sections, data

    def to_dict(self) -> dict:
        """The passport as plain values (numbers, text, lists, dicts), for JSON."""
        return self.data

    def markdown(self) -> str:
        """The passport as Markdown (tables as Markdown tables)."""
        out = [f"# {self.title}", ""]
        for title, content in self.sections:
            out += [f"## {title}", ""]
            if isinstance(content, pd.DataFrame):
                out += [_md_table(content), ""]
            else:
                out += [*(f"- {line}" for line in content), ""]
        return "\n".join(out)

    def save(self, path) -> None:
        """Write the passport: Markdown to ``path`` (``.md``) or plain data (``.json``)."""
        from pathlib import Path

        path = Path(path)
        if path.suffix == ".json":
            path.write_text(json.dumps(self.data, indent=2, default=_plain) + "\n",
                            encoding="utf-8")  # fmt: skip
        else:
            path.write_text(self.markdown() + "\n", encoding="utf-8")

    def __repr__(self) -> str:
        out = [self.title, "=" * len(self.title)]
        for title, content in self.sections:
            out += ["", title, "-" * len(title)]
            if isinstance(content, pd.DataFrame):
                out.append(content.to_string(index=False))
            else:
                out += list(content)
        return "\n".join(out)


def _plain(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return str(v)


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    rows = [" | ".join(_cell(v) for v in r) for r in df.itertuples(index=False)]
    return "\n".join([" | ".join(cols), " | ".join("---" for _ in cols), *rows])


def _cell(v) -> str:
    if isinstance(v, float):
        return "" if not math.isfinite(v) else f"{v:.4g}"
    return str(v).replace("|", "/")


# ----------------------------------------------------------------------------- building
def passport(result) -> Passport:
    """Build the passport of ``result`` (the doctor's findings, run if needed)."""
    from .results import run_record

    doctor = result.doctor()
    run = run_record(result)
    sections: list[tuple[str, object]] = []
    data: dict = {"run": run}

    # 1. the run
    p = result.problem
    opts = ", ".join(f"{k}={v}" for k, v in {**run["method options"], **run["options"]}.items())
    lines = [
        f"problem {p.name}: method {result.method} ({result.optimizer}), {result.status}",
        f"-2LL {result.m2ll:.4f} ({result.n_observations} measurements"
        + (f", {result.objective.n} units" if getattr(result, "modes", None) is not None else "")
        + ")",
        f"options: {opts or 'none written'} (rtol {p._options.get('rtol', 1e-6):g} unless written)",
        f"problem text (model and fit) SHA-256 {run['hashes']['problem.tq']}",
        *_data_lines(run.get("provenance")),
        f"data as read SHA-256 {run['hashes']['data.csv']}",
        "versions: " + ", ".join(f"{k} {v}" for k, v in run["versions"].items()),
        f"platform {run['platform']}; {run['seconds']:.0f} s",
        "all units run as one build of the model (TenQSP pads the shorter ones with slots at "
        "t = +inf; this changes the results by about the solver's tolerance)",
    ]
    near_zero = p._near_zero()
    if near_zero:
        lines.append(f"near zero: {near_zero}")
    if getattr(result, "with_priors", None) is not None:
        lines.append("written priors used: the estimates are the posterior mode")
    for f in getattr(p, "_factors", []):
        lines.append(
            f"prior factor {f.factor}: a soft constraint multiplied into the priors "
            f"of the quantities it reads, not the prior of {f.factor.expression}"
        )
    sections.append(("The run", lines))

    # the likelihood contract
    from .contract import contract

    lc = contract(p, result.method)
    sections.append(("Likelihood contract", lc.lines()))
    data["likelihood"] = lc.to_dict()

    # prior sensitivity (nuts): the one computed, else computed here (no model run)
    sens, sens_error = None, None
    if result.method == "nuts":
        sens = getattr(result, "_sensitivity", None)
        if sens is None:
            try:
                sens = result.prior_sensitivity()
            except Exception as e:  # noqa: BLE001 - the passport reports, never fails
                sens_error = str(e)

    # 2. each quantity
    q = _quantities(result, doctor, sens)
    sections.append(("Each quantity", q))
    data["quantities"] = q.to_dict(orient="records")

    # 3. ridges and combinations
    ridge = [f for f in doctor.findings if f.check == "ridge"]
    det = [f for f in doctor.findings if f.check == "determination"]
    lines = [f.message for f in ridge] or ["no ridge: no direction weaker than 1e-3 of the "
                                           "strongest"]  # fmt: skip
    lines += [f.message for f in det]
    corr = result.corr.to_numpy()
    if result.method != "nuts" and np.all(np.isfinite(corr)):  # NONMEM's $COV PRINT=E
        eig = np.linalg.eigvalsh(corr)
        ratio = f" (largest over smallest {eig[-1] / eig[0]:.3g})" if eig[0] > 0 else ""
        lines.append("eigenvalues of the correlation matrix of the estimates: "
                     + ", ".join(f"{v:.3g}" for v in eig) + ratio)  # fmt: skip
        data["correlation eigenvalues"] = [float(v) for v in eig]
    if result.method == "nuts":
        lines = ["for NUTS, ridges show as quantities the data say little about (below and "
                 "in the findings); the priors bound them."]  # fmt: skip
    ident = _ident(result)
    if ident is not None:
        lines += ident.lines()
        data["rank check"] = ident.to_dict()
    else:
        lines.append("numerical rank check: not run (tf.identifiability(problem) before the "
                     "fit, or result.identifiability() after it)")  # fmt: skip
    sections.append(("Ridges and determined combinations", lines))
    data["ridges"] = [f.evidence for f in ridge]

    # 3b. prior sensitivity (nuts)
    if result.method == "nuts":
        if sens_error is not None:
            sections.append(("Prior sensitivity", [f"not computed: {sens_error}"]))
        if sens is not None:
            sections.append(("Prior sensitivity", [sens.__repr__().splitlines()[0]]
                             + sens.lines()))  # fmt: skip
            data["prior sensitivity"] = sens.to_dict()

    # 4. findings
    main = [f for f in doctor.findings if f.check not in _NUMERICAL + ("determination",)]
    sections.append(("The doctor's findings", _finding_lines(main) or ["none"]))
    data["findings"] = [vars(f) for f in doctor.findings]

    # 4b. remedies with their consequences
    lines, data["remedies"] = _remedy_lines(result, doctor)
    sections.append(("Remedies and their consequences", lines))

    # 4c. model checking
    lines, data["model checking"] = _checking_lines(result)
    sections.append(("Model checking", lines))

    # 4d. the grid audit (models with continuous axes)
    from .gridaudit import continuous_axes

    if continuous_axes(p.model):
        audit = getattr(result, "_grid_audit", None)
        if audit is None:
            cells = ", ".join(f"{a} {n} cells" for a, n in continuous_axes(p.model).items())
            lines = [f"not run: {cells}; result.grid_audit() solves the model on a finer grid "
                     "and says whether this one is fine enough for the data"]  # fmt: skip
        else:
            lines = audit.lines()
            data["grid audit"] = audit.to_dict()
        sections.append(("Grid audit", lines))

    # 5. numerical checks
    num = [f for f in doctor.findings if f.check in _NUMERICAL]
    lines = _finding_lines(num)
    if result.method != "nuts":
        from .doctor import failed_text

        lines.append(f"{failed_text(result)}; starts redrawn: "
                     f"{int(getattr(result, 'redrawn', 0))}")  # fmt: skip
        data["failed_runs"] = {"count": int(getattr(result, "failed_runs", 0)),
                               "evaluations": int(getattr(result, "evaluations", 0)),
                               "causes": dict(getattr(result, "failure_causes", {}))}  # fmt: skip
    sections.append(("Numerical checks", lines))

    # 6. named predictions
    preds = getattr(result, "_predictions", {}) or {}
    lines = [f"{name}: {pr.summary()}" for name, pr in preds.items()]
    data["predictions"] = {name: pr.summary() for name, pr in preds.items()}
    done = getattr(result, "_summaries", {}) or {}
    shown = []
    for name, out in done.items():  # each computed named prediction, the last computed
        rows = out.table[out.table["name"] == name]
        part = _summary_lines(out, rows)
        lines += part
        shown.append(name)
    data["named predictions"] = {
        name: {**out.table[out.table["name"] == name].iloc[0].to_dict(), "kind": out.kind}
        for name, out in done.items()
    }
    for s in getattr(result.problem, "_summaries", []):
        if s.name not in shown:
            lines.append(f"{s.text()}: not computed (result.predict(summaries=True))")
    if not lines:
        lines = ["none (a predict line, or result.predict(..., name=), adds one)"]
    sections.append(("Named predictions", lines))
    prior = getattr(result.problem, "prior_predictions", {}) or {}
    if prior:
        sections.append(("Prior predictions",
                         [f"{name}: {pr.summary()}" for name, pr in prior.items()]))  # fmt: skip
    data["prior_predictions"] = {name: pr.summary() for name, pr in prior.items()}

    # 7. TenQSP's reports
    lines, tq_data = _tenqsp_reports(result)
    sections.append(("TenQSP's reports", lines))
    data["tenqsp"] = tq_data
    return Passport(f"Passport: {p.name}", sections, data)


def _finding_lines(findings) -> list[str]:
    out = []
    for f in findings:
        line = f"{f.severity}, {f.check}: {f.message}"
        if f.remedy:
            line += f" What to do: {f.remedy}"
        out.append(line)
    return out


def _remedy_lines(result, doctor) -> tuple[list[str], list]:
    """Per ridge: what fixing each quantity or a prior on it gives (the doctor's, from the
    fit's curvature), and one more sampling time (``result.remedies()``, if run)."""
    ridges = [f for f in doctor.findings if f.check == "ridge"]
    if not ridges:
        return ["no ridge: nothing to remedy"], []
    done = getattr(result, "_remedies", None)
    if done is not None and done.ridges:
        return ([repr(done).splitlines()[0]] + [f"{', '.join(w)}: {s}" for w, ls in done.ridges
                                                for s in ls],
                [{"quantities": w, "remedies": ls} for w, ls in done.ridges])  # fmt: skip
    out, data = [], []
    for f in ridges:
        who = f.evidence.get("quantities", [])
        then = f.evidence.get("remedies") or []
        out += [f"{', '.join(who)}: {s}" for s in then] or [f"{', '.join(who)}: not computed"]
        data.append({"quantities": who, "remedies": list(then)})
    out.append("expected RSEs from the fit's curvature; one more sampling time: not computed "
               "(result.remedies())")  # fmt: skip
    return out, data


def _checking_lines(result) -> tuple[list[str], dict]:
    """The model checks already computed, one summary each; the others named."""
    out, data = [], {}
    vp = getattr(result, "_vpc", None)
    if vp is not None:
        t = vp.table
        obs = [c for c in t.columns if c.startswith("obs p")]
        n_out = n_all = 0
        for c in obs:
            tag = c[len("obs ") :]
            lo, hi = t.get(f"sim {tag} lo"), t.get(f"sim {tag} hi")
            if lo is None or hi is None:
                continue
            ok = t[c].notna() & lo.notna() & hi.notna()
            n_all += int(ok.sum())
            n_out += int(((t[c] < lo) | (t[c] > hi))[ok].sum())
        what = repr(vp).strip("<>").split(":")[0]
        out.append(f"{what}: {n_out} of {n_all} data percentiles outside the simulated "
                   f"intervals ({vp.n} simulations)")  # fmt: skip
        data["vpc"] = {"kind": what, "outside": n_out, "of": n_all, "simulations": vp.n}
    else:
        out.append("VPC: not computed (result.vpc(), or result.vpc(corrected=True))")
    nd = getattr(result, "_npde", None)
    if nd is not None:
        g = nd.tests[nd.tests.test == "global"]
        ps = ", ".join(f"{r.link} {r.p:.3g}" for r in g.itertuples())
        out.append(f"NPDE: global test p {ps} ({len(nd.table)} measurements, {nd.n} "
                   "simulations)")  # fmt: skip
        data["npde"] = {str(r.link): float(r.p) for r in g.itertuples()}
    else:
        out.append("NPDE: not computed (result.npde())")
    pt = getattr(result, "_patterns", None)
    if pt is not None:
        n = int(pt.table.pattern.sum()) if len(pt.table) else 0
        out.append(f"residual patterns ({pt.residual}): {len(pt.checked)} factors, "
                   f"{len(pt.table)} groups tested, {n} pattern{'s' * (n != 1)}")  # fmt: skip
        out += [f"  {f}" for f in pt.findings]
        data["patterns"] = {"patterns": n, "findings": [str(f) for f in pt.findings]}
    else:
        out.append("residual patterns: not computed (result.patterns())")
    lo = getattr(result, "_loo", None)
    if lo is not None:
        bad = len(lo.bad)
        out.append(f"LOO: held out {lo.held} ({len(lo.table)} groups), elpd {lo.elpd:.1f} "
                   f"(SE {lo.se:.1f}), p_loo {lo.p_loo:.1f}; Pareto k > 0.7 for {bad}")  # fmt: skip
        data["loo"] = {"held out": lo.held, "elpd": lo.elpd, "se": lo.se, "p_loo": lo.p_loo,
                       "high k": bad}  # fmt: skip
    else:
        out.append("LOO: not computed (result.loo())")
    pp = getattr(result, "_ppc", None)
    if pp is not None:
        worst = pp.table.sort_values("p").head(3)
        ps = ", ".join(f"{r.statistic} {r.p:.2g}" for r in worst.itertuples())
        out.append(f"PPC: held out {pp.held}, {pp.n} replicates; smallest p: {ps}")
        data["ppc"] = {"held out": pp.held, "p": {str(r.statistic): float(r.p)
                                                  for r in pp.table.itertuples()}}  # fmt: skip
    return out, data


def _sensitivity_cell(sens, name: str) -> str:
    if sens is None:
        return ""
    t = sens.table[sens.table["name"] == name]
    if not len(t):
        return "-"
    r = t.iloc[0]
    text = f"prior {r.prior:.3f}, likelihood {r.likelihood:.3f}"
    if r.diagnosis:
        text += f": {r.diagnosis}"
    return text


def _quantities(result, doctor, sens=None) -> pd.DataFrame:
    t = result.table()
    names = list(result.names)
    ridge = {n for f in doctor.findings if f.check == "ridge"
             for n in f.evidence.get("quantities", [])}  # fmt: skip
    weak = {n for f in doctor.findings if f.check == "weakly determined"
            for n in f.evidence.get("quantities", [])}  # fmt: skip
    nuts = result.method == "nuts"
    contraction = {}
    for f in doctor.findings:
        if f.check == "prior and data":
            contraction = f.evidence
    profiles = getattr(result, "_profiles", {}) or {}
    ident = _ident(result)
    rows = []
    for i, n in enumerate(names):
        r = t.iloc[i]
        row = {
            "quantity": n,
            "estimate" if not nuts else "posterior median": float(r.iloc[1]),
            "SE" if not nuts else "posterior SD": float(r["SD"] if nuts else r["SE"]),
            "CI 2.5 %": float(r["CI 2.5 %"]),
            "CI 97.5 %": float(r["CI 97.5 %"]),
            "determined": "not (ridge)" if n in ridge else "weakly" if n in weak else "yes",
            "profile": _shape(profiles[n]) if n in profiles else "",
            "structural": _structural(ident, n),
            "prior": _prior(result, n),
        }
        if nuts:
            c = contraction.get(n)
            row["posterior SD / prior SD"] = float(c) if c is not None else float("nan")
            row["prior sensitivity"] = _sensitivity_cell(sens, n)
        rows.append(row)
    return pd.DataFrame(rows)


def _summary_lines(out, rows) -> list[str]:
    """One named prediction's lines from a ``Summaries`` (its row in ``rows``)."""
    from .summaries import Summaries

    one = Summaries(rows, out.kind, None, out.n, "")
    head, *body = one.lines()
    return [line.strip() + f" ({out.kind})" for line in body]


def _ident(result):
    """The rank check run after the fit (``result.identifiability()``), else the one run on
    its problem before (``tf.identifiability(problem)``), else None."""
    return (getattr(result, "_identifiability", None)
            or getattr(result.problem, "_identifiability", None))  # fmt: skip


def _structural(ident, name: str) -> str:
    """One quantity's numerical structural evidence, short."""
    if ident is None:
        return "not checked"
    s = ident.status(name)
    if s.startswith("not determined"):
        return "not determined (rank check)"
    if s.startswith("weak"):
        return "sloppy (rank check)"
    return "determined" if s == "determined" else "-"


FLAT = 1.0  # a profile side that rose by less than this (-2LL) is flat


def _shape(prof) -> str:
    """A profile's shape: "closed" (past the cut-off on both sides); otherwise each side
    that did not reach the cut-off is "flat" (it rose by less than 1) or "not reached"
    (rising, but the points profiled stop short: profile further). A set in several pieces
    says so first; a profile point better than the fit is added."""
    d = prof.table.sort_values("value")
    rise = d["-2LL"].to_numpy() - prof.m2ll
    sides = []
    for name, v, end in (
        ("below", prof.interval[0], rise[0]),
        ("above", prof.interval[1], rise[-1]),
    ):
        if math.isfinite(v):
            continue
        if not math.isfinite(end) or end < FLAT:
            sides.append(f"flat {name}")
        else:
            sides.append(f"not reached {name} (profile further)")
    text = "closed" if not sides else ", ".join(sides)
    pieces = getattr(prof, "pieces", None) or []
    if len(pieces) > 1:
        text = f"{len(pieces)} pieces, {text}"
    if getattr(prof, "better", None) is not None:
        text += "; a better fit found"
    return text


def _prior(result, name: str) -> str:
    for p in getattr(result, "priors", None) or []:
        if p.name == name:
            return str(p)
    if result.method == "nuts" and name.startswith("corr("):
        return "LKJ(2) (default)"
    for p in result.problem._priors:
        if p.name == name:
            return f"{p.dist} (written)"
    return ""


def _tenqsp_reports(result) -> tuple[list[str], dict]:
    m = result.problem.model
    out, data = [], {}
    report = m.validate(raise_on_error=False)
    issues = [str(i) for i in report.issues]
    out += ["validate(): " + ("no issues" if not issues else f"{len(issues)} issue(s):")]
    out += [f"  {i}" for i in issues]
    data["validate"] = issues
    try:
        sol, unit, solved = _solve_one_unit(result)
        diag = solved.diagnostics(sol)
        lines = [str(i) for i in diag.issues]
        closure = max(sol.ledger.check().values(), default=0.0) if sol.ledger else float("nan")
        out.append(f"diagnostics() for unit {unit} at the estimate: "
                   + ("no issues" if not lines else f"{len(lines)} issue(s):"))  # fmt: skip
        out += [f"  {i}" for i in lines]
        out.append(f"ledger at the estimate (unit {unit}): the largest amount not accounted "
                   f"for is {closure:.2g} of the amounts involved")  # fmt: skip
        data["diagnostics"] = lines
        data["ledger closure"] = closure
    except Exception as e:  # noqa: BLE001 (the passport reports it, it does not fail)
        out.append(f"diagnostics() at the estimate: not available ({type(e).__name__}: {e})")
        data["diagnostics"] = f"not available: {e}"
    text = m.explain()
    out.append("explain():")
    out += [f"  {line}" for line in text.splitlines() if line.strip()]
    data["explain"] = text
    return out, data


def _solve_one_unit(result):
    """The first unit's run at the estimate (its own values, at the units' scores for a
    population fit), with TenQSP's scipy backend and the fit's tolerances."""
    import jax.numpy as jnp

    from .laplace import Laplace

    obj = result.objective
    cond = obj._cond if isinstance(obj, Laplace) else obj
    x = jnp.asarray(result.x)
    Z = getattr(result, "modes", None)
    P = np.asarray(cond._model_params(x, None if Z is None else jnp.asarray(Z)))
    sc = cond._scenarios[0]
    from . import entries as E

    params = E.merged(sc.params, dict(zip(cond._wrt_arg, map(float, P[0]), strict=True)),
                      result.problem._m.tables)  # fmt: skip
    times = np.asarray(sc.times, float)
    start = sc.start if sc.start is not None else 0.0
    opts = result.problem._options
    kw = {"rtol": float(opts.get("rtol") or 1e-6)}
    if opts.get("atol") is not None:
        kw["atol"] = float(opts["atol"])
    import tenqsp as tq

    if isinstance(sc.regimen, tq.Regimen):
        kw["regimen"] = sc.regimen
    model = getattr(cond, "_model", result.problem.model)  # with occasions: as the fit runs it
    sol = model.solve((start, float(times.max())), params=params, times=times, **kw)
    return sol, cond.units[0], model
