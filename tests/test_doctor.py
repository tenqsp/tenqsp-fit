# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""The doctor and the passport. Oracles: a model where only a*b^2 is determined (the ridge's
direction known exactly), a well-determined control (the oral PK model: no ridge, no weak
quantity), the rules on hand-made results, TenQSP's own reports."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_optimize import PK, problem, table

import tenqsp_fit as tf
from tenqsp_fit import doctor as Dr

PROD = """model prod
param a=1, b=2, k=0.3
d_t(e) = -k*e
e(0) = 1
observable y = a*b^2*e
"""


def prod_problem(tmp_path):
    t = np.array([0.5, 1, 2, 4, 6, 8])
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"TIME": t, "DV": 4 * np.exp(-0.3 * t) + 0.05 * rng.normal(size=t.size)})
    f = tmp_path / "prod.csv"
    df.to_csv(f, index=False)
    return tf.Problem.from_text(
        PROD + f'fit prod\ndata "{f}"\nobserve y = DV\nestimate a = 1.5, b = 1.5, k = 0.2\n'
        "error y ~ additive(fix(0.05))\nmethod optimize\n"
        "options rtol=1e-10 atol=1e-12 progress=none checks=quick\n"
    )


@pytest.fixture(scope="module")
def pk_fit(tmp_path_factory):
    """The well-determined control, every check run."""
    return tf.fit(problem(tmp_path_factory.mktemp("doctor")))


def checks(result, severity=None):
    return {f.check for f in result.doctor().findings if severity in (None, f.severity)}


def test_a_ridge_is_named_with_its_determined_product(tmp_path):
    r = tf.fit(prod_problem(tmp_path))
    ridge = [f for f in r.doctor().findings if f.check == "ridge"]
    assert len(ridge) == 1 and ridge[0].severity == "problem"
    # only a*b^2 is determined: the ridge runs along d(log a) = -2 d(log b)
    v = np.array([ridge[0].evidence["directions"][0][n] for n in ("a", "b", "k")])
    exact = np.array([2.0, -1.0, 0.0]) / np.sqrt(5.0)
    assert abs(v @ exact) > 0.999
    assert "only a^0.5 x b is" in ridge[0].message  # (a b^2)^0.5
    assert ridge[0].evidence["quantities"] == ["a", "b"]
    assert "doctor: " in repr(r) and "ridge" in repr(r)
    # the passport marks them, and k (determined) not
    q = r.passport().to_dict()["quantities"]
    det = {row["quantity"]: row["determined"] for row in q}
    assert det == {"a": "not (ridge)", "b": "not (ridge)", "k": "yes"}


def test_the_control_is_well_determined_and_passes_the_checks(pk_fit):
    d = pk_fit.doctor()
    assert not d.count("problem") and not d.count("warning"), d
    assert {"determination", "optima", "tolerance check", "gradient check"} <= checks(pk_fit)
    tol = next(f for f in d.findings if f.check == "tolerance check")
    assert tol.evidence["change of -2LL"] < 1e-6 and tol.evidence["shift in SE"] < 1e-3
    grad = next(f for f in d.findings if f.check == "gradient check")
    assert max(grad.evidence["relative differences"]) < 1e-3
    assert "all 3 starts reached the same fit" in repr(d)


@pytest.mark.timeout(600)
def test_a_loose_tolerance_is_a_problem(tmp_path):
    p = problem(tmp_path, options="starts=1")
    p._options.update(rtol=1e-2, atol=1e-4)
    r = tf.fit(p)
    tol = next(f for f in r.doctor().findings if f.check == "tolerance check")
    assert tol.severity == "problem", tol
    assert "options rtol=0.0001" in tol.remedy


def test_quick_leaves_out_the_costly_checks(tmp_path):
    p = prod_problem(tmp_path)
    assert "checks=quick" in p.to_text()
    r = tf.fit(p)
    assert "tolerance check" not in checks(r) and "gradient check" not in checks(r)
    assert "tolerance and gradient checks" in checks(r, "note")
    with pytest.raises(ValueError, match="checks is 'full' or 'quick'"):
        p.options(checks="fast")


def test_weakness_rules():
    log, logit, plain = ("log",), ("logit", -1.0, 1.0), ("as is",)
    se = np.log(10) / (2 * 1.96)  # a factor 10 exactly
    assert Dr._weakness("k", log, 1, 10, 0.99 * se, 0) is None
    assert "spans a factor" in Dr._weakness("k", log, 1, 10, 1.01 * se, 0)
    assert Dr._weakness("r", logit, -0.4, 0.5, 0, 0) is None  # 45 % of (-1, 1)
    assert "65 % of its range" in Dr._weakness("r", logit, -0.6, 0.7, 0, 0)
    assert Dr._weakness("m", plain, 0, 1, 0, 49) is None
    assert "95 % interval" in Dr._weakness("m", plain, -0.4, 1.4, 0, 101)


def test_combinations_read_as_products():
    sc = [("log",)] * 3
    names = ["k", "beta", "tau"]
    text, who = Dr._combination(np.array([0.7, -0.7, 0.01]), names, sc)
    assert who == ["k", "beta"] and "only k x beta is" in text
    text, _ = Dr._combination(np.array([0.7, 0.7, 0.0]), names, sc)
    assert "only k / beta is" in text
    text, who = Dr._combination(np.array([0.0, 0.0, 1.0]), names, sc)
    assert who == ["tau"] and "tau is not determined" in text
    text, who = Dr._combination(np.array([0.55, -0.82, -0.31]), names, sc)
    assert len(who) == 3 and "move together as" in text


def test_optima_bounds_spreads_shrinkage():
    def starts(*v):
        return SimpleNamespace(starts=pd.DataFrame({"-2LL": v}))

    assert Dr._optima(starts(1.0))[0].severity == "note"
    assert "same fit" in Dr._optima(starts(1.0, 1.05, 1.08))[0].message
    f = Dr._optima(starts(1.0, 1.05, 3.0, 3.02, np.nan))[0]
    assert f.severity == "warning" and f.evidence["starts"] == [2, 2] and "1 failed" in f.message
    lap = SimpleNamespace(objective=SimpleNamespace(varying=[("CL", None), ("ka", None)]),
                          estimates={"CL.sdlog": 0.004, "ka.cv": 0.3})  # fmt: skip
    (s,) = Dr._spreads(lap)
    assert "CL.sdlog is 0.004" in s.message and "sdlog=0" in s.remedy
    (sh,) = Dr._shrinkage(SimpleNamespace(shrinkage={"ka": 0.45, "CL": 0.05}))
    assert "ka 45 %" in sh.message and "CL" not in sh.message


def test_jumps_in_the_model(tmp_path):
    model = PK.replace("observable", "lag depot = tlag\nextinction centr below 1e-6\n"
                       "observable").replace("ke=0.086", "ke=0.086, tlag=0.5")  # fmt: skip
    model = model.replace("ka*depot - ke*centr", "ka*depot - ke*floor(centr)")
    f = tmp_path / "pk.csv"
    table().to_csv(f, index=False)
    p = tf.Problem.from_text(
        model + f'fit pk\ndata "{f}"\nunit ID\ndoses Dose at t=0 into depot\nobserve conc = DV\n'
        "estimate ka = 1, CL = 0.05, ke = 0.1\nerror conc ~ additive(fix(0.3))\nmethod optimize\n"
    )
    found = Dr._jumps(SimpleNamespace(problem=p))
    text = " | ".join(f.message for f in found)
    assert {f.check for f in found} == {"jumps in the model"}
    assert "extinction group" in text and "lag time tlag" in text and "floor jumps" in text


def test_passport(pk_fit, tmp_path):
    prof = pk_fit.profile("ka", points=4)
    assert np.isfinite(prof.interval).all()
    pp = pk_fit.passport()
    titles = [t for t, _ in pp.sections]
    assert titles == ["The run", "Likelihood contract", "Each quantity",
                      "Ridges and determined combinations", "The doctor's findings",
                      "Remedies and their consequences", "Model checking", "Numerical checks",
                      "Named predictions", "TenQSP's reports"]  # fmt: skip
    q = pp.to_dict()["quantities"]
    # ka's set has a second piece at ke's value: in oral one-compartment PK, swapping ka and
    # ke gives the same curve
    assert [r["profile"] for r in q] == ["2 pieces, closed", "", ""]
    assert all(r["determined"] == "yes" for r in q)
    d = pp.to_dict()
    json.dumps(d, default=str)  # plain data
    assert d["tenqsp"]["ledger closure"] < 1e-8
    assert d["run"]["hashes"]["problem.tq"] and d["run"]["versions"]["tenqsp"]
    prov = d["run"]["provenance"]  # the data file's own hash, as problem.provenance() gives it
    assert prov == pk_fit.problem.provenance() and len(prov["data"]["sha256"]) == 64
    assert f"SHA-256 {prov['data']['sha256']}" in repr(pp)
    c = pk_fit.corr  # the correlations of the estimates, and NONMEM's eigenvalues of them
    assert list(c.index) == list(c.columns) == list(pk_fit.names)
    np.testing.assert_allclose(c.to_numpy(), pk_fit.cov / np.outer(pk_fit.se, pk_fit.se))
    np.testing.assert_allclose(np.diag(c), 1.0)
    np.testing.assert_allclose(d["correlation eigenvalues"], np.linalg.eigvalsh(c))
    assert "eigenvalues of the correlation matrix" in repr(pp)
    assert d["failed_runs"] == {"count": 0, "evaluations": pk_fit.evaluations, "causes": {}}
    text = repr(pp)
    assert "validate(): 2 issue(s)" in text and "no initial condition given" in text
    assert "Numerical safeguards" in text
    md = pp.markdown()
    assert md.startswith("# Passport: pk") and "quantity | estimate | SE" in md
    folder = pk_fit.save(tmp_path / "run")
    assert (folder / "passport.md").read_text("utf-8").startswith("# Passport: pk")
    assert json.loads((folder / "passport.json").read_text("utf-8"))["run"]["problem"] == "pk"


def test_flat_directions_sharing_quantities_are_one_finding():
    """Each direction is an array, as in a fit (comparing groups by == failed on them)."""
    a = (0.0, np.array([1.0, 1.0]), ["k", "beta"])
    b = (0.0, np.array([1.0, -1.0]), ["beta", "k"])
    c = (0.0, np.array([0.0, 1.0]), ["s"])
    groups = Dr._groups([a, c, b])
    assert sorted(len(g) for g in groups) == [1, 2]
    d = (0.0, np.array([1.0, 0.5]), ["s", "tau"])
    assert len(Dr._groups([a, c, b, d])) == 2  # s joins tau; k, beta apart


def test_optima_are_measured_from_each_best():
    f = Dr._optima(SimpleNamespace(starts=pd.DataFrame({"-2LL": [1.0, 1.08, 1.15]})))[0]
    assert f.check == "several optima" and f.evidence["starts"] == [2, 1]
    assert "result.profile(name)" in f.remedy  # 0.15 apart: well within the cut-off 3.84


def test_profile_advised_only_when_another_optimum_is_close():
    def advice(m2ll):
        return Dr._optima(SimpleNamespace(starts=pd.DataFrame({"-2LL": m2ll})))[0].remedy

    assert "the next fit is within 3.84 of the best" in advice([-34.5, -32.0, -34.5])
    assert "profile" not in advice([-34.5, -24.8, -34.5])  # the QSP quickstart's two fits


def test_profile_shapes():
    from tenqsp_fit.passport import _shape

    def prof(rises, interval):
        t = pd.DataFrame({"value": np.arange(len(rises), dtype=float), "-2LL": rises})
        return SimpleNamespace(table=t, m2ll=0.0, interval=interval)

    nan = float("nan")
    assert _shape(prof([5.0, 0.0, 5.0], (0.5, 1.5))) == "closed"
    assert _shape(prof([0.2, 0.0, 5.0], (nan, 1.5))) == "flat below"
    assert _shape(prof([5.0, 0.0, 2.0], (0.5, nan))) == "not reached above (profile further)"


def test_a_fit_that_did_not_end_at_a_minimum():
    (f,) = Dr._converged(SimpleNamespace(status="max iterations"))
    assert f.severity == "problem" and "'max iterations'" in f.message
    assert Dr._converged(SimpleNamespace(status="converged")) == []
    r = SimpleNamespace(hessian_u=-np.eye(2), covariance_status="failed: not positive definite",
                        names=["a", "b"], scales=[("log",)] * 2)  # fmt: skip
    assert [f.check for f in Dr._determination(r)] == ["standard errors", "not at a minimum"]


def test_a_saddle_is_not_a_ridge():
    """-2LL curving down along a direction: not at a minimum (a ridge is flat, not down)."""
    r = SimpleNamespace(hessian_u=np.diag([4.0, -1.0]), names=["ka", "ke"],
                        scales=[("log",), ("log",)], covariance_status="failed")  # fmt: skip
    found = Dr._determination(r)
    saddle = [f for f in found if f.check == "not at a minimum"]
    assert len(saddle) == 1 and "ke" in saddle[0].message
    assert not [f for f in found if f.check == "ridge"]


def _quadratic(u0, A, v0=1000.0, eps=1e-3):
    """A -2LL that is exactly quadratic with curvature ``A``, and whose value at the problem's
    tolerances is ``eps`` above its value at tighter ones (an evaluation error to measure)."""
    u0, A = np.asarray(u0, float), np.asarray(A, float)

    def vg(u, tol=None):
        d = np.asarray(u, float) - u0
        return v0 + 0.5 * d @ A @ d + (0.0 if tol is not None else eps), A @ d

    return vg


def _curved(hessian, truth, x=(1.0, 1.0)):
    """A fit whose assembled Hessian is ``hessian`` while -2LL really curves as ``truth``."""
    return SimpleNamespace(
        hessian_u=np.asarray(hessian, float), names=["ka", "ke"], x=np.asarray(x, float),
        scales=[("log",), ("log",)], covariance_status="failed: not positive definite",
        value_and_gradient=_quadratic(np.log(np.asarray(x, float)), truth),
        objective=SimpleNamespace(tighter=lambda factor: {"rtol": 1e-10}),
    )  # fmt: skip


def test_a_flat_direction_is_not_called_a_saddle():
    """A nearly flat direction's eigenvalue is measured poorly whichever way the Hessian is
    got -- differences along each axis, or Louis' formula over saem's draws -- so it can come
    out negative where -2LL really curves upward (tutorial 06 under jax 0.12.2: an eigenvalue
    of -0.199 against a largest of 4.2e4, in a direction whose own curvature measures +1.78).
    Measured along that direction, it must be reported as flat and not as a saddle."""
    found = Dr._determination(_curved([[4.0, 0.0], [0.0, -1.0]], [[4.0, 0.0], [0.0, 2.0]]))
    assert [f.check for f in found if f.check == "not at a minimum"] == []
    assert "standard errors" in {f.check for f in found}  # still said: there are none
    assert [f.check for f in found if f.check == "ridge"]  # reported as a flat direction


def test_a_real_saddle_is_still_reported():
    """Where -2LL does curve downward along the direction, the problem stands -- now with the
    curvature measured along it, and how far -2LL falls."""
    found = Dr._determination(_curved([[4.0, 0.0], [0.0, -1.0]], [[4.0, 0.0], [0.0, -1.0]]))
    (saddle,) = [f for f in found if f.check == "not at a minimum"]
    assert saddle.severity == "problem" and "ke" in saddle.message
    assert "Measured along that direction alone, the curvature is -1" in saddle.message
    assert saddle.evidence["curvature"] == pytest.approx(-1.0, rel=1e-6)
    assert saddle.evidence["eigenvalue"] == -1.0
    # a quadratic that curves at -1 is 1 lower a step sqrt(2) away, and this one is exactly that
    assert saddle.evidence["-2LL at a step that would fall by 1"] == pytest.approx(-1.0, abs=1e-3)


def test_a_curvature_that_cannot_be_measured_leaves_the_finding_alone():
    """No objective to run again (a result read back, say): the finding is reported as before,
    without the measured sentence."""
    r = SimpleNamespace(hessian_u=np.diag([4.0, -1.0]), names=["ka", "ke"],
                        scales=[("log",), ("log",)], covariance_status="failed")  # fmt: skip
    (saddle,) = [f for f in Dr._determination(r) if f.check == "not at a minimum"]
    assert "Measured along" not in saddle.message and "curvature" not in saddle.evidence


def test_waterfall_without_a_finished_start():
    r = tf.Result.__new__(tf.Result)
    r.starts = pd.DataFrame({"-2LL": [np.nan]})
    with pytest.raises(ValueError, match="no start ended with a finite -2LL"):
        r.plot_waterfall()


def _scales_of(p):
    """A result-like object with the problem's names and estimation scales (no fit needed)."""
    from tenqsp_fit.optimize import scales

    names, x0, bounds = p._starts()
    return SimpleNamespace(names=names, scales=scales(names, x0, bounds, p._kinds(names)),
                           problem=p)  # fmt: skip


def test_a_quantity_held_above_zero_by_its_start_is_noted(tmp_path):
    """Offsets with one prior: those with a positive start are on the log scale (held above 0),
    those with a negative start are not; the doctor names the held ones."""
    shared = "prior e1 ~ normal(mean=0, sd=0.3)\nprior e2 ~ normal(mean=0, sd=0.3)\n"
    shared += "prior e3 ~ normal(mean=0, sd=0.3)\nke = ke0*exp(e1 + e2 + e3)\n"
    p = problem(tmp_path, estimate="ka = 1, CL = 0.05, ke0 = 0.1, e1 = 0.2, e2 = -0.1, e3 = 0.1",
                extra=shared)  # fmt: skip
    (f,) = Dr._scales(_scales_of(p))
    assert f.severity == "note" and f.evidence == {"held above 0": ["e1", "e3"],
                                                    "may be negative": ["e2"]}  # fmt: skip
    assert "e1 and e3 are estimated on the log scale" in f.message
    assert "e2, with the same prior normal(mean=0, sd=0.3), is estimated as is" in f.message
    assert "in (-1, 1)" in f.remedy
    # all positive: the prior's weight below 0 says it
    p = problem(tmp_path, estimate="ka = 1, CL = 0.05, ke0 = 0.1, e1 = 0.2, e2 = 0.1, e3 = 0.1",
                extra=shared)  # fmt: skip
    (f,) = Dr._scales(_scales_of(p))
    assert "puts 50% of its weight below 0" in f.message
    # bounds spanning zero: nothing to note
    fixed = "e1 = 0.2 in (-1, 1), e2 = -0.1 in (-1, 1), e3 = 0.1 in (-1, 1)"
    p = problem(tmp_path, estimate=f"ka = 1, CL = 0.05, ke0 = 0.1, {fixed}", extra=shared)
    assert Dr._scales(_scales_of(p)) == []


def test_a_positive_quantity_with_a_normal_prior_is_not_noted(tmp_path):
    """A rate with prior normal(mean=0.05, sd=0.01): almost no weight below 0, no note."""
    p = problem(tmp_path, extra="prior CL ~ normal(mean=0.05, sd=0.01)\n")
    assert Dr._scales(_scales_of(p)) == []


def _replicates(m2ll, rows, se=(0.1, 0.01), column="replicate"):
    """As SAEM's table (a ``replicate`` column; multi-start Laplace has ``start``)."""
    starts = pd.DataFrame({column: range(1, len(m2ll) + 1), "-2LL": m2ll,
                           "a": [r[0] for r in rows], "b": [r[1] for r in rows]})  # fmt: skip
    return Dr._replicates(SimpleNamespace(starts=starts, names=["a", "b"], se=np.array(se)))


def test_replicates_that_reached_the_best_are_compared():
    """A replicate more than 3.84 above the best has not reached it (SAEM from its start):
    it is named, and left out of the comparison by standard errors."""
    (f, g) = _replicates([639.1, 669.0, 639.3], [(1.0, 0.05), (2.0, 0.09), (1.05, 0.051)])
    assert f.severity == "note" and "2 of 3 replicates reached the best fit" in f.message
    assert "replicate 2 (+29.90)" in f.message and "most in a (10.0 SE), b (4.0 SE)" in f.message
    assert g.severity == "note" and "the 2 replicates that reached the best fit agree" in g.message
    # multi-start Laplace names the column start
    (f, _) = _replicates([639.1, 669.0, 639.3], [(1.0, 0.05), (2.0, 0.09), (1.05, 0.051)],
                         column="start")  # fmt: skip
    assert "replicate 2 (+29.90)" in f.message
    (f,) = _replicates([639.1, 669.0, 657.2], [(1.0, 0.05), (2.0, 0.09), (1.5, 0.07)])
    assert f.severity == "warning" and "replicates 2 (+29.90), 3 (+18.10)" in f.message
    assert "replicates=6" in f.remedy
    (g,) = _replicates([639.1, 640.0, 639.3], [(1.0, 0.05), (1.3, 0.05), (1.05, 0.05)])
    assert (
        g.severity == "warning"
        and "disagree by more than a standard error: a (3.0 SE)" in g.message
    )


def test_replicates_are_not_passed_against_missing_standard_errors():
    """With no standard errors (a singular information matrix, as jax 0.12.2 produces on a
    knife-edge SAEM fit) spread/SE is NaN for every quantity, and the check used to fall
    through to "agree within the standard errors" — a reassurance about a comparison that
    never happened. It must say instead that it cannot be made."""
    rows = [(1.0, 0.05), (1.3, 0.05), (1.05, 0.05)]  # 'a' spreads 30 % between replicates
    (g,) = _replicates([639.1, 640.0, 639.3], rows, se=(np.nan, np.nan))
    assert g.severity == "warning"
    assert "agree within the standard" not in g.message
    assert "cannot be compared" in g.message and "no quantity has a standard error" in g.message
    assert "a (30 %)" in g.message  # the spread is still reported, on its own scale
    assert "method laplace" in g.remedy
    assert g.evidence["no standard error"] == ["a", "b"]
    # an SE of zero is no SE either
    (g,) = _replicates([639.1, 640.0, 639.3], rows, se=(0.0, 0.0))
    assert "cannot be compared" in g.message


def test_replicates_without_a_standard_error_are_named():
    """One quantity at a bound: the others are checked, and the uncovered one is named rather
    than silently dropped from the comparison."""
    rows = [(1.0, 0.05), (1.0, 0.09), (1.0, 0.051)]  # 'a' identical, 'b' spreads
    (g,) = _replicates([639.1, 640.0, 639.3], rows, se=(0.1, np.nan))
    assert g.severity == "warning" and "1 of 2 quantities have no standard error" in g.message
    assert "b" in g.message and g.evidence["no standard error"] == ["b"]
    # and when a quantity that is checked also disagrees, both are said
    (g,) = _replicates([639.1, 640.0, 639.3], [(1.0, 0.05), (1.3, 0.09), (1.05, 0.051)],
                       se=(0.1, np.nan))  # fmt: skip
    assert "disagree by more than a standard error: a (3.0 SE)" in g.message
    assert "A further 1 quantity has no standard error" in g.message


def test_a_shape_the_data_do_not_determine():
    """A Box-Cox power whose interval covers 0 and a Student-t's df whose interval reaches far:
    noted against the simpler family (no Laplace objective here: no -2LL comparison)."""
    from tenqsp_fit.distributions import Distribution

    table = pd.DataFrame({"quantity": ["ka.power", "CL.df"], "CI 2.5 %": [-0.25, 2.0],
                          "CI 97.5 %": [1.75, 400.0]})  # fmt: skip
    res = SimpleNamespace(
        objective=SimpleNamespace(varying=[("ka", Distribution("boxcox", ())),
                                           ("CL", Distribution("logstudent", ()))]),
        names=("ka.power", "CL.df"), estimates={"ka.power": 0.75, "CL.df": 9.0},
        table=lambda: table,
    )  # fmt: skip
    a, b = Dr._shapes(res)
    assert "covers 0" in a.message and "the lognormal" in a.message and "power=fix(0)" in a.remedy
    assert "reaches past 100" in b.message and "df=fix(1000)" in b.remedy


def test_a_quantity_held_for_a_ridge_is_sent_to_the_ridge_not_to_a_bound():
    """A "conditional" status covers both an estimate at a bound and a quantity held because
    it is not determined apart from others. What to do differs: widening a bound does nothing for a
    ridge, so the note points at the ridge finding instead."""
    status = ("conditional: a is not determined apart from b: no standard error; the others' "
              "are computed with it held there")  # fmt: skip
    H = np.diag([400.0, 1e-9])
    bound = SimpleNamespace(hessian_u=H, names=["a", "b"], scales=[("log",)] * 2,
                            covariance_status="conditional: a ended at a bound")  # fmt: skip
    ridge = SimpleNamespace(hessian_u=H, names=["a", "b"], scales=[("log",)] * 2,
                            covariance_status=status, not_determined=["a"])  # fmt: skip
    (at_bound,) = [f for f in Dr._determination(bound) if f.check == "standard errors"]
    (apart,) = [f for f in Dr._determination(ridge) if f.check == "standard errors"]
    assert at_bound.severity == apart.severity == "note"
    assert "widen it" in at_bound.remedy and "widen" not in apart.remedy
    assert apart.remedy == "see the ridge below for what tells them apart."
    assert "ridge" in [f.check for f in Dr._determination(ridge)]
