# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Predictions for a new regimen, the diagnostics figure, the profile's progress. Oracles: the
closed-form one-compartment model (a dose twice as large gives twice the curve; the interval's
width from the delta method) and the linear model (a new unit's spread known exactly)."""

import copy

import matplotlib
import numpy as np
import pandas as pd
import pytest
import tenqsp as tq
from test_laplace import lin_problem
from test_optimize import conc, problem

import tenqsp_fit as tf
from tenqsp_fit import predict as P

matplotlib.use("Agg")
T = np.linspace(0.25, 24, 25)


@pytest.fixture(scope="module")
def pooled(tmp_path_factory):
    return tf.fit(problem(tmp_path_factory.mktemp("pooled"), options="starts=1 checks=quick"))


@pytest.fixture(scope="module")
def population(tmp_path_factory):
    return tf.fit(lin_problem(tmp_path_factory.mktemp("pop"), correlate=False,
                              options="checks=quick"))  # fmt: skip


def test_a_prediction_after_optimize(pooled):
    e = pooled.estimates
    pr = pooled.predict(regimen=tq.bolus("depot", 5.0, times=[0]), times=T, n=4000)
    assert pr.kind == P.APPROXIMATE and pr.n == 4000 and pr.failed == 0
    t = pr.table
    exact = conc(T, 5.0, e["ka"], e["CL"], e["ke"])
    np.testing.assert_allclose(t["median"], exact, rtol=0.02)
    assert ((t["2.5 %"] < exact) & (exact < t["97.5 %"])).all()
    # the delta method: SD of the curve = sqrt(J cov_u J'), J the derivative of the closed form
    # by the estimation-scale quantities (log ka, log CL, log ke)
    u = np.log([e["ka"], e["CL"], e["ke"]])
    h = 1e-6
    J = np.stack([(conc(T, 5.0, *np.exp(u + h * d)) - conc(T, 5.0, *np.exp(u - h * d))) / (2 * h)
                  for d in np.eye(3)], axis=1)  # fmt: skip
    sd = np.sqrt(np.einsum("ti,ij,tj->t", J, pooled.cov_u, J))
    np.testing.assert_allclose((t["97.5 %"] - t["2.5 %"]) / (2 * 1.96), sd, rtol=0.1)
    # twice the dose, twice the curve (the same draws)
    pr2 = pooled.predict(regimen=tq.bolus("depot", 10.0, times=[0]), times=T, n=4000)
    for c in ("median", "2.5 %", "97.5 %"):
        np.testing.assert_allclose(pr2.table[c], 2 * t[c], rtol=1e-6)


def test_a_named_prediction_is_in_the_passport(pooled):
    pooled.predict(regimen=tq.bolus("depot", 5.0, start=0, every=12, n=3), times=T,
                   name="three doses", n=50)  # fmt: skip
    text = repr(pooled.passport())
    assert "three doses: conc from 0.25 to 24" in text
    assert "approximate (from the standard errors), 50 draws" in text
    fig = pooled._predictions["three doses"].plot()
    assert "three doses" in fig._suptitle.get_text()


def test_a_new_unit(population):
    """y = A exp(-k t) + B, A and B normal and independent: a new unit's spread around the
    typical curve adds sA^2 exp(-2kt) + sB^2 to the uncertainty of the typical curve."""
    e = population.estimates
    pr = population.predict(times=T, n=4000, between_units=True)
    t = pr.table
    np.testing.assert_allclose(t["median"], e["A.mean"] * np.exp(-e["k"] * T) + e["B.mean"],
                               rtol=0.02)  # fmt: skip
    typical = (t["97.5 %"] - t["2.5 %"]) / (2 * 1.96)
    between = e["A.sd"] ** 2 * np.exp(-2 * e["k"] * T) + e["B.sd"] ** 2
    new = (t["new unit 95 %"] - t["new unit 5 %"]) / (2 * 1.645)
    np.testing.assert_allclose(new, np.sqrt(typical**2 + between), rtol=0.1)
    assert "a new unit's 90 % range" in pr.summary()


def test_mistakes_are_named(pooled):
    with pytest.raises(ValueError, match="'cnc' is not an observable.*conc"):
        pooled.predict(times=T, outputs=["cnc"])
    with pytest.raises(ValueError, match="increasing"):
        pooled.predict(times=[2, 1])
    with pytest.raises(TypeError, match="TenQSP regimen"):
        pooled.predict(times=T, regimen={"depot": 5})
    with pytest.raises(ValueError, match="vary between units"):
        pooled.predict(times=T, between_units=True)
    with pytest.raises(TypeError):
        pooled.predict(times=T, draws=1)  # unknown arguments raise
    with pytest.raises(TypeError, match="seed is a whole number"):
        pooled.predict(times=T, seed=0.5)
    with pytest.raises(ValueError, match="uses no covariates"):
        pooled.predict(times=T, covariates={"WT": 70})


def test_without_standard_errors_the_estimates_only(pooled):
    r = copy.copy(pooled)
    r.cov_u = np.full_like(pooled.cov_u, np.nan)
    pr = r.predict(regimen=tq.bolus("depot", 5.0, times=[0]), times=T)
    assert pr.kind == P.ESTIMATES and pr.n == 1
    e = pooled.estimates
    np.testing.assert_allclose(pr.table["median"], conc(T, 5.0, e["ka"], e["CL"], e["ke"]),
                               rtol=1e-6)  # fmt: skip
    np.testing.assert_allclose(pr.table["2.5 %"], pr.table["median"])


def test_the_diagnostics_figure(pooled, population):
    for r in (pooled, population):
        fig = r.plot_diagnostics()
        titles = [s._suptitle.get_text() for s in fig.subfigs]
        assert "goodness of fit" in titles[0] and "visual predictive check" in titles[1]
        assert r.method in titles[2]
    with pytest.raises(ValueError, match="method nuts"):
        pooled.to_arviz()


def test_the_profile_prints_a_line_per_point(tmp_path, capsys):
    r = tf.fit(problem(tmp_path, options="starts=1 checks=quick"))
    r.problem._options["progress"] = "text"
    pr = r.profile("ke", points=2, scan=False)
    lines = [x for x in capsys.readouterr().out.splitlines() if x.strip().startswith("profile")]
    assert len(lines) == len(pr.table) - 1 == 4
    assert "below the estimate, point 1" in "".join(lines)
    pr = r.profile("ke", points=2, scan_points=3)  # the scan's points too, refinements included
    lines = [x for x in capsys.readouterr().out.splitlines() if x.strip().startswith("profile")]
    assert len(lines) == len(pr.table) - 1 > 4
    assert "scan 1 of 3" in "".join(lines)


def test_the_seed_sets_the_draws(pooled):
    dose = tq.bolus("depot", 5.0, times=[0])
    run = lambda seed: pooled.predict(regimen=dose, times=T, n=100, seed=seed).table  # noqa: E731
    a, b, c = run(0), run(0), run(1)
    np.testing.assert_array_equal(a["97.5 %"], b["97.5 %"])
    assert not np.allclose(a["97.5 %"], c["97.5 %"])
    np.testing.assert_allclose(a["median"], c["median"], rtol=0.05)  # the same curve, roughly


COV = ("estimate A_ref = 8\nestimate A ~ lognormal(median=A_ref*(WT/70)^0.75, sdlog=0.2)\n"
       "estimate B ~ normal(mean=0.5, sd=1)\nestimate k = 0.2\n")  # fmt: skip


def test_a_prediction_for_given_covariates(tmp_path):
    """A's median is A_ref (WT/70)^0.75: the typical unit of weight w is
    A_ref (w/70)^0.75 exp(-k t) + B."""
    r = tf.fit(lin_problem(tmp_path, correlate=False, estimate=COV, options="checks=quick"))
    e = r.estimates
    exact = copy.copy(r)
    exact.cov_u = np.full_like(r.cov_u, np.nan)  # the estimates only: the curve exactly
    for w in (50.0, 90):
        pr = exact.predict(times=T, covariates={"WT": w})
        typical = e["A_ref"] * (w / 70) ** 0.75 * np.exp(-e["k"] * T) + e["B.mean"]
        np.testing.assert_allclose(pr.table["median"], typical, rtol=1e-6)
        pr = r.predict(times=T, covariates={"WT": w}, between_units=True, n=50, name=f"WT {w}")
        assert f"WT {w:g}" in pr.summary()
    assert "WT 90" in repr(r.passport())
    with pytest.raises(ValueError, match=r"uses the covariate WT; give the value.*'WT'"):
        r.predict(times=T)
    with pytest.raises(ValueError, match="'wt' is not a covariate of the fit.*WT"):
        r.predict(times=T, covariates={"WT": 70, "wt": 70})
    with pytest.raises(ValueError, match="one finite number"):
        r.predict(times=T, covariates={"WT": "heavy"})


# ----------------------------------------------------------------------- prior predictions
def test_a_prior_prediction_is_the_model_over_the_prior_draws(tmp_path):
    """Oracle: the closed form run on each set of quantities drawn (``.draws``), and its
    percentiles; twice the dose gives twice the curve (the same draws, from the same seed)."""
    p = problem(tmp_path)
    dose = tq.bolus("depot", 5.0, times=[0])
    pr = tf.prior_predictive(p, regimen=dose, times=T, n=400, seed=3)
    assert pr.kind == P.PRIOR and pr.n == 400 and pr.failed == 0
    assert list(pr.draws.columns) == ["ka", "CL", "ke"]
    d = pr.draws
    curves = np.stack([conc(T, 5.0, *row) for row in d.to_numpy()])
    t = pr.table
    np.testing.assert_allclose(t["median"], np.median(curves, axis=0), rtol=1e-5,
                               atol=1e-9)  # fmt: skip
    np.testing.assert_allclose(t["2.5 %"], np.percentile(curves, 2.5, axis=0), rtol=1e-5,
                               atol=1e-9)  # fmt: skip
    np.testing.assert_allclose(t["97.5 %"], np.percentile(curves, 97.5, axis=0), rtol=1e-5,
                               atol=1e-9)  # fmt: skip
    twice = tf.prior_predictive(p, regimen=tq.bolus("depot", 10.0, times=[0]), times=T, n=400,
                                seed=3)  # fmt: skip
    np.testing.assert_allclose(twice.table["median"], 2 * t["median"], rtol=1e-6)
    assert "prior, 400 draws" in pr.summary() and repr(pr).startswith("<Prediction prior")
    assert not p.prior_predictions  # kept only when named
    labels = pr.plot().axes[0].get_legend_handles_labels()[1]
    assert "typical unit, 95 %, prior" in labels


def test_a_new_unit_from_the_priors(tmp_path):
    p = lin_problem(tmp_path)
    pr = tf.prior_predictive(p, times=T, n=300, seed=2, between_units=True)
    t = pr.table
    d = pr.draws
    typical = np.stack([a * np.exp(-k * T) + b for a, b, k in d[["A.mean", "B.mean", "k"]]
                        .to_numpy()])  # fmt: skip
    np.testing.assert_allclose(t["median"], np.median(typical, axis=0), rtol=1e-5, atol=1e-9)
    assert (t["new unit 95 %"] - t["new unit 5 %"] > 0).all()
    assert "a new unit's 90 % range" in pr.summary()


def test_a_named_prior_prediction_is_in_the_fit_passport(tmp_path):
    p = problem(tmp_path, options="starts=1 checks=quick")
    tf.prior_predictive(p, regimen=tq.bolus("depot", 5.0, start=0, every=12, n=3), times=T,
                        n=50, name="three doses")  # fmt: skip
    assert list(p.prior_predictions) == ["three doses"]
    r = tf.fit(p)
    r.predict(regimen=tq.bolus("depot", 5.0, start=0, every=12, n=3), times=T, n=50,
              name="three doses")  # fmt: skip
    pp = r.passport()
    text = repr(pp)
    assert "Prior predictions" in text
    assert "three doses: conc from 0.25 to 24" in text and "prior, 50 draws" in text
    assert "approximate (from the standard errors), 50 draws" in text
    assert pp.data["prior_predictions"]["three doses"].endswith("prior, 50 draws")


def test_prior_prediction_mistakes_are_named(tmp_path):
    p = problem(tmp_path)
    with pytest.raises(ValueError, match="give times= as well"):
        tf.prior_predictive(p, name="x")
    with pytest.raises(ValueError, match="give times= as well"):
        tf.prior_predictive(p, regimen=tq.bolus("depot", 5.0, times=[0]))
    with pytest.raises(ValueError, match="between_units= .* give times= as well"):
        tf.prior_predictive(p, between_units=True)
    with pytest.raises(ValueError, match="prior_predictive: 'cnc' is not an observable"):
        tf.prior_predictive(p, times=T, outputs=["cnc"])
    with pytest.raises(TypeError, match="TenQSP regimen"):
        tf.prior_predictive(p, times=T, regimen={"depot": 5})
    with pytest.raises(ValueError, match="vary between units"):
        tf.prior_predictive(p, times=T, between_units=True)
    with pytest.raises(ValueError, match="the problem uses no covariates"):
        tf.prior_predictive(p, times=T, covariates={"WT": 70})
    with pytest.raises(ValueError, match="n is a positive whole number"):
        tf.prior_predictive(p, times=T, n=0)
    assert not p.prior_predictions


def test_predicting_for_one_experiment_wants_only_its_covariates():
    """A prediction is for a unit of one experiment, so only that experiment's covariates
    have to be given (here the other experiment's CONC is not asked for)."""
    model = tq.Model.from_text("model cov\nparam a = 1, C = 0\nobservable y = a + C*t\n")
    with_cov = pd.DataFrame({"TIME": [1.0, 2.0], "DV": [1.5, 2.0], "CONC": 0.5})
    plain = pd.DataFrame({"TIME": [1.0, 2.0], "DV": [1.0, 1.1]})
    p = tf.Problem(model, name="two")
    p.estimate("a", 1.0)
    p.method("optimize")
    e1 = p.experiment("wells")
    e1.data(with_cov)
    e1.define("C", "CONC")
    e1.observe("y", "DV")
    e1.error("y", tf.additive(0.2))
    e2 = p.experiment("flat")
    e2.data(plain)
    e2.observe("y", "DV")
    e2.error("y", tf.additive(0.2))
    r = tf.fit(p)
    pr = r.predict(times=[1.0], outputs=["y"], experiment="flat")  # no covariates= needed
    assert len(pr.table) == 1
    with pytest.raises(ValueError, match="uses the covariate CONC"):
        r.predict(times=[1.0], outputs=["y"], experiment="wells")
