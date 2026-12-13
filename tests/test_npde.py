# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""NPDE. Oracles: the R package ``npde`` on the same data and simulations
(``validation/npde``), and data simulated from the model itself, whose npde are standard
normal."""

import importlib.util
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from test_laplace import lin_problem
from test_optimize import problem

import tenqsp_fit as tf
from tenqsp_fit.npde import discrepancies
from tenqsp_fit.npde import tests as npde_tests

matplotlib.use("Agg")

REF = Path(__file__).parents[1] / "validation" / "npde"


def _reference_simulations():
    spec = importlib.util.spec_from_file_location("npde_simulate", REF / "simulate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.simulate()


def test_matches_the_r_package():
    obs, sims = _reference_simulations()
    got = [discrepancies(y, s) for y, s in zip(obs, sims, strict=True)]
    ref = pd.read_csv(REF / "reference_npde.csv")
    np.testing.assert_array_equal(np.concatenate([g[0] for g in got]), ref.pd)
    np.testing.assert_allclose(np.concatenate([g[1] for g in got]), ref.npde, atol=1e-12)
    np.testing.assert_allclose(np.concatenate([g[2] for g in got]), ref.ypred, rtol=1e-12)
    t = npde_tests(np.concatenate([g[1] for g in got]))
    r = pd.read_csv(REF / "reference_tests.csv")
    assert list(t.test) == list(r.test)
    np.testing.assert_allclose(t.p, r.p, rtol=1e-10)


def test_beyond_every_simulation():
    rng = np.random.default_rng(0)
    s = rng.normal(size=(200, 3))
    pd_, npde, _ = discrepancies(np.array([10.0, -10.0, 0.0]), s)
    assert pd_[0] == 1 - 1 / 400 and pd_[1] == 1 / 400
    assert npde[0] == pytest.approx(stats.norm.ppf(1 - 1 / 400))
    assert np.isfinite(npde).all()


def test_one_measurement_scales_by_the_simulations_sd():
    s = np.random.default_rng(1).normal(3.0, 2.0, size=(400, 1))
    pd_, npde, m = discrepancies(np.array([5.0]), s)
    assert pd_[0] == np.mean(s[:, 0] < 5.0)
    assert m[0] == pytest.approx(s.mean())
    assert npde[0] == pytest.approx(stats.norm.ppf(pd_[0]))


def _censored_study(rng, units=300, n=500, loq=-0.5):
    """Measurements and simulations from the same model (correlated within a unit), censored
    below ``loq``: the npde of such data are standard normal."""
    times = 4
    cov = 0.6 * np.ones((times, times)) + 0.4 * np.eye(times)
    L = np.linalg.cholesky(cov)
    out = []
    for _ in range(units):
        y = L @ rng.normal(size=times)
        s = rng.normal(size=(n, times)) @ L.T
        out.append((y, s, y < loq, np.full(times, loq)))
    return out


def test_censored_measurements_are_imputed_from_the_simulations():
    rng = np.random.default_rng(2)
    pds, npdes, cens = [], [], []
    for y, s, c, lim in _censored_study(rng):
        p, e, _ = discrepancies(np.where(c, lim, y), s, censored=c, limit=lim, rng=rng)
        ploq = np.mean(s < lim, axis=0)
        assert (p[c] <= np.maximum(ploq[c], 1 / (2 * len(s)))).all()
        pds.append(p)
        npdes.append(e)
        cens.append(c)
    c = np.concatenate(cens)
    assert 0.2 < c.mean() < 0.4  # about 30 % censored
    for v in (stats.norm.ppf(np.concatenate(pds)), np.concatenate(npdes)):
        assert abs(v.mean()) < 0.1 and abs(v.var() - 1) < 0.1
        assert stats.kstest(v, "norm").pvalue > 0.01
    # left out instead: no pd or npde where censored
    y, s, c, lim = _censored_study(np.random.default_rng(3), units=1)[0]
    c[0] = True
    p, e, _ = discrepancies(y, s, censored=c, limit=lim, blq="omit")
    assert np.isnan(p[c]).all() and np.isnan(e[c]).all() and np.isfinite(e[~c]).all()


@pytest.fixture(scope="module")
def population(tmp_path_factory):
    return tf.fit(lin_problem(tmp_path_factory.mktemp("pop"), correlate=False))


def test_npde_of_a_population_fit(population):
    nd = population.npde(n=300, seed=4)
    sd = population.tables()["sdtab"]
    t = nd.table
    assert list(t.columns) == [sd.columns[0], "TIME", "link", "DV", "PRED", "EPRED", "pd",
                               "npd", "npde", "CENS"]  # fmt: skip
    assert len(t) == len(sd) and nd.n == 300 and nd.failed == 0
    np.testing.assert_array_equal(t.TIME, sd.TIME)
    np.testing.assert_allclose(t.npd, stats.norm.ppf(t.pd))
    assert ((t.pd > 0) & (t.pd < 1)).all() and np.isfinite(t.npde).all()
    # data simulated from this model: nothing to reject
    assert list(nd.tests.test) == ["mean", "variance", "normality", "global"]
    assert nd.tests.p.iloc[-1] > 0.01
    assert "global test p" in repr(nd)
    again = population.npde(n=300, seed=4).table
    np.testing.assert_array_equal(again.npde, t.npde)  # the seed reproduces it
    fig = nd.plot()
    assert len(fig.axes) == 4
    with_npde = population.tables(npde=nd)["sdtab"]
    np.testing.assert_array_equal(with_npde.npde, t.npde)
    assert {"IWRES", "EPRED", "pd", "npd"} <= set(with_npde.columns)


def test_npde_finds_a_misfit(tmp_path):
    """The one-compartment data fitted with the elimination held 4 times too fast: the
    global test rejects, and far more npd fall outside ±1.96 than the 5 % expected; the
    right model's pass."""
    good = tf.fit(problem(tmp_path, options="starts=1")).npde(n=300, seed=1)
    assert good.tests.p.iloc[-1] > 0.01
    bad = tf.fit(problem(tmp_path, options="starts=1",
                         estimate="ka = 1, CL = 0.05",
                         extra="fix ke = 0.32\n")).npde(n=300, seed=1)  # fmt: skip
    assert bad.tests.p.iloc[-1] < 1e-3
    assert (bad.table.npd.abs() > 1.96).mean() > 0.25


def test_censored_rows_in_a_fit(tmp_path):
    r = tf.fit(problem(tmp_path, options="starts=1", extra="censor conc below 2\n"))
    cdf = r.npde(n=200, seed=2)
    c = cdf.table.CENS == 1
    assert c.any() and np.isfinite(cdf.table.npde).all()
    omit = r.npde(n=200, seed=2, blq="omit")
    assert omit.table.npde[c].isna().all() and omit.table.npde[~c].notna().all()


@pytest.mark.parametrize(
    "kw, message",
    [({"n": 10}, "20 at least"), ({"n": 50.0}, "whole number"), ({"blq": "loq"}, "blq is one of")],
)
def test_npde_mistakes(population, kw, message):
    with pytest.raises(ValueError, match=message):
        population.npde(**kw)
