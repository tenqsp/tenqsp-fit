# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Residual patterns. Oracles: the clustered test against scipy's one-sample t-test (one
measurement per unit), Holm's correction by hand, and fits that are wrong on purpose
(a lag time left out, a saturable elimination fitted as linear, a proportional error fitted
as additive, an effect of weight left out), which must be flagged by the right factor,
while fits of the true model are not flagged."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.integrate import solve_ivp

import tenqsp_fit as tf
from tenqsp_fit.patterns import _groups_of, _holm, _runs, _test

matplotlib.use("Agg")

MODEL = """model oral
param ka=1, CL=1, V=10
d_t(depot) = -ka*depot
d_t(centr) = ka*depot - CL/V*centr
observable conc = centr/V
"""
TIMES = np.array([0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 24])
DOSES = (10.0, 30.0, 100.0)


def oral(t, dose, ka, cl, v, lag=0.0, km=None):
    """Concentrations of the oral one-compartment model; ``km``: elimination saturable
    (Vmax = CL km, so that CL is its clearance at low concentrations)."""
    t = np.maximum(np.asarray(t, float) - lag, 0.0)
    if km is None:
        k = cl / v
        return dose * ka / (v * (ka - k)) * (np.exp(-k * t) - np.exp(-ka * t))

    def rhs(_, y):
        c = y[1] / v
        return [-ka * y[0], ka * y[0] - cl * km * c / (km + c)]

    s = solve_ivp(rhs, (0, t.max()), [dose, 0.0], method="BDF", t_eval=np.unique(t),
                  rtol=1e-10, atol=1e-12)  # fmt: skip
    return np.interp(t, s.t, s.y[1] / v)


def pooled_table(seed=0, units=12, km=None, prop=0.15, add=0.0, lag=0.0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(units):
        dose = DOSES[i % 3]
        c = oral(TIMES, dose, 1.0, 1.0, 10.0, lag=lag, km=km)
        dv = c * (1 + prop * rng.normal(size=len(c))) + add * rng.normal(size=len(c))
        sex = int(rng.integers(0, 2))
        for t, y in zip(TIMES, dv, strict=True):
            rows.append(dict(ID=i + 1, TIME=t, DV=y, Dose=dose, SITE="AB"[i % 2], SEX=sex))
    return pd.DataFrame(rows)


def pooled(tmp_path, df, error="proportional(0.15)", extra=""):
    f = Path(tmp_path) / "d.csv"
    df.to_csv(f, index=False)
    return tf.Problem.from_text(
        MODEL + f'fit oral\ndata "{f}"\nunit ID\ndoses Dose at t=0 into depot\n'
        f"observe conc = DV\nestimate ka = 1, CL = 1, V = 10\n{extra}error conc ~ {error}\n"
        "method optimize\noptions rtol=1e-8 atol=1e-10 progress=none checks=quick\n"
    )


def population_table(seed=0, units=40, lag=0.0, wt=0.0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(units):
        dose = DOSES[i % 3]
        w = rng.uniform(50, 100)
        cl = (w / 70) ** wt * np.exp(0.3 * rng.normal())
        v = 10.0 * np.exp(0.2 * rng.normal())
        ka = np.exp(0.2 * rng.normal())
        c = oral(TIMES, dose, ka, cl, v, lag=lag)
        dv = c * (1 + 0.15 * rng.normal(size=len(c)))
        sex = int(rng.integers(0, 2))
        for t, y in zip(TIMES, dv, strict=True):
            rows.append(dict(ID=i + 1, TIME=t, DV=y, Dose=dose, WT=w, SEX=sex))
    return pd.DataFrame(rows)


def population(tmp_path, df):
    f = Path(tmp_path) / "d.csv"
    df.to_csv(f, index=False)
    return tf.Problem.from_text(
        MODEL + f'fit oral\ndata "{f}"\nunit ID\ndoses Dose at t=0 into depot\n'
        "observe conc = DV\nestimate CL ~ lognormal(median=1, sdlog=0.3)\n"
        "estimate V ~ lognormal(median=10, sdlog=0.2)\n"
        "estimate ka ~ lognormal(median=1, sdlog=0.2)\n"
        "error conc ~ proportional(0.15)\nmethod laplace\n"
        "options rtol=1e-6 atol=1e-8 progress=none\n"
    )


def warnings_of(p):
    return [f for f in p.findings if f.severity == "warning"]


# ----------------------------------------------------------------------------- the pieces
def test_one_measurement_per_unit_is_a_t_test():
    r = np.random.default_rng(0).normal(0.3, 1.0, 25)
    n, g, m, se, p = _test(r, np.arange(25))
    t = stats.ttest_1samp(r, 0.0)
    assert (n, g) == (25, 25)
    assert m == pytest.approx(r.mean())
    assert se == pytest.approx(r.std(ddof=1) / 5)
    assert p == pytest.approx(t.pvalue)


def test_a_units_measurements_count_once():
    """Copies of each unit's residual: the clustered standard error does not shrink."""
    r = np.random.default_rng(1).normal(0.0, 1.0, 10)
    one = _test(r, np.arange(10))
    four = _test(np.repeat(r, 4), np.repeat(np.arange(10), 4))
    assert four[2] == pytest.approx(one[2])
    assert four[3] == pytest.approx(one[3])
    assert _test(r[:4], np.zeros(4)) is None  # one unit: not tested
    # the same residual in every unit, up to rounding or exactly: a certain misfit
    for same in (np.full(10, -1 / 0.15), -1 / 0.15 + 1e-16 * np.arange(10)):
        n, g, m, se, p = _test(same, np.arange(10))
        assert se == 0.0 and p == 0.0
    assert _test(np.zeros(10), np.arange(10))[4] == 1.0


def test_spread_by_chi_square():
    from tenqsp_fit.patterns import _spread

    r = np.random.default_rng(2).normal(0.0, 2.0, 30)
    n, g, sd, se, p = _spread(r, np.arange(30))
    assert sd == pytest.approx(np.sqrt(np.mean(r**2)))
    assert p == pytest.approx(2 * stats.chi2.sf(np.sum(r**2), 30))


def test_holm_by_hand():
    np.testing.assert_allclose(_holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    np.testing.assert_allclose(_holm([0.5]), [0.5])


def test_groups():
    labels, order = _groups_of(np.array([0.5, 1, 1, 2, 0.5]), per_unit=None, kind="time")
    assert order == ["0.5", "1", "2"] and list(labels) == ["0.5", "1", "1", "2", "0.5"]
    w = np.linspace(50, 100, 40)
    labels, order = _groups_of(w, per_unit=w, kind="number")
    assert len(order) == 4 and order[0].startswith("< ") and order[-1].startswith(">= ")
    assert pd.Series(labels).value_counts().min() >= 9
    labels, order = _groups_of(np.array(["b", "a", "b"]), per_unit=None, kind="level")
    assert order == ["a", "b"]
    labels, order = _groups_of(np.array([0, 1, 1, 0]), per_unit=np.array([0, 1]),
                               kind="number")  # fmt: skip
    assert order == ["0", "1"]


def test_runs_split_by_sign_and_gaps():
    t = pd.DataFrame({"value": [-1.0, -0.9, 0.8, 0.1, 0.7, 0.6],
                      "pattern": [True, True, True, False, True, True]})  # fmt: skip
    assert _runs(t) == [[0, 1], [2], [4, 5]]


# ----------------------------------------------------------------------------- fits
def test_the_true_model_is_not_flagged(tmp_path):
    r = tf.fit(pooled(tmp_path, pooled_table()))
    p = r.patterns()
    assert p.residual == "IWRES" and not warnings_of(p)
    assert {"time", "prediction", "dose", "SITE", "SEX"} <= set(p.checked)
    assert any(f.check == "residual patterns" and f.severity == "note"
               for f in r.doctor().findings)  # fmt: skip
    assert "no pattern" in str(p.findings[-1])


def test_a_saturable_elimination_fitted_as_linear(tmp_path):
    r = tf.fit(pooled(tmp_path, pooled_table(units=24, km=0.5)))
    p = r.patterns()
    w = [f for f in warnings_of(p) if f.message.startswith("dose 10, time")]
    assert w and "below the predictions" in w[0].message
    assert "size of the dose" in w[0].remedy
    assert "time within each dose" in str(p.findings[-1])


def test_a_lag_left_out(tmp_path):
    r = tf.fit(pooled(tmp_path, pooled_table(lag=0.75)))
    w = [f for f in warnings_of(r.patterns()) if f.message.startswith("time")]
    early = w[0]
    assert early.message.startswith("time 0.25") and "below the predictions" in early.message
    assert "before the peak" in early.message or "while the predictions rise" in early.message
    assert "ka" in early.remedy and "more than elsewhere" in early.remedy


def test_a_proportional_error_fitted_as_additive(tmp_path):
    r = tf.fit(pooled(tmp_path, pooled_table(prop=0.25), error="additive(0.5)"))
    w = warnings_of(r.patterns())
    spread = [f for f in w if "SD by prediction" in f.message]
    assert spread and "proportional or combined" in spread[0].remedy


def test_by_columns_and_the_table(tmp_path):
    df = pooled_table()
    df["BATCH"] = np.where(df.TIME > 4, "late", "early")  # changes within a unit
    r = tf.fit(pooled(tmp_path, df))
    p = r.patterns(by="BATCH")
    assert "BATCH" in p.checked
    assert list(p.table.columns) == ["factor", "link", "group", "statistic", "n", "units",
                                     "value", "se", "p", "p_holm", "pattern"]  # fmt: skip
    assert set(p.table.statistic) == {"mean", "sd"}
    assert set(p.table[p.table.statistic == "sd"].factor) == {"time", "prediction"}
    assert len(p.data) == len(df) and "IWRES" in p.data
    p.plot()
    with pytest.raises(ValueError, match="not a column"):
        r.patterns(by="NOPE")
    with pytest.raises(ValueError, match="residual is"):
        r.patterns(residual="cwres")


# ----------------------------------------------------------------------------- population
@pytest.mark.slow
def test_population_true_model_and_npd(tmp_path):
    r = tf.fit(population(tmp_path, population_table(seed=3)))
    p = r.patterns()
    assert p.residual == "npd" and not warnings_of(p)
    assert "z(CL, V, ka) by WT" in str(p.findings[-1])
    q = r.patterns(residual="iwres")
    assert "shrinkage" in q.note
    nd = r.npde(n=200)
    np.testing.assert_array_equal(r.patterns().data.npd, nd.table.npd)  # reused


@pytest.mark.slow
def test_population_weight_left_out(tmp_path):
    r = tf.fit(population(tmp_path, population_table(seed=0, wt=1.5)))
    w = warnings_of(r.patterns())
    assert [f.message.split(":")[0] for f in w] == ["z(CL) by WT"]
    assert w[0].remedy == "try an effect of WT on CL."


@pytest.mark.slow
def test_population_lag_left_out_in_the_doctor(tmp_path):
    r = tf.fit(population(tmp_path, population_table(seed=0, lag=0.75)))
    w = [f for f in r.doctor().findings
         if f.check == "residual patterns" and f.severity == "warning"]  # fmt: skip
    assert w[0].message.startswith("time 0.25–0.5")
    assert "ka" in w[0].remedy
