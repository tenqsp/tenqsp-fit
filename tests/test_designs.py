# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Candidate designs compared by the expected Fisher information (``compare_designs``)."""

from pathlib import Path

import numpy as np
import pytest
import tenqsp as tq
from test_laplace import TIMES, lin_problem

import tenqsp_fit as tf

EXAMPLES = Path(__file__).parents[1] / "docs" / "examples"


def _mvn_fim(mean_cov, x, h=1e-6):
    """The Fisher information of independent normal vectors y_i ~ N(mu_i(x), V_i(x)) by
    central differences: sum_i dmu' V^-1 dmu + 1/2 tr(V^-1 dV V^-1 dV)."""
    p = len(x)
    mu0, V0 = mean_cov(x)
    dmu, dV = [], []
    for k in range(p):
        e = np.zeros(p)
        e[k] = h * max(1.0, abs(x[k]))
        m1, V1 = mean_cov(x + e)
        m2, V2 = mean_cov(x - e)
        dmu.append((m1 - m2) / (2 * e[k]))
        dV.append((V1 - V2) / (2 * e[k]))
    F = np.zeros((p, p))
    for i in range(len(mu0)):
        Vi = np.linalg.inv(V0[i])
        for a in range(p):
            for b in range(p):
                F[a, b] += dmu[a][i] @ Vi @ dmu[b][i]
                F[a, b] += 0.5 * np.trace(Vi @ dV[a][i] @ Vi @ dV[b][i])
    return F


def _se(c, name, x):
    v = c.table.loc[name].iloc[0]
    return v if name.startswith("corr(") else v / 100 * abs(x)


def test_population_linear_model_is_exact(tmp_path):
    """y = A e^{-kt} + B with A, B normal and correlated: FO is exact, and the information
    is that of the units' multivariate normal measurements."""
    p = lin_problem(tmp_path)
    p.check()
    from tenqsp_fit.likelihood import objective

    names = list(objective(p).names)
    x = dict(zip(names, objective(p).x0, strict=True))
    n_units = 8
    t = np.array(TIMES)

    def mean_cov(v):
        mA, sA, mB, sB, k, rho, sig = v
        e = np.exp(-k * t)
        one = np.ones_like(t)
        cross = rho * sA * sB * (np.outer(e, one) + np.outer(one, e))
        V = sA**2 * np.outer(e, e) + sB**2 * np.outer(one, one) + cross + sig**2 * np.eye(len(t))
        return np.tile(mA * e + mB, (n_units, 1)), np.tile(V, (n_units, 1, 1))

    order = ["A.mean", "A.sd", "B.mean", "B.sd", "k", "corr(A,B)", "y.additive"]
    assert names == order
    v = np.array([x[n] for n in order])
    F = _mvn_fim(mean_cov, v)
    ref = np.sqrt(np.diag(np.linalg.inv(F)))
    c = tf.compare_designs(p, {"data": None})
    for n, s in zip(order, ref, strict=True):
        assert _se(c, n, x[n]) == pytest.approx(s, rel=1e-5), n


def test_one_set_of_parameters(tmp_path):
    p = lin_problem(tmp_path, correlate=False,
                    estimate="estimate A = 9\nestimate B = 1.2\nestimate k = 0.25\n")  # fmt: skip
    p._method = None
    p.method("optimize")
    t = np.array([0.5, 1, 3, 9])

    def mean_cov(v):
        A, B, k, sig = v
        mu = A * np.exp(-k * t) + B
        return np.tile(mu, (8, 1)), np.tile(sig**2 * np.eye(len(t)), (8, 1, 1))

    x = {"A": 9.0, "B": 1.2, "k": 0.25, "y.additive": 0.5}
    F = _mvn_fim(mean_cov, np.array(list(x.values())))
    ref = np.sqrt(np.diag(np.linalg.inv(F)))
    c = tf.compare_designs(p, {"new times": tf.design(times=list(t))})
    for (n, v), s in zip(x.items(), ref, strict=True):
        assert _se(c, n, v) == pytest.approx(s, rel=1e-5), n
    assert "measurements normal around the predictions" in repr(c)


def test_units_scale_the_information(tmp_path):
    p = lin_problem(tmp_path)
    c = tf.compare_designs(p, {"8": None, "32": tf.design(units=32)})
    r = c.table.iloc[:7]
    np.testing.assert_allclose(r["32"], r["8"] / 2, rtol=1e-9)
    assert c.table.loc["D-efficiency", "32"] == pytest.approx(4.0, rel=1e-9)


def test_a_design_that_cannot_tell_the_quantities_apart(tmp_path):
    """Measured at one time only, A and B (and k) cannot be told apart."""
    p = lin_problem(tmp_path, correlate=False,
                    estimate="estimate A = 9\nestimate B = 1.2\nestimate k = 0.25\n")  # fmt: skip
    p._method = None
    p.method("optimize")
    c = tf.compare_designs(p, {"one time": tf.design(times=[2])})
    assert np.isinf(c.table.loc["A", "one time"])
    assert c.table.loc["smallest eigenvalue ratio", "one time"] < 1e-10


def test_after_a_fit_with_a_regimen_and_mistakes_named():
    p = tf.load(EXAMPLES / "theoph_pop.tq")
    p._options["progress"] = "none"
    r = tf.fit(p)
    rich = [0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 24]
    double = tf.design(times=rich, regimen=tq.bolus("depot", 9.0, times=[0]))
    c = r.compare_designs({"data": None, "rich": tf.design(times=rich), "double dose": double})
    assert "at the estimates" in repr(c) and "FO approximation" in repr(c)
    assert np.all(np.isfinite(c.table.to_numpy()))
    # the fit's own SEs (FOCE-I, observed information) for CL and ke: within 15 %
    t = r.table().set_index("quantity")["RSE %"]
    for n in ("CL.median", "ke", "conc.additive"):
        assert c.table.loc[n, "data"] == pytest.approx(t[n], rel=0.15)
    with pytest.raises(ValueError, match="not an output the fit measures"):
        r.compare_designs({"bad": tf.design(times={"cc": [1, 2]})})
    with pytest.raises(ValueError, match="needs its sampling times"):
        r.compare_designs({"bad": tf.design(regimen=tq.bolus("depot", 9.0, times=[0]))})
    with pytest.raises(ValueError, match="positive whole number"):
        tf.design(units=0)


def test_remedies_of_a_structural_ridge(tmp_path):
    """y = a b^2 e^{-kt}: only a b^2 is determined. A prior of sdlog 0.5 on a gives a 50 %
    and b 25 % (log b = (log ab^2 - log a) / 2); on b, b 50 % and a 100 %; no added time
    separates them."""
    from test_doctor import prod_problem

    r = tf.fit(prod_problem(tmp_path))
    rem = r.remedies()
    ((who, lines),) = rem.ridges
    assert who == ["a", "b"]
    text = "\n".join(lines)
    assert "a prior on a (sdlog 0.5): a 50 %, b 25 %" in text
    assert "a prior on b (sdlog 0.5): a 100 %, b 50 %" in text
    assert "the ridge is structural for this design" in text
    ridge = [f for f in r.doctor().findings if f.check == "ridge"][0]
    assert "Expected RSEs: fix a: b " in ridge.remedy and "result.remedies()" in ridge.remedy


def test_remedies_find_the_sampling_time_that_helps(tmp_path):
    """Three quantities measured at two times: one more time determines them."""
    import pandas as pd

    t = np.array([0.5, 1.0])
    df = pd.DataFrame({"ID": 1, "TIME": t, "DV": 9 * np.exp(-0.25 * t) + 1.2})
    f = tmp_path / "two.csv"
    df.to_csv(f, index=False)
    p = tf.Problem.from_text(
        "model lin\nparam A=10, B=1, k=0.3\nd_t(e) = -k*e\ne(0) = 1\nobservable y = A*e + B\n"
        f'fit two\ndata "{f}"\nunit ID\nobserve y = DV\nestimate A = 9, B = 1.2, k = 0.25\n'
        "error y ~ additive(fix(0.05))\nmethod optimize\n"
        "options rtol=1e-10 atol=1e-12 progress=none checks=quick\n"
    )
    r = tf.fit(p)
    rem = r.remedies(grid=20)
    assert rem.ridges
    last = rem.ridges[0][1][-1]
    assert last.startswith("one more sampling time at ") and "not determined" not in last


def test_an_output_not_measured_leaves_the_others_errors():
    """A design without one output gives that output's error model no information: it is
    shown as not measured, and the other quantities' errors are still computed."""
    import pandas as pd

    model = tq.Model.from_text(
        "model two\nparam A = 9, k = 0.3, m = 0.5\n"
        "observable a = A*exp(-k*t)\nobservable b = A*m*exp(-k*t)\n"
    )
    t = [0.5, 1.0, 2.0, 4.0, 8.0]
    rows = [(ti, "a", 9 * np.exp(-0.3 * ti)) for ti in t]
    rows += [(ti, "b", 4.5 * np.exp(-0.3 * ti)) for ti in t]
    data = pd.DataFrame(rows, columns=["TIME", "DVID", "DV"]).sort_values("TIME", kind="stable")
    p = tf.Problem.from_text(
        'fit two\nobserve a = DV where DVID == "a"\nobserve b = DV where DVID == "b"\n'
        "estimate A = 9\nestimate k = 0.3\nestimate m = 0.5\n"
        "error a ~ additive(0.2)\nerror b ~ additive(0.2)\nmethod optimize\n",
        model=model,
    )
    p.data(data)
    c = tf.compare_designs(p, {"both": None, "a only": tf.design(times={"a": t})})
    tab = c.table
    assert np.isnan(tab.loc["b.additive", "a only"])
    for n in ("A", "k", "a.additive"):
        assert np.isfinite(tab.loc[n, "a only"]), n
    assert np.isinf(tab.loc["m", "a only"])  # only b informs m
    assert "-: an output the design does not measure (D-efficiency without b.additive)" in repr(c)
