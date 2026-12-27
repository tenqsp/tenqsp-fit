# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Leave-one-out cross-validation, LOO-PIT and posterior predictive checks. Oracles: the exact
leave-one-out predictive density of a straight line with a known error SD and a flat prior
(closed form), arviz-stats' loo on the same pointwise log-likelihood, exact refits without a
group, and fits that are wrong on purpose (an outlier, a wrong error model, a lag time left
out), which the checks must flag."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy import stats

import tenqsp_fit as tf
from tenqsp_fit.loo import _with_starts, psis_loo

matplotlib.use("Agg")

LINE = """model line
param E0 = 40, prog = 1
observable E = E0 + prog*t
"""
TIMES = np.array([0.0, 4, 8, 12, 26, 52])


def line_table(seed=5, units=4, outlier=0.0):
    rng = np.random.default_rng(seed)
    t = np.tile(TIMES, units)
    df = pd.DataFrame(dict(ID=np.repeat(np.arange(1, units + 1), len(TIMES)), TIME=t,
                           DV=50 + 2 * t + 3 * rng.normal(size=t.size)))  # fmt: skip
    df.loc[5, "DV"] += outlier
    df["STUDY"] = np.where(df.ID <= units // 2, "A", "B")
    return df


def line(tmp_path, df, extra=""):
    f = Path(tmp_path) / "line.csv"
    df.to_csv(f, index=False)
    return tf.Problem.from_text(
        LINE + f'fit line\ndata "{f}"\nunit ID\n{extra}observe E = DV\n'
        "estimate E0 ~ normal(mean=40, sd=0)\nestimate prog ~ normal(mean=1, sd=0)\n"
        "error E ~ additive(fix(3))\nmethod optimize\noptions progress=none\n"
    )


def exact_line_loo(df, sd=3.0):
    """log p(y_j | y_-j) of a straight line, flat prior on (E0, prog), known SD."""
    X = np.column_stack([np.ones(len(df)), df.TIME])
    y = df.DV.to_numpy()
    out = []
    for j in range(len(y)):
        m = np.arange(len(y)) != j
        A = np.linalg.inv(X[m].T @ X[m])
        b = A @ X[m].T @ y[m]
        out.append(stats.norm.logpdf(y[j], X[j] @ b, sd * np.sqrt(1 + X[j] @ A @ X[j])))
    return np.array(out)


ORAL = """model oral
param ka=1, CL=1, V=10
d_t(depot) = -ka*depot
d_t(centr) = ka*depot - CL/V*centr
observable conc = centr/V
"""
OTIMES = np.array([0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 24])


def oral_table(seed=0, units=12, lag=0.0, prop=0.15):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(units):
        dose = (10.0, 30.0, 100.0)[i % 3]
        t = np.maximum(OTIMES - lag, 0.0)
        k = 0.1
        c = dose / (10 * (1 - k)) * (np.exp(-k * t) - np.exp(-t))
        dv = c * (1 + prop * rng.normal(size=len(c)))
        rows += [dict(ID=i + 1, TIME=a, DV=b, Dose=dose) for a, b in zip(OTIMES, dv, strict=True)]
    return pd.DataFrame(rows)


def oral(tmp_path, df, error="proportional(0.15)"):
    f = Path(tmp_path) / "oral.csv"
    df.to_csv(f, index=False)
    return tf.Problem.from_text(
        ORAL + f'fit oral\ndata "{f}"\nunit ID\ndoses Dose at t=0 into depot\n'
        f"observe conc = DV\nestimate ka = 1, CL = 1, V = 10\nerror conc ~ {error}\n"
        "method optimize\noptions rtol=1e-8 atol=1e-10 progress=none checks=quick\n"
    )


# ----------------------------------------------------------------------------- the pieces
def test_psis_agrees_with_arviz():
    import arviz as az
    import arviz_stats

    rng = np.random.default_rng(0)
    L = rng.normal(-1.0, 0.4, size=(800, 6))
    L[:, 2] += 3 * rng.standard_t(2, size=800).clip(-10, 0)  # a heavier tail
    elpd, lppd, k, _ = psis_loo(L, np.full(800, -np.log(800)))
    dt = az.from_dict({"posterior": {"a": rng.normal(size=(1, 800))},
                       "log_likelihood": {"y": L[None]}})  # fmt: skip
    ref = arviz_stats.loo(dt, pointwise=True)
    np.testing.assert_allclose(elpd, np.asarray(ref.elpd_i), atol=1e-8)
    np.testing.assert_allclose(k, np.asarray(ref.pareto_k), atol=1e-8)
    np.testing.assert_allclose(lppd, np.log(np.exp(L).mean(0)))


def test_starts_from_values(tmp_path):
    p = line(tmp_path, line_table())
    q = _with_starts(p, {"E0": 51.5, "prog": 1.9})
    names, x0, _ = q._starts()
    assert dict(zip(names, x0, strict=True)) == {"E0": 51.5, "prog": 1.9}
    assert p._starts()[1].tolist() == [40.0, 1.0]  # the problem itself is unchanged


def test_held_out_statement(tmp_path):
    p = line(tmp_path, line_table(), extra="held out STUDY\n")
    assert p._held_out == "STUDY" and "held out STUDY" in p.to_text()
    q = tf.Problem.from_text(p.to_text(model=True))
    assert q._held_out == "STUDY"
    df = line_table()
    df["BATCH"] = np.where(df.TIME > 10, 1, 2)  # changes within a unit
    with pytest.raises(tf.ProblemError, match="BATCH changes within unit"):
        line(tmp_path, df, extra="held out BATCH\n").check()
    with pytest.raises(tf.ProblemError, match="no column 'NOPE'"):
        line(tmp_path, line_table(), extra="held out NOPE\n").check()
    with pytest.raises(tf.ProblemError, match="held out observation"):
        tf.Problem.from_text(p.to_text(model=True).replace("held out STUDY", "held STUDY"))


# ----------------------------------------------------------------------------- LOO
def test_a_straight_line_against_the_exact_loo(tmp_path):
    df = line_table(outlier=25.0)
    r = tf.fit(line(tmp_path, df))
    lo = r.loo(held_out="observation", draws=1000)
    ex = exact_line_loo(df)
    t = lo.table
    assert (t.pareto_k > 0.7).sum() == 1 and t.pareto_k[5] > 0.7  # the outlier
    assert t.how[5] == "refit" and lo.refitted == [t.group[5]]
    np.testing.assert_allclose(t.elpd, ex, atol=0.06)
    assert lo.elpd == pytest.approx(ex.sum(), abs=0.3)
    assert lo.se == pytest.approx(np.sqrt(len(ex)) * t.elpd.std(ddof=1))
    (w,) = [f for f in r.doctor().findings
            if f.check == "leave-one-out" and f.severity == "warning"]  # fmt: skip
    assert "Pareto k > 0.7 for 1 of 24 observations" in w.message
    assert "1/E@52" in repr(lo)


def test_units_and_studies_held_out_against_the_exact_loo(tmp_path):
    """Without values that vary between units, a held-out unit (or study) is its
    measurements together: their joint predictive density without them, in closed form."""
    from scipy.stats import multivariate_normal

    df = line_table(units=6)
    r = tf.fit(line(tmp_path, df))
    X = np.column_stack([np.ones(len(df)), df.TIME])
    y = df.DV.to_numpy()

    def exact(rows):
        m = ~rows
        A = np.linalg.inv(X[m].T @ X[m])
        b = A @ X[m].T @ y[m]
        Xg = X[rows]
        return multivariate_normal(Xg @ b, 9.0 * (np.eye(len(Xg)) + Xg @ A @ Xg.T)).logpdf(y[rows])

    by_unit = r.loo(draws=800, refit=False)
    assert len(by_unit.table) == 6 and list(by_unit.table.measurements) == [6] * 6
    ex = [exact((df.ID == u).to_numpy()) for u in range(1, 7)]
    np.testing.assert_allclose(by_unit.table.elpd, ex, atol=0.15)
    by_study = r.loo(held_out="STUDY", draws=800, refit=False)
    assert list(by_study.table.group) == ["A", "B"]
    ex = [exact((df.STUDY == s).to_numpy()) for s in "AB"]
    np.testing.assert_allclose(by_study.table.elpd, ex, atol=0.5)
    by_obs = r.loo(held_out="observation", draws=800, refit=False)
    with pytest.raises(ValueError, match="hold out different groups"):
        by_unit.compare(by_obs)


def test_compare(tmp_path):
    df = oral_table(units=9)
    good = tf.fit(oral(tmp_path, df))
    bad = tf.fit(oral(tmp_path, df, error="additive(0.5)"))
    c = good.loo(draws=200, refit=False).compare(bad.loo(draws=200, refit=False))
    assert list(c.columns) == ["model", "elpd", "se", "elpd_diff", "se_diff"]
    assert c.elpd_diff[1] < -2 * c.se_diff[1]  # the wrong error model predicts worse


def test_kfold_when_many_groups_are_influential(tmp_path, monkeypatch):
    import tenqsp_fit.loo as L

    monkeypatch.setattr(L, "K_BAD", -1.0)  # every group "influential": K-fold
    r = tf.fit(line(tmp_path, line_table(units=6)))
    lo = r.loo(draws=200, k=3)
    assert lo.kfold == 3 and set(lo.table.how) == {"fold 1", "fold 2", "fold 3"}
    ref = r.loo(draws=200, refit=False)
    # K-fold leaves out two units at a time: no better than leaving out one
    assert lo.elpd < ref.elpd + 1.0


# ----------------------------------------------------------------------------- LOO-PIT
def test_pit_uniform_for_the_true_model_and_not_for_a_wrong_error_model(tmp_path):
    df = oral_table(units=24, prop=0.25)
    good = tf.fit(oral(tmp_path, df, error="proportional(0.25)"))
    lo = good.loo(held_out="observation", draws=300, refit=False)
    assert lo.pit_test()[1] > 0.05
    assert not [f for f in good.doctor().findings if "LOO-PIT" in f.message]
    bad = tf.fit(oral(tmp_path, df, error="additive(0.5)"))
    bad.loo(held_out="observation", draws=300, refit=False)
    (w,) = [f for f in bad.doctor().findings if "LOO-PIT" in f.message]
    assert "too wide" in w.message or "too narrow" in w.message
    lo.plot_pit()
    lo.plot_k()


# ----------------------------------------------------------------------------- PPC
def test_ppc_of_the_true_model_and_of_a_lag_left_out(tmp_path):
    good = tf.fit(oral(tmp_path, oral_table(units=12)))
    p = good.ppc(n=100)
    assert list(p.table.statistic) == ["max", "tmax", "last"]
    assert p.table.p.min() > 0.05 and p.n == 100
    assert set(p.groups.columns) == {"group", "statistic", "observed", "replicated", "quantile"}
    p.plot()
    bad = tf.fit(oral(tmp_path, oral_table(units=12, lag=1.5)))
    q = bad.ppc({"Cmin": "min", "first": lambda d: d.DV.to_numpy()[np.argmin(d.TIME)]}, n=100)
    assert list(q.table.statistic) == ["Cmin", "first"]
    w = [f for f in bad.doctor().findings if f.check == "predictive checks"]
    assert any(f.severity == "warning" and f.message.startswith("first") for f in w)
    with pytest.raises(ValueError, match="unknown statistic"):
        bad.ppc("median")


# ----------------------------------------------------------------------------- population
THEOPH = Path(__file__).parents[1] / "docs" / "examples" / "theoph_pop.tq"


@pytest.mark.slow
@pytest.mark.timeout(600)  # a fit, two exact refits and PSIS: 164 s here, past the 120 s default
def test_theophylline_psis_against_exact_refits():
    import tenqsp_fit.loo as L

    r = tf.fit(tf.load(THEOPH), progress="none")
    lo = r.loo(draws=200, refit=False)
    held = L.held_out_of(r)
    meas = L.measurements(r)
    g, labels, units_of = L.groups_of(r, held, meas)
    rows = L._rows_of_groups(r, held, meas, g, units_of)
    for k in (2, 3):  # Pareto k well below 0.7
        rf = L._refit(r, **rows([k]))
        e = L._refit_elpd(r, rf, held, meas, g, [k], units_of, draws=200, samples=100,
                          seed=0)[k]  # fmt: skip
        assert lo.table.elpd[k] == pytest.approx(e, abs=0.5)
    obs = r.loo(held_out="observation", draws=200, refit=False)
    assert 20 < obs.p_loo < 40  # 6 quantities and 12 units' 2 values each


@pytest.mark.slow
def test_occasions_held_out_and_saem():
    """An occasion is predicted from its unit's other measurements (its own effect integrated
    out): p_loo stays near the number of quantities and values, not hundreds."""
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from test_occasions import FIT, MODEL, _data

    p = tf.Problem.from_text(FIT, model=MODEL)
    p.data(_data(tuple(range(1, 7))))
    r = tf.fit(p)
    lo = r.loo(held_out="OCC", draws=60, samples=50, refit=False)
    assert len(lo.table) == 12 and np.isfinite(lo.table.elpd).all()
    assert 0 < lo.p_loo < 40
    pp = r.ppc(held_out="OCC", n=40)
    assert pp.held_kind == "occasion" and len(pp.groups) == 12 * 3
    q = tf.Problem.from_text(FIT.replace("method laplace", "method saem explore=60 smooth=40"),
                             model=MODEL)  # fmt: skip
    q.data(_data(tuple(range(1, 7))))
    rs = tf.fit(q)
    ls = rs.loo(draws=60, samples=50, refit=False)
    assert len(ls.table) == 6 and np.isfinite(ls.elpd)


@pytest.mark.slow
def test_nuts_agrees_with_laplace_on_theophylline(tmp_path):
    text = THEOPH.read_text(encoding="utf-8").replace(
        "method laplace", "method nuts chains=2 warmup=300 samples=300\noptions progress=none"
    )
    (tmp_path / "theoph.csv").write_bytes((THEOPH.parent / "theoph.csv").read_bytes())
    (tmp_path / "t.tq").write_text(text, encoding="utf-8")
    rn = tf.fit(tf.load(tmp_path / "t.tq"))
    ln = rn.loo(draws=200, refit=False)
    assert "draws (NUTS)" in ln.source
    assert ln.elpd == pytest.approx(-186.7, abs=2.0)  # laplace's, and exact refits': -186.6
    assert 5 < ln.p_loo < 15
