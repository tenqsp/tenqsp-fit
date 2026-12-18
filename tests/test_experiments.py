# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Several experiments in one problem: the same fit as one table with indicator formulas,
the sum of separate fits when nothing is shared, text and Python, and the results by
experiment."""

import numpy as np
import pandas as pd
import pytest
import tenqsp as tq

import tenqsp_fit as tf
from tenqsp_fit.errors import FitTextError, ProblemError

ORAL = """model oral
param ka=1, CL=1, V=10
d_t(depot) = -ka*depot
d_t(centr) = ka*depot - CL/V*centr
observable conc = centr/V
"""
TIMES = np.array([0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 24])
OPT = "options rtol=1e-8 atol=1e-10 progress=none checks=quick\n"


def table(seed, units=6, V=10.0, CL=1.0, prop=0.12):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(units):
        dose = (10.0, 30.0, 100.0)[i % 3]
        cl = CL * np.exp(0.2 * rng.normal())
        k, ka = cl / V, 1.0
        c = dose * ka / (V * (ka - k)) * (np.exp(-k * TIMES) - np.exp(-ka * TIMES))
        dv = c * (1 + prop * rng.normal(size=len(c)))
        rows += [dict(ID=i + 1, TIME=t, DV=y, Dose=dose) for t, y in zip(TIMES, dv, strict=True)]
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("exp")
    a, b = table(1), table(2, V=7.0)
    a.to_csv(d / "a.csv", index=False)
    b.to_csv(d / "b.csv", index=False)
    both = pd.concat([a.assign(STUDY=0), b.assign(STUDY=1, ID=b.ID + 100)], ignore_index=True)
    both.to_csv(d / "both.csv", index=False)
    return d


def two(d, shared, first="", second="", method="optimize", error="proportional(s)"):
    return tf.Problem.from_text(ORAL + f"""fit two
{shared}
method {method}
{OPT}
experiment first
data "{d / 'a.csv'}"
unit ID
doses Dose at t=0 into depot
observe conc = DV
error conc ~ {error}
{first}
experiment second
data "{d / 'b.csv'}"
unit ID
doses Dose at t=0 into depot
observe conc = DV
error conc ~ {error}
{second}
""")  # fmt: skip


# ----------------------------------------------------------------------------- the problem
def test_text_and_python(files):
    p = two(files, "estimate ka = 1, CL = 1, V = 10, s = 0.1", second="estimate V = 8")
    assert p.estimated() == ["ka", "CL", "V", "s", "V@second"]
    q = tf.Problem.from_text(p.to_text(), model=p.model)
    assert q == p
    assert "experiment second" in p.to_text() and "estimate V = 8" in p.to_text()
    r = tf.Problem(p.model, name="two")
    r.estimate("ka", 1)
    r.estimate("CL", 1)
    r.estimate("V", 10)
    r.estimate("s", 0.1)
    r.method("optimize")
    r.options(rtol=1e-8, atol=1e-10, progress="none", checks="quick")
    for name, f in (("first", "a.csv"), ("second", "b.csv")):
        e = r.experiment(name)
        e.data(str(files / f))
        e.unit("ID")
        e.doses(column="Dose", at=0, into="depot")
        e.observe("conc", "DV")
        e.error("conc", tf.proportional("s"))
    r.experiment("second").estimate("V", 8)
    assert r.to_text() == p.to_text()
    s = p.summary()
    assert "2 experiments: 12 units, 132 observations" in s
    assert "experiment second" in s and "its own    estimate V = 8" in s
    assert "V = V@second in second; V elsewhere" in s
    assert "ka = " not in s


def test_lines_in_the_wrong_place(files):
    with pytest.raises(FitTextError, match="method is for the whole problem"):
        tf.Problem.from_text(ORAL + "fit x\nestimate ka = 1\nexperiment a\nmethod optimize\n")
    with pytest.raises(FitTextError, match="the data lines go in the experiments"):
        tf.Problem.from_text(ORAL + f'fit x\ndata "{files / "a.csv"}"\nexperiment a\n')
    with pytest.raises(FitTextError, match="experiment a is given twice"):
        tf.Problem.from_text(ORAL + "fit x\nexperiment a\nexperiment a\n")
    p = tf.Problem(tf.Problem.from_text(ORAL + "fit x\n").model)
    p.experiment("a")
    with pytest.raises(ValueError, match="each experiment has its own"):
        p.unit("ID")
    with pytest.raises(ProblemError, match="experiment a: no data"):
        p.check()


# ----------------------------------------------------------------------------- the fit
VARYING_CL = "CL ~ lognormal(median=1, sdlog=0.3)"


@pytest.mark.parametrize("method,cl", [("optimize", "CL = 1"), ("laplace", VARYING_CL)])
def test_the_same_as_one_table_with_a_formula(files, method, cl):
    p = two(files, f"estimate ka = 1, {cl}, V = 10, s = 0.1", second="estimate V = 8",
            method=method)  # fmt: skip
    flat = tf.Problem.from_text(ORAL + f"""fit flat
data "{files / 'both.csv'}"
unit ID
doses Dose at t=0 into depot
observe conc = DV
V = V0*(1 - STUDY) + V1*STUDY
estimate ka = 1, {cl}, V0 = 10, V1 = 8, s = 0.1
error conc ~ proportional(s)
method {method}
{OPT}""")  # fmt: skip
    r, f = tf.fit(p), tf.fit(flat)
    assert r.m2ll == pytest.approx(f.m2ll, abs=1e-6)
    est, ref = r.estimates, f.estimates
    for a, b in (("V", "V0"), ("V@second", "V1"), ("ka", "ka"), ("s", "s")):
        assert est[a] == pytest.approx(ref[b], rel=1e-5)
    assert np.allclose(sorted(np.asarray(r.se)), sorted(np.asarray(f.se)), rtol=1e-3)


def test_nothing_shared_is_the_sum_of_the_separate_fits(files):
    own = "estimate ka = 1, CL = 1, V = 10"
    p = two(files, "", first=own, second=own, error="proportional(0.1)")
    r = tf.fit(p)
    total = 0.0
    for f in ("a.csv", "b.csv"):
        one = tf.Problem.from_text(ORAL + f"""fit one
data "{files / f}"
unit ID
doses Dose at t=0 into depot
observe conc = DV
estimate ka = 1, CL = 1, V = 10
error conc ~ proportional(0.1)
method optimize
{OPT}""")  # fmt: skip
        total += tf.fit(one).m2ll
    assert r.m2ll == pytest.approx(total, abs=1e-5)
    own = {f"{n}@{e}" for n in ("ka", "CL", "V") for e in ("first", "second")}
    assert set(r.estimates) == own | {"conc@first.proportional", "conc@second.proportional"}


def test_results_by_experiment(files):
    p = two(files, "estimate ka = 1, CL ~ lognormal(median=1, sdlog=0.3), V = 10, s = 0.1",
            second="estimate V ~ lognormal(median=8, sdlog=0.2)", method="laplace")  # fmt: skip
    r = tf.fit(p)
    t = r.tables()
    sd, pa = t["sdtab"], t["patab"]
    assert list(sd.columns[:2]) == ["UNIT", "EXPERIMENT"]
    assert set(sd.EXPERIMENT) == {"first", "second"}
    assert set(sd.link) == {"conc@first", "conc@second"}
    assert pa.loc[pa.EXPERIMENT == "first", "V@second"].isna().all()
    assert pa.loc[pa.EXPERIMENT == "second", "V@second"].notna().all()
    # the model's V: the shared value in first, the experiment's own in second
    v_first = pa.loc[pa.EXPERIMENT == "first", "V"].to_numpy()
    assert np.allclose(v_first, r.estimates["V"])
    assert np.allclose(pa.loc[pa.EXPERIMENT == "second", "V"], pa.loc[pa.EXPERIMENT == "second",
                                                                    "V@second"])  # fmt: skip
    ind = r.individual()
    assert ind.loc[ind.EXPERIMENT == "first", "z(V@second)"].isna().all()
    assert np.isfinite(r.shrinkage["V@second"])
    with pytest.raises(ValueError, match=r"known only from its own data.*second: V@second"):
        r.loo(held_out="experiment", draws=60, refit=False)
    v = r.vpc(n=30)
    assert {"conc@first", "conc@second"} <= set(v.table.link)


def test_a_shared_named_error_and_a_fixed_value(files):
    p = two(files, "estimate ka = 1, CL = 1, V = 10, s = 0.1", first="fix ka = 1")
    r = tf.fit(p)
    assert "ka@first" not in r.estimates and "ka" in r.estimates
    pa = r.tables()["patab"]
    assert np.allclose(pa.loc[pa.EXPERIMENT == "first", "ka"], 1.0)
    assert np.allclose(pa.loc[pa.EXPERIMENT == "second", "ka"], r.estimates["ka"])


def test_a_prediction_is_for_one_experiment(files):
    p = two(files, "estimate ka = 1, CL = 1, V = 10, s = 0.1", second="estimate V = 7")
    r = tf.fit(p)
    with pytest.raises(ValueError, match="say which one the prediction is for"):
        r.predict(times=[1, 2, 4], n=5)
    import tenqsp as tq

    reg = tq.bolus("depot", 100, times=[0])
    a = r.predict(regimen=reg, times=[1, 2, 4, 8], n=5, experiment="first").table
    b = r.predict(regimen=reg, times=[1, 2, 4, 8], n=5, experiment="second").table
    # the same dose, a smaller V in second: higher concentrations
    assert (b["median"].to_numpy() > a["median"].to_numpy()).all()
    with pytest.raises(ValueError, match="no experiment 'thrid'"):
        r.predict(times=[1, 2], n=5, experiment="thrid")


@pytest.mark.slow
@pytest.mark.parametrize("method", ["saem", "nuts"])
def test_saem_and_nuts_agree_with_one_table(files, method):
    opts = ("saem explore=60 smooth=60 replicates=1" if method == "saem"
            else "nuts chains=2 warmup=300 samples=300")  # fmt: skip
    p = two(files, "estimate ka = 1, CL ~ lognormal(median=1, sdlog=0.3), V = 10, s = 0.1",
            second="estimate V = 8", method=opts)  # fmt: skip
    flat = tf.Problem.from_text(ORAL + f"""fit flat
data "{files / 'both.csv'}"
unit ID
doses Dose at t=0 into depot
observe conc = DV
V = V0*(1 - STUDY) + V1*STUDY
estimate ka = 1, CL ~ lognormal(median=1, sdlog=0.3), V0 = 10, V1 = 8, s = 0.1
error conc ~ proportional(s)
method {opts}
{OPT}""")  # fmt: skip
    r, f = tf.fit(p), tf.fit(flat)
    est, ref = r.estimates, f.estimates
    tol = 0.02 if method == "saem" else 0.1
    for a, b in (("V", "V0"), ("V@second", "V1"), ("ka", "ka"), ("CL.median", "CL.median")):
        assert est[a] == pytest.approx(ref[b], rel=tol)


def test_a_refit_drops_rows_from_each_experiment(files):
    from tenqsp_fit.experiments import without

    p = two(files, "estimate ka = 1, CL = 1, V = 10, s = 0.1")
    low = p._lowered()
    table = low._data.table
    units = low.units()
    assert len(units) == 12
    gone = np.flatnonzero(table.UNIT.to_numpy() == "second/2")
    w = without(low, rows_drop=gone)
    ids = [u.id for u in w.units()]
    assert len(ids) == 11 and "second/2" not in ids and "first/2" in ids
    first = np.flatnonzero(table.EXPERIMENT.to_numpy() == "first")
    w = without(low, rows_drop=first)
    assert {u.id.split("/")[0] for u in w.units()} == {"second"}
    assert set(w._experiment_index) == {1}  # second keeps its place
    held = [int(np.flatnonzero(table.UNIT.to_numpy() == "first/1")[0]), int(gone[3])]
    w = without(low, meas_rows=held, held_column="HELD_")
    n = {u.id: len(u.observations[f"conc@{u.id.split('/')[0]}"].times) for u in w.units()}
    assert n["first/1"] == 10 and n["second/2"] == 10 and n["first/2"] == 11


def test_holding_out_whole_experiments(files):
    p = two(files, "estimate ka = 1, CL ~ lognormal(median=1, sdlog=0.3), V = 10, s = 0.1",
            method="laplace")  # fmt: skip
    r = tf.fit(p)
    lo = r.loo(held_out="experiment", draws=60, refit=True, samples=30)
    assert len(lo.table) == 2 and np.isfinite(lo.elpd)


def test_a_formula_reads_another_experiments_quantity(files):
    p = two(files, "estimate ka = 1, CL = 1, s = 0.1", first="estimate Va = 10\nV = Va",
            second="estimate r = 0.8\nV = r*Va@first")  # fmt: skip
    r = tf.fit(p)
    pa = r.tables()["patab"]
    est = r.estimates
    assert np.allclose(pa.loc[pa.EXPERIMENT == "first", "V"], est["Va@first"])
    assert np.allclose(pa.loc[pa.EXPERIMENT == "second", "V"], est["r@second"] * est["Va@first"])
    with pytest.raises(ProblemError, match="'Vb@first' is not an estimated"):
        two(files, "estimate ka = 1, CL = 1, V = 10, s = 0.1", second="V = Vb@first").check()


def test_one_experiment_doses_and_another_does_not():
    """TenQSP wants every scenario to say what it doses; an experiment with no doses line
    gets an empty regimen, so the two can be fitted together."""
    model = tq.Model.from_text(
        "model dosed\nparam CL = 1, V = 1, B = 2\n"
        "d_t(centr) = -CL/V*centr\nobservable conc = centr/V + B\n"
    )
    one = pd.DataFrame({"TIME": [1.0, 2.0, 4.0], "DV": [3.0, 2.5, 2.1], "AMT": [0.0, 0.0, 0.0]})
    dosed = pd.DataFrame({"TIME": [1.0, 2.0, 4.0], "DV": [5.0, 4.0, 2.8], "DOSE": 10.0})
    p = tf.Problem(model, name="mixed")
    p.estimate("CL", 1.0)
    p.estimate("B", 2.0)
    p.method("optimize")
    flat = p.experiment("flat")
    flat.data(one)
    flat.observe("conc", "DV")
    flat.error("conc", tf.additive(0.2))
    iv = p.experiment("iv")
    iv.data(dosed)
    iv.doses(column="DOSE", at=0, into="centr")
    iv.observe("conc", "DV")
    iv.error("conc", tf.additive(0.2))
    r = tf.fit(p)
    assert np.isfinite(r.m2ll)
    # the undosed experiment really gets no dose: its curve is flat at B
    pred = r.predict(times=[1.0, 4.0], outputs=["conc"], experiment="flat")
    v = pred.table["median"].to_numpy()
    assert v[0] == pytest.approx(v[1], rel=1e-6)
