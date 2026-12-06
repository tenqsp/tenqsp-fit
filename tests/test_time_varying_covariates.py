# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Covariates that change within a unit: the ``interpolate`` statement (next, the default;
previous; linear), -2LL against a closed form (a one-compartment bolus whose clearance follows
the weight: piecewise exponential decay), the value at a record's time, occasions together
with such covariates, the text and summary, the refusals, a fit that recovers a covariate
exponent, and covariates constant within each unit read as before."""

import math

import numpy as np
import pandas as pd
import pytest
import tenqsp as tq

import tenqsp_fit as tf
from tenqsp_fit.errors import FitTextError, ProblemError
from tenqsp_fit.units import covariate_at

MODEL = tq.Model.from_text("""
model iv
param CL = 1, V = 10
d_t(A) = -CL/V*A
observable C = A/V
observable kel = CL/V
""")
FIT = """fit iv
unit ID
{interp}
doses into A
observe C = DV
CL = CL_pop*(WT/70)
estimate CL_pop = 2
fix V = 10
error C ~ proportional(0.1)
method optimize
options progress=none checks=quick rtol=1e-11 atol=1e-12{backend}
"""
# unit 1: the weight changes at a measurement, on a record that is not a measurement (EVID
# 2), and comes back; it is on the dose row too. Unit 2: the same weight throughout.
ROWS = [  # ID, TIME, EVID, AMT, DV, WT
    (1, 0, 1, 100, np.nan, 70),
    (1, 1, 0, 0, 8.0, 70),
    (1, 2, 0, 0, 6.5, 80),
    (1, 3, 2, 0, np.nan, 85),
    (1, 4, 0, 0, 4.0, 80),
    (1, 6, 0, 0, 2.5, 90),
    (2, 0, 1, 100, np.nan, 60),
    (2, 1, 0, 0, 8.5, 60),
    (2, 3, 0, 0, 6.0, 60),
]


def _data(rows=ROWS) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["ID", "TIME", "EVID", "AMT", "DV", "WT"])
    df["MDV"] = (df.EVID != 0).astype(int)
    return df


def _problem(interp="", data=None, backend="", text=FIT) -> tf.Problem:
    p = tf.Problem.from_text(text.format(interp=interp, backend=backend), model=MODEL)
    p.data(_data() if data is None else data)
    return p


def _weight(T, W, t, how):
    """The weight at t, by the convention's definition (not the library's helper)."""
    if how == "linear":
        return float(np.interp(t, T, W))
    if how == "next":  # the first record at t or later; after the last, the last
        later = [w for s, w in zip(T, W, strict=True) if s >= t]
        return later[0] if later else W[-1]
    earlier = [w for s, w in zip(T, W, strict=True) if s <= t]  # previous
    return earlier[-1] if earlier else W[0]


def _m2ll_by_hand(df, how, CL_pop=2.0, V=10.0, b=0.1):
    """-2LL of the bolus model: A(t) = 100 exp(-int_0^t CL_pop W(s)/70/V ds), the integral
    exact on each piece (the weight constant on a step, a straight line for linear)."""
    total = 0.0
    for _, g in df.groupby("ID"):
        T, W = list(g.TIME.astype(float)), list(g.WT.astype(float))
        for t, dv in zip(g.TIME[g.EVID == 0], g.DV[g.EVID == 0], strict=True):
            grid = sorted({0.0, float(t), *(s for s in T if s < t)})
            integral = 0.0
            for a, c in zip(grid[:-1], grid[1:], strict=True):
                if how == "linear":
                    integral += (c - a) * (_weight(T, W, a, how) + _weight(T, W, c, how)) / 2
                else:
                    integral += (c - a) * _weight(T, W, (a + c) / 2, how)
            f = 100 * math.exp(-CL_pop / 70 / V * integral) / V
            sd = b * math.sqrt(f * f + 1e-24)  # the floor at atol (negligible here)
            total += ((dv - f) / sd) ** 2 + 2 * math.log(sd) + math.log(2 * math.pi)
    return total


# ----------------------------------------------------------------------------- -2LL
@pytest.mark.parametrize(
    "interp, how",
    [
        ("", "next"),
        ("interpolate next", "next"),
        ("interpolate previous", "previous"),
        ("interpolate linear", "linear"),
    ],
)
def test_minus_2ll_matches_the_closed_form(interp, how):
    obj = tf.objective(_problem(interp))
    value = float(obj(obj.x0))
    assert value == pytest.approx(_m2ll_by_hand(_data(), how), rel=1e-8)
    assert obj.interpolation == how and obj.changing == ("WT",)


def test_the_jax_backend_gives_the_same():
    obj = tf.objective(_problem("interpolate previous", backend=" backend=jax"))
    assert obj.backend == "jax"
    assert float(obj(obj.x0)) == pytest.approx(_m2ll_by_hand(_data(), "previous"), rel=1e-8)


@pytest.mark.parametrize("how", ["next", "previous", "linear"])
def test_at_a_record_the_value_is_its_own(how):
    """A quantity that reads the parameter directly (kel = CL/V) at each record's time shows
    that record's covariate value, whatever the convention."""
    obj = tf.objective(_problem(f"interpolate {how}"))
    x = np.asarray(obj.x0)
    times = (0.5, 1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)
    sim = obj._model.simulator(outputs=["kel"], rtol=1e-10)
    scenarios = [s.replace(times=times) for s in obj._scenarios]
    out = np.asarray(sim.function(scenarios, wrt=obj._wrt_arg)(obj._model_params(x))["kel"])
    T, W = [0.0, 1, 2, 3, 4, 6], [70.0, 70, 80, 85, 80, 90]
    expected = [2.0 * _weight(T, W, t, how) / 70 / 10 for t in times]
    assert out[0] == pytest.approx(expected, rel=1e-12)
    assert out[1] == pytest.approx([2.0 * 60 / 70 / 10] * len(times), rel=1e-12)
    for t, w in zip(T[1:], W[1:], strict=True):  # each record's own value at its time
        assert covariate_at(T, W, t, how) == w


def test_occasions_and_changing_covariates_together():
    """A spread between occasions and a weight that changes: each piece of time reads its
    occasion's effect and its weight (against the closed form at given normal scores)."""
    df = _data()
    df["OCC"] = np.where(df.TIME >= 4, 2, 1)
    text = (
        FIT.replace("CL = CL_pop*(WT/70)\nestimate CL_pop = 2\n", "")
        .replace(
            "method optimize",
            "estimate CL ~ lognormal(median=CL_pop*(WT/70), sdlog=0.3, sdlog_occasion=0.2)\n"
            "estimate CL_pop = 2\nmethod laplace",
        )
        .replace("unit ID\n", "unit ID\noccasion OCC\n")
    )
    z, z1, z2 = 0.7, -0.4, 0.9  # unit 1's scores: between units, occasion 1, occasion 2
    T, W = [0.0, 1, 2, 3, 4, 6], [70.0, 70, 80, 85, 80, 90]

    def k(t, how):  # clearance over V at t: occasion 2 from t = 4 on
        eff = math.exp(0.3 * z + 0.2 * (z2 if t >= 4 else z1))
        return 2.0 * _weight(T, W, t, how) / 70 * eff / 10

    for how in ("next", "previous", "linear"):
        p = _problem(f"interpolate {how}", data=df, text=text)
        obj = tf.objective(p)
        cond = obj._cond
        x = np.asarray(obj.x0)
        Z = np.zeros((2, cond.n_scores))
        Z[0] = [z, z1, z2]
        preds = cond._predictions(x, cond._run(cond._model_params(x, Z)))["C"]

        expected = []
        for t in (1.0, 2.0, 4.0, 6.0):
            grid = sorted({0.0, t, *(s for s in [*T, 4.0] if s < t)})
            integral = 0.0
            for a, c in zip(grid[:-1], grid[1:], strict=True):
                if how == "linear":  # a straight line within an occasion
                    eps = 1e-12
                    integral += (c - a) * (k(a + eps, how) + k(c - eps, how)) / 2
                else:
                    integral += (c - a) * k((a + c) / 2, how)
            expected.append(100 * math.exp(-integral) / 10)
        assert np.asarray(preds)[0, :4] == pytest.approx(expected, rel=1e-8), how


# ----------------------------------------------------------------------------- text, summary
def test_the_statement_round_trips_and_shows():
    p = _problem("interpolate previous")
    text = p.to_text()
    assert "occasion" not in text and "interpolate previous\n" in text
    q = tf.Problem.from_text(text, model=MODEL)
    q.data(_data())
    assert q == p
    assert "WT changes within units; interpolate previous" in p.summary()
    # the default when there is no statement, said so; not written in the text
    p = _problem()
    assert "interpolate next (default)" in p.summary()
    assert "interpolate" not in p.to_text()
    # in Python
    r = tf.Problem(MODEL)
    r.interpolate("linear")
    assert r._interpolate == "linear"


def test_no_row_in_the_summary_without_changing_covariates():
    df = _data()
    df["WT"] = df.groupby("ID").WT.transform("first")
    assert "covariates" not in _problem(data=df).summary()
    assert (
        "none changes within a unit; interpolate linear"
        in _problem("interpolate linear", data=df).summary()
    )


def test_units_and_table_hold_the_changes():
    p = _problem()
    u1, u2 = p.units()
    assert math.isnan(u1.covariates["WT"]) and u2.covariates == {"WT": 60.0}
    assert u1.changes == {"WT": ((0.0, 1.0, 2.0, 3.0, 4.0, 6.0), (70.0, 70, 80, 85, 80, 90))}
    assert "WT changing" in repr(u1)
    table = p.table()
    assert list(table.WT[table.ID == 1]) == [70.0, 70, 80, 80, 90]  # the dose row: t=0


# ----------------------------------------------------------------------------- refusals
def test_a_bad_value_is_refused():
    with pytest.raises(ValueError, match="next, previous or linear, got 'nxt'"):
        tf.Problem(MODEL).interpolate("nxt")
    with pytest.raises(FitTextError, match="line 3: interpolate step"):
        _problem("interpolate step")
    p = tf.Problem(MODEL)
    p.interpolate("next")
    with pytest.raises(ValueError, match="given twice"):
        p.interpolate("linear")


def test_two_values_at_one_time_are_refused():
    rows = [*ROWS[:3], (1, 2, 2, 0, np.nan, 81), *ROWS[3:]]
    with pytest.raises(ProblemError, match=r"WT \(a covariate\) has two different values at t=2 "
                       "in unit 1"):  # fmt: skip
        _problem(data=_data(rows)).check()
    # the same value twice at one time is one point
    rows = [*ROWS[:3], (1, 2, 2, 0, np.nan, 80), *ROWS[3:]]
    _problem(data=_data(rows)).check()


def test_text_that_changes_within_a_unit_is_refused():
    df = _data().astype({"WT": object})
    df.loc[2, "WT"] = "heavy"
    with pytest.raises(ProblemError, match="changes within unit 1 and is not a number"):
        _problem(data=df).check()


def test_saem_refuses_a_changing_covariate_in_a_distribution():
    text = FIT.replace("CL = CL_pop*(WT/70)\nestimate CL_pop = 2\n", "").replace(
        "method optimize",
        "estimate CL ~ lognormal(median=CL_pop*(WT/70), sdlog=0.3)\nestimate CL_pop = 2\n"
        "method saem",
    )
    p = _problem(text=text)
    with pytest.raises(ProblemError, match="reads WT, a covariate that changes within a unit"):
        tf.fit(p)


def test_the_fitted_model_is_refused_for_a_unit_whose_values_change():
    df = _simulated(n_units=3)
    r = tf.fit(_fit_problem(df))
    with pytest.raises(ValueError, match="CL changes with time within a unit"):
        r.model()
    with pytest.raises(ValueError, match="CL changes with time within a unit"):
        r.model(unit=1)
    patab = r.tables()["patab"]
    assert patab.CL.isna().all() and patab.WT.isna().all()
    pr = r.predict(times=[1.0, 2.0], covariates={"WT": 70})  # one weight: as before
    assert np.all(np.isfinite(pr.table["median"]))


# ----------------------------------------------------------------------------- a fit
FIT_BETA = """fit iv
unit ID
doses into A
observe C = DV
CL = CL_pop*(WT/70)^beta
estimate CL_pop = 1
estimate beta = 0.5
estimate V = 5
error C ~ proportional(0.1)
method optimize
options progress=none checks=quick
"""


def _simulated(n_units=8, seed=1, beta=1.5, how="next"):
    """Weights that drift within each unit; concentrations from the closed form."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(1, n_units + 1):
        w0, slope = rng.uniform(50, 90), rng.uniform(-3, 3)
        rows.append((i, 0.0, 1, 100, np.nan, round(w0, 1)))
        rows += [(i, t, 0, 0, 0.0, round(w0 + slope * t, 1)) for t in (0.5, 1, 2, 4, 6, 9)]
    df = _data(rows)
    for _, g in df.groupby("ID"):
        T, W = list(g.TIME), list(g.WT)
        for r in g.index[g.EVID == 0]:
            t = df.TIME[r]
            grid = sorted({0.0, t, *(s for s in T if s < t)})
            integral = sum((c - a) * (_weight(T, W, (a + c) / 2, how) / 70) ** beta
                           for a, c in zip(grid[:-1], grid[1:], strict=True))  # fmt: skip
            f = 100 * math.exp(-2.0 / 10 * integral) / 10
            df.loc[r, "DV"] = f * math.exp(0.05 * rng.standard_normal())
    return df


def _fit_problem(df, interp=""):
    text = FIT_BETA if not interp else FIT_BETA.replace("unit ID\n", f"unit ID\n{interp}\n")
    p = tf.Problem.from_text(text, model=MODEL)
    p.data(df)
    return p


def test_a_fit_recovers_the_covariate_exponent():
    df = _simulated()
    r = tf.fit(_fit_problem(df))  # no statement: next, as the data were made
    est = dict(zip(r.names, r.x, strict=True))
    assert est["beta"] == pytest.approx(1.5, abs=0.15)
    assert est["CL_pop"] == pytest.approx(2.0, rel=0.05)
    assert est["V"] == pytest.approx(10.0, rel=0.05)
    # the same data read as previous fit worse: the convention matters
    worse = tf.objective(_fit_problem(df, "interpolate previous"))
    assert float(worse(r.x)) > r.m2ll + 1.0


# ----------------------------------------------------------------------------- unchanged
def test_a_covariate_constant_within_units_is_read_as_before():
    df = _data()
    df["WT"] = df.groupby("ID").WT.transform("first")
    objs = [tf.objective(_problem(interp, data=df)) for interp in ("", "interpolate linear")]
    for obj in objs:
        assert obj._pieces is None  # the model is not rewritten
        assert obj._wrt == ("CL",)
        assert obj.changing == ()
    v = [float(o(o.x0)) for o in objs]
    assert v[0] == v[1]
    assert v[0] == pytest.approx(_m2ll_by_hand(df, "next"), rel=1e-8)
    assert _problem(data=df).units()[0].covariates == {"WT": 70.0}
