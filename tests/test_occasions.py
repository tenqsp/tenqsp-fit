# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Variability between occasions: the notation (``sdlog_occasion=``, ``occasion OCC``), the
checks of the data, the occasions each unit reads, the switch of a parameter's value at each
occasion's start within one run (against a solve by hand, the state carried over), the
scores of occasions a unit does not have (they change nothing), and the fit against NONMEM's
on the same data (validation/occasions)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tenqsp as tq
from scipy.integrate import solve_ivp

import tenqsp_fit as tf
from tenqsp_fit.errors import ProblemError

HERE = Path(__file__).parents[1] / "validation" / "occasions"
MODEL = tq.Model.from_text("""
model pk1
param ka = 1, CL = 2, V = 20
d_t(depot) = -ka*depot
d_t(centr) = ka*depot - CL/V*centr
observable Cp = centr/V
""")
FIT = """fit pk1
unit ID
occasion OCC
doses into depot
observe Cp = DV
estimate ka ~ lognormal(median=1, sdlog=0.3)
estimate CL ~ lognormal(median=2, sdlog=0.3, sdlog_occasion=0.2)
estimate V ~ lognormal(median=20, sdlog=0.3)
error Cp ~ proportional(0.1)
method laplace
options progress=none checks=quick
"""


def _data(units=(1, 2, 3)) -> pd.DataFrame:
    return pd.read_csv(HERE / "iov.csv").query("ID in @units").reset_index(drop=True)


def _problem(text=FIT, data=None) -> tf.Problem:
    p = tf.Problem.from_text(text, model=MODEL)
    p.data(_data() if data is None else data)
    return p


# ----------------------------------------------------------------------------- notation
def test_the_spread_between_occasions_is_an_argument():
    d = tf.lognormal(median=2, sdlog=0.3, sdlog_occasion=0.2)
    assert str(d) == "lognormal(median=2, sdlog=0.3, sdlog_occasion=0.2)"
    assert str(tf.normal(mean=1, sd=1, sd_occasion=tf.fix(0.5))).endswith("sd_occasion=fix(0.5))")
    d = tf.logitnormal(median=0.5, sdlogit=1, sdlogit_occasion=0.1)
    assert "sdlogit_occasion=0.1" in str(d)
    with pytest.raises(TypeError, match="Did you mean 'sdlog_occasion'"):
        tf.lognormal(median=2, sdlog=0.3, sd_occasion=0.2)
    with pytest.raises(ValueError, match="leave it out"):
        tf.lognormal(median=2, sdlog=0.3, sdlog_occasion=0)
    with pytest.raises(TypeError, match="weibull takes none"):
        tf.weibull(shape=1, scale=1, sd_occasion=0.1)
    with pytest.raises(TypeError, match="not a formula"):
        tf.lognormal(median=2, sdlog=0.3, sdlog_occasion="a*WT")
    with pytest.raises(TypeError, match="give one spread between occasions"):
        tf.lognormal(median=2, sdlog=0.3, sdlog_occasion=0.2, cv_occasion=0.2)


def test_the_text_round_trips():
    p = _problem()
    text = p.to_text()
    assert "occasion OCC\n" in text
    q = tf.Problem.from_text(text, model=MODEL)
    q.data(_data())
    assert q == p
    assert "CL.sdlog_occasion" in p.estimated()
    assert "occasions OCC: 2 per unit" in p.summary()


def test_a_spread_between_occasions_needs_a_spread_between_units():
    p = tf.Problem(MODEL)
    with pytest.raises(ValueError, match="give it a spread between units too"):
        p.estimate("CL", tf.lognormal(median=2, sdlog=0, sdlog_occasion=0.2))


# ----------------------------------------------------------------------------- checks
@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda t, d: (t.replace("occasion OCC\n", ""), d), "no occasion is named; add: occ"),
        (lambda t, d: (t.replace(", sdlog_occasion=0.2", ""), d), "no quantity varies between"),
        (lambda t, d: (t, d.rename(columns={"OCC": "OCCA"})), "the data have no column 'OCC'"),
        (lambda t, d: (t, d.assign(OCC=d.OCC.where(d.index != 3))), "missing on row 4"),
        (lambda t, d: (t, d.assign(OCC=np.where(d.TIME == 72, 1, d.OCC))), "comes back to 1"),
        (lambda t, d: (t.replace("occasion OCC", "occasion ID"), d), "the same column"),
    ],
)
def test_the_checks_say_what_to_change(edit, message):
    text, data = edit(FIT, _data())
    p = tf.Problem.from_text(text, model=MODEL)
    p.data(data)
    with pytest.raises(ProblemError, match=message):
        p.check()


def test_each_unit_reads_its_occasions():
    data = _data()
    data = data[~((data.ID == 3) & (data.OCC == 2))]  # unit 3: one occasion only
    data = data[~((data.ID == 3) & (data.TIME == 48))]
    units = _problem(data=data).units()
    assert units[0].occasions == (1, 2)
    # the trough at 48 h is recorded before the dose that opens occasion 2, with occasion 1:
    # it keeps occasion 1's values, so the switch is just after 48 h
    assert 48 < units[0].starts[0] < 48 + 1e-6
    assert units[2].occasions == (1,) and units[2].starts == ()


def test_occasions_read_from_a_column_other_than_dv():
    """No EVID, DV or AMT column: the occasions are read from the rows of the observed
    column, as from DV."""
    obs = _data().query("EVID == 0")[["ID", "TIME", "DV", "OCC"]].reset_index(drop=True)
    text = FIT.replace("doses into depot\n", "")
    dv = _problem(text, obs).units()
    conc = _problem(text.replace("= DV", "= CONC"), obs.rename(columns={"DV": "CONC"})).units()
    assert [u.occasions for u in conc] == [u.occasions for u in dv]
    assert [u.starts for u in conc] == [u.starts for u in dv]
    assert conc[0].occasions == (1, 2)


# ----------------------------------------------------------------------------- the runs
def test_the_value_switches_at_the_occasion_and_the_state_carries_over():
    """Unit 1 with chosen scores: its predictions equal a solve by hand, segment by segment,
    with CL of occasion 1 to 48 h and of occasion 2 after it."""
    p = _problem(data=_data((1,)))
    obj = tf.objective(p)
    cond = obj._cond
    x = np.asarray(obj.x0, float)
    names = list(obj.names)
    Z = np.zeros((1, obj.q))
    Z[0, cond.score_names.index("CL@1")] = 1.0
    Z[0, cond.score_names.index("CL@2")] = -0.5
    P = cond._model_params(x, Z)
    pred = np.asarray(cond._predictions(x, cond._run(P))["Cp"])[0]
    ka, V = x[names.index("ka.median")], x[names.index("V.median")]
    s_occ = x[names.index("CL.sdlog_occasion")]
    cl = x[names.index("CL.median")] * np.exp(s_occ * np.array([1, -0.5]))
    u = p.units()[0]
    t = u.observations["Cp"].times

    def rhs(_, y, c):
        return [-ka * y[0], ka * y[0] - c / V * y[1]]

    first = solve_ivp(rhs, (0, 48), [100, 0], args=(cl[0],), rtol=1e-11, atol=1e-12,
                      dense_output=True)  # fmt: skip
    second = solve_ivp(rhs, (48, 72), first.y[:, -1] + [100, 0], args=(cl[1],), rtol=1e-11,
                       atol=1e-12, dense_output=True)  # fmt: skip
    # the trough at 48 h is occasion 1's (before the dose); the rest after the dose
    ref = np.r_[first.sol(t[t <= 48])[1], second.sol(t[t > 48])[1]] / V
    np.testing.assert_allclose(pred, ref, rtol=1e-4)


def test_a_unit_with_fewer_occasions_is_not_changed_by_the_padding():
    """-2LL (FOCE-I) of all units at once equals the sum over a unit with one occasion
    alone and the others: the scores of the occasion it does not have change nothing."""
    data = _data()
    data = data[~((data.ID == 3) & ((data.OCC == 2) | (data.TIME == 48)))]
    whole = tf.objective(_problem(data=data))
    x = np.asarray(whole.x0, float)
    alone = tf.objective(_problem(data=data[data.ID == 3]))
    others = tf.objective(_problem(data=data[data.ID != 3]))
    assert alone._cond.n_occasions == 1 and whole._cond.n_occasions == 2
    assert not whole._cond.active[2, -1] and whole._cond.active[0, -1]
    assert float(whole(x)) == pytest.approx(float(alone(x)) + float(others(x)), abs=1e-6)


# ----------------------------------------------------------------------------- vs NONMEM
@pytest.mark.slow
@pytest.mark.timeout(1800)
def test_foce_i_with_occasions_agrees_with_nonmem():
    """FOCE-I on validation/occasions: -2LL within 0.05 of NONMEM's (OFV + n log 2 pi), every
    estimate within 0.1 of its SE, every SE within 2 %."""
    ref = pd.read_csv(HERE / "reference_nonmem.csv").set_index("quantity")
    p = _problem(FIT.replace(" checks=quick", ""), data=pd.read_csv(HERE / "iov.csv"))
    r = tf.fit(p)
    nonmem_m2ll = -1178.9517642 + 600 * np.log(2 * np.pi)
    assert r.m2ll == pytest.approx(nonmem_m2ll, abs=0.05)
    t = r.table().set_index("quantity")
    for q, ref_q in [("ka.median", "ka.median"), ("CL.median", "CL.median"),
                     ("V.median", "V.median")]:  # fmt: skip
        assert abs(r.estimates[q] - ref.estimate[ref_q]) < 0.1 * ref.se[ref_q]
        assert t.SE[q] == pytest.approx(ref.se[ref_q], rel=0.02)
    for q in ("ka", "CL", "V"):
        sd = np.sqrt(ref.estimate[f"{q}.var"])
        se = ref.se[f"{q}.var"] / (2 * sd)  # delta method: var -> sdlog
        assert abs(r.estimates[f"{q}.sdlog"] - sd) < 0.1 * se
    sd = np.sqrt(ref.estimate["CL.var_occasion"])
    se = ref.se["CL.var_occasion"] / (2 * sd)
    assert abs(r.estimates["CL.sdlog_occasion"] - sd) < 0.1 * se
    assert t.SE["CL.sdlog_occasion"] == pytest.approx(se, rel=0.02)
    assert set(r.shrinkage) == {"ka", "CL", "V", "CL between occasions"}
    ind = r.individual()
    assert {"CL@1", "CL@2"} <= set(ind.columns)


@pytest.mark.slow
@pytest.mark.timeout(3600)
def test_saem_with_occasions_agrees_with_nonmem():
    """SAEM on validation/occasions: the spread between occasions and the typical values
    within 2 standard errors of NONMEM's, the -2LL (importance sampling) within 3 of FOCE-I's
    (the two approximations differ little here)."""
    ref = pd.read_csv(HERE / "reference_nonmem.csv").set_index("quantity")
    text = FIT.replace("method laplace", "method saem replicates=1").replace(" checks=quick", "")
    r = tf.fit(_problem(text, data=pd.read_csv(HERE / "iov.csv")))
    for q in ("ka.median", "CL.median", "V.median"):
        assert abs(r.estimates[q] - ref.estimate[q]) < 2 * ref.se[q]
    sd = np.sqrt(ref.estimate["CL.var_occasion"])
    se = ref.se["CL.var_occasion"] / (2 * sd)
    assert abs(r.estimates["CL.sdlog_occasion"] - sd) < 2 * se
    assert abs(r.m2ll - (-1178.9517642 + 600 * np.log(2 * np.pi))) < 3


def test_a_prediction_is_for_one_occasion():
    # a new regimen has no occasions: the typical curve is the model at the medians, and a new
    # unit's range carries the spread between occasions as well as between units
    r = tf.fit(_problem())
    t = np.linspace(0.5, 24, 12)
    dose = tq.bolus("depot", 100.0, times=[0])
    ka, cl, v = (r.estimates[f"{k}.median"] for k in ("ka", "CL", "V"))
    k = cl / v
    exact = 100 * ka / (v * (ka - k)) * (np.exp(-k * t) - np.exp(-ka * t))
    one = r.predict(regimen=dose, times=t, n=1)  # the one draw is the estimates
    np.testing.assert_allclose(one.table["median"], exact, rtol=1e-4)
    pr = r.predict(regimen=dose, times=t, between_units=True, n=50)
    assert np.all(pr.table["new unit 95 %"] > pr.table["new unit 5 %"])


def test_the_doctor_warns_of_few_occasions():
    from types import SimpleNamespace

    from tenqsp_fit.doctor import _occasions

    units = [SimpleNamespace(occasions=(1, 2))] * 3 + [SimpleNamespace(occasions=(1,))] * 20
    cond = SimpleNamespace(iov=("CL",), _units=units)
    (f,) = _occasions(SimpleNamespace(objective=SimpleNamespace(_cond=cond)))
    assert f.check == "few occasions" and "only 3 of 23 units" in f.message
    cond.iov = ()
    assert _occasions(SimpleNamespace(objective=SimpleNamespace(_cond=cond))) == []


def test_nuts_samples_the_occasions_scores():
    """NUTS's potential has every unit's occasion scores, and it and its gradient are finite."""
    import jax
    import jax.numpy as jnp

    from tenqsp_fit.laplace import Laplace
    from tenqsp_fit.nuts import Posterior

    p = _problem(FIT.replace("method laplace", "method nuts"))
    lap = Laplace(p)
    post = Posterior(p, lap, lap._cond)
    assert post.q == 3 + 2 and post.d == len(lap.names) + 3 * 5
    flat = jnp.asarray(post.flat(np.asarray(lap.x0, float), np.full((3, 5), 0.1)))
    v, g = jax.value_and_grad(post.potential)(flat)
    assert np.isfinite(float(v)) and np.all(np.isfinite(np.asarray(g)))
    assert np.any(np.asarray(g)[-2:] != 0)  # the last occasion's scores reach the data
