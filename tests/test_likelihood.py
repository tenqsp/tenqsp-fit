# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""``tf.objective``: -2 log-likelihood of a problem. Oracles: oral one-compartment PK in
closed form, with the error models, M3 and the floor near zero written out by hand."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import tenqsp_fit as tf

jax.config.update("jax_enable_x64", True)

PK = """model pk
param ka=1.6, CL=0.04, ke=0.086
d_t(depot) = -ka*depot
d_t(centr) = ka*depot - ke*centr
observable conc = centr*ke/CL
"""
TIMES = (0.5, 1, 2, 4, 8, 24)
DOSE = {1: 4.0, 2: 5.0, 3: 6.0}
WT = {1: 50.0, 2: 70.0, 3: 90.0}
TIGHT = "options rtol=1e-10 atol=1e-12\n"


def conc(t, dose, ka, CL, ke):
    t = np.asarray(t, float)
    return dose * ka * ke / (CL * (ka - ke)) * (np.exp(-ke * t) - np.exp(-ka * t))


def table():
    rng = np.random.default_rng(1)
    rows = []
    for i in (1, 2, 3):
        for t in TIMES:
            y = conc(t, DOSE[i], 1.5, 0.04, 0.08) * (1 + 0.1 * rng.normal()) + 0.2 * rng.normal()
            rows.append(dict(ID=i, TIME=t, DV=y, Dose=DOSE[i], WT=WT[i]))
    return pd.DataFrame(rows)


def make(f, fit, model=PK, method="optimize"):
    """A problem on the data file ``f`` with the fit statements ``fit``."""
    return tf.Problem.from_text(
        model
        + f'fit pk\ndata "{f}"\nunit ID\ndoses Dose at t=0 into depot\n'
        + fit
        + f"\nmethod {method}\n"
        + TIGHT
    )


@pytest.fixture
def data_file(tmp_path):
    f = tmp_path / "pk.csv"
    table().to_csv(f, index=False)
    return f


def hand_normal(dv, f, sd):
    return np.sum(((dv - f) / sd) ** 2 + 2 * np.log(sd) + math.log(2 * math.pi))


def predictions(x, cl=None):
    df = table()
    ka, CL, ke = x
    cl = np.array([cl[i] for i in df.ID]) if cl is not None else CL
    return df.DV.to_numpy(), conc(df.TIME, df.Dose, ka, cl, ke)


@pytest.mark.parametrize(
    "error, sd",
    [
        ("additive(0.3)", lambda f: 0.3 + 0 * f),
        ("proportional(0.2)", lambda f: 0.2 * np.sqrt(f**2 + 1e-24)),
        ("combined(0.3, 0.2)", lambda f: np.sqrt(0.09 + (0.2 * f) ** 2)),
        ("combined1(0.3, 0.2)", lambda f: 0.3 + 0.2 * np.sqrt(f**2 + 1e-24)),
        ("power(0.2, 0.8)", lambda f: 0.2 * np.sqrt(f**2 + 1e-24) ** 0.8),
    ],
)
def test_error_models_against_the_closed_form(data_file, error, sd):
    obj = tf.objective(
        make(
            data_file,
            f"observe conc = DV\nestimate ka = 1.4, CL = 0.05, ke = 0.07\nerror conc ~ {error}",
        )
    )
    assert obj.names[:3] == ("ka", "CL", "ke") and obj.n_observations == 18
    dv, f = predictions(obj.x0[:3])
    np.testing.assert_allclose(float(obj(obj.x0)), hand_normal(dv, f, sd(f)), rtol=1e-8)


def test_gradient_against_finite_differences(data_file):
    obj = tf.objective(
        make(
            data_file,
            "observe conc = DV\nestimate ka = 1.4, CL = 0.05, ke = 0.07\nerror conc ~ "
            "combined(0.3, 0.2)",
        )  # fmt: skip
    )
    x = jnp.asarray(obj.x0)
    g = jax.grad(obj)(x)
    for i in range(len(x)):
        h = 1e-6 * abs(float(x[i]))
        fd = (float(obj(x.at[i].add(h))) - float(obj(x.at[i].add(-h)))) / (2 * h)
        np.testing.assert_allclose(float(g[i]), fd, rtol=1e-5)


def _most_at_starts(obj):
    return max(obj._fs.steps(obj._model_params(jnp.asarray(obj.x0, dtype=jnp.float64))))


def test_a_limit_on_each_solves_steps(data_file, monkeypatch):
    """A run that needs far more steps than at the starts fails (NaN, a rejected point):
    with the limit at 1 times the starts' work, a 1e4 times faster absorption (a stiff
    start) is over it; with the default 50 times (at least 5000), it runs. The limit is set
    from the fit's first run (``limit_steps``): an input of the compiled functions."""
    fit = "observe conc = DV\nestimate ka = 1.4, CL = 0.05, ke = 0.07\nerror conc ~ additive(0.3)"
    x_far = lambda obj: jnp.asarray(obj.x0).at[0].multiply(1e4)  # noqa: E731
    obj = tf.objective(make(data_file, fit))
    assert obj.max_steps == 100_000  # until a run at the starts has been counted
    obj.limit_steps(_most_at_starts(obj))
    assert 5000 <= obj.max_steps <= 100_000
    assert np.isfinite(float(obj(x_far(obj))))
    import tenqsp_fit.likelihood as L

    monkeypatch.setattr(L, "STEP_FACTOR", 1)
    monkeypatch.setattr(L, "STEP_FLOOR", 1)
    tight = tf.objective(make(data_file, fit))
    tight.limit_steps(_most_at_starts(tight))
    assert tight.max_steps < 1000
    assert np.isfinite(float(tight(jnp.asarray(tight.x0))))
    assert np.isnan(float(tight(x_far(tight))))
    assert set(tight.status(x_far(tight)).values()) == {"too many steps"}


def test_fixed_error_quantities_and_bounds(data_file):
    obj = tf.objective(
        make(
            data_file,
            "observe conc = DV\nestimate ka = 1.4 in (0.1, 10), CL = 0.05, ke = 0.07\n"
            "error conc ~ combined(fix(0.3), 0.2)",
        )
    )
    assert obj.names == ("ka", "CL", "ke", "conc.proportional")
    assert obj.bounds[0] == (0.1, 10) and obj.bounds[1] == (-np.inf, np.inf)
    dv, f = predictions(obj.x0[:3])
    np.testing.assert_allclose(
        float(obj(obj.x0)), hand_normal(dv, f, np.sqrt(0.09 + (0.2 * f) ** 2)), rtol=1e-8
    )
    assert obj.unpack(obj.x0)["conc.proportional"] == 0.2
    assert obj.status(obj.x0) == {1: "ok", 2: "ok", 3: "ok"}
    assert "3 units, 18 measurements" in repr(obj)


def test_covariates_by_a_formula_of_the_fit(data_file):
    obj = tf.objective(
        make(
            data_file,
            "observe conc = DV\nestimate ka = 1.4, CL_pop = 0.05, ke = 0.07\n"
            "CL = CL_pop*(WT/70)^0.75\nerror conc ~ additive(0.3)",
        )
    )
    ka, cl_pop, ke, _ = obj.x0
    cl = {i: cl_pop * (WT[i] / 70) ** 0.75 for i in WT}
    dv, f = predictions((ka, None, ke), cl=cl)
    np.testing.assert_allclose(float(obj(obj.x0)), hand_normal(dv, f, 0.3), rtol=1e-8)


def m3_problem(tmp_path, df, censor, column_map=""):
    f_ = tmp_path / "pk.csv"
    df.to_csv(f_, index=False)
    return tf.Problem.from_text(
        PK + f'fit pk\ndata "{f_}"{column_map}\nunit ID\ndoses Dose at t=0 into depot\n'
        f"observe conc = DV\n{censor}\nestimate ka = 1.4, CL = 0.05, ke = 0.07\n"
        "error conc ~ additive(0.3)\nmethod optimize\n" + TIGHT
    )


def m3_want(obj, c):
    dv, f = predictions(obj.x0[:3])
    return hand_normal(dv[~c], f[~c], 0.3) - 2 * np.sum(norm.logcdf((2.0 - f[c]) / 0.3))


@pytest.mark.parametrize(
    "how, censor",
    [
        ("flag", "censor conc where CENS == 1 below LLOQ"),
        ("text", 'censor conc where DV == "BLQ" below 2'),
        ("below", "censor conc below 2"),
    ],
)
def test_m3_flag_text_or_below_the_limit(tmp_path, how, censor):
    df = table().assign(LLOQ=2.0, CENS=0)
    low = (df.DV < 2.0).to_numpy()
    assert low.sum() >= 2
    df["CENS"] = low.astype(int)
    if how == "flag":
        df["DV"] = np.where(low, 2.0, df.DV)  # BLQ written as the limit, with a flag
    elif how == "text":
        df["DV"] = np.where(low, "BLQ", df.DV.astype(str))
    p = m3_problem(tmp_path, df, censor)
    obj = tf.objective(p)
    assert obj.n_censored == low.sum()
    np.testing.assert_allclose(float(obj(obj.x0)), m3_want(obj, low), rtol=1e-8)
    s = p.summary()
    assert f"censored (M3, limit {'LLOQ' if how == 'flag' else '2'}): {low.sum()} rows" in s
    assert tf.Problem.from_text(p.to_text(model=True)) == p


@pytest.mark.parametrize("above", ["0", "LOW"])
def test_censored_between_two_limits(tmp_path, above):
    """With a lower limit (a number or a column), a censored value's term is the probability
    of the interval, -2 log(Phi((2 - f)/sd) - Phi((0 - f)/sd)) (Monolix's LIMIT)."""
    df = table().assign(CENS=0, LOW=0.0)
    low = (df.DV < 2.0).to_numpy()
    df["CENS"] = low.astype(int)
    df["DV"] = np.where(low, 2.0, df.DV)
    p = m3_problem(tmp_path, df, f"censor conc where CENS == 1 below 2 above {above}")
    obj = tf.objective(p)
    assert obj.n_censored == low.sum()
    dv, f = predictions(obj.x0[:3])
    interval = norm.cdf((2.0 - f[low]) / 0.3) - norm.cdf((0.0 - f[low]) / 0.3)
    want = hand_normal(dv[~low], f[~low], 0.3) - 2 * np.sum(np.log(interval))
    np.testing.assert_allclose(float(obj(obj.x0)), want, rtol=1e-8)
    assert float(obj(obj.x0)) > m3_want(obj, low)  # a narrower interval than M3's
    assert f"censored (between {above} and 2): {low.sum()} rows" in p.summary()
    assert tf.Problem.from_text(p.to_text(model=True)) == p
    g = jax.grad(obj)(jnp.asarray(obj.x0))
    assert np.all(np.isfinite(np.asarray(g)))


def test_a_lower_limit_is_checked(tmp_path):
    df = table().assign(CENS=0, LOW=0.0)
    low = (df.DV < 2.0).to_numpy()
    df["CENS"] = low.astype(int)
    with pytest.raises(ValueError, match="the lower limit .3. must be below the upper one"):
        m3_problem(tmp_path, df, "censor conc where CENS == 1 below 2 above 3")
    with pytest.raises(tf.ProblemError, match="the data have no column 'LOWER'"):
        m3_problem(tmp_path, df, "censor conc where CENS == 1 below 2 above LOWER").check()
    bad = df.assign(LOW=np.where(low, 5.0, 0.0))
    with pytest.raises(tf.ProblemError, match="the lower limit is not below the upper one"):
        m3_problem(tmp_path, bad, "censor conc where CENS == 1 below 2 above LOW").check()
    gone = df.assign(LOW=np.where(low, np.nan, 0.0))
    with pytest.raises(tf.ProblemError, match="LOW is missing .or not a number. on censored"):
        m3_problem(tmp_path, gone, "censor conc where CENS == 1 below 2 above LOW").check()


def test_flagged_rows_may_have_no_dv(tmp_path):
    """A BLQ row with DV missing ("."): read through the flag, with or without EVID."""
    df = table().assign(CENS=0)
    low = (df.DV < 2.0).to_numpy()
    df["CENS"] = low.astype(int)
    df["DV"] = np.where(low, np.nan, df.DV)
    obj = tf.objective(m3_problem(tmp_path, df, "censor conc where CENS == 1 below 2"))
    assert obj.n_censored == low.sum()
    np.testing.assert_allclose(float(obj(obj.x0)), m3_want(obj, low), rtol=1e-8)


def test_values_equal_to_the_limit_need_a_rule(tmp_path):
    df = table()
    low = (df.DV < 2.0).to_numpy()
    df["DV"] = np.where(low, 2.0, df.DV)  # BLQ written as the limit, no flag
    with pytest.raises(tf.ProblemError, match="measurements equal the limit exactly"):
        m3_problem(tmp_path, df, "censor conc below 2").check()
    p = m3_problem(tmp_path, df, "censor conc where DV < 2 below 2")  # measured values
    assert tf.objective(p).n_censored == 0


def test_text_in_dv_without_a_censor_rule(tmp_path):
    df = table()
    df["DV"] = df.DV.astype(str)
    df.loc[3, "DV"] = "BLQ"
    with pytest.raises(tf.ProblemError, match=r'DV: row 4 is not numbers .*: "BLQ"\. If a text'):
        m3_problem(tmp_path, df, "censor conc below 2").check()
    with pytest.raises(tf.ProblemError, match="compare it with a quoted text"):
        m3_problem(tmp_path, df, "censor conc where DV < 2 below 2").check()


def test_log_scale_link_and_the_floor_near_zero(tmp_path):
    """A unit whose prediction is 0 (no dose) on a log10 link: finite, and the gradient finite."""
    df = table()
    df["logDV"] = np.log10(np.abs(df.pop("DV")) + 1e-3)
    df.loc[df.ID == 3, "Dose"] = 0.0  # unit 3 predicts exactly 0
    f_ = tmp_path / "pk.csv"
    df.to_csv(f_, index=False)
    p = tf.Problem.from_text(
        PK + f'fit pk\ndata "{f_}" with DV=logDV\nunit ID\ndoses Dose at t=0 into depot\n'
        "observe log10(conc) = DV\nestimate ka = 1.4, CL = 0.05, ke = 0.07\n"
        "error log10(conc) ~ additive(0.2)\nmethod optimize\n" + TIGHT
    )
    obj = tf.objective(p)
    assert obj.floor == 1e-12  # the solver's atol
    x = jnp.asarray(obj.x0)
    assert np.isfinite(float(obj(x))) and np.all(np.isfinite(jax.grad(obj)(x)))
    dv, f = predictions(obj.x0[:3])
    dose = table().Dose.to_numpy() * (table().ID.to_numpy() != 3)
    f = conc(table().TIME, dose, *obj.x0[:3])
    eps = 1e-12
    floored = 0.5 * (f + np.sqrt(f**2 + 4 * eps**2))
    want = hand_normal(df.logDV.to_numpy(), np.log10(floored), 0.2)
    np.testing.assert_allclose(float(obj(x)), want, rtol=1e-8)


def test_the_models_own_doses_without_a_doses_line(tmp_path):
    model = PK.replace("observable", "dose depot at t=0: 4\nobservable")
    df = table()
    df = df[df.ID == 1].drop(columns="Dose")
    f_ = tmp_path / "pk.csv"
    df.to_csv(f_, index=False)
    p = tf.Problem.from_text(
        model + f'fit pk\ndata "{f_}"\nobserve conc = DV\nestimate ka = 1.4, CL = 0.05, '
        "ke = 0.07\nerror conc ~ additive(0.3)\nmethod optimize\n" + TIGHT
    )
    obj = tf.objective(p)
    dv = df.DV.to_numpy()
    f = conc(df.TIME, 4.0, *obj.x0[:3])
    np.testing.assert_allclose(float(obj(obj.x0)), hand_normal(dv, f, 0.3), rtol=1e-8)


def test_varying_parameters_give_the_laplace_objective(data_file):
    p = make(
        data_file,
        "observe conc = DV\nestimate ka ~ lognormal(median=1.4, sdlog=0.3)\n"
        "estimate CL = 0.05, ke = 0.07\nerror conc ~ additive(0.3)",
        method="laplace",
    )
    obj = tf.objective(p)
    assert isinstance(obj, tf.Laplace) and obj.names == ("ka.median", "ka.sdlog", "CL", "ke",
                                                          "conc.additive")  # fmt: skip
    assert np.isfinite(float(obj(obj.x0)))


def test_a_parameter_without_a_value(data_file):
    model = PK.replace("param ka=1.6, CL=0.04, ke=0.086", "param ka, CL=0.04, ke=0.086")
    fit = "observe conc = DV\nestimate CL = 0.05, ke = 0.07\nerror conc ~ additive(0.3)"
    p = make(data_file, fit, model=model)
    with pytest.raises(tf.ProblemError, match="the model gives no value to ka"):
        tf.objective(p)


# ----------------------------------------------------------------------------- written
SD = "sqrt(a^2 + (b*conc)^2)"
COMBINED = f"-0.5*((DV - conc)/{SD})^2 - log({SD}) - 0.9189385332046727"  # 0.5 log(2 pi)


def test_a_written_likelihood_equals_the_error_model(data_file):
    written = make(
        data_file,
        f"observe conc = DV\nestimate ka = 1.4, CL = 0.05, ke = 0.07, a = 0.3, b = 0.2\n"
        f"likelihood conc: {COMBINED}",
    )
    model = make(
        data_file,
        "observe conc = DV\nestimate ka = 1.4, CL = 0.05, ke = 0.07\n"
        "error conc ~ combined(0.3, 0.2)",
    )
    ow, om = tf.objective(written), tf.objective(model)
    assert ow.names == ("ka", "CL", "ke", "a", "b")
    np.testing.assert_allclose(float(ow(ow.x0)), float(om(om.x0)), rtol=1e-12)
    g = jax.grad(ow)(jnp.asarray(ow.x0))
    np.testing.assert_allclose(g, jax.grad(om)(jnp.asarray(om.x0)), rtol=1e-8)
    assert f"conc: log-density {COMBINED} (written)" in written.summary()
    assert tf.Problem.from_text(written.to_text(model=True)) == written


def test_a_likelihood_as_a_python_function(data_file):
    p = make(
        data_file,
        "observe conc = DV\nestimate ka = 1.4, CL = 0.05, ke = 0.07, a = 0.3\n"
        "error conc ~ additive(0.3)",
    )
    p._errors.clear()

    def density(dv, f, v):
        return -0.5 * ((dv - f) / v["a"]) ** 2 - jnp.log(v["a"]) - 0.5 * jnp.log(2 * jnp.pi)

    p.likelihood("conc", density)
    obj = tf.objective(p)
    dv, f = predictions(obj.x0[:3])
    np.testing.assert_allclose(float(obj(obj.x0)), hand_normal(dv, f, 0.3), rtol=1e-8)
    assert "# likelihood conc: a Python function" in p.to_text()


def test_written_likelihood_checks(data_file):
    with pytest.raises(tf.ProblemError, match="give an error model or a likelihood, not both"):
        fit = "observe conc = DV\nestimate ka = 1.4, CL = 0.05, ke = 0.07, s = 1\n"
        make(
            data_file, fit + "error conc ~ additive(0.3)\nlikelihood conc: -0.5*(DV - conc)^2/s"
        ).check()
    with pytest.raises(tf.ProblemError, match="likelihood conc: 'sd' is not an estimated"):
        fit = "observe conc = DV\nestimate ka = 1.4, CL = 0.05, ke = 0.07\n"
        make(data_file, fit + "likelihood conc: -0.5*((DV - conc)/sd)^2").check()


def test_only_links_that_need_it_floor_their_observables(data_file):
    """A link's formula reads its observables as they are (negative values too), unless it
    takes a log, a root, a logit, a power that is not a whole number of 0 or more, or
    divides by them: then they are floored above 0 at atol."""
    from tenqsp_fit.likelihood import needs_floor

    for f, floor in (("log10(bact)", True), ("sqrt(c)", True), ("c^0.5", True),
                     ("1/c", True), ("logit(p)", True), ("2*E", False), ("conc*1e9", False),
                     ("E - E0", False), ("c^2", False), ("exp(c)", False)):  # fmt: skip
        assert needs_floor(f) is floor, f
    plain = tf.objective(make(data_file, "observe conc = DV\nestimate ka = 1.5, CL = 0.04, "
                              "ke = 0.08\nerror conc ~ additive(0.2)"))  # fmt: skip
    fit = "observe conc - 50 = DV\nestimate ka = 1.5, CL = 0.04, ke = 0.08\n"
    shifted = tf.objective(make(data_file, fit + "error conc - 50 ~ additive(0.2)"))
    f = np.asarray(plain.predictions(plain.x0)["conc"])
    g = np.asarray(shifted.predictions(shifted.x0)["conc - 50"])
    assert (g < 0).any()
    np.testing.assert_allclose(g, f - 50, rtol=1e-12)


# ----------------------------------------------------------------------------- a shared SD
TWO = PK + "observable conc_late = centr*ke/CL\n"
SPLIT = "observe conc = DV where TIME < 3\nobserve conc_late = DV where TIME >= 3\n"


@pytest.mark.parametrize("declare", ["estimate s = 0.3", "fix s = 0.3"])
def test_links_naming_one_sd_share_it(data_file, declare):
    """Two links whose error models name s: one SD for both, as one link with additive(0.3)
    (the closed form over all 18 measurements); s is one estimated quantity, or held."""
    fit = SPLIT + f"estimate ka = 1.4, CL = 0.05, ke = 0.07\n{declare}\n"
    fit += "error conc ~ additive(s)\nerror conc_late ~ additive(s)"
    obj = tf.objective(make(data_file, fit, model=TWO))
    assert obj.names == (("ka", "CL", "ke", "s") if declare.startswith("estimate")
                         else ("ka", "CL", "ke"))  # fmt: skip
    dv, f = predictions(obj.x0[:3])
    np.testing.assert_allclose(float(obj(obj.x0)), hand_normal(dv, f, 0.3), rtol=1e-8)
    if declare.startswith("estimate"):  # d(-2LL)/ds: sum over both links
        x = jnp.asarray(obj.x0)
        r2 = np.sum((dv - f) ** 2)
        np.testing.assert_allclose(float(jax.grad(obj)(x)[3]), -2 * r2 / 0.3**3 + 36 / 0.3,
                                   rtol=1e-7)  # fmt: skip


def test_a_shared_sd_beside_its_own(data_file):
    """combined(a, b) with b shared by name and a per link: three SD quantities."""
    fit = SPLIT + "estimate ka = 1.4, CL = 0.05, ke = 0.07, b = 0.2\n"
    fit += "error conc ~ combined(0.3, b)\nerror conc_late ~ combined(0.4, b)"
    obj = tf.objective(make(data_file, fit, model=TWO))
    assert obj.names == ("ka", "CL", "ke", "b", "conc.additive", "conc_late.additive")
    dv, f = predictions(obj.x0[:3])
    a = np.where(table().TIME < 3, 0.3, 0.4)
    sd = np.sqrt(a**2 + (0.2 * f) ** 2)
    np.testing.assert_allclose(float(obj(obj.x0)), hand_normal(dv, f, sd), rtol=1e-8)


# ----------------------------------------------------------------------------- partial links
BP = """model bp
param g = 0.5, kp = 0.2, k = 1e-7
d_t(B) = g*B - k*B*P
d_t(P) = -kp*P
B(0) = 1e5
observable bact = B
observable phage = P
"""


def test_a_unit_without_measurements_on_a_link(tmp_path):
    """A control unit (no phage dosed, P = 0 throughout) measured for bacteria only, one of
    its bacteria counts censored at its own limit: its phage terms are 0, every term and the
    gradient are finite, and the censored count is the one row."""
    rows = []
    for i, dose in ((1, 1e6), (2, 0.0)):
        rows.append(dict(ID=i, TIME=0, AMT=dose, DV=np.nan, EVID=1, DVID=0, BLQ=0, LLOQ=np.nan))
        for t in (1, 2, 4):
            rows.append(dict(ID=i, TIME=t, AMT=np.nan, DV=5 + 0.2 * t, EVID=0, DVID=1,
                             BLQ=int(i == 2 and t == 1), LLOQ=5.5))  # fmt: skip
            if dose:
                rows.append(dict(ID=i, TIME=t, AMT=np.nan, DV=6 - 0.1 * t, EVID=0, DVID=2,
                                 BLQ=0, LLOQ=np.nan))  # fmt: skip
    f = tmp_path / "bp.csv"
    pd.DataFrame(rows).to_csv(f, index=False, na_rep=".")
    obj = tf.objective(tf.Problem.from_text(
        BP + f'fit bp\ndata "{f}"\nunit ID\ndoses into P\n'
        "observe log10(bact) = DV where DVID == 1\nobserve log10(phage) = DV where DVID == 2\n"
        "censor log10(bact) where BLQ == 1 below LLOQ\n"
        "estimate g = 0.4, kp = 0.3\nerror log10(bact) ~ additive(0.3)\n"
        "error log10(phage) ~ additive(0.3)\nmethod optimize\n" + TIGHT
    ))  # fmt: skip
    x = jnp.asarray(obj.x0)
    terms = obj.terms(x)
    assert np.all(np.asarray(terms["log10(phage)"])[1] == 0)  # unit 2: no phage rows
    assert all(np.isfinite(np.asarray(t)).all() for t in terms.values())
    assert np.isfinite(float(obj(x))) and np.isfinite(np.asarray(jax.grad(obj)(x))).all()
    assert obj.n_observations == 9 and obj.n_censored == 1


# ----------------------------------------------------------------------------- a PBPK-like gate
GATE = """model gate
axis phage categorical [p1, p2]
axis organ categorical [o1, o2]
field C(phage, organ)
param k[phage, organ]
param Dose[phage] = {p1: 1, p2: 1}
d_t(C) = -k[phage, organ]*C
C(0) = Dose[phage]
observable c11 = C[phage=p1, organ=o1]
observable c12 = C[phage=p1, organ=o2]
observable c21 = C[phage=p2, organ=o1]
observable c22 = C[phage=p2, organ=o2]
"""


def test_entries_shared_sds_doses_from_a_column_and_m3_against_the_closed_form(tmp_path):
    """The features of a PBPK gate together: entries of a two-axis table without values in
    the model, estimated, fixed and tied by formulas; the dose read from a data column into a
    table entry; M3 at a limit per sample; one SD per organ shared by the two phages. -2LL
    against the closed form C = Dose exp(-k t)."""
    k = {"11": 0.5, "12": 0.2, "21": 0.3, "22": 0.2}  # k[p2, o2] = k[p1, o2] (a tie)
    rng = np.random.default_rng(5)
    rows = []
    for i, dose in ((1, 1e6), (2, 3e6)):
        for t in (1.0, 2.0, 6.0):
            for pair in k:
                y = np.log10(dose * np.exp(-k[pair] * t)) + 0.2 * rng.normal()
                lloq = 5.0 + 0.1 * i
                rows.append(dict(ID=i, TIME=t, DVID=f"c{pair}", LDV=max(y, lloq),
                                 BLQ=int(y < lloq), LLOQ=lloq, DAMT=dose))  # fmt: skip
    df = pd.DataFrame(rows)
    assert df.BLQ.sum() >= 2
    f = tmp_path / "gate.csv"
    df.to_csv(f, index=False)
    fit = f'fit gate\ndata "{f}"\nunit ID\n'
    for pair in k:
        fit += f'observe log10(c{pair}) = LDV where DVID == "c{pair}"\n'
        fit += f"censor log10(c{pair}) where BLQ == 1 below LLOQ\n"
    fit += "Dose[p1] = DAMT\nDose[p2] = DAMT\n"
    fit += "estimate k[p1, o1] = 0.5, k[p1, o2] = 0.2\nfix k[p2, o1] = 0.3\nk[p2, o2] = k[p1, o2]\n"
    fit += "estimate s1 = 0.2, s2 = 0.25\n"
    for pair in k:
        fit += f"error log10(c{pair}) ~ additive(s{pair[1]})\n"
    obj = tf.objective(tf.Problem.from_text(GATE + fit + "method optimize\n" + TIGHT))
    assert obj.names == ("k[p1, o1]", "k[p1, o2]", "s1", "s2")
    hand = 0.0
    for r in df.itertuples():
        pred = np.log10(r.DAMT) - k[r.DVID[1:]] * r.TIME / np.log(10)
        sd = 0.2 if r.DVID[2] == "1" else 0.25
        if r.BLQ:
            hand += -2 * norm.logcdf((r.LLOQ - pred) / sd)
        else:
            hand += ((r.LDV - pred) / sd) ** 2 + 2 * np.log(sd) + math.log(2 * math.pi)
    np.testing.assert_allclose(float(obj(obj.x0)), hand, rtol=1e-8)
    assert obj.n_censored == int(df.BLQ.sum())
