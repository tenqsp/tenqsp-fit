# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Levels above the unit (group STUDY, SITE): the Laplace objective against the exact
marginal likelihood of a linear normal model with three and four levels, the group line in
text and Python, its checks, groups across experiments, and the results by group."""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

import tenqsp_fit as tf
from tenqsp_fit.errors import FitTextError, ProblemError

LIN = """model lin
param E0 = 40, prog = 1
observable E = E0 + prog*t
"""
T = np.array([0.0, 1, 2, 4, 8])
SDS = {"region": 2.5, "study": 3.0, "site": 2.0}
OPTS = "progress=none checks=quick rtol=1e-10 atol=1e-10"


def nested_table(levels, seed=5, units=3):
    """y = E0_i + 0.5 t + error, E0_i = 40 + one effect per level + the unit's own."""
    rng = np.random.default_rng(seed)
    rows, uid = [], 0

    def down(path, j):
        nonlocal uid
        if j == len(levels):
            for _ in range(units):
                uid += 1
                e = sum(v for _, v in path.values()) + 1.5 * rng.normal()
                labels = {lv.upper(): lab for lv, (lab, _) in path.items()}
                for t in T:
                    rows.append(dict(ID=uid, TIME=t, DV=40 + e + 0.5 * t + rng.normal(), **labels))
            return
        for g in range(3 if j == 0 else 2):
            lab = (list(path.values())[-1][0] * 10 if path else 0) + g + 1
            down({**path, levels[j]: (lab, SDS[levels[j]] * rng.normal())}, j + 1)

    down({}, 0)
    return pd.DataFrame(rows)


def lin_problem(df, levels, method="laplace"):
    spread = ", ".join(f"sd_{lv}=1" for lv in levels)
    p = tf.Problem.from_text(LIN + f"fit lin\nestimate prog = 1\n"
                             f"estimate E0 ~ normal(mean=38, sd=1, {spread})\n"
                             f"method {method}\n"
                             f"options {OPTS}\n")  # fmt: skip
    p.data(df)
    p.unit("ID")
    p.group(*[lv.upper() for lv in levels])
    p.observe("E", "DV")
    p.error("E", tf.additive(2))
    return p


def exact_m2ll(df, levels, d):
    """-2LL of the linear normal model, its random effects integrated out exactly."""
    total = 0.0
    for _, b in df.groupby(levels[0].upper()):
        y = b.DV.to_numpy()
        r = y - (d["E0.mean"] + d["prog"] * b.TIME.to_numpy())

        def same(col, b=b):
            v = b[col].to_numpy()
            return (v[:, None] == v[None, :]).astype(float)

        V = d["E.additive"] ** 2 * np.eye(len(y)) + d["E0.sd"] ** 2 * same("ID")
        for lv in levels:
            V += d[f"E0.sd_{lv}"] ** 2 * same(lv.upper())
        total += len(y) * np.log(2 * np.pi) + np.linalg.slogdet(V)[1] + r @ np.linalg.solve(V, r)
    return total


# ----------------------------------------------------------------------------- the objective
@pytest.mark.parametrize("levels", [["study", "site"], ["region", "study", "site"]])
def test_laplace_is_exact_for_a_linear_normal_model(levels):
    df = nested_table(levels)
    p = lin_problem(df, levels)
    names = p.estimated()
    assert names == ["prog", "E0.mean", "E0.sd", *[f"E0.sd_{lv}" for lv in levels],
                     "E.additive"]  # fmt: skip
    obj = tf.objective(p)
    for x in (np.asarray(obj.x0, float), np.array([0.4, 41, 1.7, *[2.2] * len(levels), 1.2])):
        assert obj(x) == pytest.approx(
            exact_m2ll(df, levels, dict(zip(names, x, strict=True))), abs=1e-8
        )
    r = tf.fit(p)
    k = len(names)

    def f(v):
        return exact_m2ll(
            df, levels, dict(zip(names, np.concatenate([v[:2], np.exp(v[2:])]), strict=True))
        )

    v0 = np.concatenate([r.x[:2], np.log(r.x[2:])])
    opts = dict(xatol=1e-9, fatol=1e-10, maxiter=4000 * k, maxfev=40000)
    best = minimize(f, v0, method="Nelder-Mead", options=opts)
    assert r.m2ll == pytest.approx(best.fun, abs=1e-3)
    assert r.m2ll <= best.fun + 1e-3


def test_importance_sampling_per_outermost_group():
    levels = ["study", "site"]
    df = nested_table(levels)
    r = tf.fit(lin_problem(df, levels))
    ex = exact_m2ll(df, levels, dict(zip(r.names, r.x, strict=True)))
    # the Laplace posterior is the exact posterior here: a normal proposal has equal weights
    value, se, _ = r.objective.importance(r.x, r.modes, samples=200, df=None)
    assert value == pytest.approx(ex, abs=1e-8) and se < 1e-8
    value, se, _ = r.exact_m2ll(samples=400)
    assert abs(value - ex) < 5 * se + 0.05


# ----------------------------------------------------------------------------- the problem
def test_text_and_python():
    df = nested_table(["study", "site"])
    p = lin_problem(df, ["study", "site"])
    assert "group STUDY, SITE" in p.to_text()
    q = tf.Problem.from_text(LIN + "fit lin\ngroup STUDY, SITE\n")
    assert q._groups == ["STUDY", "SITE"]
    s = p.summary()
    assert "groups     STUDY 3 groups, SITE 6 groups within STUDY; units within SITE" in s


def test_spreads_at_levels():
    d = tf.lognormal(median=1, sdlog_site=0.2)
    assert str(d) == "lognormal(median=1, sdlog=fix(0), sdlog_site=0.2)"
    assert str(tf.lognormal(median=1, cv=0.3, cv_study=0.2, sdlog_occasion=0.1)) == (
        "lognormal(median=1, cv=0.3, sdlog_occasion=0.1, cv_study=0.2)")  # fmt: skip
    with pytest.raises(TypeError, match="one spread between groups"):
        tf.lognormal(median=1, sdlog=0.3, sdlog_study=0.2, cv_study=0.1)
    with pytest.raises(TypeError, match="unknown argument 'sd_study'"):
        tf.lognormal(median=1, sdlog=0.3, sd_study=0.2)
    with pytest.raises(TypeError, match="gamma takes none"):
        tf.gamma(mean=1, cv=0.2, cv_study=0.1)


def test_the_group_line_is_checked():
    df = nested_table(["study", "site"])
    p = lin_problem(df, ["study", "site"])
    p._groups = ["SITE", "STUDY"]  # the wrong way round: a study in several sites
    with pytest.raises(ProblemError, match="STUDY 1 is in more than one SITE"):
        p.check()
    p = lin_problem(df, ["study"])
    p._groups = []
    with pytest.raises(ProblemError, match="no group line names it; add: group STUDY"):
        p.check()
    p = lin_problem(df, ["study"])
    p._groups = ["STUDY", "SITE"]
    with pytest.raises(ProblemError, match="no quantity varies between the groups of SITE"):
        p.check()
    p = lin_problem(df, ["study", "site"])
    p._params[-1] = tf.Problem.from_text(  # a level the group line does not name
        LIN + "fit x\nestimate E0 ~ normal(mean=38, sd=1, sd_study=1, sd_sitee=1)\n"
    )._params[0]
    with pytest.raises(ProblemError, match="sitee is not a level of the group line"):
        p.check()
    bad = df.copy()
    bad.loc[bad.ID == 1, "SITE"] = [11, 11, 12, 12, 12]
    with pytest.raises(ProblemError, match="unit 1 is in more than one group"):
        lin_problem(bad, ["study", "site"]).check()
    with pytest.raises(ValueError, match="experiment is the outermost level"):
        tf.Problem(p.model).group("SITE", "experiment")
    with pytest.raises(FitTextError, match="group is for the whole problem"):
        tf.Problem.from_text(LIN + "fit x\nexperiment a\ngroup SITE\n")
    p = lin_problem(df, ["study", "site"])
    p.options(se="sandwich")
    with pytest.raises(ProblemError, match="se=sandwich: not available with group levels"):
        p.check()


def test_measurements_in_a_column_other_than_dv():
    """No EVID, DV or AMT column: the measurements are the rows of the observed column, for
    the groups and their checks as for the rest."""
    df = nested_table(["study"]).rename(columns={"DV": "CONC"})
    p = lin_problem(df, ["study"])
    p._links.clear()
    p.observe("E", "CONC")
    r = tf.fit(p)
    same = lin_problem(nested_table(["study"]), ["study"])
    assert r.m2ll == pytest.approx(tf.fit(same).m2ll, abs=1e-6)
    zero = df.assign(AMT=0.0)  # a dose column with no dose in it (a control arm)
    p = lin_problem(zero, ["study"])
    p._links.clear()
    p.observe("E", "CONC")
    assert tf.fit(p).m2ll == pytest.approx(r.m2ll, abs=1e-6)
    bad = df.copy()
    bad.loc[bad.ID == 1, "STUDY"] = [1, 1, 2, 2, 2]
    p = lin_problem(bad, ["study"])
    p._links.clear()
    p.observe("E", "CONC")
    with pytest.raises(ProblemError, match="unit 1 is in more than one group"):
        p.check()


def test_experiments_as_the_outer_level(tmp_path):
    df = nested_table(["study", "site"])
    flat = lin_problem(df, ["study", "site"])
    text = (LIN + "fit three\ngroup experiment, SITE\nestimate prog = 1, s = 2\n"
            "estimate E0 ~ normal(mean=38, sd=1, sd_experiment=1, sd_site=1)\n"
            f"method laplace\noptions {OPTS}\n")  # fmt: skip
    for s in (1, 2, 3):
        part = df[df.STUDY == s].drop(columns="STUDY").assign(SITE=lambda d: d.SITE % 10)
        part.to_csv(tmp_path / f"s{s}.csv", index=False)  # sites numbered 1, 2 in each
        text += (f'\nexperiment s{s}\ndata "{tmp_path / f"s{s}.csv"}"\nunit ID\n'
                 "observe E = DV\nerror E ~ additive(s)\n")  # fmt: skip
    three = tf.Problem.from_text(text)
    assert "groups     experiment 3 groups, SITE 6 groups within experiment" in three.summary()
    x = np.array([0.4, 41, 1.7, 2.2, 1.9, 1.2])
    a, b = tf.objective(flat), tf.objective(three)
    assert list(b.names) == ["prog", "s", "E0.mean", "E0.sd", "E0.sd_experiment", "E0.sd_site"]
    assert a(x) == pytest.approx(b(x[[0, 5, 1, 2, 3, 4]]), abs=1e-9)


# ----------------------------------------------------------------------------- results
def test_results_by_group():
    df = nested_table(["study", "site"])
    r = tf.fit(lin_problem(df, ["study", "site"]))
    pa = r.tables()["patab"]
    for col in ("STUDY", "SITE", "z(E0@STUDY)", "z(E0@SITE)"):
        assert col in pa.columns
    # the units of a group share its score
    assert (pa.groupby("SITE")["z(E0@SITE)"].nunique() == 1).all()
    ge = r.group_effects()
    assert list(ge.columns) == ["level", "group", "quantity", "z", "effect", "units"]
    assert len(ge) == 3 + 6 and set(ge.level) == {"STUDY", "SITE"}
    sd = dict(zip(r.names, r.x, strict=True))
    st = ge[ge.level == "STUDY"]
    assert np.allclose(st.effect, st.z * sd["E0.sd_study"])
    assert {"E0", "E0@STUDY", "E0@SITE"} <= set(r.shrinkage)
    assert "few groups" in [f.check for f in r.doctor().findings]  # 3 studies
    # new studies: each group's draw shared by its units
    E = r.objective.new_scores(np.random.default_rng(0), 4)
    q0 = r.objective.qu
    for site in np.unique(pa.SITE):
        rows = np.flatnonzero(pa.SITE.to_numpy() == site)
        assert np.allclose(E[:, rows, q0 + 1], E[:, rows[:1], q0 + 1])
    assert r.vpc(n=20) is not None and r.vpc(n=20, conditional=True) is not None
    with pytest.raises(NotImplementedError, match="loo with group levels"):
        r.loo()


@pytest.mark.slow
def test_nuts_agrees_with_laplace():
    df = nested_table(["study", "site"], units=4)
    lap = tf.fit(lin_problem(df, ["study", "site"]))
    p = lin_problem(df, ["study", "site"], method="nuts chains=2 warmup=500 samples=500")
    p.prior("E0.sd_study", tf.lognormal(median=3, sdlog=0.5))
    p.prior("E0.sd_site", tf.lognormal(median=2, sdlog=0.5))
    r = tf.fit(p)
    med = r.draws[list(r.names)].median()
    for n in ("prog", "E0.mean", "E0.sd", "E.additive"):
        assert med[n] == pytest.approx(lap.estimates[n], rel=0.15)
    Z = np.asarray(r.unit_scores)
    assert Z.shape[-1] == 3  # the unit's score, then its study's and its site's


@pytest.mark.slow
def test_saem_agrees_with_laplace():
    """saem reaches the exact optimum of the linear normal model (its -2LL by importance
    sampling, checked against the closed form), every replicate included: with few studies
    the split between studies and sites is flat, the case where plain SAEM drifts."""
    levels = ["study", "site"]
    df = nested_table(levels, units=4)
    lap = tf.fit(lin_problem(df, levels))
    r = tf.fit(lin_problem(df, levels, method="saem"))
    best = exact_m2ll(df, levels, dict(zip(r.names, r.x, strict=True)))
    assert best < lap.m2ll + 0.1  # laplace is exact here: its -2LL is the minimum
    assert abs(r.m2ll - best) < 4 * r.m2ll_se + 0.05
    for _, row in r.starts.iterrows():
        x = {n: row[n] for n in r.names}
        assert exact_m2ll(df, levels, x) < lap.m2ll + 1.0
    assert r.individual().shape[0] == df.ID.nunique()
    assert "z(E0@STUDY)" in r.individual().columns
