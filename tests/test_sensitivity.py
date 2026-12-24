# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Prior and likelihood sensitivity by power scaling (``result.prior_sensitivity()``)."""

import math

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
import tenqsp as tq
from test_laplace import lin_problem

import tenqsp_fit as tf
from tenqsp_fit.optimize import to_x
from tenqsp_fit.sensitivity import CONFLICT, PRIOR_DECIDES, log_densities

IV = tq.Model.from_text(
    "model iv\nparam k = 0.2, V = 10, kb = 0.1\nd_t(A) = -k*A\nd_t(B) = -kb*B\n"
    "observable C = A/V\nobservable Cb = B\n"
)


def _data():
    rng = np.random.default_rng(0)
    rows = [dict(ID=1, TIME=0.0, DV=0.0, EVID=1, AMT=100.0)]
    rows += [dict(ID=1, TIME=t, DV=10 * math.exp(-0.2 * t) * (1 + 0.05 * rng.normal()),
                  EVID=0, AMT=0.0) for t in (0.5, 1, 2, 4, 8)]  # fmt: skip
    return pd.DataFrame(rows)


def _fit(extra="", estimate=""):
    p = tf.Problem.from_text(f"""fit iv
unit ID
doses into A
observe C = DV
estimate k = 0.3
estimate V = 8
{estimate}
error C ~ proportional(0.1)
{extra}
method nuts chains=2 samples=1000 warmup=500
options progress=none checks=quick
""", model=IV)  # fmt: skip
    p.data(_data())
    return tf.fit(p)


@pytest.fixture(scope="module")
def unreached():
    """kb changes no measured output: its posterior is its prior."""
    return _fit(estimate="estimate kb = 0.1", extra="predict c2 = at(C, 2) with dose 100")


def test_log_densities_are_the_sampler_s(unreached):
    lp, ll = log_densities(unreached)
    post = unreached.posterior
    X = np.asarray(unreached.kept_draws).reshape(-1, len(unreached.names))
    for i in (0, 700, 1999):
        x = jnp.asarray(X[i])
        assert ll[i] == pytest.approx(-0.5 * float(post.m2ll(x, None)), abs=1e-8)
        assert lp[i] == pytest.approx(float(post.log_prior(x)), abs=1e-10)


def test_log_densities_of_a_population_model(tmp_path):
    """With unit scores and a correlation: the log likelihood given the units' values."""
    p = lin_problem(tmp_path)
    p._method = None
    p.method("nuts", chains=1, samples=200, warmup=200)
    r = tf.fit(p)
    lp, ll = log_densities(r)
    post = r.posterior
    flat = np.asarray(r.flat_draws).reshape(-1, post.d)
    for i in (0, 123, 199):
        f = jnp.asarray(flat[i])
        u, W = post.split(f)
        x = to_x(u, post.sc)
        Z = post.zx(post.scores(x, W), f)
        assert ll[i] == pytest.approx(-0.5 * float(post.m2ll(x, Z)), abs=1e-7)
        assert lp[i] == pytest.approx(float(post.log_prior(x)), abs=1e-9)


def test_the_same_as_arviz(unreached):
    """The numbers are arviz-stats' psense_summary on the same log densities."""
    import arviz_base as ab
    import arviz_stats

    lp, ll = log_densities(unreached)
    X = np.asarray(unreached.kept_draws)
    c, s = X.shape[:2]
    dt = ab.from_dict({"posterior": {n: X[:, :, i] for i, n in enumerate(unreached.names)},
                       "log_likelihood": {"y": ll.reshape(c, s)},
                       "log_prior": {"lp": lp.reshape(c, s)}})  # fmt: skip
    ref = arviz_stats.psense_summary(dt)
    ours = unreached.prior_sensitivity().table.set_index("name")
    for n in unreached.names:
        assert ours.loc[n, "prior"] == pytest.approx(float(ref.loc[n, "prior"]), abs=1e-3)
        assert ours.loc[n, "likelihood"] == pytest.approx(float(ref.loc[n, "likelihood"]),
                                                          abs=1e-3)  # fmt: skip


def test_a_quantity_the_data_do_not_reach(unreached):
    s = unreached.prior_sensitivity(summaries=True)
    t = s.table.set_index("name")
    assert t.loc["kb", "diagnosis"] == PRIOR_DECIDES
    assert t.loc["kb", "edge"].startswith("follows its prior")
    assert "a default prior" in t.loc["kb", "edge"]
    assert t.loc["k", "prior"] < 0.05 and t.loc["k", "diagnosis"] == ""
    assert t.loc["c2", "kind"] == "named prediction" and t.loc["c2", "prior"] < 0.05
    assert s.n == 2000 and s.n_predictions == 1000
    assert "the reweighting is reliable" in repr(s)
    # the passport shows the one computed
    sec = dict(unreached.passport().sections)["Prior sensitivity"]
    assert any(line.startswith("c2: prior") for line in sec)


def test_a_prior_against_the_data():
    r = _fit(extra="prior k ~ lognormal(median=0.4, sdlog=0.05)")
    t = r.prior_sensitivity().table.set_index("name")
    assert t.loc["k", "diagnosis"] == CONFLICT


def test_after_other_methods_it_says_why(tmp_path):
    r = tf.fit(lin_problem(tmp_path))
    with pytest.raises(ValueError, match="for methods nuts and vi"):
        r.prior_sensitivity()
