# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Prior factors: ``prior t_half = log(2)/k ~ lognormal(...)``, a density on a formula of the
estimated quantities multiplied into their priors."""

import math

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
import tenqsp as tq

import tenqsp_fit as tf
from tenqsp_fit.errors import FitTextError, ProblemError
from tenqsp_fit.priors import written_penalty

IV = tq.Model.from_text("model iv\nparam k = 0.2, V = 10\nd_t(A) = -k*A\nobservable C = A/V\n")


def _data():
    rng = np.random.default_rng(0)
    rows = [dict(ID=1, TIME=0.0, DV=0.0, EVID=1, AMT=100.0)]
    rows += [dict(ID=1, TIME=t, DV=10 * math.exp(-0.2 * t) * (1 + 0.05 * rng.normal()),
                  EVID=0, AMT=0.0) for t in (0.5, 1, 2, 4)]  # fmt: skip
    return pd.DataFrame(rows)


TEXT = """fit iv
unit ID
doses into A
observe C = DV
estimate k = 0.3
estimate V = 8
error C ~ proportional(0.1)
{priors}
method optimize
options progress=none checks=quick
"""


def _problem(priors: str, text=TEXT) -> tf.Problem:
    p = tf.Problem.from_text(text.format(priors=priors), model=IV)
    p.data(_data())
    return p


def test_named_and_unnamed_factors_read_and_round_trip():
    p = _problem("prior t_half = log(2)/k ~ lognormal(median=3, sdlog=0.1)\n"
                 "prior k*V ~ lognormal(median=2, sdlog=0.5)")  # fmt: skip
    names = [f.name for f in p._factors]
    assert names == ["t_half", "k*V"] and [f.factor.named for f in p._factors] == [True, False]
    again = tf.Problem.from_text(p.to_text(), model=IV)
    again.data(_data())
    assert again == p
    assert "a factor: a soft constraint on log(2)/k, not its prior" in p.summary()
    assert not p._priors  # an ordinary prior is still one: prior k ~ ... (below)
    q = _problem("prior k ~ lognormal(median=0.2, sdlog=0.5)")
    assert [x.name for x in q._priors] == ["k"] and not q._factors


def test_the_prior_it_induces():
    """k ~ lognormal(0.2, 0.3) times the lognormal(6, 0.3) density of t = log 2 / k, which
    is 1/t times a normal density of log t: log k is normal with sd 0.3 / sqrt 2 and mean the
    average of log 0.2 and log(log 2 / 6), plus 0.3^2 / 2 (from the 1/t, which is k / log 2)."""
    p = _problem("prior k ~ lognormal(median=0.2, sdlog=0.3)\n"
                 "prior t_half = log(2)/k ~ lognormal(median=6, sdlog=0.3)")  # fmt: skip
    s = tf.prior_predictive(p, summaries=True, n=2000)
    row = s.table.set_index("name").loc["t_half"]
    median = math.log(2) / math.sqrt(0.2 * math.log(2) / 6) * math.exp(-(0.3**2) / 2)
    assert row["median"] == pytest.approx(median, rel=0.02)
    sdlog = np.std(np.log(s.draws["t_half"]))
    assert sdlog == pytest.approx(0.3 / math.sqrt(2), rel=0.1)
    assert row["as written 2.5 %"] == pytest.approx(6 * math.exp(-1.96 * 0.3), rel=0.03)
    assert "the factor as written" in str(s)


def test_the_penalty_of_optimize_and_laplace():
    p = _problem("prior t_half = log(2)/k ~ lognormal(median=3, sdlog=0.1)")
    names, x0, bounds = p._starts()
    from tenqsp_fit.optimize import scales

    pen = written_penalty(p, names, x0, scales(names, x0, bounds, p._kinds(names)))
    x = np.array([0.25, 9.0, 0.1])
    t = math.log(2) / 0.25
    logpdf = -math.log(t * 0.1 * math.sqrt(2 * math.pi)) - (math.log(t / 3) / 0.1) ** 2 / 2
    assert float(pen(jnp.asarray(x))) == pytest.approx(-2 * logpdf, rel=1e-10)
    with_factor = tf.fit(p)
    without = tf.fit(_problem(""))
    t_with, t_without = (math.log(2) / r.estimates["k"] for r in (with_factor, without))
    assert abs(t_with - 3) < abs(t_without - 3)  # the factor pulls towards its median


def test_a_varying_parameter_stands_for_its_median():
    text = TEXT.replace("estimate k = 0.3", "estimate k ~ lognormal(median=0.3, sdlog=0.2)")
    text = text.replace("method optimize", "method laplace")
    p = _problem("prior t_half = log(2)/k ~ lognormal(median=3, sdlog=0.1)", text)
    p.check()
    from tenqsp_fit.priors import factors

    ((f, fn, idx),) = factors(p, list(p.estimated()))
    assert [list(p.estimated())[i] for i in idx] == ["k.median"]


def test_mistakes_are_named():
    with pytest.raises(ProblemError, match="kk is not estimated"):
        _problem("prior log(2)/kk ~ lognormal(median=3, sdlog=0.1)").check()
    with pytest.raises(ProblemError, match="is an estimated quantity's"):
        _problem("prior V = 2*k ~ lognormal(median=3, sdlog=0.1)").check()
    with pytest.raises(FitTextError, match="given twice"):
        _problem("prior a = 2*k ~ lognormal(median=3, sdlog=0.1)\n"
                 "prior a = 3*k ~ lognormal(median=3, sdlog=0.1)")  # fmt: skip
    saem = TEXT.replace("method optimize", "method saem")
    saem = saem.replace("estimate k = 0.3", "estimate k ~ lognormal(median=0.3, sdlog=0.2)")
    p = _problem("prior t = log(2)/k ~ lognormal(median=3, sdlog=0.1)", saem)
    with pytest.raises(ProblemError, match="method saem does not use priors yet"):
        p.check()


def test_factors_that_contradict_the_priors_warn():
    p = _problem("prior k ~ lognormal(median=0.2, sdlog=0.05)\n"
                 "prior t_half = log(2)/k ~ lognormal(median=30, sdlog=0.05)")  # fmt: skip
    with pytest.warns(UserWarning, match="effective draws"):
        tf.prior_predictive(p, summaries=True, n=100)


def test_nuts_and_the_passport():
    """A tight factor holds the half-life near 3 although the data say about 3.5."""
    p = _problem(
        "prior t_half = log(2)/k ~ lognormal(median=3, sdlog=0.02)",
        TEXT.replace("method optimize", "method nuts chains=1 samples=300 warmup=300"),
    )
    r = tf.fit(p)
    t = math.log(2) / r.draws["k"]
    assert abs(float(np.median(t)) - 3) < 0.1
    run = r.passport().sections[0][1]
    assert any(line.startswith("prior factor t_half = log(2)/k") for line in run)
