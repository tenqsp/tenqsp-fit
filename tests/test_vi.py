# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""``method vi``: the grammar, the result, and how good the approximation is.

Oracles: an independent NumPyro NUTS run on the closed-form one-compartment model with the
same priors (``test_nuts._reference``, the posterior ``vi`` approximates), and the exact
likelihood of the linear model (``test_laplace.exact_m2ll``) for the fast fit it starts from.
The criterion is the one the PRD sets for F13.3: the medians within 0.25 posterior SD of
NUTS's and the SDs within a factor 1.5, with the Pareto k of the approximation at most 0.7.
"""

import copy

import numpy as np
import pytest
from test_laplace import lin_problem
from test_nuts import PRIORS_PK, _reference
from test_optimize import problem

import tenqsp_fit as tf
from tenqsp_fit import vi as vi_module
from tenqsp_fit.contract import contract
from tenqsp_fit.doctor import examine

# --------------------------------------------------------------------------- the grammar


def test_guide_and_its_options(tmp_path):
    p = lin_problem(tmp_path)
    p._method = None
    p.method("vi", guide="lowrank", rank=3, steps=100, draws=50)
    assert p._method.options == {"guide": "lowrank", "rank": 3, "steps": 100, "draws": 50}
    assert "method     vi (Bayesian, approximate: variational inference)" in p.summary()
    assert "guide=lowrank" in p.summary() and "steps=100" in p.summary()


def test_guide_defaults_are_printed(tmp_path):
    p = lin_problem(tmp_path)
    p._method = None
    p.method("vi")
    text = p.summary()
    for shown in ("guide=full (default)", "rank=10 (default)", "steps=10000 (default)",
                  "draws=4000 (default)"):  # fmt: skip
        assert shown in text


@pytest.mark.parametrize(
    "options,message",
    [
        (dict(guide="mean_field"), "guide is 'full'"),
        (dict(guide=3), "guide is 'full'"),
        (dict(rank=0), "rank must be a positive whole number"),
        (dict(steps=-5), "steps must be a positive whole number"),
        (dict(draws=1.5), "draws must be a positive whole number"),
    ],
)
def test_bad_options(tmp_path, options, message):
    p = lin_problem(tmp_path)
    p._method = None
    with pytest.raises(ValueError, match=message):
        p.method("vi", **options)


def test_unknown_option(tmp_path):
    p = lin_problem(tmp_path)
    p._method = None
    with pytest.raises(TypeError, match="unknown option 'chains'"):
        p.method("vi", chains=4)


# --------------------------------------------------------------------------- the result


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    """A short run on the linear model: enough for the result's shape, not for its accuracy."""
    p = lin_problem(tmp_path_factory.mktemp("vi"), options="seed=1")
    p._method = None
    p.method("vi", steps=200, draws=300)
    p._options.update(checks="quick")
    return tf.fit(p)


@pytest.mark.slow
@pytest.mark.timeout(1200)
def test_the_vi_result(fitted):
    r = fitted
    assert r.method == "vi" and r.draw_based and r.status == "fitted"
    assert len(r.draws) == 300
    assert list(r.draws.columns)[:2] == ["chain", "draw"]
    np.testing.assert_allclose(
        list(r.estimates.values()), r.draws[list(r.names)].median().to_numpy()
    )
    t = r.table()
    assert "R-hat" not in t.columns and "ESS bulk" not in t.columns  # no chain, no R-hat
    assert set(t.columns) == {"quantity", "median", "mean", "SD", "CI 2.5 %", "CI 97.5 %",
                              "prior"}  # fmt: skip
    conv = r.convergence()
    assert list(conv.start) == [1] and conv.steps.iloc[0] == 200
    assert np.isfinite(r.elbo) and np.isfinite(r.pareto_k)
    text = repr(r)
    assert "method vi (approximate)" in text and "95 % interval (approximate)" in text
    assert "Pareto k" in text
    # the medians are a point the model can be run at, as after any other method
    assert np.isfinite(r.m2ll)
    assert len(r.individual()) == r.objective.n


@pytest.mark.slow
@pytest.mark.timeout(1200)
def test_the_contract_and_the_passport_say_approximate(fitted):
    whole = contract(fitted.problem, method="vi").whole
    assert "approximated by one fitted normal shape" in whole
    assert "running longer does not make it exact" in whole
    text = str(fitted.passport())
    assert "method vi" in text and "Pareto k" in text


# --------------------------------------------------------------------------- did it work?


def _fake(result, **kw):
    """A copy of a result with some fields replaced (the reporting, without a second fit)."""
    fake = copy.copy(result)
    fake.__dict__.update(kw)
    fake._doctor = None
    return fake


@pytest.mark.slow
@pytest.mark.timeout(1200)
def test_a_poor_approximation_is_a_problem(fitted):
    fake = _fake(fitted, pareto_k=1.2)
    w = [x for x in fake.warnings() if "Pareto k" in x][0]
    assert w.startswith("Pareto k 1.20 is above 0.7")
    assert "Use method nuts" in w
    found = [f for f in examine(fake, quick=True).findings if f.check == "approximation"]
    assert found[0].severity == "problem"
    assert found[0].evidence["Pareto k"] == 1.2


@pytest.mark.slow
@pytest.mark.timeout(1200)
def test_a_good_approximation_is_a_note(fitted):
    fake = _fake(fitted, pareto_k=0.3,
                 starts=fitted.starts.assign(ELBO=[-10.0]).reindex([0, 0]).assign(
                     start=[1, 2], ELBO=[-10.0, -10.5]))  # fmt: skip
    assert fake.warnings() == []
    found = [f for f in examine(fake, quick=True).findings if f.check == "approximation"]
    assert found[0].severity == "note" and "at most 0.7" in found[0].message


@pytest.mark.slow
@pytest.mark.timeout(1200)
def test_starts_far_apart_are_separate_modes(fitted):
    starts = fitted.starts.reindex([0, 0, 0]).assign(start=[1, 2, 3], ELBO=[-10.0, -70.0, -11.0])
    fake = _fake(fitted, pareto_k=0.2, starts=starts)
    w = [x for x in fake.warnings() if "mode" in x][0]
    assert w.startswith("1 of 3 starts ended more than 10 below the best ELBO")
    assert "method smc" in w and "method nuts" in w
    assert [f.severity for f in examine(fake, quick=True).findings
            if f.check == "approximation"] == ["warning"]  # fmt: skip


@pytest.mark.slow
@pytest.mark.timeout(1200)
def test_one_start_is_said_so(fitted):
    assert any("one start" in w for w in fitted.warnings())


# --------------------------------------------------------------------------- the accuracy


@pytest.fixture(scope="module")
def approximated(tmp_path_factory):
    """``method vi`` on the closed-form one-compartment model, with the priors of the NUTS
    reference. No parameters vary between units here, so the fast fit is ``optimize`` and the
    posterior has three dimensions: a full-rank normal should fit it well."""
    p = problem(tmp_path_factory.mktemp("vi_pk"), options="seed=2", extra=PRIORS_PK)
    p._options.update(rtol=1e-8, atol=1e-10, checks="quick")
    p._method = None
    p.method("vi", steps=10000, draws=4000)
    return tf.fit(p)


@pytest.mark.slow
@pytest.mark.timeout(2400)
def test_vi_approximates_the_posterior(approximated, reference_draws):
    """The PRD's F13.3 criterion against NUTS: medians within 0.25 posterior SD, SDs within a
    factor 1.5, and an approximation good enough to be read (Pareto k at most 0.7)."""
    t = approximated.table().set_index("quantity")
    for k in ("ka", "CL", "ke"):
        ref = reference_draws[k]
        sd = ref.std()
        assert abs(t.loc[k, "median"] - np.median(ref)) < 0.25 * sd, k
        assert 1 / 1.5 < t.loc[k, "SD"] / sd < 1.5, k
    assert approximated.pareto_k <= 0.7


@pytest.fixture(scope="module")
def reference_draws():
    return _reference()


@pytest.mark.slow
@pytest.mark.timeout(1200)
def test_the_low_rank_guide_runs(tmp_path_factory, monkeypatch):
    """``guide=lowrank``, and the note that chooses it when the dense covariance would be
    large (the limit lowered here, so the test stays small)."""
    monkeypatch.setattr(vi_module, "DENSE_MAX", 5)
    p = lin_problem(tmp_path_factory.mktemp("vi_lr"), options="seed=1")
    p._method = None
    p.method("vi", steps=100, draws=100)
    r = tf.fit(p)
    assert "rank 10" in r.optimizer and r.guide == "lowrank"
    assert any("guide=lowrank" in n for n in r.notes)


@pytest.mark.slow
@pytest.mark.timeout(1800)
def test_what_a_vi_result_can_do(approximated):
    """Everything a NUTS result does, on draws from the fitted shape."""
    r = approximated
    assert r.to_arviz().posterior["ka"].shape == (1, 4000)
    pred = r.predict(times=[0.5, 2, 8], n=5)
    assert len(pred.table)
    sens = r.prior_sensitivity(draws=200)
    assert set(sens.table.name) >= {"ka", "CL", "ke"}
    assert r.plot_corner(names=["ka", "CL"]) is not None
    assert r.plot_trace() is not None
