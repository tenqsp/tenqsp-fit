# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""``method saem`` and the importance-sampling -2LL. Oracle: the linear model of
test_laplace, whose likelihood is exact (each unit's measurements are multivariate normal),
so the maximum-likelihood estimates and -2LL are known."""

import numpy as np
import pytest
from test_laplace import as_oracle, exact_m2ll, lin_problem, lin_table

import tenqsp_fit as tf
from tenqsp_fit.saem import _stationary


def saem_problem(tmp_path, quick=False, **kw):
    p = lin_problem(tmp_path, **kw)
    p._method = None
    if quick:  # the result's pieces, not its accuracy
        p.method("saem", explore=20, smooth=10, replicates=2, chains=2, samples=100)
    else:
        p.method("saem", explore=150, smooth=150, replicates=2, samples=2000)
    return p


def test_importance_sampling_after_laplace_is_exact(tmp_path):
    """The exact -2LL by importance sampling at the FOCE-I estimates: within 3 Monte Carlo SE
    of the closed form (for this model FOCE-I is exact too)."""
    r = tf.fit(lin_problem(tmp_path))
    value, se, ess = r.exact_m2ll(samples=2000)
    truth = exact_m2ll(as_oracle(r.objective, r.x), lin_table())
    assert abs(value - truth) < 3 * se + 1e-3
    assert 0 < se < 0.1 and ess > 100
    assert r.exact == (value, se, ess)
    found = [f for f in r.doctor().findings if f.check == "FOCE-I approximation"]
    assert found and "they agree" in found[0].message


@pytest.mark.slow
def test_saem_reaches_the_maximum_likelihood(tmp_path):
    """Estimates within half a standard error of the exact maximum (as found by laplace,
    exact here), correlation and the quantity the model reads (k) included; the -2LL by
    importance sampling within 3 SE of the closed form at the SAEM estimates; the standard
    errors (Louis' formula) within 15 % of the exact ones."""
    ref = tf.fit(lin_problem(tmp_path))
    r = tf.fit(saem_problem(tmp_path))
    assert r.method == "saem" and r.status == "converged"
    se = ref.table().set_index("quantity")["SE"]
    for name in ref.names:
        assert abs(r.estimates[name] - ref.estimates[name]) < 0.5 * se[name], name
    truth = exact_m2ll(as_oracle(r.objective, r.x), lin_table())
    assert abs(r.m2ll - truth) < 3 * r.m2ll_se + 1e-3
    assert r.m2ll >= ref.m2ll - 3 * r.m2ll_se  # not better than the maximum
    # standard errors by Louis' formula: the exact ones here are laplace's (FOCE-I is exact)
    se_saem = r.table().set_index("quantity")["SE"]
    for name in ref.names:
        assert abs(se_saem[name] / se[name] - 1) < 0.15, (name, se_saem[name], se[name])
    assert "standard errors from Louis' formula on" in repr(r)
    assert r.saem["SE draws"] >= 4 * 2000 and r.saem["SE Monte Carlo error"] <= 0.1
    mean, mode = r.individual(kind="mean"), r.individual()
    assert np.allclose(mean["z(A)"], mode["z(A)"], atol=0.15)  # linear: mean = mode
    checks = {f.check for f in r.doctor().findings}
    assert {"replicates", "FOCE-I approximation"} <= checks and "several optima" not in checks


def test_the_result_of_saem(tmp_path):
    """Replicates, standard errors, conditional means, the printout, no profile."""
    r = tf.fit(saem_problem(tmp_path, quick=True))
    assert list(r.starts["replicate"]) == [1, 2]
    assert {"SE of -2LL", "lowest ESS"} <= set(r.starts.columns)
    assert r.foce_m2ll == pytest.approx(float(r.objective(r.x)), abs=1e-6)
    mean, mode = r.individual(kind="mean"), r.individual()
    assert list(mean.columns) == list(mode.columns) and len(mean) == 8
    text = repr(r)
    assert "method saem" in text and "importance sampling" in text and "8 units" in text
    assert "replicates: 2" in text
    assert r.exact_m2ll() == (r.m2ll, r.m2ll_se, r.ess)
    with pytest.raises(NotImplementedError, match="refit with method laplace"):
        r.profile("k")
    # a conditional VPC: each unit's draws centred at its conditional mean from the chains
    from tenqsp_fit.results import _conditional

    _, Z = _conditional(r, 4000, np.random.default_rng(0))
    np.testing.assert_allclose(Z.mean(axis=0), r.conditional_means, atol=0.1)
    assert r.vpc(n=20, seed=1, conditional=True).conditional


@pytest.mark.slow
def test_saem_with_a_covariate_formula(tmp_path):
    """A typical value given by a formula of estimates and a covariate (A_ref, b): moved by
    the exact M step of the distribution between units, as laplace would estimate them."""
    est = ("estimate A_ref = 8\nestimate b = 0.5\n"
           "estimate A ~ lognormal(median=A_ref*(WT/70)^b, sdlog=0.2)\n"
           "estimate B ~ normal(mean=0.5, sd=1)\nestimate k = 0.2\n")  # fmt: skip
    ref = tf.fit(lin_problem(tmp_path, correlate=False, estimate=est))
    r = tf.fit(saem_problem(tmp_path, correlate=False, estimate=est))
    se = ref.table().set_index("quantity")["SE"]
    for name in ("A_ref", "b", "A.sdlog", "B.mean", "k"):
        assert abs(r.estimates[name] - ref.estimates[name]) < 0.5 * se[name], name


def test_saem_refuses_what_it_cannot_fit(tmp_path):
    est = ("estimate A ~ weibull(shape=3, scale=10)\nestimate B ~ normal(mean=0.5, sd=1)\n"
           "estimate k = 0.2\n")  # fmt: skip
    p = lin_problem(tmp_path, correlate=False, estimate=est)
    p._method = None
    p.method("saem")
    with pytest.raises(Exception, match="weibull distribution between units; saem takes"):
        tf.fit(p)
    p = saem_problem(tmp_path, options="starts=4")
    with pytest.raises(Exception, match="method saem runs replicates instead"):
        tf.fit(p)
    p = lin_problem(tmp_path)
    p._method = None
    with pytest.raises(TypeError, match="unknown option 'iterations'"):
        p.method("saem", iterations=3)


def test_stationary():
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(100, 2, 3))
    assert _stationary(noise)
    trend = noise + np.linspace(0, 10, 100)[:, None, None]
    assert not _stationary(trend)


def _rounds(H, spread, K=4, seed=0):
    """``K`` leave-one-round-out Hessians scattered about ``H`` by ``spread``: what a jackknife
    over rounds of importance draws sees as the Monte Carlo error of Louis' formula."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(K):
        E = rng.normal(0, spread, H.shape)
        out.append(H + 0.5 * (E + E.T))
    return out


def _flat_hessian(flat):
    """A 3x3 Hessian of -2LL whose first direction (0.8 of the first quantity, 0.6 of the
    second) curves by ``flat`` and whose other two curve by 100 and 400."""
    V = np.array([[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])
    return V @ np.diag([flat, 100.0, 400.0]) @ V.T


def test_a_direction_the_draws_cannot_resolve_is_held():
    """A direction whose curvature is within its own Monte Carlo error of 0 is not resolved by
    the draws, and no reachable number of them would resolve it: the quantity it is mostly
    made of is held, and the others it is made of are named with it."""
    from tenqsp_fit.saem import _unresolved

    H = _flat_hessian(-0.2)  # as tutorial 06's: negative, but far inside the draws' error
    found = _unresolved(H, _rounds(H, 1.0), [0, 1, 2])
    assert found == (0, [1])  # 0.8 of the first quantity, 0.6 of the second


def test_a_direction_that_really_curves_downward_is_not_held():
    """-2LL curving downward by more than the draws' error is a fit not at a minimum, which is
    reported as one: holding a quantity would hide it."""
    from tenqsp_fit.saem import _unresolved

    H = _flat_hessian(-20.0)
    assert _unresolved(H, _rounds(H, 1.0), [0, 1, 2]) is None


def test_a_resolved_direction_is_left_alone():
    """Every direction's curvature clears its own error: nothing is held, and the standard
    errors come from the whole Hessian."""
    from tenqsp_fit.saem import _unresolved

    H = _flat_hessian(10.0)
    assert _unresolved(H, _rounds(H, 0.3), [0, 1, 2]) is None


def test_a_held_quantity_is_not_looked_at_again():
    """``keep`` leaves out what is already held: the next flattest direction among the rest is
    the one measured."""
    from tenqsp_fit.saem import _unresolved

    H = _flat_hessian(-0.2)
    assert _unresolved(H, _rounds(H, 1.0), [1, 2]) is None  # without 0, nothing is flat


def test_a_ridge_costs_only_its_own_quantity_its_standard_error(monkeypatch):
    """The whole of ``louis_covariance`` on a Hessian with one direction the draws cannot
    resolve: it used to return no standard error for anything. The quantity that direction is
    mostly made of is held, the rest keep theirs, and the status names what it is confounded
    with. The holds have to repeat with one more round of draws before the fit settles."""
    from types import SimpleNamespace

    from tenqsp_fit import saem as S

    H = _flat_hessian(-0.2)
    rng = np.random.default_rng(1)

    class Rounds:  # stands in for Louis: the same Hessian each round, scattered a little
        def __init__(self, eng, x):
            self.rounds = []

        def add(self, *a):
            E = rng.normal(0, 1.0, H.shape)
            self.rounds.append(H + 0.5 * (E + E.T))

        @property
        def draws(self):
            return 100 * len(self.rounds)

        def hessian(self, leave_out=None):
            rs = [r for k, r in enumerate(self.rounds) if k != leave_out]
            return sum(rs) / len(rs)

        def scores(self, leave_out=None):  # pragma: no cover - not a sandwich here
            raise AssertionError

    monkeypatch.setattr(S, "Louis", Rounds)
    eng = SimpleNamespace(sc=[("as is",)] * 3, anneal_idx=[], err_idx=[])
    names = ["a", "b", "c"]
    cov, draws, worst = S.louis_covariance(eng, np.zeros(3), (None, None), lambda: (None, None),
                                           [], names)  # fmt: skip
    assert cov["not_determined"] == ["a"]  # 0.8 of a, 0.6 of b
    assert np.isnan(cov["se"][0]) and np.all(np.isfinite(cov["se"][1:]))
    assert "a is not determined apart from b: no standard error" in cov["covariance_status"]
    # not settled at the first round that could hold anything: the same hold has to come back
    assert draws > 100 * S.LOUIS_MIN_ROUNDS
