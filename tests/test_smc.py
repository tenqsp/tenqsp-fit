# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""``method smc``: the grammar, the reference the particles start from, the posterior, the
modes and the evidence.

Oracle: numerical quadrature. Both models here have one estimated quantity, so the posterior,
its normalising constant (the evidence) and the weight of each mode can all be computed to
machine precision by integrating the likelihood times the prior on a grid — with the
likelihood written out in the test, not taken from the library. That makes the evidence an
*absolute* check, which also catches an unnormalised reference density: an error there moves
the evidence and nothing else.
"""

import numpy as np
import pandas as pd
import pytest
from test_laplace import lin_problem

import tenqsp_fit as tf
from tenqsp_fit import smc as smc_module
from tenqsp_fit.contract import contract
from tenqsp_fit.doctor import examine

# a model with no states: y is a formula of the one estimated quantity (NONMEM's $PRED)
QUAD = """model quad
param A = 4
observable y = (A - 5)^2
"""
LINE = """model line
param E0 = 40
observable y = E0 + 2*t
"""
SIGMA = 0.3
PRIOR = dict(median=5.0, sdlog=0.5)


def _table(values, n=6):
    t = np.linspace(0.0, 5.0, n)
    return pd.DataFrame(dict(ID=1, TIME=t, DV=np.asarray(values, float)))


def quad_table(y=4.0, n=6):
    return _table(np.full(n, y), n)


def line_table():
    t = np.linspace(0.0, 5.0, 6)
    return _table(40.0 + 2 * t + np.array([0.2, -0.1, 0.35, -0.3, 0.1, 0.0]))


def quad_problem(tmp_path, *, y=4.0, n=6, options="", method="method smc\n"):
    """Two values of A fit equally well: (A - 5)^2 = y at A = 5 - sqrt(y) and 5 + sqrt(y)."""
    f = tmp_path / "quad.csv"
    quad_table(y, n).to_csv(f, index=False)
    return tf.Problem.from_text(
        QUAD + f'fit quad\ndata "{f}"\nunit ID\nobserve y = DV\nestimate A = 4\n'
        f"prior A ~ lognormal(median={PRIOR['median']}, sdlog={PRIOR['sdlog']})\n"
        f"error y ~ additive(fix({SIGMA}))\n{method}"
        f"options rtol=1e-8 atol=1e-10 progress=none seed=1 {options}\n"
    )


def line_problem(tmp_path, *, options=""):
    """One quantity, one hill: the straight line y = E0 + 2 t."""
    f = tmp_path / "line.csv"
    line_table().to_csv(f, index=False)
    return tf.Problem.from_text(
        LINE + f'fit line\ndata "{f}"\nunit ID\nobserve y = DV\nestimate E0 = 40\n'
        f"prior E0 ~ lognormal(median=40, sdlog=0.5)\nerror y ~ additive(fix({SIGMA}))\n"
        f"method smc\noptions rtol=1e-8 atol=1e-10 progress=none seed=1 {options}\n"
    )


def _oracle(predict, df, grid, median=None):
    """The posterior and the evidence by quadrature over the one quantity. ``predict(a, t)``
    is the model's prediction, written out here and not taken from the library."""
    y, t = df.DV.to_numpy(), df.TIME.to_numpy()
    lo, s = np.log(median if median is not None else PRIOR["median"]), PRIOR["sdlog"]
    log_prior = -0.5 * ((np.log(grid) - lo) / s) ** 2 - np.log(grid * s * np.sqrt(2 * np.pi))
    log_lik = np.array(
        [
            float(
                np.sum(
                    -0.5 * ((y - predict(a, t)) / SIGMA) ** 2 - np.log(SIGMA * np.sqrt(2 * np.pi))
                )
            )  # fmt: skip
            for a in grid
        ]
    )
    w = np.exp(log_lik + log_prior - np.max(log_lik + log_prior))
    z = np.trapezoid(w, grid)
    dens = w / z
    log_evidence = float(np.log(z) + np.max(log_lik + log_prior))
    cdf = np.concatenate([[0.0], np.cumsum(np.diff(grid) * 0.5 * (dens[1:] + dens[:-1]))])
    median = float(np.interp(0.5, cdf, grid))
    mean = float(np.trapezoid(grid * dens, grid))
    sd = float(np.sqrt(np.trapezoid((grid - mean) ** 2 * dens, grid)))
    return dict(log_evidence=log_evidence, median=median, sd=sd, grid=grid, dens=dens, cdf=cdf)


# --------------------------------------------------------------------------- the grammar


def test_the_methods_options(tmp_path):
    p = quad_problem(tmp_path, method="")
    p.method("smc", particles=300, replicates=2, steps=4)
    assert p._method.options == {"particles": 300, "replicates": 2, "steps": 4}
    text = p.summary()
    assert "method     smc (Bayesian, sequential Monte Carlo: the modes and the evidence)" in text
    assert "particles=300" in text and "replicates=2" in text and "steps=4" in text


def test_the_defaults_are_printed(tmp_path):
    p = quad_problem(tmp_path)
    text = p.summary()
    for shown in ("particles=1000 (default)", "replicates=3 (default)", "steps=10 (default)"):
        assert shown in text


@pytest.mark.parametrize(
    "options,message",
    [
        (dict(particles=0), "particles must be a positive whole number"),
        (dict(replicates=-1), "replicates must be a positive whole number"),
        (dict(steps=2.5), "steps must be a positive whole number"),
        (dict(chains=4), "unknown option 'chains'"),
    ],
)
def test_bad_options(tmp_path, options, message):
    p = quad_problem(tmp_path, method="")
    with pytest.raises((ValueError, TypeError), match=message):
        p.method("smc", **options)


def test_starts_is_refused_and_says_what_to_use(tmp_path):
    p = quad_problem(tmp_path, options="starts=4")
    with pytest.raises(ValueError, match="method smc starts from a cloud"):
        p.check()


def test_the_contract_says_what_smc_computes(tmp_path):
    whole = contract(quad_problem(tmp_path), method="smc").whole
    assert "sequential Monte Carlo" in whole and "evidence" in whole


# ------------------------------------------------------------------- the reference density


def _reference_of(problem):
    from tenqsp_fit.likelihood import Objective
    from tenqsp_fit.nuts import Posterior

    cond = Objective(problem)
    post = Posterior(problem, None, cond)
    return post, smc_module.Reference(post)


def test_the_reference_is_a_density_that_integrates_to_one(tmp_path):
    """One quantity, so the reference can be integrated over its own scale directly."""
    import jax.numpy as jnp

    post, ref = _reference_of(quad_problem(tmp_path))
    assert post.d == 1  # one quantity, no units' scores
    u = np.linspace(-20.0, 20.0, 20001)
    dens = np.array([float(np.exp(ref.log_density(jnp.asarray([v])))) for v in u])
    assert np.trapezoid(dens, u) == pytest.approx(1.0, abs=2e-3)


def test_the_reference_draws_match_its_own_density(tmp_path):
    """The draws and the density are two statements about the same reference: the draws'
    quantiles must match the density's."""
    import jax.numpy as jnp

    post, ref = _reference_of(quad_problem(tmp_path))
    rng = np.random.default_rng(0)
    u = np.sort(ref.draw(rng, 4000)[:, 0])
    grid = np.linspace(u[0] - 1, u[-1] + 1, 4001)
    dens = np.array([float(np.exp(ref.log_density(jnp.asarray([v])))) for v in grid])
    cdf = np.concatenate([[0.0], np.cumsum(np.diff(grid) * 0.5 * (dens[1:] + dens[:-1]))])
    for q in (0.1, 0.25, 0.5, 0.75, 0.9):
        assert float(np.interp(q, cdf, grid)) == pytest.approx(np.quantile(u, q), abs=0.08)


def test_what_the_reference_leaves_out_is_tempered_instead(tmp_path):
    """With a correlation block the reference is the quantities' own priors, and the LKJ
    density of the block rides in the tempered term, which is what keeps the posterior at the
    end of the ladder the full one."""
    import jax.numpy as jnp

    from tenqsp_fit.nested import laplace_objective
    from tenqsp_fit.nuts import Posterior
    from tenqsp_fit.priors import lkj_log_density

    p = lin_problem(tmp_path, correlate=True)
    lap = laplace_objective(p)
    post = Posterior(p, lap, lap._cond)
    ref = smc_module.Reference(post)
    assert post._blocks  # the problem does correlate A and B
    rng = np.random.default_rng(1)
    flat = jnp.asarray(ref.draw(rng, 1)[0])
    x = jnp.asarray(
        [float(v) for v in __import__("tenqsp_fit").optimize.to_x(flat[: post.p], post.sc)]
    )
    loglik = -float(post.potential(flat)) - float(ref.log_density(flat))
    # with no centred column the scores' densities cancel, and what is left over the
    # likelihood is exactly the LKJ term, the uniform the reference gave the correlation
    # instead of a prior, and the normalising constant of the scores
    expected = (-0.5 * float(post.m2ll(x, post.zx(post.scores(x, post.split(flat)[1]), flat)))
                + float(lkj_log_density(post._R(x)))
                + sum(np.log(hi - lo) for lo, hi in ref.flat_ranges.values())
                + 0.5 * ref.n_scores * np.log(2 * np.pi))  # fmt: skip
    assert len(ref.flat_ranges) == 1  # corr(A,B): the only quantity with no prior of its own
    assert loglik == pytest.approx(expected, rel=1e-6)


def test_the_note_says_when_the_path_does_not_start_at_the_joint_prior(tmp_path):
    p = quad_problem(tmp_path, options="")
    p._method = None
    p.method("smc", particles=40, replicates=1, steps=2)
    r = tf.fit(p)
    assert not any("own priors" in n for n in r.notes)  # nothing ties the quantities together


# ------------------------------------------------------------ the posterior and the evidence


@pytest.fixture(scope="module")
def line_fit(tmp_path_factory):
    p = line_problem(tmp_path_factory.mktemp("smc_line"))
    p._method = None
    p.method("smc", particles=600, replicates=2, steps=5)
    return tf.fit(p)


def test_one_hill_the_posterior_and_the_evidence_against_quadrature(line_fit):
    r = line_fit
    o = _oracle(lambda a, t: a + 2 * t, line_table(), np.linspace(30.0, 50.0, 40001),
                median=40.0)  # the line problem's prior, not the quad problem's  # fmt: skip
    t = r.table().set_index("quantity")
    # 0.25 posterior SD: the PRD's criterion for one method against another, and about
    # three times the Monte Carlo error of a median over this many particles
    assert float(t.loc["E0", "median"]) == pytest.approx(o["median"], abs=0.25 * o["sd"])
    assert float(t.loc["E0", "SD"]) == pytest.approx(o["sd"], rel=0.25)
    assert r.log_evidence == pytest.approx(o["log_evidence"], abs=0.3)
    assert len(r.clusters) == 1 and r.clusters.weight.iloc[0] == pytest.approx(1.0)


def test_the_ladder_and_the_replicates_are_reported(line_fit):
    c = line_fit.convergence()
    assert list(c.replicate) == [1, 2]
    assert (c["lambda"] == 1.0).all() and (c.rungs > 1).all()
    assert set(line_fit.smc.columns) >= {"replicate", "rung", "lambda", "ancestors",
                                         "acceptance", "log evidence"}  # fmt: skip
    assert "ESS" not in line_fit.smc.columns  # it is half the particles at every rung
    assert line_fit.log_evidence_se > 0
    assert len(line_fit.evidence_per_replicate) == 2


def test_the_table_has_no_rhat_and_the_repr_says_the_evidence(line_fit):
    assert "R-hat" not in line_fit.table().columns
    text = repr(line_fit)
    assert "method smc" in text and "log evidence" in text and "mode(s)" in text


# ------------------------------------------------------------------- clustering, on its own


@pytest.mark.parametrize("dim", [1, 3])
def test_one_cloud_is_one_mode(dim):
    """The cut must not depend on how many particles there are: a single normal cloud is one
    mode whether it holds 200 particles or 2000 (a threshold in distance fails this)."""
    rng = np.random.default_rng(0)
    for n in (200, 2000):
        Y = rng.normal(size=(n, dim))
        assert len(np.unique(smc_module._split(Y))) == 1, (dim, n)


def test_two_separated_clouds_are_two_modes_with_their_weights():
    rng = np.random.default_rng(1)
    Y = np.concatenate([rng.normal(size=(1400, 2)), rng.normal(size=(600, 2)) + 12.0])
    labels = smc_module._split(Y)
    ids, counts = np.unique(labels, return_counts=True)
    assert len(ids) == 2
    assert sorted(counts / counts.sum()) == pytest.approx([0.3, 0.7], abs=0.02)


def test_a_handful_of_stray_particles_do_not_become_a_mode():
    rng = np.random.default_rng(2)
    Y = np.concatenate([rng.normal(size=(1000, 2)), rng.normal(size=(5, 2)) + 15.0])
    assert len(np.unique(smc_module._split(Y))) == 1  # 0.5 %: merged into the nearest


def test_duplicated_particles_do_not_split_the_cloud():
    """Resampling leaves copies of the same particle; distances of 0 must not drive the
    cut."""
    rng = np.random.default_rng(3)
    Y = rng.normal(size=(300, 2))
    Y = np.concatenate([Y, Y[:200]])  # 200 exact duplicates
    assert len(np.unique(smc_module._split(Y))) == 1


# ------------------------------------------------------------------------------- the modes


@pytest.fixture(scope="module")
def two_modes(tmp_path_factory):
    p = quad_problem(tmp_path_factory.mktemp("smc_quad"), method="")
    p.method("smc", particles=800, replicates=3, steps=5)
    return tf.fit(p)


def test_both_modes_are_found_with_their_weights(two_modes):
    """(A - 5)^2 = 4 at A = 3 and A = 7; the prior decides how much weight each carries, and
    quadrature says how much that is."""
    r = two_modes
    o = _oracle(lambda a, t: np.full_like(t, (a - 5) ** 2), quad_table(),
                np.linspace(0.5, 12.0, 40001))  # fmt: skip
    left = float(np.interp(5.0, o["grid"], o["cdf"]))  # the mass below the saddle at A = 5
    c = r.clusters.sort_values("A")
    assert len(c) == 2, f"expected two modes, got\n{r.clusters}"
    assert float(c.A.iloc[0]) == pytest.approx(3.0, abs=0.2)
    assert float(c.A.iloc[1]) == pytest.approx(7.0, abs=0.2)
    assert float(c.weight.iloc[0]) == pytest.approx(left, abs=0.1)
    assert float(c.weight.sum()) == pytest.approx(1.0)


def test_the_replicates_agree_on_the_modes_weights(two_modes):
    """B8: the weight of each mode, within 0.1 across the replicates."""
    r = two_modes
    import jax.numpy as jnp

    from tenqsp_fit.optimize import to_x

    n = r.particles
    # to_x maps one parameter vector, so a column of particles goes through it row by row
    weights = []
    for k in range(len(r.evidence_per_replicate)):
        u = r.flat_draws[0][k * n : (k + 1) * n, 0]
        A = np.array([float(to_x(jnp.asarray([v]), r.posterior.sc)[0]) for v in u])
        weights.append(float(np.mean(A < 5.0)))
    assert max(weights) - min(weights) < 0.1, weights
    # and the result's own per-mode spread must say the same
    spread = r.clusters["spread between replicates"].to_numpy(float)
    assert np.nanmax(spread) < 0.1, r.clusters


def test_more_than_one_mode_is_a_problem_the_doctor_raises(two_modes):
    found = examine(two_modes, quick=True).findings
    particles = [f for f in found if f.check == "particles"]
    assert particles and particles[0].severity == "problem"
    assert "modes" in particles[0].message


# ------------------------------------------------------------------------ stopping, and misc


def test_a_time_limit_stops_it_and_keeps_what_the_rungs_hold(tmp_path):
    p = quad_problem(tmp_path, options="timeout=1s")
    p._method = None
    p.method("smc", particles=200, replicates=3, steps=4)
    r = tf.fit(p)
    assert r.status == "stopped" and r.stopped_by == "the time limit"
    assert len(r.table()) == 1  # the particles it had are kept, wherever on the ladder
    if not r.evidence_per_replicate:  # it did not reach the posterior
        assert np.isnan(r.log_evidence)
        assert any("not reported" in n for n in r.notes)
        assert "log evidence not reported" in repr(r)


def test_the_draws_work_as_after_nuts(line_fit):
    assert line_fit.draw_based
    assert line_fit.to_arviz() is not None
    assert line_fit.predict(times=[0.0, 2.5, 5.0]) is not None
    assert set(line_fit.draws.columns) >= {"chain", "draw", "E0"}


def test_one_replicate_has_no_error_bar_and_says_so(tmp_path):
    p = quad_problem(tmp_path, y=0.0)  # one hill: A = 5
    p._method = None
    p.method("smc", particles=200, replicates=1, steps=3)
    r = tf.fit(p)
    assert np.isnan(r.log_evidence_se)
    assert any("one replicate" in w for w in r.warnings())


def test_a_cloud_that_collapses_is_reported():
    """The finding, from a result built by hand: a real collapse needs a long, hard fit."""

    class Stub:
        method = "smc"
        particles = 1000
        log_evidence = -10.0
        log_evidence_se = 0.1
        evidence_per_replicate = [-10.1, -9.9]
        clusters = pd.DataFrame([{"mode": 1, "weight": 1.0, "spread between replicates": 0.01}])
        smc = pd.DataFrame(
            [
                {
                    "replicate": 1,
                    "rung": 3,
                    "lambda": 1.0,
                    "ancestors": 12,
                    "acceptance": 0.7,
                    "log evidence": -10.1,
                },
                {
                    "replicate": 2,
                    "rung": 3,
                    "lambda": 1.0,
                    "ancestors": 15,
                    "acceptance": 0.7,
                    "log evidence": -9.9,
                },
            ]
        )
        convergence = smc_module.SMCResult.convergence
        warnings = smc_module.SMCResult.warnings

    s = Stub()
    warns = Stub.warnings(s)
    assert any("distinct ancestors" in w for w in warns)


def test_replicates_that_disagree_on_the_evidence_are_reported():
    class Stub:
        particles = 1000
        log_evidence = -10.0
        log_evidence_se = 2.0
        evidence_per_replicate = [-12.0, -8.0]
        clusters = pd.DataFrame([{"mode": 1, "weight": 1.0, "spread between replicates": 0.01}])
        smc = pd.DataFrame(
            [
                {
                    "replicate": 1,
                    "rung": 3,
                    "lambda": 1.0,
                    "ancestors": 900,
                    "acceptance": 0.7,
                    "log evidence": -12.0,
                },
                {
                    "replicate": 2,
                    "rung": 3,
                    "lambda": 1.0,
                    "ancestors": 900,
                    "acceptance": 0.7,
                    "log evidence": -8.0,
                },
            ]
        )
        convergence = smc_module.SMCResult.convergence

    warns = smc_module.SMCResult.warnings(Stub())
    assert any("did not agree" in w for w in warns)
