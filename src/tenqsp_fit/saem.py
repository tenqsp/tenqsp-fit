# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""``method saem``: parameters that vary between units, by stochastic approximation EM
(SAEM; Delyon, Lavielle & Moulines 1999, with MCMC as Kuhn & Lavielle 2004), with the -2LL
by importance sampling.

**The latent values.** Each varying parameter is normal on a transformed scale (normal:
itself; lognormal: its log; logitnormal: its logit): ``phi_i = m_i + s_i z_i`` with ``z_i``
the unit's normal scores (correlated by ``R``, the ``correlate`` lines), ``m_i`` the typical
value on that scale (a covariate formula makes it differ between units) and ``s_i`` the
spread. SAEM's latent values are the ``phi_i``: they do not move when the population values
do.

**Each iteration.** (1) MCMC on every unit's scores at the current population values, as
Monolix: two proposals drawn from the distribution between units, two random-walk proposals
on all scores together (the step adapted to 40 % acceptance), and one random-walk proposal per
score; every chain of every replicate in one batched run per proposal. (2) Stochastic
approximation, with step 1 during the exploration and 1/k during the smoothing, of the
sufficient statistics of the distribution between units (per unit, the chains' mean of
``phi`` and of ``phi phi'``), then the population values that maximize their expected
log-density (exact: a few Newton steps, no runs). (3) The error parameters: the values that
minimize -2LL at the chains' predictions (no runs), approached by the same step. (4) The other
estimated quantities (those the model reads directly): a Newton step on -2LL of the
complete data from central differences (one run per quantity), scaled by the same step.
During the exploration a spread or an error SD falls by at most 5 % per iteration (simulated
annealing), so the chains explore before they settle.

**Convergence is checked, not assumed.** The exploration is extended (up to 3 times) while
the fit to the data still improves: the chains' -2LL of the data given their units' values
(the complete data's -2LL without the distribution between units), which still falls while
the population values still approach the optimum. It is not misled by population values
that wander along a ridge of the likelihood, nor by a spread that slowly goes to 0 (which
lowers the complete data's -2LL without end). Replicates from dispersed starts run in the
same batch, and their spread is reported (the doctor warns when it exceeds the standard
errors).

**-2LL** by importance sampling (``importance_m2ll``): per unit, a multivariate t proposal
(5 degrees of freedom) at the mean and covariance of chains run at the estimates, ``samples``
draws, with its Monte Carlo standard error and each unit's effective sample size. The same
function gives ``Result.exact_m2ll`` after ``method laplace``, from the conditional modes and
FOCE-I's curvature.

**Standard errors** by Louis' formula (``Louis``, ``louis_covariance``): the observed
information of the exact likelihood, from importance draws at the estimates, as Monolix's
standard errors by stochastic approximation. Rounds of draws are added until the standard
errors settle (a weakly determined spread's information is a small difference of two
Monte Carlo averages). FOCE-I's curvature is not used: where the data barely determine a
spread, it can bend the wrong way at SAEM's estimates.
"""

from __future__ import annotations

import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln, logsumexp

from . import entries as E
from .distributions import OCCASION, SPREADS, level_of, occasion_sd
from .laplace import INNER_MAXITER
from .live import default_progress
from .optimize import (
    NOT_ASKED,
    SANDWICH,
    SINGULAR,
    _Progress,
    _Run,
    covariance,
    draw_starts,
    finish,
    locked_show,
    near_bounds,
    no_covariance,
    to_u,
    to_x,
    user_bounds,
    watch,
)
from .problem import seconds

__all__ = ["importance_m2ll"]

# the transformed scale on which each distribution is normal
GAUSSIAN = {"normal": "identity", "lognormal": "log", "logitnormal": "logit"}
DEFAULTS = {"explore": 150, "smooth": 100, "replicates": 3, "samples": 1000}
CHAINS_IN_ALL = 50  # chains per unit: ceil(50 / units), as Monolix
KERNELS = (2, 2, 1, 1)  # from the prior, random walk on all, one per score, Laplace
REFRESH = 10  # iterations between updates of the Laplace proposal (modes, curvature) ...
REFRESH_SMOOTH = 50  # ... and while smoothing, where the population values barely move
PROPOSAL_STEPS = 4  # Fisher-scoring steps of an update from the last modes (a proposal
# need not be exact: the acceptance step corrects it)
ACCEPT = 0.4  # the random walks' target acceptance
ANNEAL = 0.95  # during the exploration a spread falls by at most 5 % per iteration
NEWTON_STEPS = 4  # per M step (warm-started from the last iterate)
FD_SAEM = 1e-2  # central differences for the quantities the model reads (estimation scale)
MAX_STEP = 0.5  # their largest step per iteration (estimation scale)
EXTEND = 100  # the exploration grows in steps of 100 iterations (to 3 times) ...
DRIFT_WINDOW = 100  # ... while the fit to the data still improves over the last 100
# iterations (see _stationary)
CONDITIONAL_SWEEPS, CONDITIONAL_BURN = 60, 10  # chains at the estimates for the -2LL
DF = 5.0  # the importance proposal's degrees of freedom
CHUNK = 50  # importance draws per run
ADAPT_ROUNDS = 2  # of importance sampling, before the round that gives the value
PRIOR_SHARE = 0.1  # of the importance draws: from the distribution between units
LOUIS_TOL = 0.1  # draws are added until the Monte Carlo error of each standard error ...
LOUIS_DETERMINED = 0.5  # ... below 0.5 on the estimation scale (~50 % RSE) is under 10 %
LOUIS_MIN_ROUNDS = 4  # (by a jackknife over rounds of importance draws: at least 4) ...
LOUIS_MAX_ROUNDS = 16  # ... and up to 16
# A direction in which the Hessian does not curve by more than LOUIS_FLAT times the Monte
# Carlo error of that curvature is not resolved by the draws, and more of them will not
# resolve it (ADR 0009): the quantity that direction is mostly made of is held, as a spread
# near 0 is, and the others' standard errors are computed with it held there.
LOUIS_FLAT = 3.0  # the usual bar for calling a difference real
LOUIS_LOADING = 0.3  # loadings of a direction that count as part of it (the doctor's LOADING)
SPREAD_NEAR_0 = 0.01  # a spread below this without information: held, as at a bound (the
# doctor's "spread near 0")


def _h(kind, v):
    if kind == "log":
        return jnp.log(v)
    if kind == "logit":
        return jnp.log(v) - jnp.log1p(-v)
    return v


def refusal(problem) -> str | None:
    """Why ``method saem`` cannot fit ``problem`` (None: it can)."""
    for d in problem._varying():
        if d.dist.name not in GAUSSIAN:
            return (
                f"method saem: {d.name} has a {d.dist.name} distribution between units; saem "
                "takes normal, lognormal and logitnormal (use method laplace or nuts for the "
                "others)."
            )
    names = {d.name for d in problem._varying()}
    changing = set(problem._changing())
    for d in problem._varying():
        for _, v in d.dist.args:
            used = set(E.formula(v).names) & changing if isinstance(v, str) else set()
            if used:
                return (
                    f"method saem: the distribution of {d.name} reads {sorted(used)[0]}, a "
                    "covariate that changes within a unit, so the unit's typical value changes "
                    "with time; saem needs one typical value per unit. Use method laplace, or "
                    "put the covariate in a formula of the fit outside the distribution "
                    f"(estimate {d.name}_i ~ lognormal(...), then {d.name} = {d.name}_i*"
                    f"({sorted(used)[0]}/...)^...)."
                )
    for d in problem._varying():
        for _, v in d.dist.args:
            if isinstance(v, str):
                import tenqsp as tq

                used = set(tq.formula(v).names) & names
                if used:
                    return (
                        f"method saem: the distribution of {d.name} depends on {sorted(used)[0]}, "
                        "which also varies between units; saem needs each distribution's "
                        "arguments to be estimates, fixed values and covariates."
                    )
    return None


def unit_loc_scale(obj):
    """``loc_scale(x)``: each unit's typical value and spread (units, scores) on the scale
    where its family is normal; an occasion's typical value is 0 and its spread the spread
    between occasions."""
    cond = obj._cond
    n, q = obj.n, cond.n_scores
    kinds = [GAUSSIAN[d.name] for _, d in obj.varying]
    vnames = [v for v, _ in obj.varying]
    index = {nm: i for i, nm in enumerate(obj.names)}
    # an occasion's latent value is its effect on the transformed scale, mean 0, SD the
    # spread between occasions (Monolix's phi_ik = phi_i + kappa_ik)
    occ = []
    for vname, dist in obj.varying:
        for k, v in dist.args:
            if k.endswith(OCCASION):
                occ.append((k, float(v.value) if hasattr(v, "value") else index[f"{vname}.{k}"],
                            hasattr(v, "value")))  # fmt: skip
    n_occ = cond.n_occasions

    def loc_scale(x):
        e0 = cond._unit_values(x, jnp.zeros((n, q)))
        e1 = cond._unit_values(x, jnp.ones((n, q)))
        m = jnp.stack([_h(k, e0[v]) for k, v in zip(kinds, vnames, strict=True)], axis=1)
        s = jnp.stack([_h(k, e1[v]) for k, v in zip(kinds, vnames, strict=True)], axis=1)
        if occ:
            sd = jnp.stack([occasion_sd(k, v if const else x[v]) for k, v, const in occ])
            s_occ = jnp.broadcast_to(jnp.tile(sd, n_occ), (n, n_occ * len(occ)))
            m = jnp.concatenate([m, jnp.zeros_like(s_occ)], axis=1)
            s = jnp.concatenate([s, s_occ], axis=1)  # m is 0 there
        return m, s - m

    return loc_scale


class Runs:
    """Every unit's -2 log-likelihood and predictions at population values X (b, p) and
    normal scores Z (b, c, n, q): one batched run of the units for all b x c sets."""

    def __init__(self, obj):
        cond = obj._cond
        self.obj, self.cond = obj, cond
        self.n, self.q, self.p = obj.n, obj.q, len(obj.names)
        # the scores a unit has (an occasion it does not have: no data reach its scores,
        # which are left out of the distribution between units and the importance draws)
        self.active = np.asarray(cond.active, bool)

        def terms(x, Z):  # each unit's -2 log-likelihood and the predictions
            preds = obj._preds(cond._model_params(x, Z))
            _, L = obj._local(x, preds)
            return jnp.where(jnp.isfinite(L), L, jnp.inf), preds

        self._terms = jax.vmap(jax.vmap(terms, in_axes=(None, 0)), in_axes=(0, 0))
        cond.values_only()  # the runs and sweeps are never differentiated
        run = jax.jit(cond._tolerant(self._terms, values=True))
        self.runs = 0

        def F(X, Z):
            self.runs += 1
            return run(X, Z, tol=cond._tol0)

        self.F = F


class Engine(Runs):
    """The pieces of SAEM on a Laplace objective, batched over replicates and chains."""

    def __init__(self, obj):
        super().__init__(obj)
        cond = self.cond
        self.sc = obj.scales
        n, q = self.n, self.q
        index = {nm: i for i, nm in enumerate(obj.names)}
        loc_scale = getattr(obj, "loc_scale", None) or unit_loc_scale(obj)
        mask = jnp.asarray(self.active, dtype=jnp.float64)  # (n, q)
        self.loc_scale = loc_scale
        # each unit's (or with group levels: each outermost group's) sum of per-unit terms
        self.unit_sum = getattr(obj, "unit_sum", lambda v: v)

        batched = self._terms

        def local(x, preds):
            L = obj._local(x, preds)[1]
            return jnp.where(jnp.isfinite(L), L, jnp.inf)

        self.local = jax.jit(jax.vmap(jax.vmap(local, in_axes=(None, 0)), in_axes=(0, 0)))

        # which estimated quantities are which
        spec_x = set()
        spreads = []
        for vname, dist in obj.varying:
            for k, v in dist.args:
                if isinstance(v, float):
                    i = index[f"{vname}.{k}"]
                    spec_x.add(i)
                    if k in SPREADS or k.endswith(OCCASION) or level_of(k):
                        spreads.append(i)
                elif isinstance(v, str):
                    import tenqsp as tq

                    spec_x |= {index[nm] for nm in tq.formula(v).names if nm in index}
        spec_x |= {i for _, _, i in obj._pairs}
        err = set()
        err_spread = []
        for lk in cond._links:
            model = lk["error"]
            if model is None:
                continue
            from .distributions import _ERRORS

            for qname, (kind, v) in zip(_ERRORS[model], lk["sd_args"], strict=True):
                if kind == "x":
                    err.add(v)
                    if qname != "exponent":
                        err_spread.append(v)
        # a quantity of the distributions that the model also reads (at fixed phi) is moved
        # with the quantities the model reads
        x0 = jnp.asarray(obj.x0, dtype=jnp.float64)
        Z0 = jnp.asarray(np.random.default_rng(0).normal(size=(n, q)))
        m0, s0 = loc_scale(x0)
        phi0 = m0 + s0 * Z0
        P0 = cond._model_params(x0, Z0)
        both = set()
        for i in sorted(spec_x):
            xi = x0.at[i].set(x0[i] * 1.01 + 1e-3)
            mi, si = loc_scale(xi)
            Pi = cond._model_params(xi, (phi0 - mi) / si)
            if not np.allclose(np.asarray(Pi), np.asarray(P0), rtol=1e-12, atol=0):
                both.add(i)
        self.prior_idx = sorted(spec_x - both - err)
        self.err_idx = sorted(err - spec_x)
        self.model_idx = sorted(set(range(self.p)) - set(self.prior_idx) - set(self.err_idx))
        self.anneal_idx = sorted(set(spreads) | set(err_spread))
        sc = self.sc

        def prior_terms(x, Phi):  # (chains, n): -2 log-density of phi between units
            m, s = loc_scale(x)
            Z = (Phi - m) / s * mask  # an occasion a unit does not have: left out
            R = obj._R(x)
            Rinv = jnp.linalg.inv(R)
            logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(jnp.linalg.cholesky(R))))
            quad = jnp.einsum("cni,ij,cnj->cn", Z, Rinv, Z)
            return quad + 2.0 * jnp.sum(mask * jnp.log(jnp.abs(s)), axis=1) + logdet

        self.prior_terms = prior_terms

        def q_prior(u, S1, S2):  # -2 x the expected log-density between units, from S1, S2
            x = to_x(u, sc)
            m, s = loc_scale(x)
            R = obj._R(x)
            Rinv = jnp.linalg.inv(R)
            logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(jnp.linalg.cholesky(R))))
            A = Rinv[None] / (s[:, :, None] * s[:, None, :])  # (n, q, q)
            A = A * mask[:, :, None] * mask[:, None, :]
            quad = (
                jnp.einsum("nij,nji->", A, S2)
                - 2.0 * jnp.einsum("ni,nij,nj->", m, A, S1)
                + jnp.einsum("ni,nij,nj->", m, A, m)
            )
            return quad + 2.0 * jnp.sum(mask * jnp.log(jnp.abs(s))) + n * logdet

        def q_error(u, preds):  # the chains' mean -2LL at their predictions
            x = to_x(u, sc)
            L = jax.vmap(lambda f: obj._local(x, f)[1])(preds)
            return jnp.mean(jnp.sum(jnp.where(jnp.isfinite(L), L, 1e30), axis=1))

        self.q_prior = q_prior
        self._newton_prior = jax.jit(jax.vmap(_newton(q_prior, self.prior_idx)))
        self._newton_error = jax.jit(jax.vmap(_newton(q_error, self.err_idx)))

        def sweep(X, Z, L, preds, scale, key, M, Lh):
            """One MCMC iteration of every chain of every replicate at the population values
            X: the kernels of KERNELS. M (r, n, q), Lh (r, n, q, q): each unit's conditional
            mode and the Cholesky factor of its FOCE-I covariance, the Laplace proposal."""
            R = jax.vmap(obj._R)(X)  # (r, q, q)
            C = jnp.linalg.cholesky(R)
            Rinv = jnp.linalg.inv(R)

            def quad(Z):
                return jnp.einsum("rcni,rij,rcnj->rcn", Z, Rinv, Z)

            def accept(state, Zp, prior_change, key):
                Z, L, preds = state
                Lp, pp = batched(X, Zp)
                dlog = -(Lp - L) / 2 + prior_change
                ok = jnp.log(jax.random.uniform(key, L.shape)) < dlog
                ok = ok & jnp.isfinite(Lp)
                Z = jnp.where(ok[..., None], Zp, Z)
                L = jnp.where(ok, Lp, L)
                preds = tuple(
                    jnp.where(ok[..., None], a, b) for a, b in zip(pp, preds, strict=True)
                )
                return (Z, L, preds), ok

            state = (Z, L, preds)
            keys = iter(jax.random.split(key, 64))
            for _ in range(KERNELS[0]):  # from the distribution between units
                e = jax.random.normal(next(keys), Z.shape)
                Zp = jnp.einsum("rij,rcnj->rcni", C, e)
                state, _ = accept(state, Zp, 0.0, next(keys))
            for _ in range(KERNELS[1]):  # random walk on all scores
                e = jax.random.normal(next(keys), Z.shape)
                Zp = state[0] + scale[..., None] * jnp.einsum("rij,rcnj->rcni", C, e)
                state, ok = accept(state, Zp, -(quad(Zp) - quad(state[0])) / 2, next(keys))
                scale = scale * (1.0 + 0.4 * (ok - ACCEPT))
            for _ in range(KERNELS[2]):  # one score at a time
                for k in range(q):
                    e = jax.random.normal(next(keys), Z.shape[:-1])
                    Zp = state[0].at[..., k].add(scale * e)
                    state, _ = accept(state, Zp, -(quad(Zp) - quad(state[0])) / 2, next(keys))
            if KERNELS[3]:
                Lhinv = jnp.linalg.inv(Lh)  # (r, n, q, q)

                def log_q(Z):  # the Laplace proposal's log-density, up to a constant
                    y = jnp.einsum("rnij,rcnj->rcni", Lhinv, Z - M[:, None])
                    return -0.5 * jnp.sum(y**2, axis=-1)

            for _ in range(KERNELS[3]):  # independent: from each unit's Laplace approximation
                e = jax.random.normal(next(keys), Z.shape)
                Zp = M[:, None] + jnp.einsum("rnij,rcnj->rcni", Lh, e)
                change = -(quad(Zp) - quad(state[0])) / 2 + log_q(state[0]) - log_q(Zp)
                state, _ = accept(state, Zp, change, next(keys))
            return (*state, scale)

        self._sweep = jax.jit(cond._tolerant(sweep, values=True))

        def laplace(X, Z0, maxiter):  # (r, p), (r, n, q) -> the modes and covariance factors
            def one(x, Z0):
                Zm, _, H, _ = obj._modes(x, Z0, maxiter=maxiter)
                cov = jnp.linalg.inv(H) + 1e-8 * jnp.eye(q)
                return Zm, jnp.linalg.cholesky(cov)

            Zm, Lh = jax.vmap(one)(X, Z0)
            ok = jnp.all(jnp.isfinite(Lh), axis=(-1, -2))
            Lh = jnp.where(ok[..., None, None], Lh, jnp.eye(q))  # failed: a unit normal
            return jnp.where(jnp.isfinite(Zm), Zm, 0.0), Lh

        self._laplace = jax.jit(cond._tolerant(laplace))  # one compilation for both limits
        self.x_of = jax.jit(jax.vmap(lambda u: to_x(u, sc)))  # (b, p) -> (b, p)

        def phi_of(X, Z):
            m, s = jax.vmap(loc_scale)(X)
            return m[:, None] + s[:, None] * Z

        def z_of(X, Phi):
            m, s = jax.vmap(loc_scale)(X)
            return (Phi - m[:, None]) / s[:, None]

        self._phi_of, self._z_of = jax.jit(phi_of), jax.jit(z_of)
        # (b, p), (b, c, n, q), (b, c, n) -> (b,): the chains' mean -2LL of the complete data
        self.complete = jax.jit(jax.vmap(
            lambda x, P, L: jnp.mean(jnp.sum(L, axis=1) + jnp.sum(prior_terms(x, P), axis=1))
        ))  # fmt: skip

        def stats(Phi, S1, S2, g):
            s1 = jnp.mean(Phi, axis=1)
            s2 = jnp.mean(Phi[..., :, None] * Phi[..., None, :], axis=1)
            return S1 + g * (s1 - S1), S2 + g * (s2 - S2)

        self.stats = jax.jit(stats)
        self.runs_per_sweep = KERNELS[0] + KERNELS[1] + KERNELS[2] * q + KERNELS[3]

    # ------------------------------------------------------------------ steps
    def initial_scale(self, replicates, chains):
        """The random walks' first steps, per chain and unit."""
        return jnp.full((replicates, chains, self.n), 0.5)

    def prior_step(self, U, S1, S2, Phi):
        """The M step of the distributions between units, from the statistics S1, S2: the
        population values (U), the statistics and the chains' latent values (with group
        levels, ``saem_groups``, a shift of the latent values changes them)."""
        return self._newton_prior(U, S1, S2), S1, S2, Phi

    def to_units(self, Z):
        """Scores as the results show them: each unit's (with group levels, see
        ``saem_groups``, each unit's followed by its groups')."""
        return Z

    def sweep(self, X, Z, L, preds, scale, key, M, Lh):
        self.runs += self.runs_per_sweep
        return self._sweep(X, Z, L, preds, scale, key, M, Lh, tol=self.cond._tol0)

    def laplace(self, X, Z0, quick=False):
        """Each replicate's units' conditional modes (warm-started from Z0) and the Cholesky
        factors of their FOCE-I covariance; ``quick``: at most PROPOSAL_STEPS steps from Z0."""
        steps = jnp.asarray(PROPOSAL_STEPS if quick else INNER_MAXITER)
        return self._laplace(X, Z0, steps, tol=self.cond._tol0)

    def phi_of(self, X, Z):  # (r, p), (r, c, n, q) -> phi
        return self._phi_of(X, Z)

    def z_of(self, X, Phi):
        return self._z_of(X, Phi)


def _newton(fun, idx):
    """``step(u, *data) -> u``: NEWTON_STEPS Newton steps on ``fun`` over the entries ``idx``
    of u (others held), each with the Hessian's eigenvalues made positive, at most 1 long, and
    the best of a few step lengths (so it never goes uphill)."""
    idx = jnp.asarray(idx, dtype=int)
    alphas = jnp.asarray([1.0, 0.5, 0.25, 0.1, 0.0])

    def step(u, *data):
        if idx.size == 0:
            return u

        def one(u, _):
            f = lambda v: fun(u.at[idx].set(v), *data)  # noqa: E731
            v = u[idx]
            g = jax.grad(f)(v)
            H = jax.hessian(f)(v)
            w, V = jnp.linalg.eigh(0.5 * (H + H.T))
            w = jnp.maximum(jnp.abs(w), 1e-8 * jnp.maximum(1.0, jnp.max(jnp.abs(w))))
            d = -(V @ ((V.T @ g) / w))
            d = jnp.where(jnp.all(jnp.isfinite(d)), d, -g / jnp.maximum(1.0, jnp.linalg.norm(g)))
            d = d / jnp.maximum(1.0, jnp.max(jnp.abs(d)))
            vals = jax.vmap(lambda a: f(v + a * d))(alphas)
            vals = jnp.where(jnp.isfinite(vals), vals, jnp.inf)
            a = alphas[jnp.argmin(vals)]
            return u.at[idx].set(v + a * d), None

        u, _ = jax.lax.scan(one, u, None, length=NEWTON_STEPS)
        return u

    return step


def _stationary(trace: np.ndarray) -> bool:
    """Whether the last DRIFT_WINDOW iterations of a trace (iterations, ...): in the fit, the
    chains' -2LL of the data given their units' values, per replicate) no longer drift: the
    means of the two halves differ by less than the window's SD (or by less than 1e-3). A
    linear trend across the window gives 1.7 SD; the iterations' own noise far less. The
    -2LL of the data, not the population values: with many of them, one of them wobbles past
    the line by chance in nearly every window, and on a ridge they wander without changing
    the fit."""
    w = trace[-DRIFT_WINDOW:]
    a, b = w[: len(w) // 2].mean(0), w[len(w) // 2 :].mean(0)
    sd = w.std(0)
    return bool(np.all((np.abs(a - b) <= sd) | (np.abs(a - b) < 1e-3)))


# ----------------------------------------------------------------------------- importance
def importance_m2ll(eng: Runs, x, components, samples=1000, seed=7, draws=False):
    """-2LL at ``x`` by importance sampling with a defensive mixture proposal per unit, in the
    normal scores: a multivariate t (DF degrees of freedom) at each of ``components``, a list
    of (mean (n, q), covariance (n, q, q)) pairs (the conditional mode and FOCE-I curvature,
    the chains' mean and covariance), sharing 1 - PRIOR_SHARE of the draws, and the
    distribution between units (N(0, R)) with PRIOR_SHARE, so a unit whose likelihood lies
    away from every component still gets draws there. As NONMEM's IMP, the proposal adapts:
    a first round's weighted draws give each unit's mean and covariance, added as a further
    component of the final round, whose draws alone give the value. The draws are split
    between the components in fixed numbers and weighted by the mixture density; the same
    for any x (common random numbers). Returns (-2LL, its Monte Carlo SE, each unit's
    effective sample size); with ``draws``, also the final round's draws (samples, n, q) and
    their log-weights (samples, n), and a function that draws another such round."""
    x = jnp.asarray(x, dtype=jnp.float64)
    rng = np.random.default_rng(seed)
    adapted = []
    for _ in range(ADAPT_ROUNDS):
        Zs, logw = _importance_round(eng, x, [*components, *adapted[-1:]], samples, rng)
        w = np.exp(logw - logw.max(0))
        w = w / w.sum(0)
        mean = np.einsum("sn,sni->ni", w, Zs)
        d = Zs - mean[None]
        adapted.append((mean, np.einsum("sn,sni,snj->nij", w, d, d) + 1e-6 * np.eye(eng.q)))
    Zs, logw = _importance_round(eng, x, [*components, *adapted[-1:]], samples, rng)
    logw = np.where(np.isfinite(logw), logw, -np.inf)
    ll = logsumexp(logw, axis=0) - np.log(samples)
    wn = np.exp(logw - ll)  # weights over their mean, per unit
    se = float(2 * np.sqrt(np.sum(wn.var(0, ddof=1) / samples)))  # delta method
    w = np.exp(logw - logw.max(0))
    ess = w.sum(0) ** 2 / (w**2).sum(0)
    if draws:  # and a function that draws another round from the same proposal
        final = [*components, *adapted[-1:]]

        def more():
            return _importance_round(eng, x, final, samples, rng)

        return float(-2 * ll.sum()), se, ess, (Zs, logw), more
    return float(-2 * ll.sum()), se, ess


def _importance_round(eng: Runs, x, components, samples, rng):
    """One round of importance sampling: the draws (samples, n, q) and their log-weights."""
    n, q = eng.n, eng.q
    act = eng.active.astype(float)  # (n, q): the scores each unit has
    d = act.sum(1)  # (n,): their number
    R = np.asarray(eng.obj._R(x))
    Rinv = np.linalg.inv(R)
    logdetR = np.linalg.slogdet(R)[1]
    const = gammaln((DF + d) / 2) - gammaln(DF / 2) - d / 2 * np.log(DF * np.pi)  # (n,)
    comps = []
    for mean, cov in components:
        # a score a unit does not have: 0 in every draw, so left out of every density
        mean = np.asarray(mean, float) * act
        cov = np.asarray(cov) * act[:, :, None] * act[:, None, :]
        cov = cov + (1 - act)[:, :, None] * np.eye(q)
        Lc = np.linalg.cholesky(cov + 1e-10 * np.eye(q))
        comps.append((np.asarray(mean, float), Lc, np.linalg.inv(Lc),
                      np.sum(np.log(np.diagonal(Lc, axis1=1, axis2=2)), axis=1)))  # fmt: skip
    share = np.array([(1 - PRIOR_SHARE) / len(comps)] * len(comps) + [PRIOR_SHARE])
    counts = np.floor(share * samples).astype(int)
    counts[0] += samples - counts.sum()
    E = rng.standard_normal((samples, n, q))
    W = rng.chisquare(DF, (samples, n)) / DF
    C = np.linalg.cholesky(R)
    Zs_all = np.empty((samples, n, q))
    a = 0
    for k, m in enumerate(counts):
        e = E[a : a + m]
        if k < len(comps):
            mean, Lc, _, _ = comps[k]
            t = np.einsum("nij,snj->sni", Lc, e) / np.sqrt(W[a : a + m])[..., None]
            Zs_all[a : a + m] = mean[None] + t
        else:
            Zs_all[a : a + m] = np.einsum("ij,snj->sni", C, e)
        a += m
    Zs_all *= act[None]
    logw = np.empty((samples, n))
    for a in range(0, samples, CHUNK):
        Zs = Zs_all[a : a + CHUNK]
        L, _ = eng.F(x[None], jnp.asarray(Zs)[None])
        L = np.asarray(L)[0]
        log_prior = (-0.5 * np.einsum("sni,ij,snj->sn", Zs, Rinv, Zs) - 0.5 * logdetR
                     - d[None] / 2 * np.log(2 * np.pi))  # fmt: skip
        parts = []
        for mean, _, Linv, logdet in comps:
            y = np.einsum("nij,snj->sni", Linv, Zs - mean[None])
            parts.append(const[None] - logdet[None]
                         - (DF + d[None]) / 2 * np.log1p(np.sum(y**2, axis=2) / DF))  # fmt: skip
        parts.append(log_prior)
        log_q = logsumexp(np.stack(parts) + np.log(share)[:, None, None], axis=0)
        logw[a : a + CHUNK] = -L / 2 + log_prior - log_q
    return Zs_all, np.where(np.isfinite(logw), logw, -np.inf)


# ----------------------------------------------------------------------------- the fit
def fit_saem(problem, obj, *, progress=None, with_se=True):
    opts = problem._options
    mo = {**DEFAULTS, **problem._method.options}
    names, x0 = obj.names, np.asarray(obj.x0, float)
    sc = obj.scales
    bounds_written = user_bounds(problem, names)
    t_start = time.perf_counter()
    if getattr(obj, "groups", None) is not None:  # group levels: per outermost group
        from .saem_groups import GroupEngine, view

        V = view(obj)
        eng = GroupEngine(V)
    else:
        V, eng = obj, Engine(obj)
    n, q, p = eng.n, eng.q, eng.p
    Rn = int(mo["replicates"])
    # chains per unit: CHAINS_IN_ALL chains of the units in all; with group levels also of
    # the outermost groups, whose latent values alone give the M step of their spreads
    units = getattr(eng, "n_units", n)
    C = int(mo.get("chains") or max(1, int(np.ceil(CHAINS_IN_ALL / min(units, n)))))
    K1, K2 = int(mo["explore"]), int(mo["smooth"])
    seed = int(opts.get("seed", 0))
    rng = np.random.default_rng(seed)
    progress = progress or opts.get("progress") or default_progress()

    def runs(u):
        L, _ = eng.F(to_x(jnp.asarray(u), sc)[None], jnp.zeros((1, 1, n, q)))
        return jnp.all(jnp.isfinite(L))

    pool = ThreadPoolExecutor(max_workers=max(1, Rn))
    U_start, redrawn = draw_starts(problem, runs, x0, sc, rng, Rn, pool)
    pool.shutdown()
    Rn = len(U_start)
    # spreads at levels start no lower than written: started small, SAEM keeps the groups'
    # latent values small and the spread with them (on a flat likelihood it stays there)
    lv = getattr(eng, "level_idx", [])
    if lv:
        U_start = np.array(U_start, float)
        U_start[:, lv] = np.maximum(U_start[:, lv], to_u(x0, sc)[lv])

    trace: list[tuple] = []
    steps = np.zeros(Rn, int)
    m2ll = np.full(Rn, np.nan)  # shown while running: the chains' -2LL of the complete data
    X = np.array([np.asarray(to_x(jnp.asarray(u), sc)) for u in U_start])
    done = np.zeros(Rn, bool)
    stop = threading.Event()
    lock = threading.Lock()
    state: dict = {}

    def run():
        key = jax.random.PRNGKey(seed)
        U = np.array(U_start, float)
        Xj = jnp.asarray(X)
        Z = jnp.zeros((Rn, C, n, q))
        L, preds = eng.F(Xj, Z)
        scale = eng.initial_scale(Rn, C)
        Phi = eng.phi_of(Xj, Z)
        S1 = S2 = None
        M = Lh = None
        trace_fit = []  # per iteration, each replicate's chains' -2LL of the data
        k, total, explore = 0, K1 + K2, K1
        while k < total:
            if stop.is_set():
                break
            k += 1
            key, sub = jax.random.split(key)
            Z = eng.z_of(Xj, Phi)
            if M is None:  # the Laplace proposal ...
                M, Lh = eng.laplace(Xj, jnp.mean(Z, axis=1))
            elif (k - 1) % (REFRESH if k <= explore else REFRESH_SMOOTH) == 0 or k == explore + 1:
                M, Lh = eng.laplace(Xj, M, quick=True)  # ... updated from the last modes
            Z, L, preds, scale = eng.sweep(Xj, Z, L, preds, scale, sub, M, Lh)
            Phi = eng.phi_of(Xj, Z)
            g = 1.0 if k <= explore else 1.0 / (k - explore)
            if S1 is None:
                S1, S2 = jnp.zeros((Rn, n, q)), jnp.zeros((Rn, n, q, q))
            S1, S2 = eng.stats(Phi, S1, S2, g)
            U_old = U.copy()
            Uj = jnp.asarray(U)
            # the distributions between units: exact
            Uj, S1, S2, Phi = eng.prior_step(Uj, S1, S2, Phi)
            Ue = eng._newton_error(Uj, preds)  # the error: its M step, approached by g
            U = np.asarray(Uj, float).copy()
            if eng.err_idx:
                ei = eng.err_idx
                U[:, ei] = U_old[:, ei] + g * (np.asarray(Ue)[:, ei] - U_old[:, ei])
            if eng.model_idx:  # the quantities the model reads: a Newton step by differences
                U = _model_step(eng, U, Phi, preds, g)
            if k <= explore and eng.anneal_idx:  # spreads fall by at most 5 % per iteration
                ai = eng.anneal_idx
                xa_old = np.asarray(eng.x_of(jnp.asarray(U_old)))[:, ai]
                xa_new = np.asarray(eng.x_of(jnp.asarray(U)))[:, ai]
                floor = ANNEAL * xa_old
                if np.any(xa_new < floor):
                    for r in range(Rn):
                        xr = np.asarray(to_x(jnp.asarray(U[r]), sc)).copy()
                        xr[ai] = np.maximum(xa_new[r], floor[r])
                        U[r] = to_u(xr, sc)
            Xj = eng.x_of(jnp.asarray(U))
            # the chains' -2LL at the new population values
            Zn = eng.z_of(Xj, Phi)
            if eng.model_idx:
                L, preds = eng.F(Xj, Zn)
            else:
                L = eng.local(Xj, preds)
            full = np.asarray(eng.complete(Xj, Phi, L))
            trace_fit.append(np.asarray(jnp.mean(jnp.sum(L, axis=-1), axis=-1)))
            xs = np.asarray(Xj)
            with lock:
                steps[:] = k
                m2ll[:] = full
                X[:] = xs
            for r in range(Rn):
                trace.append((r + 1, k, float(full[r]), *xs[r]))
            if k == explore and len(trace_fit) >= DRIFT_WINDOW:
                if not _stationary(np.array(trace_fit)) and explore < 3 * K1:
                    explore += EXTEND
                    total += EXTEND
        state.update(U=U, X=np.asarray(Xj), Phi=Phi, Z=eng.z_of(Xj, Phi), L=L, preds=preds,
                     scale=scale, key=key, iterations=k, explore=explore, M=M)  # fmt: skip
        done[:] = True

    timing = {"setup": time.perf_counter() - t_start}
    shown = _Progress(progress, names, Rn, "saem", problem.name, trace)
    worker = ThreadPoolExecutor(max_workers=1)
    futures = [worker.submit(run)]
    show = locked_show(shown, lock, steps, m2ll, X, done, t_start)
    status, stopped_by = watch(futures, stop, seconds(opts.get("timeout")), t_start, show)
    worker.shutdown()
    show(last=True, status=status)
    if "U" not in state:
        raise RuntimeError("method saem: stopped before its first iteration ended.")

    timing["iterations"] = time.perf_counter() - t_start - timing["setup"]
    t1 = time.perf_counter()
    # chains at the estimates of each replicate: the proposal of the importance sampling and
    # the conditional means
    Xf = jnp.asarray(state["X"])
    Z, L, preds, scale, key = state["Z"], state["L"], state["preds"], state["scale"], state["key"]
    kept = []
    M, Lh = eng.laplace(Xf, state["M"])
    for i in range(CONDITIONAL_SWEEPS):
        key, sub = jax.random.split(key)
        Z, L, preds, scale = eng.sweep(Xf, Z, L, preds, scale, sub, M, Lh)
        if i >= CONDITIONAL_BURN:
            kept.append(np.asarray(Z))
    Zs = np.concatenate(kept, axis=1)  # (r, samples, n, q)
    means = Zs.mean(axis=1)
    d = Zs - means[:, None]
    covs = np.einsum("rsni,rsnj->rnij", d, d) / (Zs.shape[1] - 1)
    timing["conditional chains"] = time.perf_counter() - t1
    t1 = time.perf_counter()
    samples = int(mo["samples"])
    final = np.full(Rn, np.nan)
    ses = np.full(Rn, np.nan)
    ess_min = np.full(Rn, np.nan)
    ess_units, draws = [], []
    for r in range(Rn):  # proposals: the chains, and each unit's mode and FOCE-I curvature
        u_r = obj._u(state["X"][r])
        modes_r = V.search(u_r, means[r])
        lap = (modes_r, np.linalg.inv(V.curvature(u_r, modes_r)))
        v, se, ess, first, more = importance_m2ll(
            eng, state["X"][r], [lap, (means[r], covs[r])], samples, draws=True
        )
        final[r], ses[r], ess_min[r] = v, se, float(np.min(ess))
        ess_units.append(ess)
        draws.append((first, more))
    timing["importance sampling"] = time.perf_counter() - t1
    t1 = time.perf_counter()
    run_ = _Run(X=state["X"], steps=np.full(Rn, state["iterations"]),
                done=np.full(Rn, status != "stopped"), failed=np.zeros(Rn, int), failed_at=[],
                evaluations=np.full(Rn, eng.runs), trace=trace, status=status,
                stopped_by=stopped_by)  # fmt: skip
    best = int(np.argmin(np.where(np.isfinite(final), final, np.inf)))
    x_best = state["X"][best]
    u_best = to_u(x_best, sc)
    # FOCE-I's modes and -2LL at the estimates (shrinkage, the doctor's comparison)
    foce, Zm, _, _ = obj.evaluate(u_best)
    se_draws, se_mc = 0, float("nan")
    if status == "stopped" or not with_se:
        cov = no_covariance(p, None if with_se else NOT_ASKED)
    else:  # standard errors by Louis' formula, from the importance draws
        held = [names.index(nm) for nm in near_bounds(names, x_best, bounds_written)]
        sandwich = problem._options.get("se", "hessian") == "sandwich"
        cov, se_draws, se_mc = louis_covariance(eng, x_best, *draws[best], held, names,
                                                sandwich=sandwich)  # fmt: skip
    timing["standard errors"] = time.perf_counter() - t1
    shrink = obj._cond.shrinkage(Zm)
    notes = []
    if state["explore"] > K1:
        notes.append(f"the exploration was extended to {state['explore']} iterations (the "
                     "fit to the data still improved).")  # fmt: skip
    result = finish(problem, obj, "saem", "SAEM; -2LL by importance sampling", names, x0, sc,
                    U_start, run_, final, redrawn, bounds_written, t_start, modes=Zm,
                    shrinkage=shrink, objective=obj, notes=notes,
                    m2ll_se=float(ses[best]), ess=float(ess_min[best]),
                    ess_units=np.asarray(ess_units[best]),
                    foce_m2ll=float(foce), conditional_means=eng.to_units(means[best]),
                    se_from=_se_from(se_draws, se_mc,
                                     problem._options.get("se", "hessian") == "sandwich"),
                    saem={"chains": C, "explore": state["explore"], "smooth": K2,
                          "replicates": Rn, "samples": samples, "runs": eng.runs,
                    "SE draws": se_draws, "SE Monte Carlo error": se_mc,
                          "replicate SE": ses, "replicate ESS": ess_min, "seconds": timing},
                    **cov)  # fmt: skip
    result.starts = result.starts.rename(columns={"start": "replicate"})
    result.starts["SE of -2LL"] = ses
    result.starts["lowest ESS"] = ess_min
    return result


def _se_from(draws, mc, sandwich: bool = False) -> str:
    """How the standard errors were computed, for the result's summary."""
    text = f"Louis' formula on {draws} importance draws at the estimates (as Monolix)"
    if sandwich:
        text = (f"{SANDWICH}, H by Louis' formula and the units' scores from {draws} "
                "importance draws at the estimates")  # fmt: skip
    if np.isfinite(mc):
        text += f"; Monte Carlo error up to {100 * mc:.0f} % of a standard error"
    return text


def _model_step(eng: Engine, U, Phi, preds, g):
    """The quantities the model reads: per quantity a Newton step on the chains' mean -2LL of
    the complete data, by central differences at fixed phi, all from the same point and in
    one run of every replicate and chain at every point; scaled by g, at most MAX_STEP."""
    Rn, J = U.shape[0], eng.model_idx
    X0 = eng.x_of(jnp.asarray(U))
    f0 = np.asarray(eng.complete(X0, Phi, eng.local(X0, preds)))
    pts = []
    for j in J:
        for sign in (1.0, -1.0):
            V = U.copy()
            V[:, j] += sign * FD_SAEM
            pts.append(V)
    Ub = np.concatenate(pts)  # (b, p): +h and -h for each quantity
    Xb = eng.x_of(jnp.asarray(Ub))
    Phib = jnp.concatenate([Phi] * len(pts))
    Lb, _ = eng.F(Xb, eng.z_of(Xb, Phib))
    v = np.asarray(eng.complete(Xb, Phib, Lb)).reshape(len(pts), Rn)
    for a, j in enumerate(J):
        fp, fm = v[2 * a], v[2 * a + 1]
        grad = (fp - fm) / (2 * FD_SAEM)
        H = (fp - 2 * f0 + fm) / FD_SAEM**2
        step = np.where((H > 0) & np.isfinite(H), -grad / np.where(H > 0, H, 1.0),
                        -0.1 * np.sign(grad))  # fmt: skip
        step = np.where(np.isfinite(step), np.clip(step, -MAX_STEP, MAX_STEP), 0.0)
        U[:, j] += g * step
    return U


# ----------------------------------------------------------------------------- standard errors
class Louis:
    """The Hessian of -2LL on the estimation scale at ``x`` by Louis' formula (1982), from
    weighted draws of every unit's scores given its data (rounds of importance sampling at
    the final proposal, added with ``add``), as Monolix's standard errors by stochastic
    approximation. With C the -2 log-density of the complete data (the data and the latent
    values phi, which do not move with the population values), summed over units:
    H = E[d2 C] - 1/2 Var[d C], each unit's expectation and variance given its data.

    The parts of C: the data's (it depends on the error quantities only, at fixed
    predictions: differentiated exactly per draw), the latent values' (its expected Hessian
    depends on the draws only through each unit's weighted moments of phi: the expected
    log-density of SAEM's M step, differentiated once), and, for the quantities the model
    reads, central differences with runs at the shifted values (the same draws of phi). A
    round's draws are kept as per-unit sums, so a later round costs only its own runs."""

    def __init__(self, eng: Engine, x):
        self.eng, sc, n = eng, eng.sc, eng.n
        self.x = jnp.asarray(x, dtype=jnp.float64)
        self.u0 = jnp.asarray(to_u(np.asarray(x), sc))
        self.m, self.s = eng.loc_scale(self.x)
        links = eng.cond._links
        err = jnp.asarray(eng.err_idx, dtype=int)

        def c_link(u, preds):  # (n,): the data's part of each unit's C at one draw
            xu = to_x(u, sc)
            return eng.unit_sum(sum(jnp.sum(eng.cond._link_terms(lk, xu, f), axis=1)
                                    for lk, f in zip(links, preds, strict=True)))  # fmt: skip

        def c_prior(u, phi):  # (n,): the latent values' part
            return eng.prior_terms(to_x(u, sc), phi[None])[0]

        def c(u, preds, phi):
            return c_link(u, preds) + c_prior(u, phi)

        def grad_link_hess(u, preds, phi):
            """Each unit's gradient of C (n, p) and the Hessian of its data's part over the
            error quantities (n, e, e), at fixed predictions."""
            G = jax.jacfwd(c_prior)(u, phi)
            if not err.size:
                return G, jnp.zeros((n, 0, 0))
            cl = lambda v: c_link(u.at[err].set(v), preds)  # noqa: E731
            G = G.at[:, err].add(jax.jacfwd(cl)(u[err]))
            return G, jax.jacfwd(jax.jacfwd(cl))(u[err])

        self.value = jax.jit(jax.vmap(c, in_axes=(None, 0, 0)))  # (S, n)
        self.gh = jax.jit(jax.vmap(grad_link_hess, in_axes=(None, 0, 0)))
        self.prior_hess = jax.jit(jax.hessian(eng.q_prior))  # (u, S1, S2) -> (p, p)
        self.n_links, self.err = len(links), np.asarray(eng.err_idx, int)
        self.J = list(eng.model_idx)
        self.ref = None
        # per round, per unit: the sums of the weights (relative to ref), of w phi, w phi phi',
        # w d2 C of the data's part and on the model's rows, w dC and w dC dC'
        self.rounds: list[dict] = []

    def _predictions(self, u, Phi):  # each draw's predictions at u (phi held), in chunks
        xu = to_x(u, self.eng.sc)
        mu, su = self.eng.loc_scale(xu)
        out = []
        for a in range(0, Phi.shape[0], CHUNK):
            _, pr = self.eng.F(xu[None], ((Phi[a : a + CHUNK] - mu) / su)[None])
            out.append(tuple(f[0] for f in pr))
        return tuple(jnp.concatenate([o[k] for o in out]) for k in range(self.n_links))

    def _each(self, fn, u, preds, Phi):  # fn over the draws in chunks, concatenated
        parts = []
        for a in range(0, Phi.shape[0], CHUNK):
            sl = slice(a, a + CHUNK)
            out = fn(u, tuple(f[sl] for f in preds), Phi[sl])
            parts.append(tuple(np.asarray(o) for o in out) if isinstance(out, tuple)
                         else np.asarray(out))  # fmt: skip
        if isinstance(parts[0], tuple):
            return tuple(np.concatenate(k) for k in zip(*parts, strict=True))
        return np.concatenate(parts)

    def add(self, Zs, logw) -> None:
        """One round of draws: ``Zs`` (S, n, q), their log-weights (S, n)."""
        eng, u0, h, J = self.eng, self.u0, FD_SAEM, self.J
        Phi = self.m[None] + self.s[None] * jnp.asarray(Zs)  # fixed while u moves
        if self.ref is None:
            self.ref = np.max(logw, axis=0)
        w = np.exp(np.minimum(logw - self.ref, 700.0))  # (S, n), relative to the first round
        P0 = self._predictions(u0, Phi)
        G, He = self._each(self.gh, u0, P0, Phi)  # (S, n, p), (S, n, e, e)
        Ph = np.asarray(Phi)
        r = dict(W=w.sum(0), M1=np.einsum("sn,sni->ni", w, Ph),
                 M2=np.einsum("sn,sni,snj->nij", w, Ph, Ph),
                 He=np.einsum("sn,snij->nij", w, He), S=len(w))  # fmt: skip
        if J:  # the quantities the model reads: the predictions move with them
            E = jnp.eye(eng.p) * h
            at = {(): (u0, P0)}

            def point(*shift):  # ((j, sign), ...) -> (u, predictions)
                if shift not in at:
                    u = u0 + sum(sg * E[j] for j, sg in shift)
                    at[shift] = (u, self._predictions(u, Phi))
                return at[shift]

            c0 = self._each(self.value, *point(), Phi)
            rows = np.zeros((len(w), eng.n, len(J), eng.p))
            for a, j in enumerate(J):
                (up, Pp), (um, Pm) = point((j, 1)), point((j, -1))
                cp, cm = self._each(self.value, up, Pp, Phi), self._each(self.value, um, Pm, Phi)
                G[..., j] = (cp - cm) / (2 * h)
                gp, gm = self._each(self.gh, up, Pp, Phi)[0], self._each(self.gh, um, Pm, Phi)[0]
                rows[:, :, a, :] = (gp - gm) / (2 * h)
                rows[:, :, a, j] = (cp - 2 * c0 + cm) / h**2
            for a, j in enumerate(J):
                for b, k in enumerate(J):
                    if k <= j:
                        continue
                    v = [self._each(self.value, *point((j, sj), (k, sk)), Phi)
                         for sj, sk in ((1, 1), (1, -1), (-1, 1), (-1, -1))]  # fmt: skip
                    rows[:, :, a, k] = rows[:, :, b, j] = (v[0] - v[1] - v[2] + v[3]) / (4 * h * h)
            r["Hj"] = np.einsum("sn,snjp->njp", w, rows)
        r["G1"] = np.einsum("sn,snp->np", w, G)
        r["G2"] = np.einsum("sn,snp,snq->npq", w, G, G)
        self.rounds.append(r)

    @property
    def draws(self) -> int:
        return sum(r["S"] for r in self.rounds)

    def scores(self, leave_out=None) -> np.ndarray:
        """Each unit's expected gradient of C given its data (units, p), from every round so
        far (but round ``leave_out``): by Fisher's identity, the gradient of its term of
        -2LL (the sandwich's scores)."""
        rs = [r for k, r in enumerate(self.rounds) if k != leave_out]
        return sum(r["G1"] for r in rs) / sum(r["W"] for r in rs)[:, None]

    def hessian(self, leave_out=None) -> np.ndarray:
        """H from every round so far (but round ``leave_out``)."""
        err, J = self.err, self.J
        rs = [r for k, r in enumerate(self.rounds) if k != leave_out]

        def total(key):
            return sum(r[key] for r in rs)

        W = total("W")
        mean = total("G1") / W[:, None]
        V = np.sum(total("G2") / W[:, None, None] - mean[:, :, None] * mean[:, None, :], axis=0)
        H = np.asarray(self.prior_hess(self.u0, jnp.asarray(total("M1") / W[:, None]),
                                       jnp.asarray(total("M2") / W[:, None, None])))  # fmt: skip
        H = H.copy()
        if len(err):
            H[np.ix_(err, err)] += np.einsum("nij,n->ij", total("He"), 1.0 / W)
        if J:  # the model's rows, by differences of the whole C
            rows = np.einsum("njp,n->jp", total("Hj"), 1.0 / W)
            for a, j in enumerate(J):
                H[j, :] = H[:, j] = rows[a]
        H = H - 0.5 * V
        return 0.5 * (H + H.T)


def _unresolved(H, rounds, keep):
    """The quantity to hold where the draws do not resolve a direction's curvature, and the
    others that direction is made of: the flattest direction of ``H`` over ``keep`` whose
    curvature is within LOUIS_FLAT times its own Monte Carlo error of 0 (a jackknife over the
    leave-one-round-out Hessians ``rounds``, along that same direction). More draws cannot
    settle such a direction in any reachable number, and it is what blocks the inverse; a
    direction that curves downward by more than that error is a fit not at a minimum, which
    is reported as one. None where the flattest direction is resolved."""
    keep = list(keep)
    if len(keep) < 2 or len(rounds) < 2:
        return None
    ix = np.ix_(keep, keep)
    A = 0.5 * (H[ix] + H[ix].T)
    if not np.all(np.isfinite(A)):
        return None
    w, V = np.linalg.eigh(A)
    top = float(w[-1])
    if top <= 0:  # no direction curves upward: not a minimum, not a measurement gap
        return None
    K, v = len(rounds), V[:, 0]  # the flattest direction: the one that blocks the inverse
    q = np.array([float(v @ (0.5 * (B[ix] + B[ix].T)) @ v) for B in rounds])
    err = math.sqrt((K - 1) / K * float(np.sum((q - q.mean()) ** 2)))
    if w[0] < -LOUIS_FLAT * err:  # it really does curve downward: not a minimum, not a gap
        return None
    if w[0] > max(LOUIS_FLAT * err, SINGULAR * top):  # resolved: nothing to hold
        return None
    order = list(np.argsort(-np.abs(v)))
    return keep[order[0]], [keep[j] for j in order[1:] if abs(v[j]) >= LOUIS_LOADING]


def louis_covariance(eng: Engine, x, first, more, held, names, sandwich: bool = False):
    """Standard errors by Louis' formula: the first round of draws ``first`` (draws,
    log-weights), then further rounds from ``more()`` until the Hessian is positive definite
    and the Monte Carlo error of every standard error of a determined quantity (below
    LOUIS_DETERMINED on the estimation scale), by a jackknife over the rounds, is below
    LOUIS_TOL of it; LOUIS_MIN_ROUNDS to LOUIS_MAX_ROUNDS rounds. A spread without
    information (near 0, a boundary) gets no standard error, as an estimate at a bound; so
    does a quantity whose direction the draws cannot resolve (``_unresolved``, ADR 0009),
    rather than every quantity losing its standard error to one direction.
    ``sandwich``: ``H^-1 S H^-1``, S from each unit's expected score given its data (the
    gradient of its term of -2LL, by Fisher's identity) from the same draws.
    Returns (covariance dict, draws used, the largest Monte Carlo error of a determined
    standard error as a fraction of it; NaN if not computed)."""
    sc = eng.sc
    u = to_u(np.asarray(x), sc)
    spreads = [i for i in eng.anneal_idx if i not in held and i not in eng.err_idx]
    near = [i for i in spreads if abs(float(x[i])) < SPREAD_NEAR_0]

    flat: dict[int, list[int]] = {}  # not determined apart from others: held, as a spread near 0

    def cov_of(H, hold=None, leave_out=None):  # hold: the spreads near 0 held (None: if need)
        S = acc.scores(leave_out) if sandwich else None
        if not hold:
            cov = covariance(None, u, sc, hessian=H, held=held, names=names, scores=S,
                             undetermined=flat)  # fmt: skip
            if hold is False or not cov["covariance_status"].startswith("failed") or not near:
                return cov, False
        return covariance(None, u, sc, hessian=H, held=held, names=names, near_zero=near,
                          scores=S, undetermined=flat), True  # fmt: skip

    acc = Louis(eng, x)
    acc.add(*first)
    worst, before = float("nan"), None
    while True:
        H = acc.hessian()
        K = len(acc.rounds)
        # which quantities are held is decided again from every round's Hessian, never
        # carried over: the first rounds' estimate of a nearly flat direction is the
        # roughest, and holding what it happened to point at would outlive the draws
        # that said so
        flat.clear()
        cov, hold = cov_of(H)
        loo_H = [acc.hessian(leave_out=k) for k in range(K)] if K >= LOUIS_MIN_ROUNDS else []
        while loo_H and cov["covariance_status"].startswith("failed"):
            # a direction the draws do not resolve is why it will not invert, and more draws
            # will not resolve it: hold the quantity it is mostly made of and try again
            out = set(held) | set(flat) | (set(near) if hold else set())
            found = _unresolved(H, loo_H, [i for i in range(len(u)) if i not in out])
            if found is None:
                break
            flat[found[0]] = found[1]
            cov, hold = cov_of(H)
        if loo_H and not cov["covariance_status"].startswith("failed"):
            se_u = np.sqrt(np.diag(np.asarray(cov["cov_u"], float)))
            det = np.isfinite(se_u) & (se_u < LOUIS_DETERMINED)
            # the Monte Carlo error of each standard error: jackknife over the rounds
            loo = []
            for k in range(K):
                c, _ = cov_of(loo_H[k], hold, leave_out=k)
                loo.append(np.sqrt(np.diag(np.asarray(c["cov_u"], float))))
            loo = np.array(loo)
            mc = np.sqrt((K - 1) / K * np.sum((loo - loo.mean(0)) ** 2, axis=0))
            worst = float(np.max(mc[det] / se_u[det])) if det.any() else 0.0
            # where quantities were held, one more round has to hold the same ones: that the
            # draws agree on which direction they cannot resolve is part of being settled
            settled = not flat or set(flat) == before
            if settled and np.isfinite(worst) and worst <= LOUIS_TOL:
                break
        before = set(flat)
        if K >= LOUIS_MAX_ROUNDS:
            break
        acc.add(*more())
    return cov, acc.draws, worst
