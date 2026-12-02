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
the trace of a population value still drifts; replicates from dispersed starts run in the same
batch, and their spread is reported (the doctor warns when it exceeds the standard errors).

**-2LL** by importance sampling (``importance_m2ll``): per unit, a multivariate t proposal
(5 degrees of freedom) at the mean and covariance of chains run at the estimates, ``samples``
draws, with its Monte Carlo standard error and each unit's effective sample size. The same
function gives ``Result.exact_m2ll`` after ``method laplace``, from the conditional modes and
FOCE-I's curvature.

**Standard errors** from FOCE-I's curvature at the SAEM estimates (labelled as such).
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln, logsumexp

from .distributions import SPREADS
from .laplace import INNER_MAXITER
from .live import default_progress
from .optimize import (
    NOT_ASKED,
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
DRIFT_WINDOW = 100  # ... while the last 100 iterations drift (see _stationary)
CONDITIONAL_SWEEPS, CONDITIONAL_BURN = 60, 10  # chains at the estimates for the -2LL
DF = 5.0  # the importance proposal's degrees of freedom
CHUNK = 50  # importance draws per run
ADAPT_ROUNDS = 2  # of importance sampling, before the round that gives the value
PRIOR_SHARE = 0.1  # of the importance draws: from the distribution between units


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
                "takes normal, lognormal and logitnormal (use method laplace for the others)."
            )
    names = {d.name for d in problem._varying()}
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


class Runs:
    """Every unit's -2 log-likelihood and predictions at population values X (b, p) and
    normal scores Z (b, c, n, q): one batched run of the units for all b x c sets."""

    def __init__(self, obj):
        cond = obj._cond
        self.obj, self.cond = obj, cond
        self.n, self.q, self.p = obj.n, obj.q, len(obj.names)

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
        kinds = [GAUSSIAN[d.name] for _, d in obj.varying]
        vnames = [v for v, _ in obj.varying]
        index = {nm: i for i, nm in enumerate(obj.names)}

        def loc_scale(x):  # each unit's typical value and spread on the transformed scale
            e0 = cond._unit_values(x, jnp.zeros((n, q)))
            e1 = cond._unit_values(x, jnp.ones((n, q)))
            m = jnp.stack([_h(k, e0[v]) for k, v in zip(kinds, vnames, strict=True)], axis=1)
            s = jnp.stack([_h(k, e1[v]) for k, v in zip(kinds, vnames, strict=True)], axis=1)
            return m, s - m

        self.loc_scale = loc_scale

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
                    if k in SPREADS:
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
            Z = (Phi - m) / s
            R = obj._R(x)
            Rinv = jnp.linalg.inv(R)
            logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(jnp.linalg.cholesky(R))))
            quad = jnp.einsum("cni,ij,cnj->cn", Z, Rinv, Z)
            return quad + 2.0 * jnp.sum(jnp.log(jnp.abs(s)), axis=1) + logdet

        self.prior_terms = prior_terms

        def q_prior(u, S1, S2):  # -2 x the expected log-density between units, from S1, S2
            x = to_x(u, sc)
            m, s = loc_scale(x)
            R = obj._R(x)
            Rinv = jnp.linalg.inv(R)
            logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(jnp.linalg.cholesky(R))))
            A = Rinv[None] / (s[:, :, None] * s[:, None, :])  # (n, q, q)
            quad = (
                jnp.einsum("nij,nji->", A, S2)
                - 2.0 * jnp.einsum("ni,nij,nj->", m, A, S1)
                + jnp.einsum("ni,nij,nj->", m, A, m)
            )
            return quad + 2.0 * jnp.sum(jnp.log(jnp.abs(s))) + n * logdet

        def q_error(u, preds):  # the chains' mean -2LL at their predictions
            x = to_x(u, sc)
            L = jax.vmap(lambda f: obj._local(x, f)[1])(preds)
            return jnp.mean(jnp.sum(jnp.where(jnp.isfinite(L), L, 1e30), axis=1))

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


def _stationary(trace_u: np.ndarray) -> bool:
    """Whether the last DRIFT_WINDOW iterations of every population value (estimation scale;
    trace (iterations, replicates, p)) no longer drift: the means of the two halves differ by
    less than the window's SD (or by less than 1e-3). A linear trend across the window gives
    1.7 SD; the iterations' own noise, autocorrelated as it is, far less."""
    w = trace_u[-DRIFT_WINDOW:]
    a, b = w[: len(w) // 2].mean(0), w[len(w) // 2 :].mean(0)
    sd = w.std(0)
    return bool(np.all((np.abs(a - b) <= sd) | (np.abs(a - b) < 1e-3)))


# ----------------------------------------------------------------------------- importance
def importance_m2ll(eng: Runs, x, components, samples=1000, seed=7):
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
    effective sample size)."""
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
    _, logw = _importance_round(eng, x, [*components, *adapted[-1:]], samples, rng)
    logw = np.where(np.isfinite(logw), logw, -np.inf)
    ll = logsumexp(logw, axis=0) - np.log(samples)
    wn = np.exp(logw - ll)  # weights over their mean, per unit
    se = float(2 * np.sqrt(np.sum(wn.var(0, ddof=1) / samples)))  # delta method
    w = np.exp(logw - logw.max(0))
    ess = w.sum(0) ** 2 / (w**2).sum(0)
    return float(-2 * ll.sum()), se, ess


def _importance_round(eng: Runs, x, components, samples, rng):
    """One round of importance sampling: the draws (samples, n, q) and their log-weights."""
    n, q = eng.n, eng.q
    R = np.asarray(eng.obj._R(x))
    Rinv = np.linalg.inv(R)
    logdetR = np.linalg.slogdet(R)[1]
    const = gammaln((DF + q) / 2) - gammaln(DF / 2) - q / 2 * np.log(DF * np.pi)
    comps = []
    for mean, cov in components:
        Lc = np.linalg.cholesky(np.asarray(cov) + 1e-10 * np.eye(q))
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
    logw = np.empty((samples, n))
    for a in range(0, samples, CHUNK):
        Zs = Zs_all[a : a + CHUNK]
        L, _ = eng.F(x[None], jnp.asarray(Zs)[None])
        L = np.asarray(L)[0]
        log_prior = (-0.5 * np.einsum("sni,ij,snj->sn", Zs, Rinv, Zs) - 0.5 * logdetR
                     - q / 2 * np.log(2 * np.pi))  # fmt: skip
        parts = []
        for mean, _, Linv, logdet in comps:
            y = np.einsum("nij,snj->sni", Linv, Zs - mean[None])
            parts.append(const - logdet[None]
                         - (DF + q) / 2 * np.log1p(np.sum(y**2, axis=2) / DF))  # fmt: skip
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
    eng = Engine(obj)
    n, q, p = eng.n, eng.q, eng.p
    Rn = int(mo["replicates"])
    C = int(mo.get("chains") or max(1, int(np.ceil(CHAINS_IN_ALL / n))))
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
        scale = jnp.full((Rn, C, n), 0.5)
        Phi = eng.phi_of(Xj, Z)
        S1 = S2 = None
        M = Lh = None
        trace_u = []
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
            Uj = eng._newton_prior(Uj, S1, S2)  # the distributions between units: exact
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
            trace_u.append(U.copy())
            xs = np.asarray(Xj)
            with lock:
                steps[:] = k
                m2ll[:] = full
                X[:] = xs
            for r in range(Rn):
                trace.append((r + 1, k, float(full[r]), *xs[r]))
            if k == explore and len(trace_u) >= DRIFT_WINDOW:
                if not _stationary(np.array(trace_u)) and explore < 3 * K1:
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
    ess_units = []
    for r in range(Rn):  # proposals: the chains, and each unit's mode and FOCE-I curvature
        u_r = obj._u(state["X"][r])
        modes_r = obj.search(u_r, means[r])
        lap = (modes_r, np.linalg.inv(obj.curvature(u_r, modes_r)))
        v, se, ess = importance_m2ll(eng, state["X"][r], [lap, (means[r], covs[r])], samples)
        final[r], ses[r], ess_min[r] = v, se, float(np.min(ess))
        ess_units.append(ess)
    timing["importance sampling"] = time.perf_counter() - t1
    t1 = time.perf_counter()
    run_ = _Run(X=state["X"], steps=np.full(Rn, state["iterations"]),
                done=np.full(Rn, status != "stopped"), failed=np.zeros(Rn, int), failed_at=[],
                evaluations=np.full(Rn, eng.runs), trace=trace, status=status,
                stopped_by=stopped_by)  # fmt: skip
    best = int(np.argmin(np.where(np.isfinite(final), final, np.inf)))
    x_best = state["X"][best]
    u_best = to_u(x_best, sc)
    # standard errors from FOCE-I's curvature at the estimates; its modes and -2LL there
    foce, Zm, _, dz = obj.evaluate(u_best)
    if status == "stopped" or not with_se:
        cov = no_covariance(p, None if with_se else NOT_ASKED)
    else:

        def gradient(u):
            Zp = Zm + np.einsum("nkp,p->nk", dz, np.asarray(u) - u_best)
            return obj.evaluate(u, Zp)[2]

        held = [names.index(nm) for nm in near_bounds(names, x_best, bounds_written)]
        cov = covariance(None, u_best, sc, gradient=gradient, held=held, names=names)
    timing["standard errors"] = time.perf_counter() - t1
    shrink = {name: float(1.0 - np.std(Zm[:, k], ddof=1)) if n > 1 else float("nan")
              for k, (name, _) in enumerate(obj.varying)}  # fmt: skip
    notes = []
    if state["explore"] > K1:
        notes.append(f"the exploration was extended to {state['explore']} iterations (the "
                     "traces still drifted).")  # fmt: skip
    result = finish(problem, obj, "saem", "SAEM; -2LL by importance sampling", names, x0, sc,
                    U_start, run_, final, redrawn, bounds_written, t_start, modes=Zm,
                    shrinkage=shrink, objective=obj, notes=notes,
                    m2ll_se=float(ses[best]), ess=float(ess_min[best]),
                    ess_units=np.asarray(ess_units[best]),
                    foce_m2ll=float(foce), conditional_means=means[best],
                    se_from="FOCE-I's curvature at the SAEM estimates",
                    saem={"chains": C, "explore": state["explore"], "smooth": K2,
                          "replicates": Rn, "samples": samples, "runs": eng.runs,
                          "replicate SE": ses, "replicate ESS": ess_min, "seconds": timing},
                    **cov)  # fmt: skip
    result.starts = result.starts.rename(columns={"start": "replicate"})
    result.starts["SE of -2LL"] = ses
    result.starts["lowest ESS"] = ess_min
    return result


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
