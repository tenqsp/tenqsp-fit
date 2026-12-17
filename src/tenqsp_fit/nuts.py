# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""``method nuts``: draws from the posterior by the No-U-Turn Sampler (NumPyro's).

**What is sampled.** The estimated quantities on their estimation scales (log, logit, as is;
``u``) and, when parameters vary between units, each unit's standard-normal scores ``E``
(non-centred: the scores of ``laplace`` are ``Z = E L'``, ``L L' = R`` the correlation matrix
of the ``correlate`` lines). With ``centred=``, the parameters named are sampled as each unit's
value on the scale where its family is normal, ``w = location + scale z``, and ``|E|^2/2``
below becomes for them minus the log density of w under the population distribution
(``Posterior.score_density``). The potential (minus the log posterior) is

    U = -2LL/2 + |E|^2/2 - log prior(x) - log |dx/du|,

with -2LL that of ``tf.objective`` given the units' values (the data, error models, M3), the
priors written or by default (``priors``), and the Jacobian of the estimation scale.

**How a run goes.** (1) The fast fit (``laplace`` when parameters vary, else ``optimize``), with
the written priors. (2) The curvature of U there (central differences of its exact gradient)
gives NUTS the shape of the posterior: its inverse is the mass matrix, held through the run;
the chains start one curvature-SD away from the fast fit in random directions. Without this,
NUTS learns the shape during warmup, in windows too short for a dense matrix: on theophylline
(CL and ke move together, 7 times narrower together than apart) it took 15 times more steps
per draw. (3) Warmup tunes the step size (dual averaging) to the acceptance rate
``target_accept`` (0.9 by default: on theophylline it gave 3 divergences where 0.8 gave 18, and
twice the effective sample size, for 10 % more time). (4) The draws. Each chain runs in its
own thread, in chunks of ``CHUNK`` draws, between which the progress is shown and a stop
(Ctrl-C, or the time limit) keeps the draws all chains have so far. (Batched with ``jax.vmap``
instead, the chains shared one core and every step waited for the chain with the longest
trajectory: 2.4 times slower on theophylline.)

**Convergence**, per quantity and chain: rank-normalized split R-hat, bulk and tail
effective sample sizes (ArviZ), divergences after warmup, energy BFMI per chain, and how often
a trajectory reached the maximum tree depth.
"""

from __future__ import annotations

import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from .live import default_progress
from .optimize import Result, scales, to_u, to_x, watch
from .priors import lkj_log_density, priors
from .problem import METHOD_DEFAULTS, seconds

__all__ = ["PosteriorResult", "fit_nuts"]

CHUNK = 10  # draws per chain between two progress updates
MAX_TREE_DEPTH = 10
FD_HESS = 1e-4  # central differences of the gradient, for the curvature at the fast fit
RHAT_MAX, ESS_MIN, BFMI_MIN = 1.01, 400, 0.3


def _log_jacobian(u, sc):
    """log |dx/du| of the estimation scales."""
    parts = []
    for i, s in enumerate(sc):
        if s[0] in ("log", "above", "below"):
            parts.append(u[i])
        elif s[0] == "logit":
            parts.append(math.log(s[2] - s[1]) + jax.nn.log_sigmoid(u[i])
                         + jax.nn.log_sigmoid(-u[i]))  # fmt: skip
    return sum(parts) if parts else 0.0


# the families NUTS can sample centred: normal on a scale (the unit's value there is the
# location plus the scale times its score)
_NORMAL_SCALE = {
    "normal": lambda v: v,
    "lognormal": jnp.log,
    "logitnormal": jax.scipy.special.logit,
}


def centred_columns(problem, cond) -> list[int]:
    """The columns of the scores sampled centred (``method nuts centred=``), checked: those
    of the varying parameters named (all of them for ``all``), normal, lognormal or
    logitnormal, a correlation block all centred or all not, no distribution of theirs
    reading another varying parameter."""
    from . import entries as E
    from .errors import ProblemError, nearest

    value = (problem._method.options if problem._method else {}).get("centred", False)
    if value is False:
        return []
    varying = [name for name, _ in cond.varying]
    names = varying if value == "all" else list(value.split(","))
    problems = []
    for n in names:
        if n not in varying:
            problems.append(
                f"method nuts: centred={n}: {n} does not vary between units"
                + (f".{nearest(n, varying)}" if varying else "; nothing does.")
                + (f" Varying: {', '.join(varying)}." if varying else "")
            )
    chosen = [n for n in names if n in varying]
    dists = dict(cond.varying)
    for n in chosen:
        family = dists[n].name
        if family not in _NORMAL_SCALE:
            problems.append(
                f"method nuts: {n} ~ {family} cannot be sampled centred (only normal, lognormal "
                "and logitnormal, normal on some scale); leave it out of centred= (sampled "
                "from its normal score, the default)."
            )
        reads = set()
        for _, v in dists[n].args:
            if isinstance(v, str):
                reads |= set(E.formula(v).names)
        others = sorted(reads & (set(varying) - {n}))
        if others:
            problems.append(
                f"method nuts: {n} cannot be sampled centred: its distribution reads "
                f"{', '.join(others)}, which also varies between units."
            )
    for c in problem._correlations:
        inside = [a for a in c.names if a in chosen]
        if inside and len(inside) != len(c.names):
            problems.append(
                f"method nuts: correlate {', '.join(c.names)}: centred= takes all of them or "
                f"none (centred={','.join(dict.fromkeys(chosen + list(c.names)))})."
            )
    if problems:
        raise ProblemError(problems)
    return sorted(varying.index(n) for n in dict.fromkeys(chosen))


class Posterior:
    """The potential of a problem (minus its log posterior) over the flat vector
    ``[u, E.ravel()]``, and the maps back to the quantities and the units' scores."""

    def __init__(self, problem, lap, cond):
        self.problem, self.lap, self.cond = problem, lap, cond
        self.names = cond.names
        self.x0 = np.asarray(cond.x0, float)
        self.sc = scales(self.names, self.x0, cond.bounds, cond.kinds)
        self.p = len(self.names)
        self.n = len(cond.units)
        self.q = getattr(cond, "n_scores", len(cond.varying))  # with occasions: their scores too
        self.priors, problems = priors(problem, self.names, self.x0, self.sc, defaults=True)
        if problems:  # pragma: no cover (problem.check() reports them first)
            raise ValueError("; ".join(problems))
        index = {n: i for i, n in enumerate(self.names)}
        self._at = [(index[p.name], p) for p in self.priors]
        from .priors import factors

        self._factors = factors(problem, list(self.names))
        position = {name: k for k, (name, _) in enumerate(cond.varying)}
        self._blocks = [[position[a] for a in c.names] for c in problem._correlations]
        # with group levels: one standard-normal score per group and quantity with a spread
        # at its level (non-centred), after the units'; a unit reads its groups' (gidx)
        gr = getattr(cond, "groups", None)
        self.r = cond.n_group_cols if gr is not None else 0
        self.ng = 0
        if self.r:
            gidx = np.zeros((self.n, self.r), np.int64)
            for c, (_, _, j, _, _, _) in enumerate(cond.group_spec):
                gidx[:, c] = self.ng + gr.index[:, j]
                self.ng += gr.counts[j]
            self._gidx = jnp.asarray(gidx)
        self.qx = self.q + self.r
        self.d = self.p + self.n * self.q + self.ng
        # the centred scores (between units; occasions' stay non-centred) and the others
        self.centred = centred_columns(problem, cond)
        self._C = jnp.asarray(self.centred, dtype=int)
        self._N = jnp.asarray([k for k in range(self.q) if k not in self.centred], dtype=int)
        self._scale_of = [_NORMAL_SCALE[cond.varying[k][1].name] for k in self.centred]

    def split(self, flat):
        return flat[: self.p], flat[self.p : self.p + self.n * self.q].reshape(self.n, self.q)

    def _R(self, x):
        """The correlation of a unit's own scores."""
        return getattr(self.lap, "_Ru", self.lap._R)(x)

    def zx(self, Z, flat):
        """Each unit's scores, then its groups' (group levels), from the flat vector."""
        if not self.r:
            return Z
        G = flat[self.p + self.n * self.q :]
        return jnp.concatenate([Z, G[self._gidx]], axis=1)

    def scores(self, x, W):
        """The units' scores Z (laplace's) from the sampled W: the standard-normal E of the
        non-centred columns (``Z = E L'``), each unit's value on the scale where its family
        is normal in the centred ones (``Z = (w - location) / scale``)."""
        if not self.q:
            return None
        R = self._R(x)
        if not self.centred:
            return W @ jnp.linalg.cholesky(R).T
        Z = jnp.zeros_like(W)
        if self._N.size:
            L = jnp.linalg.cholesky(R[jnp.ix_(self._N, self._N)])
            Z = Z.at[:, self._N].set(W[:, self._N] @ L.T)
        loc, scale = self.location_scale(x)
        return Z.at[:, self._C].set((W[:, self._C] - loc) / scale)

    def location_scale(self, x):
        """Each unit's location and scale (units, centred) of the centred parameters on the
        scale where their family is normal (log for a lognormal, logit for a logitnormal),
        covariate formulas included: their values at scores 0 and 1 there."""
        Z0 = jnp.zeros((self.n, self.q))
        env0 = self.cond._unit_values(x, Z0)
        env1 = self.cond._unit_values(x, Z0.at[:, self._C].set(1.0))
        loc, scale = [], []
        for k, g in zip(self.centred, self._scale_of, strict=True):
            name = self.cond.varying[k][0]
            a = g(env0[name])
            loc.append(a)
            scale.append(g(env1[name]) - a)
        return jnp.stack(loc, axis=1), jnp.stack(scale, axis=1)

    def score_density(self, x, W, Z):
        """Minus the log density of the sampled W given the quantities: standard normal for
        the non-centred columns; for the centred ones the population distribution of the
        units' values (correlated as written), with the Jacobian of the scale."""
        if not self.q:
            return 0.0
        if not self.centred:
            return 0.5 * jnp.sum(W * W)
        out = 0.5 * jnp.sum(W[:, self._N] ** 2) if self._N.size else 0.0
        Zc = Z[:, self._C]
        Lc = jnp.linalg.cholesky(self._R(x)[jnp.ix_(self._C, self._C)])
        sol = jax.scipy.linalg.solve_triangular(Lc, Zc.T, lower=True)
        _, scale = self.location_scale(x)
        return (out + 0.5 * jnp.sum(sol * sol) + self.n * jnp.sum(jnp.log(jnp.diag(Lc)))
                + jnp.sum(jnp.log(jnp.abs(scale))))  # fmt: skip

    def log_prior(self, x):
        from .priors import factor_log_density

        lp = sum(p.log_density(x[i]) for i, p in self._at) if self._at else 0.0
        lp = lp + factor_log_density(self._factors, x)
        if self._blocks:
            R = self._R(x)
            for b in self._blocks:
                lp = lp + lkj_log_density(R[jnp.ix_(jnp.asarray(b), jnp.asarray(b))])
        return lp

    def m2ll(self, x, Z):
        c = self.cond
        return sum(jnp.sum(t) for t in c._terms(x, c._run(c._model_params(x, Z))).values())

    def potential(self, flat):
        u, W = self.split(flat)
        x = to_x(u, self.sc)
        Z = self.scores(x, W)
        out = (0.5 * self.m2ll(x, self.zx(Z, flat)) + self.score_density(x, W, Z)
               - self.log_prior(x) - _log_jacobian(u, self.sc))  # fmt: skip
        if self.r:  # the groups' scores, standard normal
            out = out + 0.5 * jnp.sum(flat[self.p + self.n * self.q :] ** 2)
        return out

    def flat(self, x, Z):
        """The flat vector at the quantities x and the units' scores Z."""
        u = np.asarray(to_u(np.asarray(x), self.sc))
        if not self.q:
            return u
        xj = jnp.asarray(x, dtype=jnp.float64)
        R = np.asarray(self._R(xj))
        Z = np.asarray(Z, float)
        G = np.zeros(self.ng)
        if self.r:  # each unit's groups' scores, after its own
            G[np.asarray(self._gidx)] = Z[:, self.q :]
            Z = Z[:, : self.q]
        W = np.zeros_like(Z)
        N = np.asarray(self._N, int)
        if N.size:
            L = np.linalg.cholesky(R[np.ix_(N, N)])
            W[:, N] = np.linalg.solve(L, Z[:, N].T).T
        if self.centred:
            loc, scale = (np.asarray(a) for a in self.location_scale(xj))
            W[:, self.centred] = loc + scale * Z[:, self.centred]
        return np.concatenate([u, W.ravel(), G])


def _curvature(grad, flat0):
    """The Hessian of the potential by central differences of its gradient (batched)."""
    d = flat0.size
    h = FD_HESS
    pts = np.concatenate([flat0 + h * np.eye(d), flat0 - h * np.eye(d)])
    G = []
    for k in range(0, len(pts), 64):
        G.append(np.asarray(jax.vmap(grad)(jnp.asarray(pts[k : k + 64]))))
    G = np.concatenate(G)
    H = (G[:d] - G[d:]) / (2 * h)
    return 0.5 * (H + H.T)


def _mass(H) -> tuple[np.ndarray, str | None]:
    """The inverse mass matrix from the curvature: its inverse, with directions of no or
    negative curvature given the largest spread found (and a note)."""
    w, V = np.linalg.eigh(H)
    good = w > 0
    note = None
    if not good.all() or not np.isfinite(w).all():
        note = (
            f"the curvature at the fast fit is not positive in {int((~good).sum())} "
            "direction(s): there the sampler starts with the widest spread found"
        )
    floor = np.max(w[good]) * 1e-10 if good.any() else 1.0
    widest = np.min(w[good]) if good.any() else 1.0
    w = np.where(good & np.isfinite(w), np.maximum(w, floor), widest)
    return (V / w) @ V.T, note


def fit_nuts(problem, *, progress=None) -> PosteriorResult:
    from numpyro.infer.hmc import hmc

    from .laplace import fit_laplace
    from .likelihood import Objective
    from .optimize import fit_optimize

    opts = problem._options
    mo = {**METHOD_DEFAULTS["nuts"], **problem._method.options}
    chains, warmup, samples = int(mo["chains"]), int(mo["warmup"]), int(mo["samples"])
    target = float(mo["target_accept"])
    seed = int(opts.get("seed", 0))
    progress = progress or opts.get("progress") or default_progress()
    t_start = time.perf_counter()
    say = (lambda text: None) if progress == "none" else (lambda text: print(text, flush=True))

    # ---- 1. the fast fit
    if problem._varying():
        from .nested import laplace_objective

        lap = laplace_objective(problem)
        say("nuts: the starting point, by laplace (FOCE-I) with the written priors")
        start = fit_laplace(problem, lap, progress="none", with_se=False)
        cond, Z0 = lap._cond, np.asarray(start.modes)
    else:
        lap = None
        cond = Objective(problem)
        say("nuts: the starting point, by optimize with the written priors")
        start = fit_optimize(problem, cond, progress="none", with_se=False)
        Z0 = None
    post = Posterior(problem, lap, cond)
    flat0 = post.flat(start.x, Z0)
    say(f"nuts: started at -2LL {start.m2ll:.4f} ({start.status}, {start.seconds:.0f} s)")

    # ---- 2. the shape of the posterior there
    U = jax.jit(post.potential)
    grad = jax.jit(jax.grad(post.potential))
    H = _curvature(grad, flat0)
    Minv, note = _mass(H)
    notes = [note] if note else []
    rng = np.random.default_rng(seed)
    Lm = np.linalg.cholesky(Minv + 1e-12 * np.eye(post.d))
    inits = flat0[None] + (Lm @ rng.normal(size=(post.d, chains))).T
    for c in range(chains):  # a start where the model does not run: drawn again, closer
        for k in range(20):
            if np.isfinite(float(U(jnp.asarray(inits[c])))):
                break
            inits[c] = flat0 + 0.5 ** (k + 1) * (Lm @ rng.normal(size=post.d))

    # ---- 3-4. warmup and draws, each chain in its own thread
    init_kernel, sample_kernel = hmc(potential_fn=post.potential, algo="NUTS")
    keys = jax.random.split(jax.random.PRNGKey(seed), chains)

    @jax.jit
    def chunk(s):
        def body(s, _):
            s = sample_kernel(s)
            return s, (s.z, s.diverging, s.num_steps, s.potential_energy, s.energy,
                       s.adapt_state.step_size)  # fmt: skip

        return jax.lax.scan(body, s, None, length=CHUNK)

    total = warmup + samples
    names = ("z", "div", "steps", "pe", "energy", "step")
    per = [{k: [] for k in names} for _ in range(chains)]  # each chain's chunks so far
    stop = threading.Event()
    lock = threading.Lock()

    def run(c):
        s = init_kernel(jnp.asarray(inits[c]), num_warmup=warmup, rng_key=keys[c],
                        dense_mass=True, inverse_mass_matrix=jnp.asarray(Minv),
                        adapt_mass_matrix=False, step_size=0.5, target_accept_prob=target,
                        max_tree_depth=MAX_TREE_DEPTH)  # fmt: skip
        n = 0
        while n < total and not (n and stop.is_set()):  # a stop keeps at least one chunk
            s, out = chunk(s)
            out = [np.asarray(v) for v in out]
            with lock:
                for k, v in zip(names, out, strict=True):
                    per[c][k].append(v)
            n += CHUNK

    def together():
        """The chunks every chain has finished, as (draws, chains, ...) pieces."""
        with lock:
            m = min(len(pc["z"]) for pc in per)
            return {k: [np.stack([pc[k][i] for pc in per], axis=1) for i in range(m)]
                    for k in names}  # fmt: skip

    shown = _NutsProgress(progress, post.names, chains, warmup, total, problem.name)
    timeout = seconds(opts.get("timeout"))
    workers = ThreadPoolExecutor(max_workers=chains)
    futures = [workers.submit(run, c) for c in range(chains)]
    status, stopped_by = watch(
        futures, stop, timeout, t_start,
        lambda last=False, status=None: shown.update(together(), post,
                                                     time.perf_counter() - t_start),
    )  # fmt: skip
    workers.shutdown()
    rec = together()
    # (draws, chains, ...) -> (chains, draws, ...); the last chunk may overshoot
    arr = {k: np.swapaxes(np.concatenate(v), 0, 1)[:, :total] for k, v in rec.items() if v}
    shown.update(rec, post, time.perf_counter() - t_start, last=True, status=status)
    result = _result(problem, post, start, arr, chains, warmup, samples, status, notes,
                     time.perf_counter() - t_start, Minv)  # fmt: skip
    result.stopped_by, result.target_accept = stopped_by, target
    return result


class _NutsProgress:
    """A line per few seconds (or the live plot: each chain's path, the warmup's end dotted),
    with the divergences after warmup."""

    def __init__(self, mode, names, chains, warmup, total, problem_name):
        self.mode, self.names, self.chains = mode, names, chains
        self.warmup, self.total = warmup, total
        self.printed = -1e9
        self.plot = None
        if mode == "plot":
            from .live import LivePlot

            self.plot = LivePlot(names, "nuts", problem_name, value="-2 log posterior",
                                 line="chain", xlabel="draw (warmup, then draws)",
                                 warmup=warmup)  # fmt: skip

    def update(self, rec, post, seconds, last=False, status=None):
        if self.mode == "none" or not rec["z"]:
            return
        z = np.concatenate(rec["z"])  # (draws so far, chains, d)
        done = min(len(z), self.total)
        div = np.concatenate(rec["div"])[:done]
        n_div = int(div[self.warmup :].sum())
        steps = np.concatenate(rec["steps"])[max(0, done - CHUNK) : done].mean()
        phase = "warmup" if done <= self.warmup else "draws"
        clock = f"{int(seconds // 60)}:{int(seconds % 60):02d}"
        at, of = ((min(done, self.warmup), self.warmup) if phase == "warmup"
                  else (done - self.warmup, self.total - self.warmup))  # fmt: skip
        head = (f"nuts  {self.chains} chains  {phase} {at}/{of}   divergences {n_div}   "
                f"steps/draw {steps:.0f}   {clock}")  # fmt: skip
        if self.plot is not None:
            pe = np.concatenate(rec["pe"])[:done]
            X = np.asarray(jax.vmap(jax.vmap(lambda f: to_x(f[: post.p], post.sc)))(
                jnp.asarray(z[:done])))  # fmt: skip
            rows = [(c + 1, i + 1, 2.0 * float(pe[i, c]), *X[i, c])
                    for c in range(self.chains) for i in range(done)]  # fmt: skip
            text = status or (f"{phase}, {n_div} divergences" if not last else "done")
            self.plot.update(rows, ["chain", "iteration", "-2 log posterior", *self.names],
                             text, seconds, last=last)  # fmt: skip
            if not last:
                return
        if last or seconds - self.printed >= 10:
            print(head + (f"   {status}" if status else ""), flush=True)
            self.printed = seconds


def _diagnostics(X, arr, warmup):
    from arviz_stats import bfmi, ess, rhat

    def _halves(a):  # one chain: R-hat of its two halves (arviz gives NaN for one chain)
        return a[:, : 2 * (a.shape[1] // 2)].reshape(2, -1)

    post = X[:, warmup:]  # (chains, draws, p)
    rows = []
    for i in range(X.shape[2]):
        a = post[:, :, i]
        ok = a.shape[1] >= 4
        rows.append(dict(
            rhat=float(rhat(a if a.shape[0] > 1 else _halves(a))) if ok else math.nan,
            ess_bulk=float(ess(a)) if ok else math.nan,
            ess_tail=float(ess(a, method="tail", prob=(0.05, 0.95))) if ok else math.nan,
        ))  # fmt: skip
    energy = arr["energy"][:, warmup:]
    per_chain = pd.DataFrame({
        "chain": np.arange(1, X.shape[0] + 1),
        "draws": [energy.shape[1]] * X.shape[0],
        "divergences": arr["div"][:, warmup:].sum(axis=1).astype(int),
        "BFMI": (np.asarray(bfmi(energy)) if energy.shape[1] > 2
                 else np.full(X.shape[0], math.nan)),
        "step size": arr["step"][:, -1],
        "max tree depth reached": (arr["steps"][:, warmup:] >= 2**MAX_TREE_DEPTH - 1).sum(axis=1),
        "mean steps per draw": arr["steps"][:, warmup:].mean(axis=1),
    })  # fmt: skip
    return rows, per_chain


def _result(problem, post, start, arr, chains, warmup, samples, status, notes, seconds, Minv):
    names = post.names
    z = arr["z"]  # (chains, all draws, d)
    n_all = z.shape[1]
    warm = min(warmup, n_all)
    X = np.asarray(jax.vmap(jax.vmap(lambda f: to_x(f[: post.p], post.sc)))(jnp.asarray(z)))
    kept = X[:, warm:]
    flat_kept = kept.reshape(-1, post.p)
    stats, per_chain = _diagnostics(X, arr, warm)
    med = np.median(flat_kept, axis=0) if len(flat_kept) else np.full(post.p, np.nan)
    modes, Zs = None, None
    if post.q and len(flat_kept):
        zk = z[:, warm:].reshape(-1, post.d)

        def scores(f):
            return post.zx(post.scores(to_x(f[: post.p], post.sc), post.split(f)[1]), f)

        Zs = np.asarray(jax.vmap(scores)(jnp.asarray(zk)))
        modes = np.median(Zs, axis=0)
        Zs = Zs.reshape(chains, kept.shape[1], post.n, post.qx)
    sample_stats = {  # per chain and draw, after warmup (ArviZ's names)
        "diverging": arr["div"][:, warm:].astype(bool),
        "energy": arr["energy"][:, warm:],
        "lp": -arr["pe"][:, warm:],
        "n_steps": arr["steps"][:, warm:],
        "step_size": arr["step"][:, warm:],
    }
    draws = pd.DataFrame(
        {
            "chain": np.repeat(np.arange(1, chains + 1), kept.shape[1]),
            "draw": np.tile(np.arange(1, kept.shape[1] + 1), chains),
            **{n: kept[:, :, i].ravel() for i, n in enumerate(names)},
            "divergent": arr["div"][:, warm:].ravel().astype(bool),
        }
    )
    trace = pd.DataFrame(
        [(c + 1, i + 1, 2.0 * float(arr["pe"][c, i]), *X[c, i])
         for c in range(chains) for i in range(n_all)],
        columns=["chain", "iteration", "-2 log posterior", *names],
    )  # fmt: skip
    if status is None:
        status = "sampled"
    m2ll = float("nan")
    if np.all(np.isfinite(med)):  # -2LL as the fast fit's (laplace: over the units' values)
        m2ll = float((post.lap or post.cond)(med))
    starts = pd.DataFrame({"start": [1], "-2LL": [start.m2ll], "steps": [0],
                           "status": [start.status]})  # fmt: skip
    return PosteriorResult(
        problem=problem, method="nuts", optimizer=f"NUTS (NumPyro), {chains} chains",
        names=names, x=med, x0=post.x0, m2ll=m2ll, status=status, starts=starts,
        trace=trace, scales=post.sc, redrawn=0, failed_runs=0,
        n_observations=post.cond.n_observations, seconds=seconds, near_bounds={},
        objective=post.lap if post.lap is not None else post.cond, modes=modes,
        draws=draws, stats=stats, per_chain=per_chain, chains=chains, warmup=warmup,
        samples=samples, kept=kept.shape[1], priors=post.priors, start=start, notes=notes,
        posterior=post, inverse_mass=Minv, flat_draws=np.asarray(z[:, warm:]),
        kept_draws=kept, unit_scores=Zs, sample_stats=sample_stats,
        shrinkage={},
    )  # fmt: skip


def _smooth(H):
    """A 2-D histogram smoothed by the kernel (1, 2, 1) / 4 along each axis, twice."""
    for _ in range(2):
        for axis in (0, 1):
            P = np.pad(H, [(1, 1) if a == axis else (0, 0) for a in (0, 1)])
            lo = P[:-2] if axis == 0 else P[:, :-2]
            mid = P[1:-1] if axis == 0 else P[:, 1:-1]
            hi = P[2:] if axis == 0 else P[:, 2:]
            H = (lo + 2 * mid + hi) / 4
    return H


def _mass_levels(H, masses):
    """The heights of a 2-D histogram above which it holds each of ``masses`` (ascending
    heights, as contour wants), or None when they do not separate."""
    h = np.sort(H.ravel())[::-1]
    c = np.cumsum(h)
    if not c[-1]:
        return None
    c = c / c[-1]
    levels = sorted({float(h[min(np.searchsorted(c, q), len(h) - 1)]) for q in masses})
    levels = [v for v in levels if v > 0]
    return levels if len(levels) == len(masses) else None


class PosteriorResult(Result):
    """A NUTS fit: ``result.table()`` (posterior median, mean, SD, 95 % interval, R-hat,
    effective sample sizes), ``result.draws`` (every draw after warmup), ``result.corr``
    (correlations over the draws), ``result.convergence()`` (per chain), ``result.plot_trace()``
    (each chain's path), ``result.plot_corner()`` (the posterior, each quantity and pair);
    ``individual()``, ``plot_gof()``, ``plot_individual()`` and ``tables()`` at the posterior
    medians; ``vpc()`` with each simulated study from a different draw. ``result.x`` and
    ``result.estimates`` are the posterior medians."""

    @property
    def corr(self) -> pd.DataFrame:
        """Correlations of the quantities over the posterior draws."""
        from .optimize import _corr_frame

        k = self.draws[list(self.names)].to_numpy()
        n = len(self.names)
        cov = np.cov(k, rowvar=False).reshape(n, n) if len(k) > 1 else np.full((n, n), np.nan)
        return _corr_frame(cov, self.names)

    def table(self) -> pd.DataFrame:
        k = self.draws[list(self.names)].to_numpy()
        lo, hi = (np.percentile(k, q, axis=0) if len(k) else np.full(len(self.names), np.nan)
                  for q in (2.5, 97.5))  # fmt: skip
        return pd.DataFrame(
            {
                "quantity": list(self.names),
                "median": self.x,
                "mean": k.mean(axis=0) if len(k) else np.nan,
                "SD": k.std(axis=0, ddof=1) if len(k) > 1 else np.nan,
                "CI 2.5 %": lo,
                "CI 97.5 %": hi,
                "R-hat": [s["rhat"] for s in self.stats],
                "ESS bulk": [s["ess_bulk"] for s in self.stats],
                "ESS tail": [s["ess_tail"] for s in self.stats],
                "prior": [self._prior_text(n) for n in self.names],
            }
        )

    def _prior_text(self, name: str) -> str:
        for p in self.priors:
            if p.name == name:
                return str(p)
        return "LKJ(2) (default)" if name.startswith("corr(") else ""

    def convergence(self) -> pd.DataFrame:
        """Per chain: draws after warmup, divergences, energy BFMI, the step size, how often
        a trajectory reached the maximum tree depth (10), and the mean steps per draw."""
        return self.per_chain.copy()

    def warnings(self) -> list[str]:
        """The convergence checks that fail."""
        out = []
        t = self.table()
        bad = t[t["R-hat"] > RHAT_MAX]
        if len(bad):
            out.append(f"R-hat above {RHAT_MAX} for {', '.join(bad.quantity)}: the chains do "
                       "not agree yet; run longer (more warmup and samples).")  # fmt: skip
        low = t[np.minimum(t["ESS bulk"], t["ESS tail"]) < ESS_MIN]
        if len(low):
            out.append(f"effective sample size below {ESS_MIN} for {', '.join(low.quantity)}: "
                       "the intervals are rough; run longer.")  # fmt: skip
        d = int(self.per_chain.divergences.sum())
        ta = getattr(self, "target_accept", METHOD_DEFAULTS["nuts"]["target_accept"])
        if d:
            out.append(f"{d} divergent transition(s) after warmup: the sampler missed part of "
                       "the posterior; the results may be biased. Raise target_accept (now "
                       f"{ta:g}; e.g. method nuts target_accept={0.95 if ta < 0.95 else 0.99:g}), "
                       "reparameterize, or give priors to quantities the data do not "
                       "determine.")  # fmt: skip
        b = self.per_chain.BFMI
        if (b < BFMI_MIN).any():
            out.append(f"energy BFMI below {BFMI_MIN} in chain(s) "
                       f"{', '.join(str(c) for c in self.per_chain.chain[b < BFMI_MIN])}: "
                       "the sampler explores the posterior's tails poorly.")  # fmt: skip
        hits = int(self.per_chain["max tree depth reached"].sum())
        if hits:
            out.append(f"{hits} draw(s) reached the maximum tree depth ({MAX_TREE_DEPTH}): "
                       "slow mixing.")  # fmt: skip
        return out

    def individual(self) -> pd.DataFrame:
        """Each unit's values at the posterior medians (of the quantities and of its
        scores)."""
        if self.modes is None:
            raise ValueError("individual values are for parameters that vary between units; "
                             "none does here.")  # fmt: skip
        return self.objective.individual(self.x, self.modes)

    def plot_trace(self):
        """Each chain's path per quantity (and -2 log posterior), warmup and draws, the
        warmup's end dotted. Returns the figure."""
        return self._draw_trace()

    def plot_corner(self, names=None, *, bins: int = 40, log: bool | None = None,
                    mark: dict | None = None):  # fmt: skip
        """The posterior as a corner plot: each quantity's draws as a histogram on the
        diagonal; below it, each pair's draws with the contours that hold 39 % and 86 % of
        them (1 and 2 SD of a normal in two dimensions), so skew, bounds and correlations
        show. The posterior medians are marked; ``mark``: other values to mark, e.g. another
        fit's ``result.estimates``. ``names``: the quantities (default: all). ``log``: axes on
        the log scale for the quantities estimated on it (default), or never (False). Returns
        the figure."""
        try:
            import matplotlib.pyplot as plt
            from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator
        except ImportError:  # pragma: no cover
            raise ImportError(
                "plots need matplotlib: pip install matplotlib (or tenqsp-fit[plot])."
            ) from None
        names = list(self.names) if names is None else list(names)
        unknown = [n for n in names if n not in self.names]
        if unknown:
            raise ValueError(f"plot_corner: no quantity {unknown[0]!r}; quantities: "
                             f"{', '.join(self.names)}.")  # fmt: skip
        k = self.draws[names].to_numpy(float)
        if len(k) < 2:
            raise ValueError("plot_corner: fewer than 2 draws.")
        scale = {n: s[0] for n, s in zip(self.names, self.scales, strict=True)}
        on_log = [log is not False and scale[n] == "log" and np.all(k[:, i] > 0)
                  for i, n in enumerate(names)]  # fmt: skip
        mark = mark or {}
        m = len(names)
        size = min(1.9 * m, 10.0)
        fig, axes = plt.subplots(m, m, figsize=(size, size), squeeze=False)
        fig.subplots_adjust(left=0.13, right=0.97, bottom=0.13, top=0.93, hspace=0.08,
                            wspace=0.08)  # fmt: skip

        def edges(i):
            v = k[:, i]
            lo, hi = np.percentile(v, [0.1, 99.9])
            if on_log[i]:
                return np.geomspace(lo, hi, bins + 1)
            return np.linspace(lo, hi, bins + 1)

        E = [edges(i) for i in range(m)]
        # pairs: coarser bins (about 25 draws per filled bin), smoothed, for clean contours
        pair_bins = int(np.clip(np.sqrt(len(k) / 4), 10, bins))
        E2 = [np.geomspace(e[0], e[-1], pair_bins + 1) if on_log[i] else
              np.linspace(e[0], e[-1], pair_bins + 1) for i, e in enumerate(E)]  # fmt: skip
        # three ticks per axis, plain numbers
        T = [np.geomspace(e[0], e[-1], 5)[1:-1] if on_log[i] else np.linspace(e[0], e[-1], 5)[1:-1]
             for i, e in enumerate(E)]  # fmt: skip

        def ticks(axis, i):
            axis.set_major_locator(FixedLocator(T[i]))
            axis.set_minor_locator(NullLocator())
            axis.set_major_formatter(FormatStrFormatter("%.3g"))

        med = {n: float(np.median(k[:, i])) for i, n in enumerate(names)}
        for r in range(m):
            for c in range(m):
                ax = axes[r, c]
                if c > r:
                    ax.set_visible(False)
                    continue
                if r == c:
                    ax.hist(k[:, c], bins=E[c], color="#4c72b0", alpha=0.8)
                    ax.axvline(med[names[c]], color="black", lw=1)
                    if names[c] in mark:
                        ax.axvline(mark[names[c]], color="#c44e52", lw=1, ls="--")
                    ax.set_yticks([])
                else:
                    x, y = k[:, c], k[:, r]
                    ax.plot(x, y, ".", ms=1, color="#4c72b0", alpha=0.15, rasterized=True)
                    H, xe, ye = np.histogram2d(x, y, bins=[E2[c], E2[r]])
                    H = _smooth(H)
                    levels = _mass_levels(H, (0.865, 0.393))
                    if levels is not None:
                        xc = np.sqrt(xe[:-1] * xe[1:]) if on_log[c] else 0.5 * (xe[:-1] + xe[1:])
                        yc = np.sqrt(ye[:-1] * ye[1:]) if on_log[r] else 0.5 * (ye[:-1] + ye[1:])
                        ax.contour(xc, yc, H.T, levels=levels, colors="black", linewidths=0.8)
                    ax.plot(med[names[c]], med[names[r]], "o", color="black", ms=3)
                    if names[c] in mark and names[r] in mark:
                        ax.plot(mark[names[c]], mark[names[r]], "x", color="#c44e52", ms=6)
                    if on_log[r]:
                        ax.set_yscale("log")
                    ax.set_ylim(E[r][0], E[r][-1])
                    ticks(ax.yaxis, r)
                if on_log[c]:
                    ax.set_xscale("log")
                ax.set_xlim(E[c][0], E[c][-1])
                ticks(ax.xaxis, c)
                ax.tick_params(labelsize=7)
                if r == m - 1:
                    ax.set_xlabel(names[c], fontsize=8)
                    ax.tick_params(axis="x", labelrotation=45)
                else:
                    ax.tick_params(axis="x", labelbottom=False)
                if c == 0 and r > 0:
                    ax.set_ylabel(names[r], fontsize=8)
                else:
                    ax.tick_params(axis="y", labelleft=False)
        fig.suptitle(f"{self.problem.name}: posterior ({len(k)} draws)", fontsize=9)
        return fig

    def plot_waterfall(self, ax=None):
        raise ValueError("the waterfall is for multi-start fits; NUTS has chains: "
                         "result.plot_trace().")  # fmt: skip

    def to_arviz(self):
        """The posterior as ArviZ data (a DataTree): ``posterior`` (every quantity, and with
        parameters that vary between units each unit's normal score ``z(name)``),
        ``sample_stats`` (diverging, energy, lp, n_steps, step_size) and ``observed_data`` (the
        measured values per link; censored ones left out), by chain and draw after warmup."""
        import arviz as az

        posterior = {n: self.kept_draws[:, :, i] for i, n in enumerate(self.names)}
        coords, dims = {}, {}
        if self.unit_scores is not None:
            coords["unit"] = list(self.objective.units)
            for k, (name, _) in enumerate(self.objective.varying):
                posterior[f"z({name})"] = self.unit_scores[:, :, :, k]
                dims[f"z({name})"] = ["unit"]
        observed = {}
        cond = getattr(self.objective, "_cond", self.objective)
        for lk in cond._links:
            observed[lk["lhs"]] = np.asarray(lk["dv"])[np.asarray(lk["obs"])]
        return az.from_dict({"posterior": posterior, "sample_stats": self.sample_stats,
                             "observed_data": observed}, coords=coords, dims=dims,
                            name=self.problem.name)  # fmt: skip

    def _draw_trace(self, fig=None):
        from .live import draw_trace

        return draw_trace(self.trace, self.names, value="-2 log posterior", line="chain",
                          xlabel="draw (warmup, then draws)", warmup=self.warmup, fig=fig,
                          title=f"{self.problem.name}: nuts, {self.status}")  # fmt: skip

    def prior_sensitivity(self, *, summaries=None, draws: int = 1000, seed: int = 0,
                          covariates=None):  # fmt: skip
        """How much each quantity (and, with ``summaries``, each named prediction) depends on
        the priors and on the likelihood, by power scaling of the posterior draws (no refit):
        see ``tenqsp_fit.sensitivity``. Kept for the passport."""
        from .sensitivity import prior_sensitivity

        out = prior_sensitivity(self, summaries=summaries, draws=draws, seed=seed,
                                covariates=covariates)  # fmt: skip
        self._sensitivity = out
        return out

    def profile(self, name, **kw):
        raise ValueError("profile is for likelihood fits (optimize, laplace); NUTS gives each "
                         "quantity's posterior: result.table() has its 95 % interval, "
                         "result.draws every draw.")  # fmt: skip

    def __repr__(self) -> str:
        d = int(self.per_chain.divergences.sum())
        t = self.table()
        rh, es = np.nanmax(t["R-hat"]) if len(t) else np.nan, np.nanmin(
            np.minimum(t["ESS bulk"], t["ESS tail"])) if len(t) else np.nan  # fmt: skip
        units = f", {self.objective.n} units" if self.modes is not None else ""
        lines = [
            f"{self.problem.name}: method nuts, {self.status}; {self.chains} chains x "
            f"{self.kept} draws (after {self.warmup} warmup), {d} divergences, R-hat <= "
            f"{rh:.3f}, ESS >= {es:.0f}; {self.seconds:.0f} s",
            f"started from {self.start.method}: -2LL {self.start.m2ll:.4f} "
            f"({self.n_observations} measurements{units}); -2LL at the posterior medians "
            f"{self.m2ll:.4f}",
            "",
            f"{'quantity':<22}{'median':>11}{'SD':>10}   {'95 % interval':<22}{'R-hat':>7}"
            f"{'ESS':>7}  prior",
        ]
        for r in t.itertuples(index=False):
            ci = f"({r[4]:.4g}, {r[5]:.4g})"
            ess_ = min(r[7], r[8])
            lines.append(f"{r[0]:<21} {r[1]:>10.5g} {r[3]:>9.3g}   {ci:<21} {r[6]:>6.3f}"
                         f" {ess_:>6.0f}  {r[9]}")  # fmt: skip
        lines += [f"note: {n}" for n in self.notes]
        if getattr(self, "_doctor", None) is not None:  # the doctor reports the warnings
            return "\n".join(lines + self._doctor_lines())
        warns = self.warnings()
        if warns:
            lines += ["", *(f"warning: {w}" for w in warns)]
        return "\n".join(lines)
