# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""``method smc``: the posterior by sequential Monte Carlo along a tempered path, for a
posterior with more than one mode — and for the evidence, which no other method here returns.

**What is sampled.** The same density ``nuts`` samples and ``vi`` approximates: the potential of
:class:`~tenqsp_fit.nuts.Posterior`. A problem fitted with any of the three describes the same
posterior; only the algorithm differs.

**The path.** A cloud of ``particles`` starts at a reference density and is carried to the
posterior through a ladder of temperatures, each chosen so that half the particles still carry
weight. At every rung the particles are resampled and then moved by ``steps`` HMC moves, whose
mass matrix and step size are taken from the cloud itself.

The reference (:class:`Reference`) is each quantity's own prior and a standard normal for every
unit and group score. It is the prior exactly when nothing ties the quantities together; where
something does — a correlation block, a prior factor, or a parameter sampled centred — that
part cannot be drawn from directly, so it rides in the tempered term instead of the reference.
The path is then from *independent priors* to the posterior rather than from the joint prior,
which changes none of the answers and is said plainly in ``result.notes``.

**What it gives that the others do not.**

Every rung is chosen so that the effective sample size is half the particles, so the ESS is
not reported: it is the same by construction at every rung. What varies, and is reported, is
how many *distinct* particles survive the resampling (``ancestors``) — the number that says
whether the cloud is still a cloud.

- **The modes.** The particles are clustered (``result.clusters``), so a posterior with two
  modes is reported as two, with the weight of each. One normal shape (``vi``) cannot hold
  that, and NUTS chains can sit in one mode without saying so.
- **The evidence.** The tempering ladder gives ``result.log_evidence``, for comparing two
  models fitted to the same data. It is run ``replicates`` times independently, and the spread
  between replicates (``result.log_evidence_se``) is the honest error bar on it.

**The cost.** ``particles`` x ``steps`` x temperatures model runs, and the number of
temperatures is not known in advance. For a QSP model that is hours. ``options timeout=`` and
Ctrl-C stop it and keep what the finished rungs hold, marked ``stopped``.
"""

from __future__ import annotations

import math
import time

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from .live import default_progress
from .nuts import Posterior, PosteriorResult
from .optimize import to_u, to_x
from .problem import METHOD_DEFAULTS, seconds

__all__ = ["Reference", "SMCResult", "fit_smc"]

TARGET_ESS = 0.5  # the next temperature keeps this fraction of the particles carrying weight
BATCH = 64  # particles per batch in the model runs (peak memory, not speed)
INTEGRATION = 8  # leapfrog steps in one HMC move
ACCEPT = (0.4, 0.9)  # the acceptance the step size is searched for, before every rung
PROBE = 32  # particles the search tries a step size on (each try costs PROBE model runs)
TRIES = 12  # halvings or doublings the search makes before it gives up
STEP_LIMITS = (1e-8, 5.0)  # the step size is kept inside this
MOVED = 0.1  # a mean acceptance below this over the ladder is reported: the cloud sat still
POLISH_MAX = 12  # most settling passes at the posterior itself, after the ladder arrives
POLISH_TOL = 0.01  # a pass that changes the cloud's spread by less than this ends the settling
MAX_RUNGS = 200  # a ladder longer than this is reported rather than run for ever
REDRAW = 20  # tries to replace a starting particle where the model does not run
SPLIT = 5.0  # a jump this big between merge heights separates modes (see _clusters)
TOP = 10  # merge heights looked at for that jump: the last few, where modes join
CLUSTER_MIN = 0.02  # a cluster holding less weight than this is merged into the nearest
EVIDENCE_APART = 1.0  # replicates further apart than this in log evidence are a finding
WEIGHT_APART = 0.1  # modes' weights further apart than this between replicates are a finding
ESS_LOW = 0.25  # a final ESS below this fraction of the particles is a finding


class Reference:
    """The density the particles start from: each quantity's own prior (written or by
    default), and a standard normal for every unit and group score. Normalised, and drawn from
    exactly — which is what tempered SMC needs of a starting density, and what the joint prior
    cannot give when a correlation block, a prior factor or a centred parameter ties the
    quantities together. Everything the reference leaves out is in the tempered term, so the
    posterior at the end of the ladder is the full one either way."""

    def __init__(self, post: Posterior):
        from .priors import _range

        self.post = post
        by_index = dict(post._at)
        self.priors, self.flat_ranges, unbounded = [], {}, []
        for i, name in enumerate(post.names):
            if i in by_index:
                self.priors.append(by_index[i])
                continue
            # a quantity with no prior of its own: an entry of a correlation block, whose
            # prior is the LKJ density over the whole block. The reference gives it the
            # uniform density over the values it can take, and the LKJ density rides in the
            # tempered term with everything else that ties the quantities together.
            lo, hi = _range(post.sc[i])
            if not (np.isfinite(lo) and np.isfinite(hi)):
                unbounded.append(name)
            self.priors.append(None)
            self.flat_ranges[i] = (float(lo), float(hi))
        if unbounded:  # pragma: no cover (only correlations reach here, and they are bounded)
            raise ValueError(
                f"method smc starts from the priors, and {', '.join(unbounded)} has none and "
                "is unbounded, so there is nothing to start from. Write a prior, or use "
                "method nuts."
            )
        self.n_scores = post.n * post.q + post.ng
        self._const = -0.5 * self.n_scores * math.log(2 * math.pi) - sum(
            math.log(hi - lo) for lo, hi in self.flat_ranges.values()
        )

    def draw(self, rng, n: int) -> np.ndarray:
        """``n`` draws, as the flat vector ``[u, E.ravel(), G]``."""
        post = self.post
        cols = []
        for i, pr in enumerate(self.priors):
            if pr is None:
                lo, hi = self.flat_ranges[i]
                cols.append(rng.uniform(lo, hi, n))
            else:
                cols.append(pr.draw(rng, n))
        U = np.stack([to_u(x, post.sc) for x in np.column_stack(cols)])
        W = rng.normal(size=(n, self.n_scores))
        return np.concatenate([U, W], axis=1)

    def log_density(self, flat):
        """The log density of the reference at ``flat``, in the flat vector's own coordinates
        (so the Jacobian of the estimation scales is in it). JAX, one point."""
        from .nuts import _log_jacobian

        post = self.post
        u = flat[: post.p]
        x = to_x(u, post.sc)
        lp = sum(p.log_density(x[i]) for i, p in enumerate(self.priors) if p is not None)
        w = flat[post.p :]
        return lp + _log_jacobian(u, post.sc) - 0.5 * jnp.sum(w * w) + self._const


def fit_smc(problem, *, progress=None) -> SMCResult:
    import blackjax
    from blackjax.smc import resampling

    from .laplace import fit_laplace
    from .likelihood import Objective
    from .optimize import fit_optimize

    opts = problem._options
    mo = {**METHOD_DEFAULTS["smc"], **problem._method.options}
    n_particles, n_reps, n_moves = int(mo["particles"]), int(mo["replicates"]), int(mo["steps"])
    seed = int(opts.get("seed", 0))
    progress = progress or opts.get("progress") or default_progress()
    timeout = seconds(opts.get("timeout"))
    t_start = time.perf_counter()
    say = (lambda text: None) if progress == "none" else (lambda text: print(text, flush=True))

    # ---- the fast fit: not a starting point (the particles start at the reference), but the
    # -2LL to compare against, as every other method prints
    if problem._varying():
        from .nested import laplace_objective

        lap = laplace_objective(problem)
        say("smc: the comparison fit, by laplace (FOCE-I) with the written priors")
        start = fit_laplace(problem, lap, progress="none", with_se=False)
        cond = lap._cond
    else:
        lap = None
        cond = Objective(problem)
        say("smc: the comparison fit, by optimize with the written priors")
        start = fit_optimize(problem, cond, progress="none", with_se=False)
    post = Posterior(problem, lap, cond)
    ref = Reference(post)
    say(f"smc: compared with -2LL {start.m2ll:.4f} ({start.status}, {start.seconds:.0f} s)")

    notes = []
    if post.centred:
        notes.append(
            "centred parameters are sampled from a standard-normal reference, which is a poor "
            "start for them: method smc is at its best non-centred (the default)."
        )
    if post._blocks or post._factors:
        what = []
        if post._blocks:
            what.append("a correlation block")
        if post._factors:
            what.append("a prior factor")
        notes.append(
            f"the path starts from the quantities' own priors, not the joint prior: "
            f"{' and '.join(what)} cannot be drawn from directly, so it is tempered with the "
            "likelihood. The posterior at the end is the full one."
        )

    U = jax.jit(post.potential)
    log_ref = jax.jit(ref.log_density)
    logprior_fn = ref.log_density
    loglik_fn = lambda flat: -post.potential(flat) - ref.log_density(flat)  # noqa: E731
    hmc_kernel, hmc_init = blackjax.hmc.build_kernel(), blackjax.hmc.init
    probe = _probe(hmc_kernel, hmc_init, logprior_fn, loglik_fn)
    mover = _mover(hmc_kernel, hmc_init, logprior_fn, loglik_fn, n_moves)

    shown = _SmcProgress(progress, post.names, n_reps, problem.name)
    rng = np.random.default_rng(seed)
    ladders, clouds, evidence, status, stopped_by = [], [], [], None, None
    for r in range(n_reps):
        points = _start_cloud(ref, U, rng, n_particles)
        key = jax.random.PRNGKey(seed + 1000 * (r + 1))
        state, logZ, rows = None, 0.0, []
        step_size = 0.5 * post.d**-0.25
        try:
            for rung in range(MAX_RUNGS):
                imm = jnp.var(jnp.asarray(points), axis=0) + 1e-12
                # the step size is searched for, not carried over with a nudge: in a cloud
                # that spans two modes the mass matrix is the spread *between* them, which
                # is far wider than either, so a step tuned at one rung can be hopeless at
                # the next and a controller that only nudges never catches up — it leaves
                # the particles resampled but unmoved, at acceptance 0
                key, k = jax.random.split(key)
                lam_now = 0.0 if state is None else float(state.tempering_param)
                step_size = _tune_step(probe, lam_now, points, imm, step_size, k)
                algo = blackjax.adaptive_tempered_smc(
                    logprior_fn, loglik_fn, hmc_kernel, hmc_init,
                    mcmc_parameters={
                        "step_size": jnp.array([step_size]),
                        "inverse_mass_matrix": imm[None],
                        "num_integration_steps": jnp.array([INTEGRATION]),
                    },
                    resampling_fn=resampling.systematic, target_ess=TARGET_ESS,
                    num_mcmc_steps=n_moves, batch_size=BATCH,
                )  # fmt: skip
                if state is None:
                    state = algo.init(jnp.asarray(points))
                key, k = jax.random.split(key)
                state, info = algo.step(k, state)
                points = np.asarray(state.particles)
                lam = float(state.tempering_param)
                logZ += float(info.log_likelihood_increment)
                acc = float(jnp.mean(info.update_info.acceptance_rate))
                ancestors = int(len(np.unique(np.asarray(info.ancestors))))
                rows.append({"replicate": r + 1, "rung": rung + 1, "lambda": lam,
                             "ancestors": ancestors, "acceptance": acc,
                             "step size": step_size, "log evidence": logZ})  # fmt: skip
                shown.update(r, rows, points, post, time.perf_counter() - t_start)
                if lam >= 1.0:
                    # the ladder has arrived, but blackjax moved these particles at the
                    # temperature before it (see _mover): settle them at the posterior
                    points, step_size, key = _settle(
                        mover, probe, points, step_size, key, rows,
                        {"replicate": r + 1, "rung": rung + 1, "lambda": 1.0,
                         "ancestors": ancestors, "log evidence": logZ},
                    )  # fmt: skip
                    shown.update(r, rows, points, post, time.perf_counter() - t_start)
                    break
                if timeout is not None and time.perf_counter() - t_start > timeout:
                    status, stopped_by = "stopped", "the time limit"
                    break
            else:
                notes.append(
                    f"replicate {r + 1} did not reach the posterior in {MAX_RUNGS} rungs: its "
                    f"particles are at temperature {lam:.3g}, so it is left out."
                )
                continue
        except KeyboardInterrupt:
            status, stopped_by = "stopped", "Ctrl-C"
        if rows:
            ladders.append(pd.DataFrame(rows))
            if rows[-1]["lambda"] >= 1.0:
                clouds.append(points)
                evidence.append(logZ)
            elif status == "stopped":
                # stopped part way: the particles are at temperature lambda, between the
                # reference and the posterior. They are kept, because they are what the run
                # has, and the note says what they are; the evidence is not, because a
                # ladder that did not reach the posterior does not estimate it.
                clouds.append(points)
                notes.append(
                    f"stopped at temperature {rows[-1]['lambda']:.3g}, not 1: these particles "
                    "are part way from the priors to the posterior, so they are wider than "
                    "the posterior and the evidence is not reported."
                )
        if status == "stopped":
            break
    if not clouds:
        raise KeyboardInterrupt(
            "smc: stopped before a replicate reached the posterior."
            if status == "stopped"
            else f"smc: no replicate reached the posterior in {MAX_RUNGS} rungs."
        )

    z = np.concatenate(clouds)
    ladder = pd.concat(ladders, ignore_index=True) if ladders else pd.DataFrame()
    logz = float(np.mean(evidence)) if evidence else math.nan
    logz_se = (float(np.std(evidence, ddof=1) / math.sqrt(len(evidence)))
               if len(evidence) > 1 else math.nan)  # fmt: skip
    rep_of = np.concatenate([np.full(len(c), k) for k, c in enumerate(clouds)])
    clusters = _clusters(z[:, : post.p], post, rep_of)
    say(f"smc: {len(clouds)} replicate(s) x {n_particles} particles, log evidence "
        f"{logz:.3f}, {len(clusters)} mode(s)")  # fmt: skip
    result = _result(problem, post, start, z, ladder, clusters, logz, logz_se, evidence,
                     status or "sampled", notes, time.perf_counter() - t_start,
                     n_particles, n_moves, log_ref)  # fmt: skip
    result.stopped_by = stopped_by
    shown.last(result)
    return result


def _probe(kernel, init_fn, logprior_fn, loglik_fn):
    """The mean acceptance of one HMC move on a sample of the cloud, compiled once: the
    temperature, the mass matrix and the step size are arguments, not constants, so trying
    ten step sizes costs ten runs and not ten compilations of the model's gradient."""

    @jax.jit
    def run(sub, keys, lam, imm, size):
        def logdensity(flat):
            return logprior_fn(flat) + lam * loglik_fn(flat)

        states = jax.vmap(lambda z: init_fn(z, logdensity))(sub)
        _, info = jax.vmap(lambda kk, st: kernel(kk, st, logdensity, size, imm, INTEGRATION))(
            keys, states
        )
        return info.acceptance_rate

    return run


def _mover(kernel, init_fn, logprior_fn, loglik_fn, n_moves):
    """Runs ``n_moves`` HMC moves on every particle at one temperature, compiled once.

    This is what settles the cloud at the posterior once the ladder reaches it, and it is
    needed because of how blackjax tempers. Its tempered step reweights the particles to the
    *new* temperature and then moves them with

        tempered_loglikelihood = state.tempering_param * loglikelihood_fn(position)

    - ``state.tempering_param``, the temperature the step began at. So the particles that
    come back from the last rung are weighted for the posterior but distributed at the
    temperature before it, which is wider. On a line fit whose posterior SD is 0.1225 the
    last rung arrived from lambda = 0.618 and the cloud came back at 0.1558 = 0.1225 /
    sqrt(0.618): the exact tempered width, every time. More moves per rung cannot mend it,
    because they equilibrate to that same wider target (10, 30 and 100 all gave ~1.3x in
    ADR 0010); the moves have to happen at lambda = 1 after the ladder has arrived."""

    @jax.jit
    def run(points, keys, lam, imm, size):
        def logdensity(flat):
            return logprior_fn(flat) + lam * loglik_fn(flat)

        def per_particle(z, kk):
            state = init_fn(z, logdensity)

            def one(st, k):
                st, info = kernel(k, st, logdensity, size, imm, INTEGRATION)
                return st, info.acceptance_rate

            last, accepted = jax.lax.scan(one, state, jax.random.split(kk, n_moves))
            return last.position, jnp.mean(accepted)

        return jax.vmap(per_particle)(points, keys)

    return run


def _spread(points) -> float:
    """One number for how wide the cloud is: the mean log spread over the coordinates. What
    the settling passes watch, because it is what was wrong -- the centre was already right."""
    sd = np.std(np.asarray(points, float), axis=0, ddof=1)
    return float(np.mean(np.log(np.maximum(sd, 1e-300))))


def _settle(mover, probe, points, step, key, rows, row):
    """Move the particles at the posterior itself until their spread stops changing.

    Each pass is ``steps`` HMC moves with a freshly searched step size, and the passes stop
    as soon as one changes the spread by less than POLISH_TOL -- normally two or three. The
    cost is a few rungs' worth of model runs, against an interval that is otherwise reported
    too wide by a third."""
    before = _spread(points)
    for extra in range(POLISH_MAX):
        imm = jnp.var(jnp.asarray(points), axis=0) + 1e-12
        key, k = jax.random.split(key)
        step = _tune_step(probe, 1.0, points, imm, step, k)
        key, k = jax.random.split(key)
        moved, accepted = mover(
            jnp.asarray(points), jax.random.split(k, len(points)), jnp.asarray(1.0), imm,
            jnp.asarray(float(step)),
        )  # fmt: skip
        points = np.asarray(moved)
        after = _spread(points)
        rows.append({**row, "rung": row["rung"] + extra + 1, "settling": extra + 1,
                     "acceptance": float(jnp.mean(accepted)), "step size": step,
                     "spread change": after - before})  # fmt: skip
        done = abs(after - before) < POLISH_TOL
        before = after
        if done:
            break
    return points, step, key


def _tune_step(probe, lam, points, imm, step, key):
    """A step size the particles actually accept, found before each rung by trying one HMC
    move on PROBE of them: halved while too few are accepted, doubled while nearly all are.
    A try costs PROBE model runs, against particles x steps for the rung itself.

    Tuning by measurement rather than by a rule matters most where SMC is worth using. The
    inverse mass matrix is the whole cloud's variance; with two modes in the cloud that is
    the distance between them, while the move that has to be accepted is within one mode.
    The two can differ by a factor of fifty, and no fixed starting step covers both: the
    particles are then resampled but never moved, which loses whole modes without ever
    failing (measured in ADR 0010)."""
    # spread across the cloud, not its first rows: systematic resampling leaves the
    # particles grouped by ancestor, so the first PROBE of them can all be from one region
    stride = max(1, len(points) // PROBE)
    sub = jnp.asarray(points[::stride][:PROBE])
    keys = jax.random.split(key, len(sub))
    lam_j, imm_j = jnp.asarray(float(lam)), jnp.asarray(imm)

    def acceptance(size):
        a = np.asarray(probe(sub, keys, lam_j, imm_j, jnp.asarray(float(size))), float)
        return float(np.mean(a[np.isfinite(a)])) if np.isfinite(a).any() else 0.0

    lo, hi = ACCEPT
    acc = acceptance(step)
    if acc < lo:
        for _ in range(TRIES):
            step = max(step / 2, STEP_LIMITS[0])
            if acceptance(step) >= lo or step <= STEP_LIMITS[0]:
                break
    elif acc > hi:
        for _ in range(TRIES):
            bigger = min(step * 2, STEP_LIMITS[1])
            got = acceptance(bigger)
            if got < lo:  # too far: keep the last step that was accepted enough
                break
            step = bigger
            if got <= hi or bigger >= STEP_LIMITS[1]:  # inside the window, or at the limit
                break
    return float(np.clip(step, *STEP_LIMITS))


def _start_cloud(ref, U, rng, n) -> np.ndarray:
    """``n`` draws from the reference, those the model cannot run at drawn again."""
    pts = ref.draw(rng, n)
    for _ in range(REDRAW):
        bad = ~np.isfinite(_batched(U, pts))
        if not bad.any():
            return pts
        pts[bad] = ref.draw(rng, int(bad.sum()))
    bad = ~np.isfinite(_batched(U, pts))
    if bad.all():
        raise ValueError(
            "method smc: the model does not run at any draw from the priors. The priors are "
            "too wide for it, or the model fails over part of their range: narrow them, or "
            "use method nuts, which starts from the fast fit."
        )
    return pts[~bad]


def _batched(f, pts, size: int = BATCH):
    out = []
    for k in range(0, len(pts), size):
        out.append(np.asarray(jax.vmap(f)(jnp.asarray(pts[k : k + size]))))
    return np.concatenate(out)


def _clusters(Uq, post, rep_of) -> pd.DataFrame:
    """The modes the particles found: single-linkage clusters in the whitened space of the
    quantities, cut at a jump in the merge heights (``_split``). Returns each mode's weight,
    its centre per quantity, and **how much that weight differs between the replicates** —
    the one number that says whether the modes were really found or whether each replicate
    simply fell into one of them and stayed there."""
    n, p = Uq.shape
    C = np.cov(Uq, rowvar=False) if p > 1 else np.array([[np.var(Uq)]])
    C = np.atleast_2d(C) + 1e-12 * np.eye(p)
    try:
        L = np.linalg.cholesky(C)
        Y = np.linalg.solve(L, (Uq - Uq.mean(0)).T).T
    except np.linalg.LinAlgError:  # pragma: no cover (a flat direction in the particles)
        Y = Uq - Uq.mean(0)
    labels = _split(Y)
    rows = []
    X = np.asarray(jax.vmap(lambda u: to_x(u, post.sc))(jnp.asarray(Uq)))
    reps = np.unique(rep_of)
    for c in np.unique(labels):
        m = labels == c
        centre = {name: float(np.median(X[m, i])) for i, name in enumerate(post.names)}
        per_rep = [float(np.mean(m[rep_of == k])) for k in reps]
        rows.append({"mode": 0, "weight": float(m.mean()), "particles": int(m.sum()),
                     "spread between replicates": (float(np.ptp(per_rep)) if len(reps) > 1
                                                   else math.nan), **centre})  # fmt: skip
    rows.sort(key=lambda r: -r["weight"])
    for k, r in enumerate(rows):
        r["mode"] = k + 1
    return pd.DataFrame(rows)


def _split(Y) -> np.ndarray:
    """Single linkage, cut at a **jump** in the merge heights rather than at a distance.

    One cloud joins up smoothly: its last merges are all about the same size, and the largest
    ratio between consecutive heights is small. Two separated clouds join at the end by a
    height far above the rest, and that ratio is large. So the cut is where the heights jump
    by SPLIT or more, and where they do not, everything is one mode. A threshold in distance
    cannot do this: the typical spacing between particles falls as the cloud grows, so any
    fixed multiple of it splits a single mode into as many pieces as there are particles."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist

    n = len(Y)
    if n < 8:  # pragma: no cover (a handful of particles: nothing to cluster)
        return np.ones(n, int)
    Z = linkage(pdist(Y), method="single")
    h = Z[:, 2]
    top = h[-min(TOP, len(h)) :]
    cut, best = None, SPLIT
    for i in range(len(top) - 1):
        if top[i] <= 0:
            continue
        ratio = top[i + 1] / top[i]
        if ratio >= best:
            cut, best = math.sqrt(top[i] * top[i + 1]), ratio
    if cut is None:
        return np.ones(n, int)
    return _merge_small(fcluster(Z, t=cut, criterion="distance"), Y)


def _merge_small(labels, Y):
    """Clusters holding less than CLUSTER_MIN of the particles go to the nearest cluster that
    does not, by the distance between their centres."""
    labels = np.asarray(labels).copy()
    while True:
        ids, counts = np.unique(labels, return_counts=True)
        w = counts / counts.sum()
        if len(ids) < 2 or w.min() >= CLUSTER_MIN:
            return labels
        small = ids[int(np.argmin(w))]
        keep = [i for i in ids if i != small]
        centres = {i: Y[labels == i].mean(0) for i in ids}
        near = min(keep, key=lambda i: float(np.linalg.norm(centres[i] - centres[small])))
        labels[labels == small] = near


def _result(problem, post, start, z, ladder, clusters, logz, logz_se, evidence, status, notes,
            secs, n_particles, n_moves, log_ref):  # fmt: skip
    names = post.names
    X = np.asarray(jax.vmap(lambda f: to_x(f[: post.p], post.sc))(jnp.asarray(z)))
    med = np.median(X, axis=0)
    modes, Zs = None, None
    if post.q:

        def scores(f):
            return post.zx(post.scores(to_x(f[: post.p], post.sc), post.split(f)[1]), f)

        Zs = np.asarray(jax.vmap(scores)(jnp.asarray(z)))
        modes = np.median(Zs, axis=0)
        Zs = Zs[None]
    draws = pd.DataFrame({
        "chain": np.ones(len(X), int),
        "draw": np.arange(1, len(X) + 1),
        **{n: X[:, i] for i, n in enumerate(names)},
    })  # fmt: skip
    trace = ladder.rename(columns={"replicate": "chain"}) if len(ladder) else pd.DataFrame()
    m2ll = float("nan")
    if np.all(np.isfinite(med)):
        m2ll = float((post.lap or post.cond)(med))
    stats = [{"rhat": math.nan, "ess_bulk": math.nan, "ess_tail": math.nan} for _ in names]
    return SMCResult(
        problem=problem, method="smc",
        optimizer=f"adaptive tempered SMC (blackjax), {n_particles} particles, "
        f"{n_moves} HMC moves per rung",
        names=names, x=med, x0=post.x0, m2ll=m2ll, status=status, starts=pd.DataFrame(),
        trace=trace, scales=post.sc, redrawn=0, failed_runs=0,
        n_observations=post.cond.n_observations, seconds=secs, near_bounds={},
        objective=post.lap if post.lap is not None else post.cond, modes=modes, draws=draws,
        stats=stats, per_chain=ladder, chains=1, warmup=0, samples=len(X), kept=len(X),
        priors=post.priors, start=start, notes=notes, posterior=post, inverse_mass=None,
        flat_draws=z[None], kept_draws=X[None], unit_scores=Zs, sample_stats={}, shrinkage={},
        smc=ladder, clusters=clusters, log_evidence=logz, log_evidence_se=logz_se,
        evidence_per_replicate=list(map(float, evidence)), particles=n_particles,
    )  # fmt: skip


class _SmcProgress:
    """A line per few seconds (or the live plot): the temperature reached and the particles'
    medians."""

    def __init__(self, mode, names, reps, problem_name):
        self.mode, self.names, self.reps = mode, list(names), reps
        self.printed = -1e9
        self.rows = []
        self.plot = None
        if mode == "plot":
            from .live import LivePlot

            self.plot = LivePlot(names, "smc", problem_name, value="lambda",
                                 line="replicate", xlabel="rung")  # fmt: skip

    def update(self, r, rows, points, post, secs):
        if self.mode == "none":
            return
        last = rows[-1]
        if self.plot is not None:
            med = np.median(
                np.asarray(jax.vmap(lambda u: to_x(u, post.sc))(jnp.asarray(points[:, : post.p]))),
                axis=0,
            )
            self.rows.append((r + 1, last["rung"], last["lambda"], *med))
            text = f"replicate {r + 1}/{self.reps}, rung {last['rung']}"
            self.plot.update(self.rows, ["replicate", "iteration", "lambda", *self.names],
                             text, secs)  # fmt: skip
            return
        if secs - self.printed >= 10:
            clock = f"{int(secs // 60)}:{int(secs % 60):02d}"
            print(f"smc  replicate {r + 1}/{self.reps}  rung {last['rung']}  "
                  f"temperature {last['lambda']:.3g}  acceptance {last['acceptance']:.2f}  "
                  f"{clock}", flush=True)  # fmt: skip
            self.printed = secs

    def last(self, result):
        if self.plot is not None:
            self.plot.update(self.rows, ["replicate", "iteration", "lambda", *self.names],
                             f"done, log evidence {result.log_evidence:.3f}"
                             if not math.isnan(result.log_evidence) else "done",
                             result.seconds,
                             last=True)  # fmt: skip


class SMCResult(PosteriorResult):
    """A sequential Monte Carlo fit. ``result.table()`` (median, mean, SD, 95 % interval over
    the particles), ``result.draws``, ``result.clusters`` (the modes found and their weights),
    ``result.log_evidence`` and ``result.log_evidence_se`` (its spread between replicates),
    ``result.smc`` (the tempering ladder: one row per replicate and rung),
    ``result.convergence()``, ``result.plot_trace()`` (the temperature against the rung),
    ``result.plot_corner()``; ``individual()``, ``plot_gof()``, ``tables()``, ``predict`` and
    named predictions as after ``nuts``. ``result.x`` and ``result.estimates`` are the medians
    of the particles — which, with more than one mode, sit between them: read
    ``result.clusters`` first."""

    def table(self) -> pd.DataFrame:
        """The posterior per quantity: median, mean, SD and 95 % interval over the pooled
        particles, and the prior. No R-hat or effective sample size: particles are not a
        chain. What to read instead is the replicates' agreement, in ``convergence()``."""
        t = super().table()
        return t.drop(columns=["R-hat", "ESS bulk", "ESS tail"])

    def convergence(self) -> pd.DataFrame:
        """Each replicate: the rungs it took, the temperature it reached, the distinct
        ancestors its particles ended with, and its log evidence."""
        if not len(self.smc):  # pragma: no cover
            return pd.DataFrame()
        out = []
        for r, g in self.smc.groupby("replicate"):
            last = g.iloc[-1]
            out.append({"replicate": int(r), "rungs": int(last["rung"]),
                        "lambda": float(last["lambda"]),
                        "ancestors": int(last["ancestors"]),
                        "log evidence": float(last["log evidence"])})  # fmt: skip
        return pd.DataFrame(out)

    def warnings(self) -> list[str]:
        """The checks that fail: the replicates' agreement on the evidence, the particles that
        survive, and whether one replicate found modes another did not."""
        out = []
        ev = np.asarray(self.evidence_per_replicate, float)
        if not len(ev):
            return ["no replicate reached the posterior: there is no evidence to report, and "
                    "the particles are wider than the posterior."]  # fmt: skip
        if len(ev) > 1 and np.ptp(ev) > EVIDENCE_APART:
            out.append(
                f"the replicates' log evidence spans {np.ptp(ev):.2f} (more than "
                f"{EVIDENCE_APART:g}): they did not agree, so the evidence is not yet reliable. "
                "Run more particles (method smc particles=4000) or more moves per rung "
                "(steps=20)."
            )
        elif len(ev) < 2:
            out.append(
                "one replicate: the evidence has no error bar, and modes a single run missed "
                "would not be noticed (method smc replicates=3)."
            )
        c = self.convergence()
        if len(c):
            low = c[c["ancestors"] < ESS_LOW * self.particles]
            if len(low):
                out.append(
                    f"{len(low)} of {len(c)} replicates ended with fewer than "
                    f"{ESS_LOW:.0%} of the particles as distinct ancestors: the cloud "
                    "collapsed onto a few points, so the interval is narrower than the "
                    "posterior. More particles, or more moves per rung, fix it."
                )
        if len(self.smc):
            acc = float(np.mean(np.asarray(self.smc["acceptance"], float)))
            if acc < MOVED:
                out.append(
                    f"the HMC moves were accepted {acc:.1%} of the time on average: the "
                    "particles were resampled but barely moved, so the cloud holds fewer "
                    "distinct points than it appears to and the intervals are too narrow. "
                    "More moves per rung (method smc steps=20) is the first thing to try."
                )
        spread = self.clusters.get("spread between replicates")
        values = np.asarray([], float) if spread is None else spread.to_numpy(float)
        values = values[np.isfinite(values)]  # one replicate: there is nothing to compare
        if len(values) and values.max() > WEIGHT_APART:
            worst = float(values.max())
            out.append(
                f"the replicates disagree about how much weight the modes carry, by up to "
                f"{worst:.0%} (more than {WEIGHT_APART:.0%}): a cloud cannot move between "
                "modes that are far apart, so each replicate keeps whatever share of them it "
                "started with, and no weight here can be believed. More particles, and a "
                "finer ladder, are what change it."
            )
        if len(self.clusters) > 1:
            w = ", ".join(f"{r.weight:.0%}" for r in self.clusters.itertuples())
            out.append(
                f"the particles found {len(self.clusters)} modes, with weights {w}: the "
                "posterior is not one hill, so a median or an interval over all of them "
                "describes none of them. Read result.clusters."
            )
        return out

    def plot_trace(self):
        """The temperature reached against the rung, one line per replicate, and the
        particles' medians along the way. Returns the figure."""
        return self._draw_trace()

    def _draw_trace(self, fig=None):
        from .live import draw_trace

        return draw_trace(self.trace, [], value="lambda", line="chain", xlabel="rung", fig=fig,
                          title=f"{self.problem.name}: smc, {self.status}")  # fmt: skip

    def to_arviz(self):
        """The posterior as ArviZ data (a DataTree), the particles as one chain."""
        self.sample_stats = {}
        return super().to_arviz()

    def __repr__(self) -> str:
        t = self.table()
        units = f", {self.objective.n} units" if self.modes is not None else ""
        se = "" if math.isnan(self.log_evidence_se) else f" +/- {self.log_evidence_se:.3f}"
        ev = (f"log evidence {self.log_evidence:.3f}{se}"
              if not math.isnan(self.log_evidence)
              else "log evidence not reported (no replicate reached the posterior)")  # fmt: skip
        lines = [
            f"{self.problem.name}: method smc, {self.status}; "
            f"{len(self.evidence_per_replicate)} replicate(s) x {self.particles} particles, "
            f"{ev}, {len(self.clusters)} mode(s); {self.seconds:.0f} s",
            f"compared with {self.start.method}: -2LL {self.start.m2ll:.4f} "
            f"({self.n_observations} measurements{units}); -2LL at the medians {self.m2ll:.4f}",
            "",
            f"{'quantity':<22}{'median':>11}{'SD':>10}   {'95 % interval':<30}  prior",
        ]
        for r in t.itertuples(index=False):
            ci = f"({r[4]:.4g}, {r[5]:.4g})"
            lines.append(f"{r[0]:<21} {r[1]:>10.5g} {r[3]:>9.3g}   {ci:<29}  {r[6]}")
        lines += [f"note: {n}" for n in self.notes]
        if getattr(self, "_doctor", None) is not None:
            return "\n".join(lines + self._doctor_lines())
        warns = self.warnings()
        if warns:
            lines += ["", *(f"warning: {w}" for w in warns)]
        return "\n".join(lines)
