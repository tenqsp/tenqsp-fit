# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""``method vi``: an **approximate** posterior by stochastic variational inference (NumPyro's
SVI), for when NUTS is too slow to run.

**What is approximated.** Exactly the density ``nuts`` samples: the potential of
:class:`~tenqsp_fit.nuts.Posterior` — the -2LL of ``tf.objective`` given the units' values, the
units' and groups' standard-normal scores (non-centred), the priors written or by default, and
the Jacobian of the estimation scales. No new modelling statement: a problem fitted with
``method vi`` and one fitted with ``method nuts`` describe the same posterior, and the only
difference is that VI *fits a shape to it* instead of sampling it.

**The shape.** ``guide=full`` (the default): one multivariate normal over the whole flat vector
``[u, E.ravel(), G]``, so correlations between quantities and units' scores are kept.
``guide=lowrank`` with ``rank=`` (10 by default): a low-rank plus diagonal covariance, for
problems with more dimensions than a dense covariance can afford (the dimension is the number
of quantities plus one score per unit and varying parameter).

**How a run goes.** (1) The fast fit (``laplace`` when parameters vary, else ``optimize``), as
``nuts`` does, and the curvature there. (2) One start per ``options starts=``: the first at the
fast fit, the others one curvature SD away in random directions. (3) Adam on the ELBO for
``steps`` steps, in chunks, between which the progress is shown and a stop (Ctrl-C, or the time
limit) keeps what the starts have. (4) The start with the best final ELBO is kept; every
start's ELBO is listed in ``result.convergence()``, and starts more than 10 apart are reported
as separate optima — the posterior has more than one mode there, which VI cannot represent and
``nuts`` or ``smc`` can. (5) ``draws`` draws from the fitted shape.

**How good the approximation is.** The draws are importance-weighted against the true
posterior (log p - log q) and smoothed by PSIS: the Pareto k of those weights is the diagnostic
(Yao et al. 2018, *Yes, but did it work?*). k below 0.7 means the shape is close enough for the
weights to be usable; above 0.7 the fit is reported as poor and the advice is ``method nuts``.
Everything a VI result prints says **approximate**, because it is: unlike NUTS, running longer
does not make it exact.
"""

from __future__ import annotations

import math
import time

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from .live import default_progress
from .nuts import Posterior, PosteriorResult, _curvature, _mass
from .optimize import to_x
from .problem import METHOD_DEFAULTS, seconds

__all__ = ["VIResult", "fit_vi"]

CHUNK = 100  # steps between two progress updates
STEP_SIZE = 0.003  # Adam: measured on the theophylline population against NUTS (ADR 0007)
K_DRAWS = 1000  # draws used for the Pareto k check (each costs one model run)
K_BAD = 0.7  # above this the approximation is reported as poor (Yao et al. 2018)
ELBO_APART = 10.0  # starts further apart than this in final ELBO are separate optima
DENSE_MAX = 30  # above this many dimensions, guide=lowrank is the default


def _guide(post, kind, rank, point):
    """The variational family, started at ``point``."""
    import numpyro
    from numpyro.distributions import ImproperUniform, constraints
    from numpyro.infer.autoguide import AutoLowRankMultivariateNormal, AutoMultivariateNormal
    from numpyro.infer.initialization import init_to_value

    d = post.d

    def model():
        flat = numpyro.sample("flat", ImproperUniform(constraints.real_vector, (), (d,)))
        numpyro.factor("joint", -post.potential(flat))

    init = init_to_value(values={"flat": jnp.asarray(point)})
    if kind == "lowrank":
        return model, AutoLowRankMultivariateNormal(model, init_loc_fn=init, rank=rank)
    return model, AutoMultivariateNormal(model, init_loc_fn=init)


def fit_vi(problem, *, progress=None) -> VIResult:
    from numpyro.infer import SVI, Trace_ELBO
    from numpyro.optim import Adam

    from .laplace import fit_laplace
    from .likelihood import Objective
    from .optimize import fit_optimize

    opts = problem._options
    mo = {**METHOD_DEFAULTS["vi"], **problem._method.options}
    steps, n_draws, rank = int(mo["steps"]), int(mo["draws"]), int(mo["rank"])
    n_starts = int(opts.get("starts", 1))
    seed = int(opts.get("seed", 0))
    progress = progress or opts.get("progress") or default_progress()
    t_start = time.perf_counter()
    say = (lambda text: None) if progress == "none" else (lambda text: print(text, flush=True))

    # ---- 1. the fast fit, and the shape of the posterior there
    if problem._varying():
        from .nested import laplace_objective

        lap = laplace_objective(problem)
        say("vi: the starting point, by laplace (FOCE-I) with the written priors")
        start = fit_laplace(problem, lap, progress="none", with_se=False)
        cond, Z0 = lap._cond, np.asarray(start.modes)
    else:
        lap = None
        cond = Objective(problem)
        say("vi: the starting point, by optimize with the written priors")
        start = fit_optimize(problem, cond, progress="none", with_se=False)
        Z0 = None
    post = Posterior(problem, lap, cond)
    flat0 = post.flat(start.x, Z0)
    say(f"vi: started at -2LL {start.m2ll:.4f} ({start.status}, {start.seconds:.0f} s)")

    kind = str(mo["guide"])
    notes = []
    if kind == "full" and post.d > DENSE_MAX and "guide" not in problem._method.options:
        kind = "lowrank"
        notes.append(
            f"{post.d} dimensions (quantities and units' scores) is more than {DENSE_MAX}: "
            f"guide=lowrank rank={rank}. method vi guide=full asks for the dense covariance."
        )
    U = jax.jit(post.potential)
    inits = [flat0]
    if n_starts > 1:  # dispersed as nuts disperses its chains: one curvature SD away
        H = _curvature(jax.jit(jax.grad(post.potential)), flat0)
        Minv, note = _mass(H)
        if note:
            notes.append(note)
        rng = np.random.default_rng(seed)
        Lm = np.linalg.cholesky(Minv + 1e-12 * np.eye(post.d))
        for _ in range(n_starts - 1):
            p = flat0 + Lm @ rng.normal(size=post.d)
            for k in range(20):  # a start where the model does not run: drawn again, closer
                if np.isfinite(float(U(jnp.asarray(p)))):
                    break
                p = flat0 + 0.5 ** (k + 1) * (Lm @ rng.normal(size=post.d))
            inits.append(p)

    # ---- 2-3. the starts, each Adam on the ELBO in chunks
    timeout = seconds(opts.get("timeout"))
    shown = _ViProgress(progress, post.names, n_starts, steps, problem.name)
    rows, best, status = [], None, None
    stopped_by = None
    for s, point in enumerate(inits):
        model, guide = _guide(post, kind, rank, point)
        svi = SVI(model, guide, Adam(STEP_SIZE), Trace_ELBO())
        key = jax.random.PRNGKey(seed + s)
        state, params = svi.init(key), None
        losses, locs, done = [], [], 0
        try:
            while done < steps:
                n = min(CHUNK, steps - done)
                # a key per chunk: the same key every chunk would draw the same ELBO
                # samples again and again, so the steps would stop being stochastic
                out = svi.run(jax.random.fold_in(key, done), n, init_state=state,
                              progress_bar=False)  # fmt: skip
                state, params = out.state, out.params
                losses.append(np.asarray(out.losses))
                done += n
                locs.append(np.asarray(to_x(guide.get_posterior(params).mean[: post.p], post.sc)))
                shown.update(s, done, np.concatenate(losses), locs,
                             time.perf_counter() - t_start)  # fmt: skip
                if timeout is not None and time.perf_counter() - t_start > timeout:
                    status, stopped_by = "stopped", "the time limit"
                    break
        except KeyboardInterrupt:
            status, stopped_by = "stopped", "Ctrl-C"
        loss = np.concatenate(losses) if losses else np.array([np.nan])
        elbo = -float(np.mean(loss[-min(len(loss), CHUNK) :]))  # the last chunk, ELBO is noisy
        rows.append({"start": s + 1, "ELBO": elbo, "steps": done,
                     "status": "stopped" if status == "stopped" else "fitted"})  # fmt: skip
        if params is not None and (best is None or elbo > best[0]):
            best = (elbo, guide, params, loss, locs)
        if status == "stopped":
            break
    if best is None:  # stopped inside the first chunk of the first start
        raise KeyboardInterrupt("vi: stopped before the first steps finished.")
    elbo, guide, params, loss, locs = best
    starts = pd.DataFrame(rows)

    # ---- 4. the draws from the fitted shape, and how good it is
    q = guide.get_posterior(params)
    key = jax.random.PRNGKey(seed + 1000)
    z = np.asarray(q.sample(key, (n_draws,)))
    logq = np.asarray(q.log_prob(jnp.asarray(z)))
    m = min(K_DRAWS, n_draws)
    logp = -np.asarray(_batched(U, z[:m]))
    k = _pareto_k(logp - logq[:m])
    say(f"vi: {n_starts} start(s), best ELBO {elbo:.4f}, Pareto k {k:.2f} "
        f"({'usable' if k <= K_BAD else 'poor: use nuts'})")  # fmt: skip
    result = _result(problem, post, start, z, starts, loss, locs, k, elbo, kind, rank,
                     status or "fitted", notes, time.perf_counter() - t_start)  # fmt: skip
    result.stopped_by = stopped_by
    shown.last(result)
    return result


def _batched(f, pts, size: int = 64):
    out = []
    for k in range(0, len(pts), size):
        out.append(np.asarray(jax.vmap(f)(jnp.asarray(pts[k : k + size]))))
    return np.concatenate(out)


def _pareto_k(lw) -> float:
    """The Pareto k of the importance weights log p - log q (PSIS; arviz-stats)."""
    import warnings

    from arviz_stats.base import array_stats

    lw = np.asarray(lw, float)
    lw = lw[np.isfinite(lw)]
    if len(lw) < 10:
        return math.nan
    if np.ptp(lw) < 1e-9:  # every weight the same: the shape is the posterior (or a constant)
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # arviz-stats negates what it is given (for LOO it takes the log-likelihood), so the
        # log weights go in with a minus; centring them changes nothing but the scale
        _, k = array_stats.psislw(np.max(lw) - lw, axis=-1)
    return float(np.asarray(k))


class _ViProgress:
    """A line per few seconds (or the live plot: each start's ELBO and the variational mean)."""

    def __init__(self, mode, names, starts, steps, problem_name):
        self.mode, self.names, self.starts, self.steps = mode, list(names), starts, steps
        self.printed = -1e9
        self.rows = []  # (start, chunk, -ELBO, *means) for the live plot
        self.plot = None
        if mode == "plot":
            from .live import LivePlot

            self.plot = LivePlot(names, "vi", problem_name, value="-ELBO", line="start",
                                 xlabel=f"step (x {CHUNK})")  # fmt: skip

    def update(self, s, done, losses, locs, secs):
        if self.mode == "none":
            return
        elbo = -float(np.mean(losses[-min(len(losses), CHUNK) :]))
        if self.plot is not None:
            self.rows.append((s + 1, len(locs), -elbo, *locs[-1]))
            text = f"start {s + 1}/{self.starts}, step {done}/{self.steps}"
            self.plot.update(self.rows, ["start", "iteration", "-ELBO", *self.names], text,
                             secs)  # fmt: skip
            return
        if secs - self.printed >= 10:
            clock = f"{int(secs // 60)}:{int(secs % 60):02d}"
            print(f"vi  start {s + 1}/{self.starts}  step {done}/{self.steps}   "
                  f"ELBO {elbo:.4f}   {clock}", flush=True)  # fmt: skip
            self.printed = secs

    def last(self, result):
        if self.plot is not None:
            self.plot.update(self.rows, ["start", "iteration", "-ELBO", *self.names],
                             f"done, Pareto k {result.pareto_k:.2f}", result.seconds,
                             last=True)  # fmt: skip


def _result(problem, post, start, z, starts, loss, locs, k, elbo, kind, rank, status, notes,
            secs):  # fmt: skip
    names = post.names
    X = np.asarray(jax.vmap(lambda f: to_x(f[: post.p], post.sc))(jnp.asarray(z)))
    med = np.median(X, axis=0)
    modes, Zs = None, None
    if post.q:

        def scores(f):
            return post.zx(post.scores(to_x(f[: post.p], post.sc), post.split(f)[1]), f)

        Zs = np.asarray(jax.vmap(scores)(jnp.asarray(z)))
        modes = np.median(Zs, axis=0)
        Zs = Zs[None]  # (chain, draw, unit, score): one "chain"
    draws = pd.DataFrame({
        "chain": np.ones(len(X), int),
        "draw": np.arange(1, len(X) + 1),
        **{n: X[:, i] for i, n in enumerate(names)},
    })  # fmt: skip
    cols = ["start", "iteration", "-ELBO", *names]
    per_chunk = np.asarray(loss)[::CHUNK][: len(locs)]
    rows = [(1, i + 1, float(v), *locs[i]) for i, v in enumerate(per_chunk)]
    trace = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    m2ll = float("nan")
    if np.all(np.isfinite(med)):
        m2ll = float((post.lap or post.cond)(med))
    stats = [{"rhat": math.nan, "ess_bulk": math.nan, "ess_tail": math.nan} for _ in names]
    return VIResult(
        problem=problem, method="vi", optimizer=f"SVI (NumPyro), guide {kind}"
        + (f" rank {rank}" if kind == "lowrank" else ""),
        names=names, x=med, x0=post.x0, m2ll=m2ll, status=status, starts=starts, trace=trace,
        scales=post.sc, redrawn=0, failed_runs=0, n_observations=post.cond.n_observations,
        seconds=secs, near_bounds={}, objective=post.lap if post.lap is not None else post.cond,
        modes=modes, draws=draws, stats=stats, per_chain=starts, chains=1, warmup=0,
        samples=len(X), kept=len(X), priors=post.priors, start=start, notes=notes,
        posterior=post, inverse_mass=None, flat_draws=z[None], kept_draws=X[None],
        unit_scores=Zs, sample_stats={}, shrinkage={}, pareto_k=k, elbo=elbo, guide=kind,
    )  # fmt: skip


class VIResult(PosteriorResult):
    """A variational fit: an **approximate** posterior. ``result.table()`` (median, mean, SD,
    95 % interval over the draws), ``result.draws``, ``result.pareto_k`` (how good the
    approximation is: above 0.7 it is poor), ``result.elbo``, ``result.convergence()`` (each
    start's final ELBO), ``result.plot_trace()`` (the ELBO and the variational mean per start),
    ``result.plot_corner()``; ``individual()``, ``plot_gof()``, ``tables()``, ``predict`` and
    named predictions as after ``nuts``, all approximate. ``result.x`` and
    ``result.estimates`` are the medians of the draws."""

    def table(self) -> pd.DataFrame:
        """The approximate posterior per quantity: median, mean, SD and 95 % interval over the
        draws, and the prior. No R-hat or effective sample size: the draws are independent
        draws from a fitted shape, not a chain, so those say nothing about the error that
        matters here — ``result.pareto_k`` does."""
        t = super().table()
        return t.drop(columns=["R-hat", "ESS bulk", "ESS tail"])

    def convergence(self) -> pd.DataFrame:
        """Each start: its final ELBO (the mean over its last 100 steps), the steps it ran and
        how it ended. Starts more than 10 apart in ELBO have found different modes."""
        return self.starts.copy()

    def warnings(self) -> list[str]:
        """The checks that fail: the Pareto k of the approximation, and the starts' spread."""
        out = []
        if math.isfinite(self.pareto_k) and self.pareto_k > K_BAD:
            out.append(
                f"Pareto k {self.pareto_k:.2f} is above {K_BAD}: the fitted shape is a poor "
                "approximation of the posterior, so the intervals here cannot be trusted. Use "
                "method nuts (exact up to sampling error), or method vi guide=lowrank rank= "
                "with a higher rank if the dense covariance was too large."
            )
        e = self.starts["ELBO"].to_numpy(float)
        apart = e[np.isfinite(e)]
        if len(apart) > 1 and apart.max() - apart.min() > ELBO_APART:
            far = int((apart < apart.max() - ELBO_APART).sum())
            out.append(
                f"{far} of {len(apart)} starts ended more than {ELBO_APART:g} below the best "
                "ELBO: the posterior has more than one mode, and one normal shape cannot hold "
                "them. Use method nuts, or method smc, which reports the modes and their "
                "weights."
            )
        if len(apart) < 2:
            out.append("one start: other optima were not looked for (options starts=4).")
        return out

    def plot_trace(self):
        """The ELBO against the step and the variational mean of each quantity, one line per
        start. Returns the figure."""
        return self._draw_trace()

    def _draw_trace(self, fig=None):
        from .live import draw_trace

        return draw_trace(self.trace, self.names, value="-ELBO", line="start",
                          xlabel=f"step (x {CHUNK})", fig=fig,
                          title=f"{self.problem.name}: vi, {self.status}")  # fmt: skip

    def to_arviz(self):
        """The approximate posterior as ArviZ data (a DataTree), one chain."""
        self.sample_stats = {}
        return super().to_arviz()

    def __repr__(self) -> str:
        t = self.table()
        units = f", {self.objective.n} units" if self.modes is not None else ""
        k = self.pareto_k
        how = "usable" if math.isfinite(k) and k <= K_BAD else "poor: use method nuts"
        lines = [
            f"{self.problem.name}: method vi (approximate), {self.status}; "
            f"{len(self.starts)} start(s) x {self.samples} draws from the fitted shape "
            f"({self.guide}), ELBO {self.elbo:.4f}, Pareto k {k:.2f} ({how}); "
            f"{self.seconds:.0f} s",
            f"started from {self.start.method}: -2LL {self.start.m2ll:.4f} "
            f"({self.n_observations} measurements{units}); -2LL at the medians {self.m2ll:.4f}",
            "",
            f"{'quantity':<22}{'median':>11}{'SD':>10}   {'95 % interval (approximate)':<30}"
            "  prior",
        ]
        for r in t.itertuples(index=False):
            ci = f"({r[4]:.4g}, {r[5]:.4g})"
            lines.append(f"{r[0]:<21} {r[1]:>10.5g} {r[3]:>9.3g}   {ci:<29}  {r[6]}")
        lines += [f"note: {n}" for n in self.notes]
        if getattr(self, "_doctor", None) is not None:  # the doctor reports the warnings
            return "\n".join(lines + self._doctor_lines())
        warns = self.warnings()
        if warns:
            lines += ["", *(f"warning: {w}" for w in warns)]
        return "\n".join(lines)
