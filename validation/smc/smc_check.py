# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""``method smc``: does it find the modes, and is the posterior the same one NUTS samples?
(PRD F4.6, F13.1, and B8.)

Three checks, each with its own oracle:

**modes** — a posterior with two modes, where the weight of each can be computed exactly by
quadrature (one quantity, so the integral is one-dimensional). SMC must find both and get
each weight within 0.1, in every replicate. This is B8, and it is the thing no other method
here can do: `nuts` can sit in one mode and `vi` can only ever hold one.

**evidence** — the same one-dimensional problem, where the marginal likelihood is also exact
by quadrature. An unnormalised reference density would move the evidence and nothing else, so
this is the check that catches it. Reported with the spread between replicates, which is what
`result.log_evidence_se` claims as its error bar: the claim is good if the error bar covers
the distance to the exact value.

**posterior** — the oral-PK problem of `validation/vi/`, three dimensions, against NUTS with
4 chains. SMC is exact up to Monte Carlo error, so the criterion is the one NUTS sets for
itself: the medians within 0.25 posterior SD and the SDs within a factor 1.5.

    python validation/smc/smc_check.py              # all three
    python validation/smc/smc_check.py --only modes
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import pandas as pd

import tenqsp_fit as tf

HERE = Path(__file__).parent
SHIFT, RATIO = 0.25, 1.5  # the same acceptance as vi's, because smc is not approximate
WEIGHT_OK = 0.1  # B8: the weight of each mode, this close to the truth
SIGMA = 0.3
PRIOR = dict(median=5.0, sdlog=0.5)

QUAD = """model quad
param A = 4
observable y = (A - 5)^2
"""
PK = """model pk
param ka=1.6, CL=0.04, ke=0.086
d_t(depot) = -ka*depot
d_t(centr) = ka*depot - ke*centr
observable conc = centr*ke/CL
"""
PRIORS_PK = (
    "prior ka ~ lognormal(median=1.5, sdlog=0.5)\n"
    "prior CL ~ lognormal(median=0.04, sdlog=0.5)\n"
    "prior ke ~ lognormal(median=0.08, sdlog=0.5)\n"
)
TIMES = (0.25, 0.5, 1, 2, 4, 8, 12, 24)
DOSE = {1: 4.0, 2: 5.0, 3: 6.0}


def quad_table(y=4.0, n=6):
    return pd.DataFrame(dict(ID=1, TIME=np.linspace(0.0, 5.0, n), DV=float(y)))


def quad_problem(folder, *, y=4.0):
    f = Path(folder) / "quad.csv"
    quad_table(y).to_csv(f, index=False)
    return tf.Problem.from_text(
        QUAD + f'fit quad\ndata "{f}"\nunit ID\nobserve y = DV\nestimate A = 4\n'
        f"prior A ~ lognormal(median={PRIOR['median']}, sdlog={PRIOR['sdlog']})\n"
        f"error y ~ additive(fix({SIGMA}))\noptions rtol=1e-8 atol=1e-10\n"
    )


def pk_problem(folder):
    rng = np.random.default_rng(2)

    def conc(t, dose, ka, CL, ke):
        return dose * ka * ke / (CL * (ka - ke)) * (np.exp(-ke * t) - np.exp(-ka * t))

    rows = [dict(ID=i, TIME=t, DV=conc(t, DOSE[i], 1.5, 0.04, 0.08) + 0.3 * rng.normal(),
                 Dose=DOSE[i]) for i in DOSE for t in TIMES]  # fmt: skip
    f = Path(folder) / "pk.csv"
    pd.DataFrame(rows).to_csv(f, index=False)
    return tf.Problem.from_text(
        PK + f'fit pk\ndata "{f}"\nunit ID\ndoses Dose at t=0 into depot\nobserve conc = DV\n'
        "estimate ka = 1, CL = 0.05, ke = 0.1\n"
        + PRIORS_PK
        + "error conc ~ additive(fix(0.3))\noptions rtol=1e-10 atol=1e-12\n"
    )


def exact(y=4.0):
    """The posterior, the evidence and the weight of each mode by quadrature. The likelihood
    is written out here, not taken from the library."""
    df = quad_table(y)
    obs, grid = df.DV.to_numpy(), np.linspace(0.3, 14.0, 200001)
    lo, s = np.log(PRIOR["median"]), PRIOR["sdlog"]
    log_prior = -0.5 * ((np.log(grid) - lo) / s) ** 2 - np.log(grid * s * np.sqrt(2 * np.pi))
    pred = (grid - 5.0) ** 2
    log_lik = np.array(
        [
            float(np.sum(-0.5 * ((obs - m) / SIGMA) ** 2 - np.log(SIGMA * np.sqrt(2 * np.pi))))
            for m in pred
        ]
    )
    top = np.max(log_lik + log_prior)
    w = np.exp(log_lik + log_prior - top)
    z = np.trapezoid(w, grid)
    dens = w / z
    cdf = np.concatenate([[0.0], np.cumsum(np.diff(grid) * 0.5 * (dens[1:] + dens[:-1]))])
    return {
        "log evidence": float(np.log(z) + top),
        "left weight": float(np.interp(5.0, grid, cdf)),
        "median": float(np.interp(0.5, cdf, grid)),
    }


def _fit(problem, method, **options):
    problem._method = None
    problem.method(method, **options)
    problem._options.update(seed=1, progress="text", checks="quick")
    t0 = time.perf_counter()
    return tf.fit(problem), time.perf_counter() - t0


def to_quantity(r, u_column):
    """The quantity's values on its natural scale, for a one-quantity problem. ``to_x`` maps
    one parameter *vector*, so a column of particles has to go through it row by row — pass
    the column itself and it reads only its first entry."""
    import jax.numpy as jnp

    from tenqsp_fit.optimize import to_x

    return np.array([float(to_x(jnp.asarray([v]), r.posterior.sc)[0]) for v in u_column])


def check_modes(particles, replicates):
    o = exact()
    with tempfile.TemporaryDirectory() as folder:
        r, secs = _fit(quad_problem(folder), "smc", particles=particles,
                       replicates=replicates, steps=10)  # fmt: skip
    n = r.particles
    rows = []
    for k in range(len(r.evidence_per_replicate)):
        A = to_quantity(r, r.flat_draws[0][k * n : (k + 1) * n, 0])
        left = float(np.mean(A < 5.0))
        rows.append({"replicate": k + 1, "left weight": left,
                     "error": abs(left - o["left weight"]),
                     "left mode": float(np.median(A[A < 5])) if (A < 5).any() else np.nan,
                     "right mode": float(np.median(A[A >= 5])) if (A >= 5).any() else np.nan,
                     "log evidence": r.evidence_per_replicate[k]})  # fmt: skip
    out = pd.DataFrame(rows)
    out["weight ok"] = out["error"] < WEIGHT_OK
    print(f"\n=== modes: {secs:.0f} s, {len(r.clusters)} clusters found, exact left weight "
          f"{o['left weight']:.4f} (modes at 3 and 7)")  # fmt: skip
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    passed = bool(out["weight ok"].all() and len(r.clusters) == 2)
    print(f"modes: {'PASS' if passed else 'FAIL'} (two clusters, each weight within "
          f"{WEIGHT_OK})")  # fmt: skip
    return out.assign(check="modes"), passed


def check_evidence(particles, replicates):
    o = exact()
    with tempfile.TemporaryDirectory() as folder:
        r, secs = _fit(quad_problem(folder), "smc", particles=particles,
                       replicates=replicates, steps=10)  # fmt: skip
    err = r.log_evidence - o["log evidence"]
    bars = abs(err) / r.log_evidence_se if r.log_evidence_se > 0 else np.inf
    out = pd.DataFrame([{
        "check": "evidence", "exact": o["log evidence"], "smc": r.log_evidence,
        "error": err, "se": r.log_evidence_se, "error in se": bars,
    }])  # fmt: skip
    print(f"\n=== evidence: {secs:.0f} s, {particles} particles x {replicates} replicates")
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    passed = bool(abs(err) < 0.5 and bars < 3)
    print(f"evidence: {'PASS' if passed else 'FAIL'} (within 0.5 of exact, and within 3 of "
          "its own error bar)")  # fmt: skip
    return out, passed


def check_posterior(particles, replicates):
    with tempfile.TemporaryDirectory() as folder:
        ref, t_nuts = _fit(pk_problem(folder), "nuts", chains=4, warmup=1000, samples=1000)
        r, t_smc = _fit(pk_problem(folder), "smc", particles=particles,
                        replicates=replicates, steps=10)  # fmt: skip
    a, b = ref.table().set_index("quantity"), r.table().set_index("quantity")
    draws = ref.draws[list(ref.names)]
    rows = []
    for q in ref.names:
        sd = float(a.loc[q, "SD"])
        lo, hi = float(b.loc[q, "CI 2.5 %"]), float(b.loc[q, "CI 97.5 %"])
        d = draws[q].to_numpy()
        rows.append({
            "quantity": q, "nuts median": float(a.loc[q, "median"]),
            "smc median": float(b.loc[q, "median"]),
            "median shift": abs(float(b.loc[q, "median"]) - float(a.loc[q, "median"])) / sd,
            "SD ratio": float(b.loc[q, "SD"]) / sd,
            "covered": float(np.mean((d >= lo) & (d <= hi))),
        })  # fmt: skip
    out = pd.DataFrame(rows)
    out["shift ok"] = out["median shift"] < SHIFT
    out["SD ok"] = (out["SD ratio"] > 1 / RATIO) & (out["SD ratio"] < RATIO)
    print(f"\n=== posterior: nuts {t_nuts:.0f} s, smc {t_smc:.0f} s, log evidence "
          f"{r.log_evidence:.3f} +/- {r.log_evidence_se:.3f}")  # fmt: skip
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    passed = bool(out["shift ok"].all() and out["SD ok"].all())
    print(f"posterior: {'PASS' if passed else 'FAIL'} (medians within {SHIFT} SD, SDs within "
          f"x{RATIO})")  # fmt: skip
    return out.assign(check="posterior"), passed


CHECKS = {"modes": check_modes, "evidence": check_evidence, "posterior": check_posterior}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=sorted(CHECKS))
    ap.add_argument("--particles", type=int, default=2000)
    ap.add_argument("--replicates", type=int, default=3)
    args = ap.parse_args()
    which = [args.only] if args.only else list(CHECKS)
    frames, ok = [], True
    for name in which:
        out, passed = CHECKS[name](args.particles, args.replicates)
        frames.append(out)
        ok = ok and passed
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(results / "smc_check.csv", index=False)
    print(f"\nwritten to {results / 'smc_check.csv'}")
    print("ALL PASS" if ok else "SOME FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
