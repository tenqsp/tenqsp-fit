# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""``method vi`` against ``method nuts`` on the same problems (PRD F13.3).

Two problems: **B1**, the theophylline population model (12 subjects, ka and CL varying,
the posterior in 30 dimensions), and **oral PK**, three subjects of oral one-compartment data
with priors on ka, CL and ke and nothing varying between them (3 dimensions — the problem the
tests use as their oracle). For each, NUTS is the reference and VI the candidate, with the
same priors, the same seed and the same solver tolerances.

Per quantity it reports

- ``median shift``: |VI median - NUTS median| / NUTS posterior SD — **acceptance: < 0.25**;
- ``SD ratio``: VI SD / NUTS SD — **acceptance: within a factor 1.5**;
- ``covered``: the share of the NUTS draws inside VI's 95 % interval — reported, and about
  0.95 when the two agree (lower means VI is too narrow, higher too wide).

The Pareto k of the VI approximation is reported beside them: the point of the exercise is to
learn whether k, which is computed on the whole joint density, tracks the accuracy of the
quantities people actually report.

    python validation/vi/vi_vs_nuts.py            # both problems
    python validation/vi/vi_vs_nuts.py --only oral  # one of them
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
ROOT = HERE.parent.parent
SHIFT, RATIO = 0.25, 1.5  # the acceptance criteria (PRD F13.3)

PRIORS_POP = (  # the population model estimates ka.median and CL.median, not ka and CL
    "prior ka.median ~ lognormal(median=1.5, sdlog=0.5)\n"
    "prior CL.median ~ lognormal(median=0.04, sdlog=0.5)\n"
    "prior ke ~ lognormal(median=0.08, sdlog=0.5)\n"
)
PRIORS_PK = (
    "prior ka ~ lognormal(median=1.5, sdlog=0.5)\n"
    "prior CL ~ lognormal(median=0.04, sdlog=0.5)\n"
    "prior ke ~ lognormal(median=0.08, sdlog=0.5)\n"
)
PK = """model pk
param ka=1.6, CL=0.04, ke=0.086
d_t(depot) = -ka*depot
d_t(centr) = ka*depot - ke*centr
observable conc = centr*ke/CL
"""
TIMES = (0.25, 0.5, 1, 2, 4, 8, 12, 24)
DOSE = {1: 4.0, 2: 5.0, 3: 6.0}


def b1_problem():
    """Theophylline, the population model of the tutorials (docs/examples/theoph_pop.tq)."""
    text = (ROOT / "docs/examples/theoph_pop.tq").read_text(encoding="utf-8")
    data = ROOT / "docs/examples/theoph.csv"
    return tf.Problem.from_text(text.replace('data "theoph.csv"', f'data "{data}"') + PRIORS_POP)


def pk_problem(folder):
    """Three subjects of oral PK, ka, CL and ke with priors, nothing varying: the oracle of
    ``tests/test_optimize.py`` and ``tests/test_nuts.py``, in three dimensions."""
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


def _fit(problem, method, **options):
    p = problem
    p._method = None
    p.method(method, **options)
    p._options.update(seed=1, progress="text", checks="quick")
    t0 = time.perf_counter()
    r = tf.fit(p)
    return r, time.perf_counter() - t0


def compare(name, make, *, steps, nuts_draws):
    with tempfile.TemporaryDirectory() as folder:
        ref, t_nuts = _fit(make(folder), "nuts", chains=4, warmup=1000, samples=nuts_draws)
        vi_options = {"draws": 4000} | ({"steps": steps} if steps else {})
        approx, t_vi = _fit(make(folder), "vi", **vi_options)
    nuts_draws_df = ref.draws[list(ref.names)]
    a, b = ref.table().set_index("quantity"), approx.table().set_index("quantity")
    rows = []
    for q in ref.names:
        sd = float(a.loc[q, "SD"])
        lo, hi = float(b.loc[q, "CI 2.5 %"]), float(b.loc[q, "CI 97.5 %"])
        d = nuts_draws_df[q].to_numpy()
        rows.append({
            "problem": name,
            "quantity": q,
            "nuts median": float(a.loc[q, "median"]),
            "vi median": float(b.loc[q, "median"]),
            "median shift": abs(float(b.loc[q, "median"]) - float(a.loc[q, "median"])) / sd,
            "SD ratio": float(b.loc[q, "SD"]) / sd,
            "covered": float(np.mean((d >= lo) & (d <= hi))),
        })  # fmt: skip
    out = pd.DataFrame(rows)
    out["shift ok"] = out["median shift"] < SHIFT
    out["SD ok"] = (out["SD ratio"] > 1 / RATIO) & (out["SD ratio"] < RATIO)
    print(f"\n=== {name}: nuts {t_nuts:.0f} s, vi {t_vi:.0f} s "
          f"({t_nuts / max(t_vi, 1e-9):.1f}x), Pareto k {approx.pareto_k:.2f}, "
          f"ELBO {approx.elbo:.2f}, {len(approx.names)} quantities in "
          f"{approx.posterior.d} dimensions")  # fmt: skip
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    passed = bool(out["shift ok"].all() and out["SD ok"].all())
    print(f"{name}: {'PASS' if passed else 'FAIL'} "
          f"(medians within {SHIFT} SD, SDs within x{RATIO})")  # fmt: skip
    out["pareto k"] = approx.pareto_k
    out["nuts seconds"] = t_nuts
    out["vi seconds"] = t_vi
    return out, passed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["b1", "oral"], default=None)
    ap.add_argument("--steps", type=int, default=None, help="default: the method's own")
    args = ap.parse_args()
    jobs = {
        "b1 theophylline": (lambda _: b1_problem(), 1000),
        "oral pk": (pk_problem, 1000),
    }
    if args.only:
        jobs = {k: v for k, v in jobs.items() if k.startswith(args.only)}
    tables, ok = [], True
    for name, (make, nuts_draws) in jobs.items():
        t, passed = compare(name, make, steps=args.steps, nuts_draws=nuts_draws)
        tables.append(t)
        ok &= passed
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    pd.concat(tables).to_csv(results / "vi_vs_nuts.csv", index=False)
    print(f"\nwritten: {results / 'vi_vs_nuts.csv'}")
    print("ALL PASS" if ok else "SOME FAILED")


if __name__ == "__main__":
    main()
