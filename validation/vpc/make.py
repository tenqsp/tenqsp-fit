# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Fits and simulations for the VPC reference. Data simulated here: one compartment, an
intravenous dose in three groups of 10 units (10, 30 and 100), clearance and volume
log-normal between units, proportional error, a limit of quantification of 0.5. Two fits:

- ``conc``: the concentrations, censored below the limit (M3);
- ``lnconc``: their logarithms, on the log scale (``observe log(conc) = LNDV``), uncensored.

For each, the measurements and the VPC's simulated studies (the same draws ``result.vpc``
makes with ``n=N, seed=SEED``) are written in the R package vpc's layout (``obs_*.csv``,
``sim_*.csv``, with PRED), for ``reference.R``:

    python validation/vpc/make.py && Rscript validation/vpc/reference.R
"""

from pathlib import Path

import numpy as np
import pandas as pd

import tenqsp_fit as tf

N, SEED = 100, 7
TIMES = np.array([0.5, 1, 2, 4, 6, 8, 12, 24])
LOQ = 0.5
MODEL = """model iv
param CL=1, V=10
d_t(centr) = -CL/V*centr
observable conc = centr/V
"""


def data() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    rows = []
    for i in range(30):
        dose = (10.0, 30.0, 100.0)[i // 10]
        cl = 1.0 * np.exp(0.3 * rng.normal())
        v = 10.0 * np.exp(0.2 * rng.normal())
        for t in TIMES:
            c = dose / v * np.exp(-cl / v * t) * (1 + 0.15 * rng.normal())
            rows.append(dict(ID=i + 1, TIME=t, DV=c, Dose=dose, GROUP=dose,
                             BLQ=int(c < LOQ), LLOQ=LOQ))  # fmt: skip
    df = pd.DataFrame(rows)
    df["LNDV"] = np.log(np.maximum(df.DV, 1e-3))
    return df


def problem(folder, which: str):
    folder = Path(folder)
    df = data()
    f = folder / "vpc_data.csv"
    (df if which == "conc" else df[df.DV > 0]).to_csv(f, index=False)
    link = ("observe conc = DV\ncensor conc where BLQ == 1 below LLOQ\n"
            "error conc ~ proportional(0.15)\n") if which == "conc" else (
            "observe log(conc) = LNDV\nerror log(conc) ~ additive(0.15)\n")  # fmt: skip
    return tf.Problem.from_text(
        MODEL + f'fit {which}\ndata "{f}"\nunit ID\ndoses Dose at t=0 into centr\n{link}'
        "estimate CL ~ lognormal(median=1, sdlog=0.3)\n"
        "estimate V ~ lognormal(median=10, sdlog=0.2)\n"
        "method laplace\noptions rtol=1e-8 atol=1e-10 progress=none checks=quick\n"
    )


def simulations(result):
    """``(obs, sim)``: the measurements and the simulated studies of ``result.vpc(n=N,
    seed=SEED)``, with PRED, in the R package vpc's layout."""
    import jax

    from tenqsp_fit.results import _cond, _vpc_tol, _vpc_xs, _xs, simulate_studies

    rng = np.random.default_rng(SEED)
    xs = _vpc_xs(result, N, rng)
    sims, _, _ = simulate_studies("vpc", result.objective, xs, rng,
                                  tol=_vpc_tol(result.objective, None, None))  # fmt: skip
    cond, x = _cond(result), _xs(result)
    pred = jax.tree.map(np.asarray, cond._predictions(x, cond._fs(cond._model_params(x, None))))
    lk = cond._links[0]
    lhs = lk["lhs"]
    df = result.problem._data.table
    obs, sim = [], []
    for i, u in enumerate(cond._units):
        o = u.observations[lhs]
        k = len(o.times)
        rows = df.iloc[np.asarray(o.rows) - 1]
        dv = rows.DV.to_numpy() if lhs == "conc" else rows.LNDV.to_numpy()
        base = dict(ID=u.id, TIME=o.times, PRED=pred[lhs][i, :k], GROUP=rows.GROUP.to_numpy())
        obs.append(pd.DataFrame({**base, "DV": dv}))
        for s in range(len(sims[lhs])):
            sim.append(pd.DataFrame({**base, "DV": sims[lhs][s, i, :k], "SIM": s + 1}))
    sim = pd.concat(sim).sort_values(["SIM", "ID", "TIME"], kind="stable")
    return pd.concat(obs, ignore_index=True), sim


if __name__ == "__main__":
    here = Path(__file__).parent
    for which in ("conc", "lnconc"):
        r = tf.fit(problem(here, which))
        obs, sim = simulations(r)
        obs.to_csv(here / f"obs_{which}.csv", index=False)
        sim.to_csv(here / f"sim_{which}.csv", index=False)
    (here / "vpc_data.csv").unlink()
