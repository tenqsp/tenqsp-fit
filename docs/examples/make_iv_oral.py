# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Simulate the two studies of the experiments guide: one drug given intravenously to 8
subjects (rich sampling, assay A: combined error) and by mouth to 12 others (sparse sampling,
assay B: proportional error). Clearance and volume vary between subjects as in one population;
absorption and bioavailability are the oral study's."""

import numpy as np
import pandas as pd
import tenqsp as tq

model = tq.load("iv_oral.tq")  # the model part; the fit part is ignored here
sim = model.simulator(outputs=["conc"], rtol=1e-10, atol=1e-10)
rng = np.random.default_rng(11)


def study(n, dose, into, times, error, first_id, ka=False):
    rows = []
    for i in range(n):
        params = {"CL": 2.0 * np.exp(0.3 * rng.normal()), "V": 20.0 * np.exp(0.2 * rng.normal())}
        if ka:
            params |= {"ka": 1.2 * np.exp(0.4 * rng.normal()), "F": 0.6}
        reg = tq.bolus(into, dose, times=[0])
        c = sim(tq.Scenario(times=times, regimen=reg, params=params))["conc"]
        dv = error(c)
        rows += [dict(ID=first_id + i, TIME=t, DV=round(float(y), 4), DOSE=dose)
                 for t, y in zip(times, dv, strict=True)]  # fmt: skip
    return pd.DataFrame(rows)


iv = study(
    8,
    100.0,
    "centr",
    np.array([0.1, 0.25, 0.5, 1, 2, 4, 6, 8, 12, 24]),
    lambda c: c + np.sqrt(0.05**2 + (0.08 * c) ** 2) * rng.normal(size=c.size),
    1,
)
oral = study(
    12,
    200.0,
    "depot",
    np.array([0.5, 2, 6, 12]),
    lambda c: c * (1 + 0.15 * rng.normal(size=c.size)),
    101,
    ka=True,
)
iv.to_csv("iv.csv", index=False)
oral.to_csv("oral.csv", index=False)
