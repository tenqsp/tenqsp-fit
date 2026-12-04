# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Simulate iov.csv: one compartment with first-order absorption, 40 subjects, two occasions
48 h apart (100 mg at 0 h and at 48 h, seven samples after each), CL varying between subjects
(sdlog 0.3) and between occasions (sdlog 0.25), proportional error 10 %. The trough at 48 h is
recorded before the second dose, with the first occasion. Run from this folder:
``python simulate.py``."""

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

rng = np.random.default_rng(1)
N = 40
KA, CL, V = 1.0, 2.0, 20.0
OMEGA = {"ka": 0.3, "CL": 0.3, "V": 0.2}  # sdlog between subjects
IOV_CL = 0.25  # sdlog between occasions
SIGMA = 0.1  # proportional
SAMPLES = [0.5, 1, 2, 4, 8, 12, 24]


def rhs(t, y, ka, cl, v):
    return [-ka * y[0], ka * y[0] - cl / v * y[1]]


rows = []
for i in range(1, N + 1):
    eta = {k: rng.normal(0, s) for k, s in OMEGA.items()}
    ka, v = KA * np.exp(eta["ka"]), V * np.exp(eta["V"])
    y, t0, cl_before = np.zeros(2), 0.0, None
    for occ in (1, 2):
        start = (occ - 1) * 48.0
        cl = CL * np.exp(eta["CL"] + rng.normal(0, IOV_CL))
        if occ == 2:  # the state carries over to 48 h, under occasion 1's CL
            y = solve_ivp(rhs, (t0, start), y, args=(ka, cl_before, v), rtol=1e-10,
                          atol=1e-12).y[:, -1]  # fmt: skip
            rows.append(dict(ID=i, TIME=start, AMT=0, DV=y[1] / v * (1 + SIGMA * rng.normal()),
                             EVID=0, OCC=1))  # fmt: skip
        y = y + [100.0, 0.0]
        rows.append(dict(ID=i, TIME=start, AMT=100, DV=0, EVID=1, OCC=occ))
        ts = [start + s for s in SAMPLES]
        sol = solve_ivp(rhs, (start, ts[-1]), y, args=(ka, cl, v), t_eval=ts, rtol=1e-10,
                        atol=1e-12)  # fmt: skip
        for t, c in zip(ts, sol.y[1] / v, strict=True):
            rows.append(dict(ID=i, TIME=t, AMT=0, DV=c * (1 + SIGMA * rng.normal()), EVID=0,
                             OCC=occ))  # fmt: skip
        y, t0, cl_before = sol.y[:, -1], ts[-1], cl
pd.DataFrame(rows).to_csv("iov.csv", index=False, float_format="%.10g")
