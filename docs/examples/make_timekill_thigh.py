# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Simulate the two experiments of Tutorial 8 (synthetic, generic): an in-vitro time-kill
of one antibiotic at five static concentrations, and a mouse thigh infection given four
subcutaneous doses. The killing (Emax, EC50, hill) is the same in both; growth, capacity,
the assay and the PK are each experiment's own.

    python make_timekill_thigh.py
"""

import numpy as np
import pandas as pd
import tenqsp as tq

TRUE = dict(Emax=3.5, EC50=1.2, hill=1.8)
BROTH = dict(g=1.4, K=1e9)
THIGH = dict(g=0.55, K=1e8, CL=0.45, V=0.5, ka=2.5)
LLOQ = 2.0  # log10 CFU/mL the plate can count down to

model = tq.load("timekill_thigh.tq")
sim = model.simulator(outputs=["cfu", "drug"], rtol=1e-10, atol=1e-10)
rng = np.random.default_rng(8)


def log10_cfu(cfu):
    return np.log10(np.maximum(np.asarray(cfu, float), 1e-12))


rows = []
times = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 24.0])
wells = [c for c in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0) for _ in range(2)]  # two per level
for well, c in enumerate(wells, start=1):
    params = TRUE | BROTH | {"C": c, "use_pk": 0.0}
    y = sim(tq.Scenario(times=times, params=params))["cfu"]
    dv = log10_cfu(y) + 0.15 * rng.normal(size=times.size)
    for t, v in zip(times, dv, strict=True):
        blq = int(v < LLOQ)
        rows.append(dict(WELL=well, TIME=t, DV=round(LLOQ if blq else float(v), 3),
                         CONC=c, BLQ=blq))  # fmt: skip
broth = pd.DataFrame(rows)

rows = []
cfu_times = np.array([0.0, 2.0, 6.0, 12.0, 24.0])
pk_times = np.array([0.5, 1.0, 2.0, 4.0, 8.0])
mice = [d for d in (0.0, 1.0, 4.0, 8.0, 16.0, 32.0) for _ in range(3)]  # three per dose
for mouse, dose in enumerate(mice, start=1):
    params = THIGH | TRUE | {"use_pk": 1.0}
    reg = tq.bolus("depot", dose, times=[0.0])  # the control mouse gets a dose of 0
    all_t = np.unique(np.concatenate([cfu_times, pk_times]))
    out = sim(tq.Scenario(times=all_t, regimen=reg, params=params))
    cfu = log10_cfu(out["cfu"])[np.isin(all_t, cfu_times)]
    cfu = cfu + 0.25 * rng.normal(size=cfu.size)
    for t, v in zip(cfu_times, cfu, strict=True):
        blq = int(v < LLOQ)
        rows.append(dict(MOUSE=mouse, TIME=t, DVID="cfu", DV=round(LLOQ if blq else float(v), 3),
                         DOSE=dose, BLQ=blq))  # fmt: skip
    if dose and mouse % 3 == 1:  # the drug is measured in one mouse of each dose group
        drug = np.asarray(out["drug"], float)[np.isin(all_t, pk_times)]
        drug = drug * (1 + 0.12 * rng.normal(size=drug.size))
        for t, v in zip(pk_times, drug, strict=True):
            rows.append(dict(MOUSE=mouse, TIME=t, DVID="drug", DV=round(float(v), 4),
                             DOSE=dose, BLQ=0))  # fmt: skip
thigh = pd.DataFrame(rows).sort_values(["MOUSE", "TIME"], kind="stable")

broth.to_csv("timekill_broth.csv", index=False)
thigh.to_csv("timekill_thigh.csv", index=False)
print(broth.head(3), "\n", thigh.head(3), sep="")
print(f"broth: {len(broth)} rows, {int(broth.BLQ.sum())} below the limit; "
      f"thigh: {len(thigh)} rows, {int(thigh.BLQ.sum())} below the limit")  # fmt: skip
