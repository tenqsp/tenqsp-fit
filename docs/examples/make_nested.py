# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Simulate the data of the groups guide: one oral dose (100 mg) in 6 studies, each with 3
sites of 4 subjects, 8 samples each. Clearance varies between studies (sdlog 0.3), between
the sites of a study (0.15) and between subjects (0.2); proportional error 10 %."""

import numpy as np
import pandas as pd
import tenqsp as tq

model = tq.load("nested.tq")  # the model part; the fit part is ignored here
sim = model.simulator(outputs=["conc"], rtol=1e-10, atol=1e-10)
rng = np.random.default_rng(3)
times = np.array([0.5, 1, 2, 4, 6, 8, 12, 24])
rows, subject = [], 0
for study in range(1, 7):
    e_study = 0.3 * rng.normal()
    for site in range(1, 4):
        e_site = 0.15 * rng.normal()
        for _ in range(4):
            subject += 1
            cl = 1.0 * np.exp(e_study + e_site + 0.2 * rng.normal())
            run = sim(tq.Scenario(times=times, regimen=tq.bolus("depot", 100.0, times=[0]),
                                  params={"CL": cl, "V": 10.0, "ka": 1.0}))  # fmt: skip
            c = run["conc"] * (1 + 0.1 * rng.normal(size=times.size))
            rows += [dict(ID=subject, STUDY=study, SITE=10 * study + site, TIME=t,
                          DV=round(float(y), 4), DOSE=100.0)
                     for t, y in zip(times, c, strict=True)]  # fmt: skip
pd.DataFrame(rows).to_csv("nested.csv", index=False)
