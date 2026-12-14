# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""The residual patterns of the doctor guide: 40 subjects of an oral study whose absorption
starts after a lag and whose clearance grows with weight, fitted without either; writes the
figure of the page to docs/images. Run from docs/examples: python patterns.py"""

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import tenqsp_fit as tf  # noqa: E402

# 40 subjects, an oral dose of 10, 30 or 100 absorbed after a lag of 0.75 h;
# clearance proportional to (WT/70)^1.5
rng = np.random.default_rng(0)
rows = []
for i in range(40):
    dose, wt = (10.0, 30.0, 100.0)[i % 3], rng.uniform(50, 100)
    cl = (wt / 70) ** 1.5 * np.exp(0.3 * rng.normal())
    v, ka = 10 * np.exp(0.2 * rng.normal()), np.exp(0.2 * rng.normal())
    sex = int(rng.integers(0, 2))
    for t in (0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 24):
        s = max(t - 0.75, 0.0)
        c = dose * ka / (v * (ka - cl / v)) * (np.exp(-cl / v * s) - np.exp(-ka * s))
        rows.append(dict(ID=i + 1, TIME=t, DV=round(c * (1 + 0.15 * rng.normal()), 4),
                         Dose=dose, WT=round(wt, 1), SEX=sex))  # fmt: skip
pd.DataFrame(rows).to_csv("oral_lag.csv", index=False)

problem = tf.Problem.from_text("""model oral
param ka=1, CL=1, V=10
d_t(depot) = -ka*depot
d_t(centr) = ka*depot - CL/V*centr
observable conc = centr/V
fit oral_lag
data "oral_lag.csv"
unit ID
doses Dose at t=0 into depot
observe conc = DV
estimate CL ~ lognormal(median=1, sdlog=0.3)
estimate V ~ lognormal(median=10, sdlog=0.2)
estimate ka ~ lognormal(median=1, sdlog=0.2)
error conc ~ proportional(0.15)
method laplace
options rtol=1e-6 atol=1e-8 progress=none
""")
result = tf.fit(problem)
print(result.doctor())
p = result.patterns()
print(p)
print(p.table.head(6))
p.plot().savefig("../images/patterns_oral_lag.png", dpi=90, bbox_inches="tight")
