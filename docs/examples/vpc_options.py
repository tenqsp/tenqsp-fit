# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""The VPC options of the results guide: three dose groups, a limit of quantification;
writes the figures of the page to docs/images. Run from docs/examples: python vpc_options.py"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import tenqsp_fit as tf  # noqa: E402

# 30 subjects, an intravenous dose of 10, 30 or 100, a limit of quantification of 0.5
rng = np.random.default_rng(11)
rows = []
for i in range(30):
    dose = (10.0, 30.0, 100.0)[i // 10]
    cl, v = np.exp(0.3 * rng.normal()), 10 * np.exp(0.2 * rng.normal())
    for t in (0.5, 1, 2, 4, 6, 8, 12, 24):
        c = dose / v * np.exp(-cl / v * t) * (1 + 0.15 * rng.normal())
        rows.append(dict(ID=i + 1, TIME=t, DV=round(c, 4), Dose=dose, BLQ=int(c < 0.5)))
pd.DataFrame(rows).to_csv("iv_groups.csv", index=False)

problem = tf.Problem.from_text("""model iv
param CL=1, V=10
d_t(centr) = -CL/V*centr
observable conc = centr/V
fit iv_groups
data "iv_groups.csv"
unit ID
doses Dose at t=0 into centr
observe conc = DV
censor conc where BLQ == 1 below 0.5
estimate CL ~ lognormal(median=1, sdlog=0.3)
estimate V ~ lognormal(median=10, sdlog=0.2)
error conc ~ proportional(0.15)
method laplace
""")
result = tf.fit(problem)

v = result.vpc(by="Dose", log=True)
print(v)
v.figure.savefig("../images/vpc_by_dose_blq.png", dpi=90, bbox_inches="tight")
v = result.vpc(corrected=True, log=True)
print(v)
v.figure.savefig("../images/vpc_corrected.png", dpi=90, bbox_inches="tight")
Path("iv_groups.csv").unlink()
