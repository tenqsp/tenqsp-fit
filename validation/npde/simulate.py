# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Data and simulations for the NPDE reference: 12 units, 5 times each, measurements
correlated within a unit (a random level and slope on the log scale, log-normal error), 500
simulations of each unit; the first unit's measurements 30 % high (in the tails). Written as
``obs.csv`` and ``sim.csv`` (the R package's layout) for ``reference.R``:

    python validation/npde/simulate.py && Rscript validation/npde/reference.R
"""

from pathlib import Path

import numpy as np
import pandas as pd

TIMES = np.array([0.5, 1, 2, 4, 8])
N, UNITS = 500, 12


def simulate():
    """``(obs, sims)``: per unit, the measurements ``(5,)`` and simulations ``(N, 5)``."""
    rng = np.random.default_rng(5)

    def draw(m):
        a = rng.normal(2, 0.4, m)
        b = rng.normal(0.3, 0.1, m)
        return np.exp(a[:, None] - b[:, None] * TIMES + rng.normal(0, 0.15, (m, len(TIMES))))

    obs, sims = [], []
    for i in range(UNITS):
        obs.append(draw(1)[0] * (1.3 if i == 0 else 1.0))
        sims.append(draw(N))
    return obs, sims


if __name__ == "__main__":
    here = Path(__file__).parent
    obs, sims = simulate()
    pd.concat(
        [pd.DataFrame({"id": i + 1, "time": TIMES, "y": y}) for i, y in enumerate(obs)]
    ).to_csv(here / "obs.csv", index=False)
    pd.concat(
        [
            pd.DataFrame({"id": i + 1, "time": TIMES, "ysim": s[r]})
            for r in range(N)
            for i, s in enumerate(sims)
        ]  # fmt: skip
    ).to_csv(here / "sim.csv", index=False)
