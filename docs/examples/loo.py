# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Cross-validation and predictive checks of the results guide: the theophylline fit of the
population quickstart (additive error) against the same model with a combined error; writes
the figures of the page to docs/images. Run from docs/examples: python loo.py"""

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import tenqsp_fit as tf  # noqa: E402

text = Path("theoph_pop.tq").read_text(encoding="utf-8")
additive = tf.Problem.from_text(text)
combined = tf.Problem.from_text(
    text.replace("additive(1)", "combined(0.3, 0.1)").replace("fit theoph_pop", "fit theoph_comb")
)
a = tf.fit(additive, progress="none")
c = tf.fit(combined, progress="none")

t = time.perf_counter()
loo_a = a.loo()
print(loo_a, f"({time.perf_counter() - t:.0f} s)")
print(loo_a.table.head())
loo_c = c.loo()
print(loo_c)
print(loo_c.compare(loo_a))

obs_a = a.loo(held_out="observation", refit=False)
obs_c = c.loo(held_out="observation", refit=False)
print(obs_a)
print("PIT test, additive:", obs_a.pit_test(), "combined:", obs_c.pit_test())
fig = obs_a.plot_pit()
fig.savefig("../images/theoph_loo_pit.png", dpi=110)

pp = a.ppc({"Cmax": "max", "Tmax": "tmax", "C24": "last"})
print(pp)
print(pp.table)
fig = pp.plot()
fig.savefig("../images/theoph_ppc.png", dpi=110)
print(a.doctor())
