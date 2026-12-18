# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""The QSP quickstart, start to end; writes the figures of the page to docs/images.
Run from docs/examples: python quickstart_qsp.py (about 10 minutes)"""

import matplotlib

matplotlib.use("Agg")
import tenqsp_fit as tf  # noqa: E402

problem = tf.load("infection_age.tq")
print(problem.summary())
result = tf.fit(problem)
print(result)
result.plot_individual().savefig("../images/timekill_fit.png", dpi=90, bbox_inches="tight")

bacteria = tf.fit(tf.load("infection_age_bacteria.tq"))
print(bacteria)
bacteria.plot_trace().savefig("../images/timekill_bacteria_trace.png", dpi=90,
                              bbox_inches="tight")  # fmt: skip

# what bacteria counts could determine in principle: the rank check
print(tf.identifiability(tf.load("infection_age_bacteria.tq")))

# how many phage plates the full fit needs: candidate designs
counts = [0.5 * i for i in range(1, 13)]
print(result.compare_designs({
    "as measured": None,
    "bacteria only": tf.design(times={"log10(bact)": counts}),
    "phage every hour": tf.design(times={"log10(bact)": counts,
                                         "log10(phage)": [1, 2, 3, 4, 5, 6]}),
    "phage at 1, 2, 3 h": tf.design(times={"log10(bact)": counts, "log10(phage)": [1, 2, 3]}),
}))
