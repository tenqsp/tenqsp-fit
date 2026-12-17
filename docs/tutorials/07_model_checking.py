# %% [markdown]
# # Tutorial 7: is the model right?
#
# Six volunteers, one intravenous dose of indomethacin each, eleven concentrations over eight
# hours. This is R's `Indometh` data set, the worked example of Pinheiro and Bates (2000,
# section 6.2). The concentrations fall fast, then slowly: one exponential or two?
#
# A fit always finds estimates. Whether the model describes the data is a separate question,
# and this tutorial answers it with the model checks, in six steps:
#
# 1. the data;
# 2. one exponential, fitted, next to R's `nlme`;
# 3. checking it: the residual patterns, the prediction-corrected VPC and NPDE;
# 4. two exponentials, with three quantities varying between subjects: one of them does not;
# 5. two exponentials, with two varying: the checks pass, and the fit reaches the exact
#    maximum likelihood;
# 6. the two models by cross-validation.
#
# Every step ends with checks, against R's `nlme` and against the exact likelihood maximized
# in R, stored with the repository (`validation/indometh/`).

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tenqsp as tq

import tenqsp_fit as tf

data = pd.read_csv("../examples/indometh.csv")
ref = pd.read_csv("../../validation/indometh/reference.csv")


def reference(model):
    """One reference fit: its estimates by quantity, and its -2LL."""
    r = ref[ref.model == model]
    return r.set_index("quantity").estimate, float(r.m2ll.iloc[0])


print(data.head(4))

# %% [markdown]
# ## 1. The data
#
# One row per measurement: the subject, the time (h) and the concentration (mcg/mL). The dose
# is the same for everyone (25 mg), so it is not in the data: the models below describe the
# concentration directly, as formulas of time.

# %%
fig, ax = plt.subplots(figsize=(5, 3.5))
for _, u in data.groupby("Subject"):
    ax.plot(u.time, u.conc, "o-", ms=3, lw=0.8)
ax.set_yscale("log")
ax.set_xlabel("time (h)")
ax.set_ylabel("indomethacin (mcg/mL)")
plt.show()

# %% [markdown]
# On a log scale one exponential is a straight line. These curves bend: steep for the first
# hour, then flatter. Suppose we fit one anyway.
#
# ## 2. One exponential
#
# The concentration is A·exp(−k t), with k = exp(lrc) so that k stays positive, as
# Pinheiro and Bates write it. A and lrc vary between subjects (normal); the error is
# additive. No differential equation: the model is a formula of `t`
# ([models given by formulas](../guide/estimates.md#models-given-by-formulas)).

# %%
ONE = """model one_exponential
param A = 2.8, lrc = 0.3
observable conc = A*exp(-exp(lrc)*t)
"""


def problem(name, model_text, estimates):
    p = tf.Problem.from_text(
        f"fit {name}\nunit ID\nobserve conc = DV\n" + estimates
        + "error conc ~ additive(0.1)\nmethod laplace\noptions starts=4 seed=1 progress=none\n",
        model=tq.Model.from_text(model_text),
    )
    p.data(data, ID="Subject", TIME="time", DV="conc")
    return p


one = tf.fit(problem("one_exponential", ONE, "estimate A ~ normal(mean=2.8, sd=0.4)\n"
                          "estimate lrc ~ normal(mean=0.3, sd=0.1)\n"))  # fmt: skip
print(one)

# %% [markdown]
# The estimates are as `nlme` finds them by maximum likelihood (below). `laplace` (FOCE-I)
# and `nlme` (Lindstrom and Bates) approximate the likelihood differently where lrc, which
# enters the model nonlinearly, varies between subjects; here the two agree to 0.01 in −2LL.
#
# The doctor already has a warning: **residual patterns**. At 4 h and from 6 to 8 h the
# observations lie above the predictions, in every subject. That is the slow second phase
# that one exponential cannot follow.

# %%
nl, nl_m2ll = reference("one exponential, nlme")
est = one.table().set_index("quantity")
print(f"-2LL: tenqsp-fit {one.m2ll:.3f}, nlme {nl_m2ll:.3f}")
for q, r in (("A.mean", "A"), ("lrc.mean", "lrc"), ("A.sd", "A.sd"), ("lrc.sd", "lrc.sd"),
             ("conc.additive", "conc.additive")):  # fmt: skip
    print(f"{q:14s} {est.loc[q, 'estimate']:.4f}  nlme {nl[r]:.4f}")
    assert abs(est.loc[q, "estimate"] - nl[r]) <= max(0.1 * abs(nl[r]), est.loc[q, "SE"])
assert abs(one.m2ll - nl_m2ll) < 0.1
patterns = [f for f in one.doctor().findings if f.check == "residual patterns"
            and f.severity == "warning"]  # fmt: skip
assert patterns, "the doctor should see the misfit"

# %% [markdown]
# ## 3. Checking it
#
# Three checks, each from simulations of the fitted model
# ([checking the model](../guide/checking.md)):
#
# - **residual patterns**, which the doctor ran: the residuals grouped by time and by the
#   prediction;
# - **the prediction-corrected VPC**: the data's percentiles over time against those of 200
#   simulated studies;
# - **NPDE**: each measurement against its own 1000 simulations, decorrelated within each
#   subject; standard normal under the model.

# %%
one.patterns().plot()
plt.show()

# %%
v = one.vpc(corrected=True)
plt.show()

# %%
nd = one.npde()
print(nd.tests)
nd.plot()
plt.show()

# %% [markdown]
# All three say the same. In the VPC the data's median lies above its simulated band at 2
# and 3 h, and the data's 5th percentile lies above its band from 2 h on: the model's late
# concentrations fall too low. NPDE's mean is 0.42, not 0, and the global test rejects the
# model (p < 0.001): the measurements are, on the whole, above what the model predicts.

# %%
p_one = float(nd.tests[nd.tests.test == "global"].p.iloc[0])
assert p_one < 0.01
late = v.table[v.table.time >= 2]
assert (late["obs p5"] > late["sim p5 hi"]).all()

# %% [markdown]
# ## 4. Two exponentials, three quantities varying
#
# The second phase gets its own exponential:
# conc = A1·exp(−exp(lrc1)·t) + A2·exp(−exp(lrc2)·t). Pinheiro and Bates first let A1, lrc1
# and A2 vary between subjects, and lrc2 not.

# %%
TWO = """model two_exponentials
param A1 = 2.8, lrc1 = 0.8, A2 = 0.5, lrc2 = -1.3
observable conc = A1*exp(-exp(lrc1)*t) + A2*exp(-exp(lrc2)*t)
"""
three = tf.fit(problem("two_three_varying", TWO, "estimate A1 ~ normal(mean=2.8, sd=0.5)\n"
                            "estimate lrc1 ~ normal(mean=0.8, sd=0.15)\n"
                            "estimate A2 ~ normal(mean=0.5, sd=0.1)\n"
                            "estimate lrc2 = -1.3\n"))  # fmt: skip
print(three)

# %% [markdown]
# The doctor finds that **lrc1 does not vary** between these six subjects: its spread is
# near 0, its curvature is flat (a ridge along a spread of 0 is a boundary), and the subjects'
# own lrc1 are all shrunk to the typical value. What to do: let it be the same in everyone.
#
# `nlme` from its usual starting values stops elsewhere: lrc1 varying with an SD of 0.16, and
# a −2LL 3 higher. That is a local optimum, not the maximum. Started from these estimates,
# `nlme` also finds a spread of 0.

# %%
nl3, nl3_m2ll = reference("biexponential, A1 lrc1 A2 vary, nlme")
sd_lrc1 = float(three.table().set_index("quantity").loc["lrc1.sd", "estimate"])
print(f"lrc1.sd: tenqsp-fit {sd_lrc1:.2g}, nlme {nl3['lrc1.sd']:.3f}; -2LL {three.m2ll:.2f} "
      f"against nlme's {nl3_m2ll:.2f}")  # fmt: skip
assert sd_lrc1 < 0.01 and three.m2ll < nl3_m2ll - 2
assert any(f.check == "spread near 0" for f in three.doctor().findings)

# %% [markdown]
# ## 5. Two exponentials, A1 and A2 varying
#
# lrc1 is now one value for all.

# %%
two = tf.fit(problem("two_exponentials", TWO, "estimate A1 ~ normal(mean=2.8, sd=0.5)\n"
                          "estimate lrc1 = 0.8\n"
                          "estimate A2 ~ normal(mean=0.5, sd=0.1)\n"
                          "estimate lrc2 = -1.3\n"))  # fmt: skip
print(two)

# %% [markdown]
# No warning: no residual pattern, no boundary. The checks agree:

# %%
nd2 = two.npde()
print(nd2.tests)
two.vpc(corrected=True)
plt.show()
p_two = float(nd2.tests[nd2.tests.test == "global"].p.iloc[0])
assert p_two > 0.05
assert not [f for f in two.doctor().findings if f.severity != "note"]

# %% [markdown]
# **Is this the maximum likelihood?** A1 and A2 enter the model linearly, so each subject's
# measurements are exactly multivariate normal: the likelihood can be written out and
# maximized directly, which the reference script does in R (`optim`, three starts). For such
# a model FOCE-I is exact, and tenqsp-fit lands on the same estimates.
#
# `nlme` stops 0.74 above that minimum: tenqsp-fit's −2LL at `nlme`'s estimates is `nlme`'s
# own value, so both compute the same likelihood, and `nlme`'s alternating algorithm ends
# before the maximum (tighter tolerances make it fail with "step halving factor reduced below
# minimum").

# %%
exact, exact_m2ll = reference("biexponential, A1 A2 vary, exact")
nl2, nl2_m2ll = reference("biexponential, A1 A2 vary, nlme")
est = two.table().set_index("quantity")
names = {"A1.mean": "A1", "A1.sd": "A1.sd", "lrc1": "lrc1", "A2.mean": "A2", "A2.sd": "A2.sd",
         "lrc2": "lrc2", "conc.additive": "conc.additive"}  # fmt: skip
print(f"{'':14s} {'tenqsp-fit':>10s} {'exact (R)':>10s} {'nlme':>10s}")
for q, r in names.items():
    print(f"{q:14s} {est.loc[q, 'estimate']:10.4f} {exact[r]:10.4f} {nl2[r]:10.4f}")
    assert abs(est.loc[q, "estimate"] - exact[r]) < 2e-3 * max(1.0, abs(exact[r]))
obj = tf.objective(two.problem)
at_nlme = float(obj(np.array([nl2[names[n]] for n in two.names])))
print(f"-2LL: tenqsp-fit {two.m2ll:.4f}, exact maximum {exact_m2ll:.4f}; at nlme's estimates "
      f"{at_nlme:.4f} (nlme: {nl2_m2ll:.4f})")  # fmt: skip
assert abs(two.m2ll - exact_m2ll) < 1e-3
assert abs(at_nlme - nl2_m2ll) < 1e-3

# %% [markdown]
# ## 6. The two models by cross-validation
#
# How well does each model predict a subject it was not fitted to? `result.loo()` holds out
# each subject in turn (PSIS-LOO: importance weights, and an exact refit for a subject whose
# Pareto k is above 0.7) and sums the log predictive densities, the elpd. Higher is better;
# `compare` gives the difference with its SE from the subjects' paired differences.

# %%
loo_one, loo_two = one.loo(), two.loo()
print(loo_two)
cmp = loo_two.compare(loo_one)
print(cmp)

# %% [markdown]
# Two exponentials predict a new subject better, by more than twice the SE of the difference.
# With six subjects the SE is wide, and a difference within it would not decide between the
# models: here the checks of step 3 decide already.

# %%
diff, se = -float(cmp.elpd_diff.iloc[1]), float(cmp.se_diff.iloc[1])
assert diff > 2 * se, (diff, se)

# %% [markdown]
# ## What to take from this
#
# - A fit that converges is not a model that fits: **check it**. The doctor's residual
#   patterns run with every fit; the VPC, NPDE and cross-validation cost seconds here.
# - Read the doctor before the estimates: a spread at 0 is a finding, not a result.
# - Start from more than one place. `nlme`'s usual starting values gave a worse optimum in
#   step 4, and its stopping rule left 0.74 in −2LL in step 5.
