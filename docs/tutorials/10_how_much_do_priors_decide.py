# %% [markdown]
# # Tutorial 10: how much do the priors decide?
#
# A routine study: twelve subjects, one oral dose of theophylline each, and only four
# samples per subject — before the dose, at about 1 h, at about 4 h and the next morning.
# This is R's `Theoph` data thinned to a sampling schedule a clinic might actually run.
#
# Four samples are enough for clearance and not much for absorption, and that is the usual
# situation. The question this tutorial answers is not "what are the estimates" but **how
# much of each estimate comes from the data and how much from what we assumed**, in five
# steps:
#
# 1. the data, and the fit by maximum likelihood;
# 2. sampling it with the default priors: why it does not converge;
# 3. priors that say what is known, and the fit that follows;
# 4. power-scaling: which quantities are the prior's and which the data's;
# 5. what to report.

# %%
import matplotlib.pyplot as plt
import pandas as pd
import tenqsp as tq

import tenqsp_fit as tf

full = pd.read_csv("../examples/theoph.csv")
rows = []
for _, u in full.groupby("Subject"):
    want = [u.Time.loc[(u.Time - h).abs().idxmin()] for h in (0.0, 1.0, 4.0, 24.0)]
    rows.append(u[u.Time.isin(want)])
data = pd.concat(rows)
model = tq.load("../examples/theoph_pop.tq")
print(data.groupby("Subject").Time.apply(lambda t: [round(x, 2) for x in t]).head(3))

# %% [markdown]
# ## 1. The data and a maximum-likelihood fit
#
# The model is one-compartment with first-order absorption: `ka` and `CL` vary between
# subjects (lognormal), `ke` is one value for all.

# %%
fig, ax = plt.subplots(figsize=(5, 3.4))
for _, u in full.groupby("Subject"):
    ax.plot(u.Time, u.conc, "-", lw=0.4, color="0.75")
for _, u in data.groupby("Subject"):
    ax.plot(u.Time, u.conc, "o", ms=3)
ax.set_xlabel("time (h)")
ax.set_ylabel("theophylline (mg/L)")
ax.set_title("grey: every sample taken; dots: the four kept", fontsize=9)
plt.show()

FIT = """fit sparse
unit ID
doses Dose at t=0 into depot
observe conc = DV
estimate ka ~ lognormal(median=1.5, sdlog=0.5)
estimate CL ~ lognormal(median=0.04, sdlog=0.5)
estimate ke = 0.08
error conc ~ additive(1)
"""


def problem(extra):
    p = tf.Problem.from_text(FIT + extra, model=model)
    p.data(data, ID="Subject", TIME="Time", DV="conc")
    p._options["progress"] = "none"
    return p


ml = tf.fit(problem("method laplace\noptions starts=4 seed=1\n"))
print(ml)

# %% [markdown]
# Clearance is determined to about 6 %, and the absorption rate to about 33 % with an
# interval spanning a factor of four. That is the shape of the problem: the late samples
# pin down elimination, and one sample on the way up says little about how fast the drug
# gets in.

# %%
t = ml.table().set_index("quantity")
print(f"CL.median RSE {t.loc['CL.median', 'RSE %']:.1f} %, "
      f"ka.median RSE {t.loc['ka.median', 'RSE %']:.1f} %")  # fmt: skip
assert t.loc["ka.median", "RSE %"] > 4 * t.loc["CL.median", "RSE %"]

# %% [markdown]
# ## 2. Sampling with the default priors
#
# `method nuts` gives every quantity a prior, written or by default. The default for a
# positive quantity is `lognormal(median=start, sdlog=2)`: 95 % within a factor of 50 of the
# starting value — deliberately vague, so that it says as little as possible.
#
# On these data that is too vague to sample.

# %%
vague = tf.fit(problem("method nuts chains=4 warmup=500 samples=500\noptions seed=1\n"))
print(vague)

# %% [markdown]
# The sampler reports divergences, R-hat above 1.01 for both absorption quantities and an
# effective sample size in the tens where the others are in the thousands: the chains do not
# agree about `ka`. Its posterior interval spans nearly a factor of ten, running up to
# absorption rates no oral drug has.
#
# This is not a failure of the sampler, and it is not too few draws: run the same fit with
# twice the warmup and twice the samples, and `target_accept` raised to 0.95, and it gets
# worse (R-hat 1.08, 41 effective draws, 39 divergences). The data do not determine `ka`,
# so the posterior is whatever the prior allows, and a prior spanning a factor of 50 allows
# a region the chains cannot cover. A maximum-likelihood fit hides this: it reports a mode
# and a curvature there and says nothing about the long tail.

# %%
v = vague.table().set_index("quantity")
lo, hi = v.loc["ka.median", "CI 2.5 %"], v.loc["ka.median", "CI 97.5 %"]
print(f"ka.median: R-hat {v.loc['ka.median', 'R-hat']:.3f}, ESS bulk "
      f"{v.loc['ka.median', 'ESS bulk']:.0f}, 95 % interval {lo:.2f} to {hi:.1f} "
      f"(a factor of {hi / lo:.1f})")  # fmt: skip
assert float(v.loc["ka.median", "R-hat"]) > 1.01
assert int(vague.per_chain.divergences.sum()) > 0
assert hi / lo > 5

# %% [markdown]
# ## 3. Priors that say what is known
#
# Theophylline absorption has been measured many times: an absorption rate near 1.5 /h,
# within a factor of about two, and a spread between subjects of the usual size. Written as
# priors, with `ke` given the prior the example file has always carried:

# %%
PRIORS = """prior ka.median ~ lognormal(median=1.5, sdlog=0.4)
prior ka.sdlog ~ lognormal(median=0.5, sdlog=0.5)
prior ke ~ lognormal(median=0.08, sdlog=0.5)
"""
informed = tf.fit(problem(
    PRIORS + "method nuts chains=4 warmup=1000 samples=1000 target_accept=0.95\n"
             "options seed=1\n"))  # fmt: skip
print(informed)

# %% [markdown]
# R-hat is at most 1.004 and the smallest effective sample size is in the hundreds: the
# chains agree now. One divergence remains, which the doctor still raises — with a
# posterior this flat in `ka` the sampler can slip once; a higher `target_accept` removes
# it, and the estimates do not move when it does.
#
# Note what did **not** happen. `ka.median` moved from 4.3 (default priors) to 2.3, and its
# interval narrowed from nearly a factor of ten to a factor of about two and a half — but
# that narrowing is the prior's doing, not the data's. The next step measures exactly
# that.

# %%
iv = informed.table().set_index("quantity")
assert float(iv.loc["ka.median", "R-hat"]) < 1.01
assert float(iv["ESS bulk"].min()) > 400

# %% [markdown]
# ## 4. Which quantities are the prior's?
#
# A fit with priors raises the question of what they decided. `prior_sensitivity()` answers
# it by power scaling: the posterior draws are reweighted as if the prior, or the
# likelihood, were raised to a power slightly above and below 1, and each quantity's
# sensitivity is how far its distribution moves (Kallioinen et al. 2024, the method of the R
# package priorsense). No refit; it costs seconds.

# %%
sens = informed.prior_sensitivity()
print(sens)

# %% [markdown]
# The three columns say different things:
#
# - **`conc.additive`: likelihood 0.72, prior 0.02.** The residual SD is the data's; its
#   prior could be anything.
# - **`CL.median`: likelihood 0.08, prior 0.005.** Clearance is the data's too. Scaling its
#   prior up or down does not move it.
# - **`ka.median`: prior 0.25, likelihood 0.09** — and `ka.sdlog` the same way round. The
#   absorption quantities move further when the prior is scaled than when the data are.
#   They are the prior's.
#
# The label `prior-data conflict?` is priorsense's, and it is put on any quantity sensitive
# to both. Here the prior sensitivity is nearly three times the likelihood sensitivity, so
# the reading is not that prior and data disagree but that the prior is doing the work —
# which is also what the doctor says in its own words, from a different calculation (the
# posterior SD of `ka.median` is 58 % of the prior's).

# %%
tab = sens.table.set_index("name")
assert tab.loc["ka.median", "prior"] > 2 * tab.loc["ka.median", "likelihood"]
assert tab.loc["CL.median", "likelihood"] > 5 * tab.loc["CL.median", "prior"]
assert tab.loc["conc.additive", "likelihood"] > 0.3
assert any(f.check == "prior and data" for f in informed.doctor().findings)

# %% [markdown]
# ## 5. What to report
#
# The passport collects it: the estimates, the convergence, the priors with their
# sensitivities, and the doctor's findings.

# %%
print(informed.passport())

# %% [markdown]
# ## What to take from this
#
# - **A vague prior is not a neutral one.** With four samples a subject, the default
#   factor-of-50 prior on `ka` left a posterior the chains could not sample; the problem was
#   not the sampler.
# - **Write priors you can defend**, from earlier studies or the literature, and say in the
#   report where they came from.
# - **Then measure what they decided.** `prior_sensitivity()` costs seconds after a NUTS fit
#   and separates the estimates that are the data's (`CL`, the residual SD) from those that
#   are mostly the prior's (`ka`).
# - **Report both kinds, differently.** Clearance here is a result; the absorption rate is
#   an assumption with an interval around it, and a reader deserves to be told which is
#   which.
