# %% [markdown]
# # Tutorial 9: what the data determine, and what to measure next
#
# Bacteria in a flask with a lytic phage, counted every half hour for six hours — and only
# the bacteria counted, no phage plates. The model tracks infected cells by their
# **infection age**, so it is a partial differential equation in age next to ordinary ones;
# it is the model of the [QSP quickstart](../start/quickstart-qsp.md), and the data are
# synthetic, so the true values are known.
#
# This fit does not settle what the phage do, and the tutorial is about everything that
# follows from that, in seven steps:
#
# 1. the fit as the file writes it — and why its estimates must not be read;
# 2. finishing it, which changes the diagnosis;
# 3. how wide the interval for k really is: the profile likelihood;
# 4. would any bacteria counts have done? the rank check;
# 5. what would fix it: `remedies()`;
# 6. the thing the experiment was asking is determined anyway: named predictions;
# 7. is any of it the age grid's doing? the grid audit.
#
# Steps 3 to 7 need no new data, and only the grid audit solves the model again.
#
# The age axis is put on 40 cells here, coarser than the example file's 100, so that the
# page runs in a few minutes. Step 7 audits exactly that choice.

# %%
import matplotlib.pyplot as plt
import tenqsp as tq

import tenqsp_fit as tf

TRUE = dict(g=1.0, k=5e-8, beta=50.0, tau=0.5)

# %% [markdown]
# ## 1. The fit as written
#
# `infection_age_bacteria.tq` is the model with the phage rows ignored. Two named
# predictions are added — the questions the experiment was really asking: how far down the
# count goes, and when.

# %%
text = (
    open("../examples/infection_age_bacteria.tq", encoding="utf-8")
    .read()
    .replace('data "', 'data "../examples/')
)
text = text.replace("n=100", "n=40")  # a coarse age grid, audited in step 7
text = text.replace("method optimize", "predict nadir = log10(min(bact)) from 0 to 6\n"
                                       "predict t_nadir = tmin(bact) from 0 to 6\n"
                                       "method optimize")  # fmt: skip
head, fit_text = text.split("fit timekill_bacteria")
model = tq.Model.from_text(head)


def problem(extra=""):
    p = tf.Problem.from_text(("fit timekill_bacteria" + fit_text).replace(
        "options rtol=1e-8", "options rtol=1e-8 " + extra), model=model)  # fmt: skip
    p._options["progress"] = "none"
    return p


stopped = tf.fit(problem())
print(stopped)

# %% [markdown]
# **Read the status before the numbers.** It says `max iterations`: the optimizer ran out of
# steps. The doctor makes it a problem, in those words — "the estimates are where it
# stopped, not a minimum". Whatever the table says about k and beta, it is not the fit's
# answer, because the fit has no answer yet.
#
# The table also shows why it ran out: k and beta have RSEs around 100 % and move together
# with a correlation of −0.96. The optimizer is walking along a valley in which −2LL hardly
# changes, and 200 steps were not enough to reach the end of it.

# %%
assert "max iterations" in stopped.status
assert any(f.check == "convergence" for f in stopped.doctor().findings)

# %% [markdown]
# ## 2. Finishing the fit
#
# The doctor's first suggestion is more iterations. Ten times as many:

# %%
result = tf.fit(problem("maxiter=2000"))
print(result)

# %% [markdown]
# Now it converges, at a lower −2LL, and **the diagnosis has changed**. The walk down
# the valley ended with `tau`, the delay before an infected cell bursts, pushed to zero, and
# the doctor now reports a ridge: `tau` is not determined at all. k and beta are still
# weakly determined and now correlate −0.99.
#
# This is why a fit that stopped early must not be interpreted, even to say what is wrong
# with it: the unfinished fit reported no ridge, and would have sent us looking for the
# wrong thing.

# %%
assert "converged" in result.status
assert result.m2ll < stopped.m2ll
ridges = [f for f in result.doctor().findings if f.check == "ridge"]
assert ridges and "tau" in ridges[0].message
print(f"-2LL {stopped.m2ll:.4f} (stopped) -> {result.m2ll:.4f} (converged); "
      f"the doctor's ridge: {ridges[0].message}")  # fmt: skip

# %% [markdown]
# ## 3. How wide is the interval for k?
#
# The standard error describes −2LL near the estimate by its curvature, and the interval it
# gives is symmetric on the estimation scale. A profile looks at −2LL itself: k is held at
# values around its estimate and everything else is refitted at each one.

# %%
prof = result.profile("k", scan=False, points=2)
print(prof)
prof.plot()
plt.show()

# %% [markdown]
# The profile reaches neither end: −2LL is still inside the cut-off at the furthest value
# tried on each side, so the interval prints as `(not reached, not reached)`. The honest
# reading is that these data put **no bound on k** on either side within the range looked
# at — a wider statement than the standard error's interval, which came from the curvature
# at a single point. (The cut-off is the small-sample one, F(1, 5): twelve measurements and
# four parameters.)
#
# ## 4. Would any bacteria counts have done?
#
# The fit says these counts did not determine k, beta and tau. Whether *any* bacteria
# counts could — however many, however exact — is a question about the design, not about
# these 12 numbers, and the rank check answers it from the model alone.

# %%
ident = result.identifiability()
print(ident)

# %% [markdown]
# Rank 4 of 4: **nothing is structurally undetermined**. Dense, exact bacteria counts would
# determine all four quantities, so the ridge is a matter of how much data there is and how
# precise it is, not of the design. That rules out the expensive answer — reparameterizing
# the model — before anyone tries it.
#
# (Two directions are weak at one of the drawn points. There the phage never take off, so
# beta and tau do nothing; that is a statement about those parameter values, not about the
# design.)

# %%
assert not ident.directions  # nothing confirmed structural
assert ident.rank == ident.q

# %% [markdown]
# ## 5. What would fix it
#
# `remedies()` takes each ridge the doctor found and prices every way out, from the Fisher
# information at the estimates: fix the quantity, write a prior on it, or take one more
# sample.

# %%
print(result.remedies())

# %% [markdown]
# ## 6. Are the predictions determined, at least?
#
# A parameter the data do not determine is not always fatal: what a study has to report is
# often a prediction, and a prediction can be well determined where its parameters are not.
# Here the two `predict` lines ask what the experiment was for — how far down the count
# goes, and when.

# %%
# every draw solves the PDE at 1001 times, so a dozen draws here, not the default 200
named = result.predict(summaries=True, n=12)
print(named)

# %% [markdown]
# Not here, and a dozen draws are enough to see it. `nadir` runs over nearly the whole
# range the count can take, and `t_nadir`'s interval covers every hour of the experiment,
# from 0 to 6. The `contraction` column says it outright: 0 or below for both, meaning
# neither interval is any narrower than the prior's.
#
# So the ridge is not harmless. With `tau` at zero and k and beta trading off along their
# valley, the fitted model cannot say when the bacteria bottom out — which was the question.
# A report of these estimates would be a report of nothing.

# %%
tab = named.table.set_index("name")
print(tab[["median", "2.5 %", "97.5 %", "contraction"]].to_string())
assert tab.loc["t_nadir", "contraction"] < 0.05  # no narrower than the prior
assert tab.loc["nadir", "contraction"] < 0.05
assert tab.loc["t_nadir", "2.5 %"] == 0 and tab.loc["t_nadir", "97.5 %"] == 6  # the whole window

# %% [markdown]
# ## 7. Is any of it the age grid's doing?
#
# Infected cells live on an axis of infection age, here on 40 cells. A coarse grid gives
# slightly wrong predictions, and a fit absorbs that error into its estimates, exactly as a
# misspecified model would. The grid audit solves the model again on a grid twice as fine
# and reports whether anything that matters moves.

# %%
# refit=True fits the model again on the refined grid, to see whether the estimates move
audit = result.grid_audit(draws=3, refit=True)
print(audit)

# %% [markdown]
# The audit flags the grid on three counts: a prediction moves by 1.6 residual SD at one
# measurement, the −2LL moves by 2.2, and the gradient's change would move an estimate by
# half a standard error. So 40 cells are too coarse to report a −2LL from, or to compare
# models with.
#
# And yet `refit=True` fitted the model again on 80 cells, and every estimate moved by at
# most 0.1 SE — the report says so in as many words: *the estimates stand*. Both are true,
# and they are not in conflict. The valley this fit walks is set by the data, not by the
# grid, so the estimates survive a change that the likelihood value does not.
#
# **This is why a PDE's grid is audited before its results are read**, not after. Had the
# estimates moved, everything above would have had to be done again on a finer grid.
#
# TenQSP's own note explains why: with `sharp` the solver follows the bursting front cell by
# cell, and the front crosses a cell in 0.02 time units.

# %%
assert audit.flagged  # the grid is flagged
assert "the estimates stand" in str(audit)  # ... and the estimates are not what it threatens
# the library flags a refitted estimate only above 1 SE; here the largest move is 0.1
assert max(abs(m[-1]) for m in audit.moves) < 0.2
#
# ## What to take from this
#
# - **The status line comes before the estimates.** A fit at its iteration limit has no
#   answer to interpret, and here the unfinished fit also gave the wrong diagnosis: no
#   ridge, where the finished one has one.
# - **A standard error is a local description.** The profile said these data bound k on
#   neither side; the standard error's interval did not say that.
# - **Separate "this data did not determine it" from "no such data could".** The rank check
#   makes that distinction, and it decides between collecting more data and changing the
#   model — here, collecting more.
# - **Check the predictions too.** They are sometimes determined where the parameters are
#   not; here they were not, which is what makes this fit unreportable rather than merely
#   imprecise.
# - **On a PDE, audit the grid first** — and read which conclusion it threatens. Here the
#   −2LL and the predicted curve move and the estimates stand, so the estimates above may
#   be read and a likelihood comparison may not.
