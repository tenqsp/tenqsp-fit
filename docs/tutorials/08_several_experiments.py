# %% [markdown]
# # Tutorial 8: two experiments, one model
#
# An antibiotic is studied twice. **In broth**, fourteen wells are held at seven static
# concentrations and the bacteria are counted over 24 hours. **In mice**, eighteen animals
# with a thigh infection are given one subcutaneous dose each, six dose levels, and the
# count in the thigh is taken over 24 hours; in one mouse of each group the drug is measured
# in plasma as well.
#
# The killing is a property of the drug and the bug, so it is the same in both. Almost
# nothing else is: bacteria grow faster in broth than in an infected thigh, the capacity is
# not the same, the plate counts have different scatter, and only the mice have
# pharmacokinetics. One fit of both estimates the shared killing from all the data and each
# experiment's own from its own, in six steps:
#
# 1. the data;
# 2. the model, and the fit that says what is shared;
# 3. each experiment on its own: do they agree?
# 4. both in one fit;
# 5. a censored row read as a number: what it costs;
# 6. what dose holds the count down, predicted for a mouse.
#
# The data are synthetic (`docs/examples/make_timekill_thigh.py`), so the true values are
# known and every step checks against them.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tenqsp as tq

import tenqsp_fit as tf

TRUE = dict(Emax=3.5, EC50=1.2, hill=1.8, g_broth=1.4, g_thigh=0.55, CL=0.45, V=0.5, ka=2.5)
broth = pd.read_csv("../examples/timekill_broth.csv")
thigh = pd.read_csv("../examples/timekill_thigh.csv")
print(broth.head(3), thigh.head(3), sep="\n\n")

# %% [markdown]
# ## 1. The data
#
# Two tables, each with its own columns. In broth, `CONC` is the concentration the well is
# held at and `WELL` the unit. In the thigh, `MOUSE` is the unit, `DOSE` the dose given at
# time 0, and `DVID` says whether a row is a count or a drug concentration. In both, `BLQ`
# marks a count at or below the limit the plate can read (10² per mL, log10 2).

# %%
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
for c, d in broth.groupby("CONC"):
    ax[0].plot(d.TIME, d.DV, "o-", ms=3, lw=0.8, label=f"{c:g}")
ax[0].set_title("broth: static concentrations (mg/L)", fontsize=9)
ax[0].legend(fontsize=6, ncol=2)
cfu, drug = thigh[thigh.DVID == "cfu"], thigh[thigh.DVID == "drug"]
for dose, d in cfu.groupby("DOSE"):
    for _, u in d.groupby("MOUSE"):
        ax[1].plot(u.TIME, u.DV, "o-", ms=3, lw=0.8, color=plt.cm.viridis(dose / 32))
ax[1].set_title("thigh: counts, by dose (mg/kg)", fontsize=9)
for _, u in drug.groupby("MOUSE"):
    ax[2].plot(u.TIME, u.DV, "o-", ms=3, lw=0.8)
ax[2].set_yscale("log")
ax[2].set_title("thigh: drug in plasma (mg/L)", fontsize=9)
for a in ax[:2]:
    a.axhline(2, ls=":", color="0.5")
    a.set_ylabel("log10 CFU/mL")
for a in ax:
    a.set_xlabel("time (h)")
plt.show()

print(f"broth: {broth.WELL.nunique()} wells, {len(broth)} counts, "
      f"{int(broth.BLQ.sum())} below the limit")  # fmt: skip
print(f"thigh: {cfu.MOUSE.nunique()} mice, {len(cfu)} counts, {int(cfu.BLQ.sum())} below the "
      f"limit; {len(drug)} drug values in {drug.MOUSE.nunique()} mice")  # fmt: skip

# %% [markdown]
# ## 2. The model and what is shared
#
# One model serves both. The killing is an Emax function of the concentration the bacteria
# see; a switch `use_pk` says where that concentration comes from — the well's static `C`,
# or `centr/V` from the drug's own compartments.

# %%
print(open("../examples/timekill_thigh.tq", encoding="utf-8").read())

# %% [markdown]
# Everything before the first `experiment` line is shared: `Emax`, `EC50`, `hill` and the
# method. Everything after one belongs to that experiment, and is named after it in the
# results: `g@broth`, `g@thigh`, `CL@thigh`, `log10(cfu)@broth.additive`. The broth
# experiment reads its concentration from a column (`C = CONC`); the thigh gets its dose
# from `DOSE` and switches the pharmacokinetics on (`fix use_pk = 1`).
#
# `summary()` says where every quantity comes from before anything is fitted:

# %%
problem = tf.load("../examples/timekill_thigh.tq")
problem._options["progress"] = "none"
print(problem.summary())

# %% [markdown]
# ## 3. Each experiment on its own
#
# Before pooling two experiments, it is worth asking whether they say the same thing. Each
# fits on its own: the same text, one `experiment` section at a time.

# %%
# the file's data lines name the CSVs next to it; this notebook runs one folder away
text = (
    open("../examples/timekill_thigh.tq", encoding="utf-8")
    .read()
    .replace('data "', 'data "../examples/')
)
head, rest = text.split("fit timekill_thigh")
model = tq.Model.from_text(head)
shared, broth_part, thigh_part = ("fit timekill_thigh" + rest).split("experiment ")


def problem_of(*parts):
    p = tf.Problem.from_text(shared + "".join("experiment " + x for x in parts), model=model)
    p._options["progress"] = "none"
    return p


alone = {}
for name, part in (("broth", broth_part), ("thigh", thigh_part)):
    alone[name] = tf.fit(problem_of(part))
    print(f"===== {name} alone\n{alone[name]}")

# %% [markdown]
# Both determine the killing, and they agree: the intervals for `Emax`, `EC50` and `hill`
# overlap, and each covers the true value. They determine it with very different precision.
# The broth wells hold the concentration still at seven known levels, so the potency is
# sharp there (`EC50` to about 3 %). In the mice the concentration rises and falls, each
# animal gives one curve, and the same three quantities have to be read through the
# pharmacokinetics: `EC50` to 8 %, `hill` to 16 %.

# %%
for q in ("Emax", "EC50", "hill"):
    lo, hi = (alone[k].table().set_index("quantity") for k in ("broth", "thigh"))
    print(f"{q:5s} broth {lo.loc[q, 'estimate']:.3f} ({lo.loc[q, 'RSE %']:.1f} %)   "
          f"thigh {hi.loc[q, 'estimate']:.3f} ({hi.loc[q, 'RSE %']:.1f} %)   "
          f"true {TRUE[q]}")  # fmt: skip
    for r in (lo, hi):  # each interval covers the truth
        assert abs(r.loc[q, "estimate"] - TRUE[q]) < 2.5 * r.loc[q, "SE"], q
    assert hi.loc[q, "RSE %"] > lo.loc[q, "RSE %"]  # the mice say less about the killing

# %% [markdown]
# ## 4. Both in one fit
#
# They agree, so one fit of both is justified. It estimates the killing from all 199
# measurements and each experiment's growth, capacity, assay and pharmacokinetics from its
# own.

# %%
result = tf.fit(problem)
print(result)

# %% [markdown]
# The doctor finds nothing but notes. Every estimate is near the truth, and the shared
# killing is sharper than in either experiment alone: pooling helped because the two
# experiments constrain the same three quantities in different ways.

# %%
est = result.table().set_index("quantity")
true = {"Emax": TRUE["Emax"], "EC50": TRUE["EC50"], "hill": TRUE["hill"],
        "g@broth": TRUE["g_broth"], "g@thigh": TRUE["g_thigh"], "CL@thigh": TRUE["CL"],
        "V@thigh": TRUE["V"], "ka@thigh": TRUE["ka"]}  # fmt: skip
for q, v in true.items():
    print(f"{q:10s} {est.loc[q, 'estimate']:9.4g}  true {v:<6g} "
          f"({(est.loc[q, 'estimate'] - v) / est.loc[q, 'SE']:+.1f} SE)")  # fmt: skip
    assert abs(est.loc[q, "estimate"] - v) < 2.5 * est.loc[q, "SE"], q
for q in ("Emax", "EC50", "hill"):  # sharper than either experiment alone
    assert est.loc[q, "RSE %"] <= alone["broth"].table().set_index("quantity").loc[q, "RSE %"]
assert not [f for f in result.doctor().findings if f.severity != "note"]

# %% [markdown]
# The goodness-of-fit and individual plots split by experiment, because the links are the
# experiments' (`log10(cfu)@broth`, `log10(cfu)@thigh`, `drug@thigh`):

# %%
result.plot_gof()
plt.show()

# %% [markdown]
# ## 5. A censored row read as a number
#
# Fifteen broth counts and nine thigh counts fell below the plate's limit. The `censor`
# lines say so, and those rows enter the likelihood as "at most 10²" (the M3 method), not as
# the value 2. Leaving one `censor` line out is an easy mistake and not a harmless one: the
# limit then acts as a floor the model must pass through.

# %%
CENSOR = "censor log10(cfu) where BLQ == 1 below 2\n"
assert CENSOR in thigh_part
bad = tf.fit(problem_of(broth_part, thigh_part.replace(CENSOR, "")))
b = bad.table().set_index("quantity")
print(f"{'':10s} {'with censor':>12s} {'without':>10s} {'true':>8s}")
for q, v in (("Emax", TRUE["Emax"]), ("hill", TRUE["hill"]), ("g@thigh", TRUE["g_thigh"])):
    print(f"{q:10s} {est.loc[q, 'estimate']:12.4g} {b.loc[q, 'estimate']:10.4g} {v:8g}")
print(
    f"the thigh's residual SD: {est.loc['log10(cfu)@thigh.additive', 'estimate']:.3f} "
    f"with the censor line, {b.loc['log10(cfu)@thigh.additive', 'estimate']:.3f} without"
)

# %% [markdown]
# Without the line the model is pulled up to meet rows that only ever said "below the
# limit": the killing comes out weaker than it is (`Emax` 3.14 against 3.42, true 3.5, more
# than four standard errors low), the curve is made steeper to compensate (`hill` 2.05
# against 1.82), and the thigh's residual SD is inflated by half (0.37 against 0.25) because
# the floor cannot be fitted. The fit still converges with standard errors on everything,
# and nothing announces the mistake — not even −2LL, which cannot be compared between the
# two: writing a row as "at most 2" and as "2" makes them likelihoods of different data
# ([Tutorial 6](06_parent_metabolite.ipynb) measures that difference).

# %%
assert b.loc["Emax", "estimate"] < est.loc["Emax", "estimate"] - 4 * est.loc["Emax", "SE"]
assert b.loc["hill", "estimate"] > est.loc["hill", "estimate"] + 2 * est.loc["hill", "SE"]
assert b.loc["log10(cfu)@thigh.additive", "estimate"] > \
    1.4 * est.loc["log10(cfu)@thigh.additive", "estimate"]  # fmt: skip

# %% [markdown]
# ## 6. What dose holds the count down?
#
# A prediction is for a unit of one experiment, which takes that experiment's own values, so
# `experiment=` says which. Here: a mouse given a dose the study did not try.

# %%
times = np.linspace(0, 24, 49)
for dose in (16.0, 32.0, 64.0, 128.0):
    pr = result.predict(regimen=tq.bolus("depot", dose, times=[0]), times=times,
                        outputs=["cfu"], experiment="thigh")  # fmt: skip
    end = pr.table[pr.table.time == 24.0].iloc[0]
    print(f"{dose:6.0f} mg/kg: log10 CFU at 24 h {np.log10(end['median']):.2f} "
          f"({np.log10(end.iloc[-2]):.2f} to {np.log10(end.iloc[-1]):.2f})")  # fmt: skip

# %% [markdown]
# Every dose the study tried lets the bacteria regrow by 24 h: the drug is cleared long
# before then, and the thigh's own growth takes over. To hold the count at the limit of
# detection takes about 128 mg/kg, four times the highest dose given — and that number
# rests on the killing estimated from both experiments, not from the mice alone.

# %%
pr = result.predict(regimen=tq.bolus("depot", 32.0, times=[0]), times=times, outputs=["cfu"],
                    experiment="thigh")  # fmt: skip
assert np.log10(pr.table[pr.table.time == 24.0]["median"].iloc[0]) > 2  # regrowth by 24 h

# %% [markdown]
# ## What to take from this
#
# - **Write one model and say what is shared.** Lines before the first `experiment` are
#   shared; lines after one are that experiment's, and carry its name in the results.
# - **Fit the experiments separately first.** If they disagree, pooling hides it; here they
#   agreed, and pooling sharpened the shared killing.
# - **Each experiment keeps its own assay**, its own units and its own error model — an
#   in-vitro plate count and an in-vivo one are not the same measurement.
# - **Every experiment needs its own `censor` line.** A limit read as a value is a silent
#   bias, not an error.
