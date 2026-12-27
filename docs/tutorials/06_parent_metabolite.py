# %% [markdown]
# # Tutorial 6: a drug and its metabolite, by SAEM
#
# Eighty subjects, one oral dose each, the drug and its metabolite measured in plasma over a
# week; the drug's last values are below the limit of quantification. This is a demo data
# set of Monolix, and Monolix's fit of it by SAEM is stored with it. This tutorial fits the
# same model by `method saem`, in five steps:
#
# 1. the data;
# 2. the model, written as Monolix's;
# 3. the fit by SAEM, next to Monolix's;
# 4. what the data do not determine;
# 5. why the censoring has to be written as Monolix's to compare −2LL.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tenqsp as tq

import tenqsp_fit as tf

# "." marks an empty cell; the file starts with a byte-order mark
data = pd.read_csv("../examples/parent_metabolite.csv", na_values=".", encoding="utf-8-sig")
# Monolix's fit of the same data and model, stored in the repository
ref = pd.read_csv("../../validation/parent_metabolite/reference_monolix.csv")
ref = ref.set_index("parameter")
MONOLIX_M2LL, MONOLIX_M2LL_SE = 8406.01, 0.37  # by importance sampling
print(data.head(4))

# %% [markdown]
# ## 1. The data
#
# One row per dose (`AMOUNT`) or measurement (`OBS`); `OBSID` says which: `1_Cp` the drug
# (the parent), `2_Cm` the metabolite. `CENS` is 1 for a value below the limit of
# quantification: `OBS` then holds the limit (0.1) and `LIMIT` the lowest value it could
# have (0), as Monolix reads them.
#
# Monolix takes each subject's parent values first and its metabolite values after them;
# tenqsp-fit, as NONMEM, wants each subject's rows in time order. A stable sort keeps the
# dose row first.

# %%
data = data.sort_values(["ID", "TIME"], kind="stable")
cp, cm = data[data.OBSID == "1_Cp"], data[data.OBSID == "2_Cm"]
print(f"{data.ID.nunique()} subjects; {len(cp)} parent and {len(cm)} metabolite values; "
      f"{int(data.CENS.sum())} below the limit, all of the parent")  # fmt: skip
print("sampling times (h):", sorted(cp.TIME.unique()))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
for a, d, title in ((ax[0], cp, "parent"), (ax[1], cm, "metabolite")):
    for _, u in d.groupby("ID"):
        a.plot(u.TIME, u.OBS, "-", lw=0.4, color="0.6")
    low = d[d.CENS == 1]
    a.plot(low.TIME, low.OBS, "x", ms=4, color="#d62728", label="below 0.1")
    a.set_yscale("log")
    a.set_xlabel("time (h)")
    a.set_title(title, fontsize=9)
ax[0].set_ylabel("concentration")
ax[0].legend(fontsize="small")
assert data.ID.nunique() == 80 and int(data.CENS.sum()) == 113

# %% [markdown]
# Every subject was sampled at the same times, from 1 hour to 7 days. The parent falls below
# 0.1 from the fourth day on in some subjects; the metabolite stays measurable.
#
# ## 2. The model
#
# As Monolix's: the parent is absorbed into a central compartment with a peripheral one,
# eliminated at rate `k` and turned into the metabolite at rate `Kpm`; the metabolite is in
# a compartment of the same volume `V` and eliminated at rate `km`.

# %%
model = tq.Model.from_text("""
model parent_metabolite
param ka = 0.158, V = 9.664, k = 0.139, k12 = 0.0402, k21 = 0.0437, km = 0.0302, Kpm = 0.1
d_t(depot) = -ka*depot
d_t(centr) = ka*depot - (k + k12 + Kpm)*centr + k21*periph
d_t(periph) = k12*centr - k21*periph
d_t(metab) = Kpm*centr - km*metab
observable Cp = centr/V
observable Cm = metab/V
""")

# %% [markdown]
# The fit, with Monolix's starts: all seven quantities lognormal between subjects, their
# spreads starting at 1, and Monolix's error model `combined1`, whose SD is `a + b·f` (the
# two parts' SDs add; `combined` adds their variances). The censored values lie between 0
# and 0.1: `below 0.1 above 0`. The data come in as a DataFrame (`p.data`), sorted above.

# %%
TEXT = """fit parent_metabolite
unit ID
doses into depot
observe Cp = DV where OBSID == "1_Cp"
observe Cm = DV where OBSID == "2_Cm"
censor Cp where CENS == 1 below 0.1 above 0
estimate ka ~ lognormal(median=0.158, sdlog=1)
estimate V ~ lognormal(median=9.664, sdlog=1)
estimate k ~ lognormal(median=0.139, sdlog=1)
estimate k12 ~ lognormal(median=0.0402, sdlog=1)
estimate k21 ~ lognormal(median=0.0437, sdlog=1)
estimate km ~ lognormal(median=0.0302, sdlog=1)
estimate Kpm ~ lognormal(median=0.1, sdlog=1)
error Cp ~ combined1(1, 0.3)
error Cm ~ combined1(1, 0.3)
method saem
options progress=none
"""


def problem(text=TEXT):
    p = tf.Problem.from_text(text, model=model)
    p.data(data, ID="ID", TIME="TIME", AMT="AMOUNT", DV="OBS")
    return p


# %% [markdown]
# ## 3. The fit by SAEM, next to Monolix's

# %%
r = tf.fit(problem())
print(r)
assert "not at a minimum" not in {f.check for f in r.doctor().findings}

# %% [markdown]
# Three replicates from dispersed starts; the −2LL is computed afterwards by importance
# sampling, with its Monte Carlo SE. Next to Monolix's:

# %%
names = {"ka": "ka", "V": "V", "k": "k", "k12": "k12", "k21": "k21", "km": "km", "Kpm": "Kpm"}
pairs = {f"{n}.median": f"{m}_pop" for n, m in names.items()}
pairs |= {f"{n}.sdlog": f"omega_{m}" for n, m in names.items()}
pairs |= {"Cp.additive": "a1_Cp", "Cp.proportional": "b1_Cp", "Cm.additive": "a2_Cm",
          "Cm.proportional": "b2_Cm"}  # fmt: skip
t = r.table().set_index("quantity")
compare = pd.DataFrame({
    "tenqsp-fit": [r.estimates[q] for q in pairs], "SE": [t.SE[q] for q in pairs],
    "Monolix": [ref.estimate[m] for m in pairs.values()],
    "Monolix SE": [ref.se[m] for m in pairs.values()]}, index=list(pairs))  # fmt: skip
both_se = np.hypot(compare.SE, compare["Monolix SE"])
compare["difference / SE"] = (compare["tenqsp-fit"] - compare.Monolix) / both_se
print(compare.round(4).to_string())
print(f"-2LL {r.m2ll:.2f} ± {r.m2ll_se:.2f}; Monolix {MONOLIX_M2LL:.2f} ± {MONOLIX_M2LL_SE:.2f}")
assert abs(r.m2ll - MONOLIX_M2LL) < 3.84  # below the likelihood-ratio test's 5 % threshold
assert (compare["difference / SE"].abs().dropna() < 2).all()

# %% [markdown]
# The two −2LL differ by about 1, less than 3.84, the likelihood-ratio test's 5 % threshold
# for one parameter: the two fits are equally good. The difference is larger than the Monte
# Carlo error of each because SAEM is stochastic: runs with different random seeds end
# about a unit of −2LL apart on this problem. Every estimate agrees with Monolix's within
# two standard errors of the difference. The error
# model, the metabolite (`km`) and the conversion (`Kpm`) agree closely; the absorption, the
# volume and the parent's elimination (`ka`, `V`, `k`) differ most, and their standard
# errors are about twice Monolix's. The next section shows why, and which are right.
#
# The standard errors come from Louis' formula on the importance draws, as Monolix's come
# from its own draws; the printout says how many draws it took for their Monte Carlo error
# to fall below 10 %.
#
# ## 4. What the data do not determine
#
# Absorption (`ka`, about 0.2 per hour) is about as fast as the parent leaves its central
# compartment (`k + k12 + Kpm`, about 0.24 per hour). With the two rates this close, a
# faster absorption with a slower elimination (and a matching volume) gives nearly the same
# curves: `ka`, `V` and `k` move together along a ridge of −2LL. The estimates' correlations
# (`result.corr`) show it:

# %%
ridge = ["ka.median", "V.median", "k.median"]
print(r.corr.loc[ridge, ridge].round(2).to_string())
assert r.corr.loc["ka.median", "k.median"] < -0.8

# %% [markdown]
# Along the ridge, SAEM and Monolix stopped at different points of the same height.
#
# Which standard errors are right? A likelihood profile answers without a curvature: hold
# one quantity at a value, refit all the others, and see where −2LL rises by 3.84. That
# needs `method laplace` (FOCE-I is close to the exact −2LL here: the printout above shows
# it within 0.3), and takes some minutes per quantity, so it is not run here;
# `validation/parent_metabolite/` records it. The 95 % intervals, with the ones the standard
# errors give:
#
# | | profile | SAEM ± 1.96 SE | Monolix ± 1.96 SE |
# |---|---|---|---|
# | `ka.median` | 0.174 to 0.265 | 0.161 to 0.209 | 0.185 to 0.209 |
# | `V.median` | 10.4 to 16.0 | 9.6 to 12.6 | 11.1 to 12.5 |
# | `k.median` | not reached below, to 0.128 | 0.089 to 0.149 | 0.090 to 0.114 |
#
# The profile intervals are lopsided (the ridge bends) and contain both programs'
# estimates. Monolix's intervals are about a quarter as wide: its standard errors
# understate how little the data say about each of the three. SAEM's are about half as
# wide, closer but still too narrow: no standard error, which assumes −2LL is a parabola,
# can follow a bent ridge. For such quantities, report the profile.
#
# The spreads between subjects are the other thing the data barely determine here. The
# spread of `Kpm` is near 0 (about 0.01): the conversion rate hardly varies between subjects,
# and its standard error is larger than the estimate (an RSE above 200 %). It is not
# determined apart from the spread of `k`: the doctor reports that ridge, and one of the two
# is held with no standard error of its own ("conditional" in the printout), so that the
# other sixteen quantities keep theirs instead of all of them being lost to one flat
# direction. Monolix's estimate of the same spread, 0.02, is as small; its interval reaches 0.
# Fixing it at 0 is a reasonable model, and the doctor prices that remedy.
#
# ## 5. Censoring between 0 and the limit
#
# Monolix's data give each censored value a lower limit, 0: the value lies between 0 and
# 0.1. Without `above 0`, a censored value may be anywhere below 0.1, negative values
# included (M3). Where the prediction is near 0, that interval is about twice as likely, so
# the −2LL is lower, by much more than any difference between the fits:

# %%
m3 = tf.objective(problem(TEXT.replace(" above 0", "")))
both = tf.objective(problem())
gap = float(both(r.x)) - float(m3(r.x))
print(
    f"at the estimates, -2LL of the data given the typical values: {gap:.1f} higher "
    "with the lower limit 0"
)
assert gap > 50

# %% [markdown]
# Both are valid models of censoring; what matters is to compare −2LL only between fits that
# treat the censored values the same way, here as Monolix's data say.
#
# ## What this shows
#
# - `method saem` reaches Monolix's fit of Monolix's demo: the same −2LL, the estimates within
#   two standard errors, the error model and the metabolite to a few percent.
# - Where two rates are close, the data determine a combination of them, not each: the
#   estimates' correlations and the wider standard errors say so.
# - A spread near 0 has no standard error; consider fixing it at 0.
# - `combined1` and `censor ... above` write Monolix's error model and censoring, so −2LL can
#   be compared with Monolix's.
