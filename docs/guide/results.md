# Results

`tf.fit` returns a result. This page goes through what it holds, with the theophylline fit of
the [population quickstart](../start/quickstart-population.md) as the example
(`method laplace`; an `optimize` fit has the same parts, without the per-unit ones).

```python
import tenqsp_fit as tf

result = tf.fit(tf.load("theoph_pop.tq"))
print(result)
```

```text
theoph_pop: method laplace (L-BFGS-B, FOCE-I), converged; -2LL 353.9837 (132 measurements, 12 units)
starts: 1; 1 at the best fit (within 0.1); redrawn 0; failed runs during the fit 0; 41 s

quantity                  estimate         SE  RSE %   95 % CI                 also
ka.median                   1.6195     0.3207   19.8   (1.099, 2.388)
ka.sdlog                   0.65643       0.15   22.9   (0.4194, 1.027)         cv 73.4 %, var 0.4309
CL.median                 0.039544   0.002353   5.95   (0.03519, 0.04444)
CL.sdlog                   0.16751    0.03643   21.7   (0.1094, 0.2566)        cv 16.9 %, var 0.02806
ke                        0.084964   0.004342   5.11   (0.07687, 0.09392)
conc.additive              0.70777    0.04815    6.8   (0.6194, 0.8087)

shrinkage (1 - SD of the units' scores): ka 0.8 %, CL -0.7 %

doctor: 5 notes
note     determination: condition number of the curvature 39.1; no ridge, every quantity determined within a factor 10.
note     optima: one start: other optima were not looked for.
         what to do: options starts=8 looks from 8 starts.
note     residual patterns: npd: checked time, prediction, dose, Wt, z(ka, CL) by Wt; no pattern.
note     tolerance check: at rtol 1e-08 the -2LL changes by 2.2e-05 and the estimates by less than 0.001 SE; rtol 1e-06 is enough.
note     gradient check: the fit's gradients (differences at fixed modes) agree with differences (at rtol 1e-08) to 0.0014 % (3 directions).
```

## The printout, line by line

**The first line**: the problem's name, the method and the optimizer that ran it, the
status, −2LL, and how many measurements (and units) it is based on.

| Status | Means |
|---|---|
| `converged` | the optimizer's stopping rule was met |
| `max iterations` | the step limit (`options maxiter`, 200 by default) was reached first: the estimates are where it stopped, and the doctor says so as a problem |
| `stopped` | Ctrl-C or `options timeout` stopped it: no standard errors (see [running a fit](running.md)) |
| `failed` | no start ended with a finite −2LL |

**−2LL** is minus twice the log-likelihood, including the constant n log 2π for the n
measured values. NONMEM's objective function value leaves that constant out: OFV = −2LL −
n log 2π. Monolix reports −2LL with it. The constant does not depend on the parameters, so it
changes no estimate, standard error or likelihood-ratio test on the same data.

**The second line**: how many starts ran and how many ended within 0.1 of the best −2LL
(the same optimum); how many starts were drawn again because the model did not run at them;
how many runs of the model failed during the fit (a step the optimizer had to refuse); the
time of the optimization (preparing the model before it and the doctor's checks after it are
not counted).

**The table**: one row per estimated quantity.

| Column | Means |
|---|---|
| `quantity` | the name: a parameter (`ke`), a distribution's parameter (`ka.median`, `ka.sdlog`), or an error model's (`conc.additive`) |
| `estimate` | the value at the best fit |
| `SE` | the standard error, from the curvature of −2LL at the estimates (NONMEM's covariance step, the R matrix) |
| `RSE %` | 100 × SE / \|estimate\| |
| `95 % CI` | the 95 % interval, symmetric on the scale the quantity was estimated on: on the log scale for a positive quantity, so it stays positive and is not symmetric around the estimate |
| `also` | a spread in its other usual forms: for a lognormal's `sdlog`, the CV and the variance (NONMEM's OMEGA); `at its lower bound` for an estimate at a bound |

The scale of each quantity is listed by `problem.summary()` (`scales`).

**An estimate at a bound** written for it (`estimate k = 0.3 in (0.01, 0.4)`; within 1 % of
its own size or the bound's, or of the interval's width if that is smaller) has no standard error or interval: the curvature there does not describe
it, and a likelihood-ratio test against a value on the bound does not follow the usual
chi-square. The other quantities' standard errors are computed with it held at the bound, as
if it were fixed there, and `result.covariance_status` begins with "conditional" and names it.
The doctor warns about it. Report such an estimate as "at the bound",
and use a [profile](determined.md#profile-likelihood) for what the data say about it.

**A quantity not determined apart from others** is held in the same way, after `method saem`:
where one direction of the curvature is one the draws cannot resolve, the quantity it is
mostly made of has no standard error, "conditional" names what it is confounded with, and
every other quantity keeps its own rather than all of them being lost to that one direction.
`result.not_determined` lists them, and the doctor's
[ridge](determined.md#ridges-quantities-the-data-cannot-tell-apart) finding says what would tell them
apart.

**Shrinkage** (with parameters that vary between units): 1 minus the SD of the units' normal
scores, per varying parameter. Near 0, each unit's own values are informed by its own data;
above 30 % the doctor warns that plots of the units' values are unreliable.

**The doctor**: its findings, most severe first. See [the doctor](doctor.md).

When the standard errors could not be computed, a line under the table says why, and the SE,
RSE and interval columns are empty. A `note:` line under the table reports a start that the
`laplace` optimizer ended early, with its reason.

## The same, as data

| | What it is |
|---|---|
| `result.estimates` | `{name: value}` |
| `result.table()` | the table above as a pandas DataFrame (columns `quantity`, `estimate`, `SE`, `RSE %`, `CI 2.5 %`, `CI 97.5 %`, `also`, and `bound`: `lower`, `upper` or empty) |
| `result.se`, `result.cov` | standard errors, and the covariance matrix of the estimates |
| `result.corr` | the correlations of the estimates, one row and column per quantity (after `nuts`, over the draws); the passport adds the eigenvalues of this matrix, as NONMEM's `$COV PRINT=E` |
| `result.m2ll`, `result.status` | −2LL and the status |
| `result.covariance_status` | `"ok"`, or why there are no standard errors |
| `result.not_determined` | quantities held because they are not determined apart from others (`saem`); `result.no_information`, the spreads near 0 |
| `result.shrinkage` | `{parameter: shrinkage}` (`laplace`) |
| `result.starts` | one row per start: its −2LL, steps, status, where it started and where it ended |
| `result.trace` | every step of every start: start, iteration, −2LL and the values |
| `result.doctor()` | the doctor's findings (`.table()` as a DataFrame) |
| `result.patterns()` | residual patterns: where the fit misses the data systematically |
| `result.loo()` | leave-one-out cross-validation (PSIS-LOO) with LOO-PIT (below) |
| `result.compare_designs({...})` | expected standard errors under candidate designs (`tf.design(...)`; [comparing designs](determined.md#comparing-designs)) |
| `result.grid_audit()` | for a PDE model: the model solved again on a finer grid ([grid audit](grid.md)) |
| `result.remedies()` | for each ridge: what fixing a quantity, a prior on it, or one more sampling time would give ([remedies](determined.md#remedies-and-their-consequences)) |
| `result.prior_sensitivity()` | after `nuts`: how much each quantity depends on the priors and on the data ([power scaling](../methods/nuts.md#how-much-the-answer-depends-on-the-priors)) |
| `result.ppc()` | posterior predictive checks with statistics of your choice (below) |
| `result.model()` | the TenQSP model with the fitted values in (below) |

```python
result.table()
```

```text
        quantity  estimate        SE      RSE %  CI 2.5 %  CI 97.5 %                    also
0      ka.median  1.619518  0.320713  19.802978  1.098549   2.387548
1       ka.sdlog  0.656425  0.150018  22.853720  0.419421   1.027354   cv 73.4 %, var 0.4309
2      CL.median  0.039544  0.002353   5.950846  0.035190   0.044436
3       CL.sdlog  0.167511  0.036433  21.749586  0.109372   0.256554  cv 16.9 %, var 0.02806
4             ke  0.084964  0.004342   5.110862  0.076865   0.093916
5  conc.additive  0.707770  0.048153   6.803514  0.619412   0.808733
```

With several starts, `result.starts` shows where each began and ended. From a small `optimize`
fit with `options starts=4 seed=1`:

```text
   start       -2LL  steps     status  k (start)  amount.proportional (start)         k  amount.proportional
0      1 -47.428993     50  converged   0.300000                     0.100000  0.491087             0.045597
1      2 -47.428993     37  converged   0.396185                     0.193706  0.491087             0.045597
2      3 -47.428993     56  converged   0.391385                     0.035040  0.491087             0.045597
3      4 -47.428993     68  converged   0.621627                     0.143219  0.491087             0.045597
```

Start 1 is the values written in the problem; the others are drawn around them with the
`seed` (see [running a fit](running.md#options)).

## Each unit

With parameters that vary between units, `result.individual()` gives each unit's normal
scores (NONMEM's ETAs divided by their SD; the conditional modes, NONMEM's EBEs) and its
values:

```text
   unit     z(ka)     z(CL)        ka        CL        ke
0     1 -0.195645 -2.137339  1.424331  0.027643  0.084964
1     2  0.418646  0.043821  2.131740  0.039835  0.084964
2     3  0.545603  0.141746  2.317006  0.040494  0.084964
```

With [group levels](estimates.md#variability-between-studies-and-sites) each row also has
the unit's group at each level and its groups' scores (`z(CL@STUDY)`), and
`result.group_effects()` gives one row per group and quantity: the level, the group, its
score, its effect on the normal scale (the score times the level's spread) and its units.

After `method saem`, `result.individual(kind="mean")` gives the conditional means from its
chains instead of the modes. After `method optimize` there are no per-unit values: one set
fits all, and `result.individual()` says so.

## The exact −2LL

FOCE-I's −2LL is an approximation. `result.exact_m2ll()` after `method laplace` computes the
−2LL at the estimates by importance sampling around each unit's conditional mode, with its
Monte Carlo standard error and the lowest effective sample size of a unit (with group
levels: of an outermost group, sampled with everything in it):

```text
(355.50, 0.071, 862)
```

The doctor then reports the gap to FOCE-I's −2LL (theophylline: FOCE-I is 1.5 lower). Compare
models by −2LL computed the same way. `method saem` reports this −2LL itself (see
[SAEM](../methods/saem.md)).

## NONMEM-style tables

`result.tables()` returns two DataFrames, `{"sdtab": ..., "patab": ...}`; `result.tables("folder")` also writes them as CSV.

**sdtab**, one row per measurement:

```text
   ID  TIME  link     DV      PRED      IPRED     IWRES  CENS  LIMIT
0   1  0.00  conc   0.74  0.000000   0.000000  1.045537     0    NaN
1   1  0.25  conc   2.84  2.843413   3.660303 -1.158996     0    NaN
2   1  0.57  conc   6.57  5.063290   6.684125 -0.161246     0    NaN
3   1  1.12  conc  10.50  6.802147   9.281487  1.721621     0    NaN
4   1  2.02  conc   9.66  7.332101  10.327774 -0.943489     0    NaN
```

| Column | Means |
|---|---|
| `ID` | the unit (the column named in `unit`; `unit` when none is) |
| `link` | the left side of the `observe` line the measurement belongs to |
| `PRED` | the typical unit's prediction (all normal scores 0) |
| `IPRED` | the unit's own prediction (at its conditional modes); without varying parameters, PRED = IPRED |
| `IWRES` | (DV − IPRED) / sd, with sd from the error model at IPRED |
| `CENS`, `LIMIT` | 1 for a censored measurement, and its limit; a censored measurement has no DV |

**patab**, one row per unit: the normal scores, the varying quantities, the model parameters
the fit sets, and the covariates the fit uses.

```text
   ID     z(ka)     z(CL)        ka        CL        ke
0   1 -0.195645 -2.137339  1.424331  0.027643  0.084964
1   2  0.418646  0.043821  2.131740  0.039835  0.084964
2   3  0.545603  0.141746  2.317006  0.040494  0.084964
3   4 -0.439296 -0.401549  1.213810  0.036971  0.084964
```

## Plots

Each returns a matplotlib figure (or axes), which `.savefig(...)` writes to a file. Plots need
matplotlib.

| Call | Shows |
|---|---|
| `result.plot_gof()` | DV against PRED (with varying parameters) and IPRED, with the line of identity; IWRES against TIME and IPRED, with 0 and ±2. One row per link; censored values are crosses at their limit |
| `result.plot_individual(units=None, ncols=4)` | each unit's measurements with its own curve (solid) and the typical unit's (dashed); `units`, a list of unit ids |
| `result.vpc()` | the visual predictive check ([checking the model](checking.md#the-visual-predictive-check)) |
| `result.npde().plot()` | normalised prediction distribution errors: QQ plot, histogram, against TIME and PRED ([NPDE](checking.md#normalised-prediction-distribution-errors-npde)) |
| `result.plot_trace()` | the path of the fit: −2LL and each quantity against the step, one line per start, the best dark; a quantity whose path spans more than a factor 10 is on a log axis |
| `result.plot_waterfall()` | each start's final −2LL above the best, sorted: a flat step at the bottom shows how many starts reached the best fit, a staircase shows several optima (an example is in the [QSP quickstart](../start/quickstart-qsp.md)) |
| `result.plot_diagnostics()` | goodness of fit, the VPC and the path of the fit in one figure |
| `result.plot_diagnostics(panels="identifiability")` | the profiles, the eigenvalue spectrum, the rank check's directions and the prior-to-posterior contraction ([identifiability panels](determined.md#the-identifiability-panels)) |

```python
result.plot_individual(units=[1, 2, 3, 4])
```

![Each unit's data and curves](../images/guide_theoph_individual.png)

## Checking the model, and what the data determine

The VPC, NPDE, residual patterns, cross-validation and predictive checks are in
[checking the model](checking.md); profile likelihoods, the rank check, remedies and
candidate designs in [what the data determine](determined.md).

## Predictions for a new regimen

```python
import numpy as np
import tenqsp as tq

dose = tq.bolus("depot", 4.0, times=[0, 12, 24])
pred = result.predict(regimen=dose, times=np.linspace(0, 48, 97), outputs=["conc"],
                      name="4 mg/kg q12h", n=200, between_units=True)
pred.table
```

```text
    time output    median     2.5 %    97.5 %  new unit 5 %  new unit 95 %
0    0.0   conc  0.000000  0.000000  0.000000      0.000000       0.000000
12   6.0   conc  5.423255  4.935246  5.876680      3.863374       7.466291
24  12.0   conc  3.255519  2.904252  3.572856      2.354353       4.450498
36  18.0   conc  7.356271  6.628184  8.046278      5.300290      10.222030
...
```

(every twelfth row shown)

| Argument | Means |
|---|---|
| `regimen` | a TenQSP regimen; None: the model's own doses |
| `times` | where to predict |
| `outputs` | observables (default: those the fit measures) |
| `covariates` | the covariate values to predict for, one number each, when the fit uses covariates: `covariates={"WT": 70}` |
| `n` | draws for the interval (200) |
| `between_units` | also a new unit's 90 % range (`new unit 5 %`, `new unit 95 %`) |
| `name` | keeps the prediction in the passport |
| `seed` | the random draws: the same seed, the same prediction |

Before the fit, `tf.prior_predictive(problem, regimen=..., times=...)` makes the same
prediction from the priors (see [the prior predictive check](python.md#a-prior-prediction-for-a-regimen)).

The median and its 2.5–97.5 % interval are the typical unit's. After `optimize` and `laplace`
the interval comes from draws of the estimates from their standard errors and correlations and
is labelled approximate; after `nuts` it comes from the posterior draws. `pred.plot()` draws it
(`log=True` for a log axis); `pred.summary()` says in one line what was predicted:

```text
conc from 0 to 48 (bolus 4 into depot at t = 0; bolus 4 into depot at t = 12; bolus 4 into depot at t = 24); approximate (from the standard errors), 200 draws; with a new unit's 90 % range
```

## Named predictions

Often the question is one number, not a curve: the peak, the area under the curve, the lowest
neutrophil count. A `predict` line names it:

```text
predict cmax = max(conc) from 0 to 24 with dose 4
predict t_max = tmax(conc) from 0 to 24 with dose 4
predict auc24 = auc(conc) from 0 to 24 with dose 4
predict c12 = at(conc, 12) with dose 4
predict above5 = time_above(conc, 5) from 0 to 24 with dose 4
```

| Function | Gives |
|---|---|
| `min(X)`, `max(X)` | the lowest and highest value |
| `tmin(X)`, `tmax(X)` | the time of the lowest and highest value |
| `auc(X)` | the area under the curve (trapezoids) |
| `mean(X)` | the area over the window's length |
| `at(X, t)` | the value at time `t` |
| `time_below(X, c)`, `time_above(X, c)` | the time spent below or above `c` |

`X` is an observable of the model. The functions combine with numbers, `+ - * / ^` and `exp`,
`log`, `log10`, `sqrt`, `abs`: `predict swing = max(conc) / min(conc) from 0 to 24 with dose 4`.

- **The window.** `from ... to ...` sets the window. Without it the window runs from 0 to
  the data's last measurement.
- **The curve.** The typical unit's curve is computed at 1001 times over the window, plus
  every `at` time.
- **The doses.** When the doses come from the data, `with dose 4` gives one dose at time 0
  into the compartment of the `doses` line. Without it the line is refused, because the
  model alone has no dose. For any other regimen, use Python:

  ```python
  tf.summary("trough", "at(conc, 23.9)", regimen=tq.bolus("depot", 4, times=[0, 12]))
  ```

After fitting [theophylline](../start/quickstart-population.md) with these lines:

```python
s = result.predict(summaries=True)   # the problem's predict lines; or a list of names
print(s)
```

```text
named predictions: approximate (from the standard errors), 200 draws
  cmax = max(conc): median 7.211, 95 % 6.455 to 7.936; prior 95 % 0.03933 to 545.7, contraction 0.98
  t_max = tmax(conc): median 1.968, 95 % 1.488 to 2.501; prior 95 % 0.1194 to 24, contraction 0.90
  auc24 = auc(conc): median 86.5, 95 % 77.99 to 94.76; prior 95 % 0.7062 to 2930, contraction 0.98
  c12 = at(conc, 12): median 3.256, 95 % 2.904 to 3.573; prior 95 % 0.0003788 to 70.27, contraction 0.99
  above5 = time_above(conc, 5): median 6.375, 95 % 5.095 to 7.419; prior 95 % 0 to 23.99, contraction 0.90
```

Each named prediction comes with:

- **its median and 95 % interval**, from the same draws as `predict`: posterior after `nuts`,
  approximate (from the standard errors) after `optimize` and `laplace`;
- **the same from the priors**, written or default as under [`method nuts`](../methods/nuts.md);
- **the contraction**: 1 minus the width of the fit's 95 % interval over the prior's. The
  widths are on the log scale when every value is positive. A contraction near 1 means the
  data determine the number, even when the quantities behind it are poorly determined.

`s.table` has the same as columns and `s.draws` has one column per prediction. The passport
lists each one computed.

**Confidence bounds.** After `optimize` and `laplace`, use
`result.predict(summaries=True, bounds="profile")`. It computes each named prediction at
every [profile](determined.md#profile-likelihood) point inside the cut-off: along the profiles already
computed, or, when there are none, along the profiles of the quantities that set the typical
unit's curve, computed first. The lowest and highest values are the bounds:

```text
named predictions: confidence bounds (along the profiles)
  cmax = max(conc): estimate 7.3; bounds 6.728 to 7.896 (26 profile points)
  along the profiles of ka.median, CL.median, ke: the lowest and highest value at the points within the cut-off; bounds, not quantiles
```

These are bounds of a confidence set, not quantiles of a distribution, so the table has no
median and no `draws`.

Before the fit, `tf.prior_predictive(problem, summaries=True)` gives the named predictions
from the priors alone.

## The fitted model

`result.model()` is the TenQSP model with the values of the fit in: every model parameter the
fit estimated, fixed or set by a formula (entries of a table included) holds its value at the
estimates; the rest are as in the model. `.to_text()` writes it at full precision, so the file
simulates the fitted curves without the fit:

```python
fitted = result.model()
open("fitted.tq", "w", encoding="utf-8").write(fitted.to_text())
```

A parameter that varies between units takes its typical value. When values differ between
units (a covariate in a formula), name the unit: `result.model(unit=3)`.

## Save everything

```python
result.save("theoph_run")
```

writes one folder:

| File | Holds |
|---|---|
| `problem.tq` | the model and the fit, as text |
| `data.csv` | the data as read |
| `result.txt` | the printout |
| `estimates.csv` | `result.table()` |
| `fitted_model.tq` | `result.model()`: the model with the fitted values in |
| `starts.csv`, `trace.csv` | each start, every step |
| `sdtab.csv`, `patab.csv` | the NONMEM-style tables |
| `trace.png`, `gof.png`, `individual.png` | the path of the fit, goodness of fit, each unit; `waterfall.png` with several starts |
| `passport.md`, `passport.json` | the [passport](doctor.md#the-passport) |
| `run.json` | what reproduces the run: method, status, −2LL, estimates, options, the SHA-256 of the problem text and of the data as read, versions of tenqsp-fit, TenQSP, JAX, NumPy, pandas, SciPy and Python, platform, time |
| `draws.csv`, `convergence.csv` | after `nuts`: every draw, and the convergence checks |

Two runs with the same `problem.tq` and `data.csv` hashes and the same versions are the same
run.
