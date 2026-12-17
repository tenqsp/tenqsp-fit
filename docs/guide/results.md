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
and use a [profile](#profile-likelihood) for what the data say about it.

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
| `result.shrinkage` | `{parameter: shrinkage}` (`laplace`) |
| `result.starts` | one row per start: its −2LL, steps, status, where it started and where it ended |
| `result.trace` | every step of every start: start, iteration, −2LL and the values |
| `result.doctor()` | the doctor's findings (`.table()` as a DataFrame) |
| `result.patterns()` | residual patterns: where the fit misses the data systematically |
| `result.loo()` | leave-one-out cross-validation (PSIS-LOO) with LOO-PIT (below) |
| `result.compare_designs({...})` | expected standard errors under candidate designs (`tf.design(...)`; [comparing designs](doctor.md#comparing-designs)) |
| `result.grid_audit()` | for a PDE model: the model solved again on a finer grid ([grid audit](doctor.md#the-grid-audit-pde-models)) |
| `result.remedies()` | for each ridge: what fixing a quantity, a prior on it, or one more sampling time would give ([remedies](doctor.md#remedies-and-their-consequences)) |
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
| `result.vpc()` | the visual predictive check (below) |
| `result.npde().plot()` | normalised prediction distribution errors: QQ plot, histogram, against TIME and PRED (below) |
| `result.plot_trace()` | the path of the fit: −2LL and each quantity against the step, one line per start, the best dark; a quantity whose path spans more than a factor 10 is on a log axis |
| `result.plot_waterfall()` | each start's final −2LL above the best, sorted: a flat step at the bottom shows how many starts reached the best fit, a staircase shows several optima (an example is in the [QSP quickstart](../start/quickstart-qsp.md)) |
| `result.plot_diagnostics()` | goodness of fit, the VPC and the path of the fit in one figure |
| `result.plot_diagnostics(panels="identifiability")` | the profiles, the eigenvalue spectrum, the rank check's directions and the prior-to-posterior contraction ([identifiability panels](doctor.md#the-identifiability-panels)) |

```python
result.plot_individual(units=[1, 2, 3, 4])
```

![Each unit's data and curves](../images/guide_theoph_individual.png)

### The visual predictive check

```python
v = result.vpc()      # n=200, seed=0, bins=None, percentiles=(5, 50, 95), interval=0.95, log=False,
                      # rtol=None, atol=None (the fit's solver tolerances), by=None, groups=None,
                      # corrected=False, blq=None, conditional=False
v.figure              # the plot
v.table               # the numbers
```

The data are simulated `n` times with the same design (doses, times, censoring limits): each
simulated study draws new units from the estimated distributions (and their correlations)
and residual errors from the error model. The data's percentiles over time are drawn over
bands: for each percentile, the `interval` of that percentile across the simulated studies.
A study whose model does not run is left out and counted in the title.

**Bins.** By default the bins are the distinct times when there are 12 or fewer (a designed
study), otherwise 8 bins with equal numbers of measurements. `bins=5` makes 5 equal-count
bins; `bins="distinct"` gives each distinct time its own bin; `bins=[0, 1, 2, 4, 8, 24]`
gives the edges. A time on an edge is in the bin above it, and times outside the edges are in
the first or last bin.

**Prediction correction.** When the design varies within a bin (several doses, covariates
that change the typical curve), a bin mixes measurements that the model expects to differ, and
its percentiles show that mixture rather than the variability. `result.vpc(corrected=True)`
corrects for it, as PsN's `-predcorr` and the R package vpc do (Bergstrand et al. 2011). Each
measurement and each simulated value is multiplied by PRED_bin / PRED, where PRED is the
typical unit's prediction at that measurement (at the estimates) and PRED_bin the median PRED
in its bin. On a link observed on a log scale (`observe log(conc) = LNDV`), PRED_bin − PRED is
added instead. A value whose PRED is 0 (a measurement before the first dose) is left as it
is. The title says "prediction-corrected", and the points drawn are the corrected data.

**By group.** When the units differ by design (dose groups, studies), one set of percentiles
over all of them mixes the groups: the spread between the 5th and 95th percentiles is then
mostly the difference between the groups, not the variation within them.
`result.vpc(by="GROUP")` draws one row of panels per value of a data column, each with its
own time bins and percentiles, and `v.table` gets a `GROUP` column. The value is read from
each measurement's row, so a column that changes within a unit works too.

- `by=["DOSE", "SEX"]`: one stratum per combination of the columns' values.
- `by="WT", groups=3`: a continuous column cut into 3 groups with equal numbers of
  measurements, at its terciles a and b; the panels say `WT < a`, `WT a-b` and `WT >= b`.
- `by={"WT": [60, 80]}`: cut at the given points; `by={"WT": [60, 80], "SEX": None}` mixes
  cut and categorical columns.

12 strata at most. `tf.prior_predictive(problem, by=..., groups=...)` does the same before
fitting.

**Censored measurements.** A link with `censor` is drawn as PsN and the R package vpc draw
it. A percentile of the data that falls below the limit is not known, and is not drawn (nor
is a simulated one, with prediction correction); the limit is the dotted line. Next to each
VPC panel, a second panel shows the fraction of measurements below the limit per bin: the
data's (line) against the simulated median (dashed) and `interval` (band). `v.table` gets
`obs below`, `sim below`, `sim below lo` and `sim below hi`. `blq=False` leaves the second
panel out. With prediction correction, a value is below its limit before the correction, and
is not corrected.

![VPC by dose group, with the fraction below the limit](../images/vpc_by_dose_blq.png)

Three dose groups of 10 subjects and a limit of 0.5 (`docs/examples/vpc_options.py`). In
each group the data's 5th percentile disappears where more than 5 % of the measurements
are below the limit. Pooled over the groups and prediction-corrected, all 30 subjects share
one panel:

![Prediction-corrected VPC](../images/vpc_corrected.png)

**Conditional.** `result.vpc(conditional=True)` keeps the data's own units instead of drawing
new ones: each simulated study draws every unit's scores from their distribution given that
unit's data, then residual errors. After `method laplace` that distribution is a normal at the
unit's conditional mode, with the inverse of its FOCE-I curvature as covariance; after
`method saem`, the same centred at the conditional mean from its chains; after `method nuts`,
each study takes one posterior draw, its quantities and its units' scores together. Holding
each unit at its mode (its EBE) instead would leave out how uncertain the unit's parameters
are, and give too narrow a band for a unit with few measurements. A conditional VPC checks
the structural and error models given the units; the default checks the distribution of the
units as well. The title says "conditional VPC (each unit's own parameters)" and
`v.conditional` is `True`.

The simulations run at the fit's solver tolerances (`options rtol`, `atol`). A fit set to
`rtol=1e-10` for the last digits of −2LL makes every simulated study that much slower, though
the VPC's spread comes from the residual and between-unit variation, far above the solver's
error. `result.vpc(rtol=1e-6)` runs it at a looser tolerance without rebuilding the model;
the title says so. The figure is in the
[population quickstart](../start/quickstart-population.md#goodness-of-fit-and-the-vpc).

```text
<VPC: 200 simulations, percentiles [5.0, 50.0, 95.0], 8 bins; .table, .figure>
```

### Normalised prediction distribution errors (NPDE)

```python
nd = result.npde()    # n=1000, seed=0, blq="cdf", rtol=None, atol=None
nd.table              # per measurement: unit, TIME, link, DV, PRED, EPRED, pd, npd, npde, CENS
nd.tests              # per link: mean, variance, normality and global tests
nd.plot()             # QQ plot, histogram, npde against TIME and PRED
```

NPDE are computed as in the R package `npde` (Brendel et al. 2006, Comets et al. 2008). The
data are simulated `n` times with the same design and new units, as for the VPC (after
`method nuts`, each simulated study takes a different posterior draw). For each measurement,
`pd` is the fraction of its simulated values below it; under the model it is uniform on
(0, 1), and `npd` = Φ⁻¹(pd) is standard normal. The measurements of one unit are correlated,
so their npd are too. For `npde`, each unit's measurements of one output are first
decorrelated with the mean (`EPRED`) and covariance of their simulated values, the same
transformation applied to the data and to every simulation. Under the model the npde are then
independent and standard normal, so a QQ plot and tests apply. A fraction of 0 or 1 (the
measurement beyond every simulation) is set to 1/(2n) or 1 − 1/(2n), which bounds the npde
at ±3.09 for `n=1000`.

Unlike a VPC, NPDE need no time bins and do not mix dose groups: each measurement is compared
with the simulations of its own design.

`nd.tests` has the R package's tests that the npde are standard normal: mean 0 (t-test),
variance 1 (two-sided chi-square), normality (Shapiro–Wilk), and the global test, 3 times
the smallest of the three p-values. As in the R package, the three p-values are reported
Bonferroni-adjusted (× 3, at most 1). With several links there is a row set per link and one
over all. With hundreds of measurements, small departures are significant. Read the tests
with the plots, which show where the misfit is.

**Censored measurements.** A measurement below its limit has no value to compare. By default
(`blq="cdf"`, the R package's `cens.method = "cdf"`, Nguyen et al. 2017) its pd is drawn
uniformly between 0 and the simulated probability of being below the limit, and a value is
imputed at that quantile of its simulations. Simulated values below the limit are imputed the
same way before the decorrelation. `blq="omit"` leaves censored measurements out (pd and
npde are NaN there).

If the simulated values of a unit have no Cholesky factor (simulations far from the data, or
measurements that repeat each other), its npde are NaN, its npd are kept, and a warning says
for how many units. `result.tables(npde=nd)` adds the EPRED, pd, npd and npde columns to
`sdtab` (and `result.tables(folder, npde=nd)` writes them).

For the theophylline fit of the
[population quickstart](../start/quickstart-population.md#goodness-of-fit-and-the-vpc):

```text
<NPDE: 132 measurements, 1000 simulations; global test p: conc 1.69e-05; .table, .tests, .plot()>
   link       test  statistic         p
0  conc       mean   0.035647  1.000000
1  conc   variance   0.998316  1.000000
2  conc  normality   0.932607  0.000017
3  conc     global        NaN  0.000017
```

The mean and variance are right; the tails are too heavy, and the plot puts them in the
first two hours, the absorption phase.

![NPDE of the theophylline fit](../images/theoph_npde.png)

### Residual patterns

`result.patterns()` groups the residuals by time, time after dose, the prediction, the dose,
the link and the covariates (also data columns the model does not use), and the units'
normal scores by covariate, and says where the fit misses the data systematically. The
doctor runs it at the end of every fit. See
[the doctor](doctor.md#residual-patterns).

## Cross-validation and predictive checks

```python
lo = result.loo()     # held_out=None, draws=400, refit="auto", k=10, samples=100, seed=0
lo.elpd, lo.se        # expected log predictive density (higher is better) and its SE
lo.table              # per held-out group: measurements, elpd, pareto_k, how (PSIS, refit, fold)
lo.pit                # per measurement: its LOO-PIT
lo.compare(other_lo)  # elpd difference with another model of the same data, with its SE
lo.plot_k(); lo.plot_pit()

pp = result.ppc({"Cmax": "max", "Tmax": "tmax"})   # n=200, held_out=None, seed=0
pp.table              # per statistic: data, replicates (median, 90 %), posterior predictive p
pp.groups             # per group and statistic: the data's quantile among its replicates
pp.plot()
```

**What is held out.** Every check says what it holds out, one line in the problem:

```text
held out ID            # a unit: the default when nothing is written
held out observation   # each measurement
held out OCC           # an occasion within a unit (the occasion column)
held out STUDY         # a column whose groups are whole units: a study, a lab
held out experiment    # whole experiments (several experiments in one fit)
```

`held_out=` overrides it for one call. A held-out unit (or study) is predicted as a *new*
unit: for each draw of the population quantities its own parameter values are integrated
out, never taken from its own estimates, which saw its data. That is the question "how well
does the model predict a subject it has not seen". A held-out observation or occasion keeps
its unit's own values (an occasion's own effect is integrated out): "how well does the
model predict a unit's next measurement". The two answer different questions and their elpd
are not comparable with each other; compare models with the same `held_out`.

**PSIS-LOO.** Refitting the model once per held-out group would be exact but slow. Pareto
smoothed importance sampling (Vehtari, Gelman & Gabry 2017) gets the same from one set of
draws: each group's draws are reweighted by one over its likelihood, and the largest
weights smoothed by a generalized Pareto fit. The fit's shape, Pareto k, says whether the
estimate holds: k ≤ 0.7, it does; above, the group changes the fit so much that the draws
of the full fit cannot stand in for the fit without it. Those groups are then refitted
without their data, from the estimates (`refit="auto"`), or, when more groups exceed 0.7
than there are folds (`k=10`), the whole LOO becomes grouped K-fold cross-validation, which
then takes fewer refits.
`refit=True` refits every such group, `refit=False` none (their elpd is then unreliable and
the printout says so). `lo.table.how` says how each group's elpd was computed.

**The draws.** After `nuts`, the posterior draws (thinned to `draws`). After `laplace`,
`saem` or `optimize`, `draws` values from the estimates' normal approximation (a
multivariate t with the covariance of the estimates), weighted by importance sampling to the
likelihood of the data (and the written priors; a flat prior on the estimation scale where
none is written). With parameters that vary between units, a draw's likelihood integrates
every unit's values out, by importance sampling at the units' conditional modes for that
draw (`samples` draws per unit); this is the costly part, about 0.3 s per draw on the 12
theophylline subjects, so about 2 minutes for 400 draws. Refits cost a fit each, and a new
set of draws.

**elpd and p_loo.** `elpd` is the sum over the held-out groups of the log density of each
group's data predicted without it. Its SE is √G × the SD of the groups' terms. `p_loo`, the
log density with every group in minus `elpd`, is the effective number of parameters: near
the number of estimated quantities for held-out units, plus the units' values for held-out
observations. A `p_loo` much larger than that points to groups the model cannot predict.
For NONMEM users: a difference in elpd is on the scale of minus half a difference in OFV
(OFV is −2 log-likelihood), but measured on data each model did not see, so a more flexible
model is not favoured for its flexibility alone.

**LOO-PIT.** Each measurement's probability integral transform under the prediction made
without its held-out group: the share of that prediction below the measurement. Under the
model these values are uniform on (0, 1). `lo.plot_pit()` draws their empirical
distribution minus the uniform with a 95 % band. A curve above the band at low values
means observations below the predictions; an S shape, predictions too wide (the error model
or the spread between units too large); the reverse S, too narrow. A censored measurement's
value is drawn uniformly below the predicted probability of being under its limit.

**Posterior predictive checks.** Statistics of each held-out group's measurements are
computed on the data and on `n` replicate data sets with the same design (doses, times,
covariates): new units for a held-out unit or study, the data's own units (their values
from the fit) for a held-out observation or occasion; statistics are then by unit. The
built-in statistics are `max`, `min`, `tmax` (the time of the largest value), `last`,
`mean` and `auc` (trapezoids), per link; any function of a group's measurements (a frame
with TIME, DV and link) works too: `{"first": lambda d: d.DV.iloc[0]}`. The default is
max, tmax and last. A replicated value below its measurement's limit is reported at the
limit, as the data are. `pp.table` compares the data's median over groups with the
replicates' (a two-sided posterior predictive p-value); `pp.groups` gives each group's
quantile among its own replicates, which should be uniform over groups.

For the theophylline fit of the
[population quickstart](../start/quickstart-population.md) (additive error), and the same
model with a combined error (`docs/examples/loo.py`):

```text
loo: held out ID (12 groups), 400 draws ...
loo: Pareto k > 0.7 for 1 of 12 groups: 1 exact refits, about 87 s (refit=False skips them)
<LOO of theoph_pop: held out ID (12 units (as new units)), 400 draws from the estimates' normal approximation, importance-weighted
 elpd -186.7 (SE 15.4), p_loo 9.8
 Pareto k > 0.7 for 1 units (1): refitted exactly; .table, .pit, .compare(), .plot_k(), .plot_pit()>

>>> loo_comb.compare(loo_add)
         model        elpd         se  elpd_diff    se_diff
0  theoph_comb -199.080273  27.736621   0.000000   0.000000
1   theoph_pop -186.674759  15.438366  12.405514  17.186223
```

`p_loo` 9.8 is near the 6 estimated quantities. Exact refits without each subject give the
same elpd as PSIS within 0.3 for every subject; after `nuts` the LOO is −186.8. The
combined error predicts new subjects no better: the difference, 12.4, is within its SE,
17.2. With observations held out, `p_loo` is 33.3, the 6 quantities and the 24 values of
the 12 subjects. Its LOO-PIT is not uniform (KS p = 0.005): the values gather between 0.4
and 0.8, the observations a little above the middle of their predictions, which are somewhat
too wide. The [NPDE](#normalised-prediction-distribution-errors-npde) find the same fit
wanting in the absorption phase.

![LOO-PIT of the theophylline fit](../images/theoph_loo_pit.png)

```text
<PPC of theoph_pop: held out ID, 200 replicates (new units); 3 statistics, smallest p: Tmax 0.065, C24 0.43, Cmax 0.98; .table, .groups, .plot()>
  statistic  observed  replicated      lo90      hi90      p
0      Cmax     8.465    8.453054  7.128714  9.806643  0.980
1      Tmax     1.135    2.020000  1.525000  3.505250  0.065
2       C24     1.150    1.428744  0.884722  1.887309  0.430
```

The data reach their peak earlier than new subjects of the model do (median Tmax 1.1 h
against 2.0 h), not quite significant with 12 subjects.

![Posterior predictive checks of the theophylline fit](../images/theoph_ppc.png)

The doctor reports on both once they have run: groups with Pareto k > 0.7, a LOO-PIT outside
its band, and statistics outside their replicates (Holm-adjusted over the statistics).

## Profile likelihood

```python
prof = result.profile("ke")
```

The standard error describes −2LL near the estimate by its curvature. A profile looks at −2LL
itself: the quantity is held at values around its estimate and everything else is refitted at
each value. The 95 % interval is where −2LL stays within a cut-off of its minimum.

**The walk.** From the estimate, in steps of `step` on the quantity's estimation scale (by
default half its standard error there; 0.2 without one), on each side until −2LL is past the
cut-off or `points` steps (8) are taken. Each point is refitted from its neighbour. The two
sides run at the same time; the model is compiled once for all points.

**The scan** (`scan=True`, the default). The walk alone sees only the stretch of values around
the estimate. Beyond a hump higher than the cut-off, the data may allow a second, separate
range of values. So the profile goes on past each end of the walk, out to 1/100 and 100 times
the estimate (for a quantity on the log scale; within bounds, near them; for a quantity of any
sign, 20 steps further), in `scan_points` points a side (8), each refitted from its neighbour
and from where the fit's other starts ended. Where the scan finds a dip, it finds the bottom
by golden section; where the dip goes below the cut-off, it finds each end of that piece by
four halvings. `scan_range=(low, high)` sets where the scan ends.

The scan costs time: the theophylline profile of ke takes about 3 minutes with it and under
a minute without. `scan=False` leaves it out.

**At values you choose** (`values=[...]`). `result.profile("ke", values=[0.05, 0.07, 0.1])`
holds ke at those values only: no walk, no scan, and every value is fitted, also past the
cut-off. Each side of the estimate is visited outward from it, every fit starting from the
neighbouring one, so the profile follows one branch of the likelihood. A loop of your own
that fits each value from fixed starts can jump between branches where the likelihood has
two, and draws a zigzag that is not the profile. `points`, `step`, `scan` and `scan_range`
do not apply with `values`.

**At a bound.** A quantity that ended at a bound written for it has no standard error (the
summary and `doctor()` say it is at its bound). If the bound is real (a rate that cannot be
negative, a fraction that cannot exceed 1), the data give a one-sided limit, not an estimate:
the profile goes away from the bound only, on distances from it that grow geometrically up
to the other bound (or 100 times the quantity's start or estimate), and finds where −2LL
crosses the cut-off by halving. The cut-off is the one-sided one, the chi-square quantile at
2 × level − 1 (2.71 for 95 %; Self and Liang 1987). `prof.one_sided` has the limit, and
`doctor()` adds it as a note:

```text
<Profile of ka: estimate 2, 95% one-sided limit: ka at most 2.025 (at its lower bound 2), ...>
[note] ka is at its lower bound 2; the data give ka at most 2.025 (95%, one-sided).
```

Report it as that inequality. If −2LL stays within the cut-off all the way, the profile says
so: the data do not limit the quantity over the range profiled.

While it runs, each point prints a line (not with `options progress=none`):

```text
   profile k = 0.4891: -2LL +0.245 from the best (below the estimate, point 1; 1 s)
   profile k = 0.493: -2LL +0.246 from the best (above the estimate, point 1; 1 s)
   ...
   profile k = 0.2704: -2LL +45.4 from the best (below the estimate, scan 1 of 8; 1 s)
   ...
   profile k = 24.2: -2LL +53.5 from the best (above the estimate, refining; 2 s)
```

**The result** is a `Profile`:

| | What it is |
|---|---|
| `prof.table` | each value held, −2LL, `status` (`estimate`, `scan`, `value` for `values=` or a profile from a bound, or the refit's status) and the other quantities' refitted values |
| `prof.pieces` | each stretch of values within the cut-off, in order; NaN at an end the profile did not reach |
| `prof.interval` | from the lowest to the highest value of the pieces |
| `prof.cut`, `prof.rule` | the cut-off and which rule gave it |
| `prof.repaired` | points that lay above the line between their neighbours and were refitted from the neighbours' fits with a lower −2LL (status `refit` in the table); the doctor reports them |
| `prof.one_sided` | for a quantity at a bound: the one-sided limit (`words` "at most" or "at least", `limit`, the bound `at`, and `profiled to`); else None |
| `prof.better` | a profile point whose −2LL is lower than the fit's by more than 0.01 (the fit missed a better optimum), or None |
| `prof.plot()` | −2LL above the minimum against the value: walk points filled, scan points open, the cut-off dashed, the pieces shaded |

```text
<Profile of ke: estimate 0.08496, 95% interval (0.07669, 0.09387), 36 points; cut-off 3.84 (chi-square, 1 df)>
```

**Pieces.** When the set of values within the cut-off has more than one piece, the data allow
separate ranges of values that they cannot tell apart, and the doctor warns ("profile in
pieces"). Report the whole set: `prof.interval` spans all the pieces. A standard error, which
sees only the optimum it sits in, would understate the uncertainty.

**A better fit.** When a profile point fits better than the estimate, the fit missed an
optimum: the doctor reports it as a problem ("better fit in the profile"), and the cut-off is
then taken from that point. Refit with more starts, or from `prof.better`'s values.

### The cut-off

For large data, the cut-off is the chi-square quantile with 1 degree of freedom: 3.84 at 95 %.
When the residual SD is estimated from few measurements, that gives intervals that are too
narrow. So for individual or pooled data (`method optimize`) with an error-model quantity
estimated (and no likelihood written by hand), the cut-off is the small-sample one:

n log(1 + F / (n − p))

with F the 95 % quantile of the F distribution with 1 and n − p degrees of freedom, n the
measured (not censored) values and p the estimated quantities other than the error model's.
It is the profile-t rule of Bates and Watts (1988), as in R's `confint` for `nls`, and it
approaches 3.84 as n grows. With 7 measurements and one parameter:

```text
<Profile of k: estimate 0.4911, 95% interval (0.4808, 0.5014), 39 points; cut-off 4.84 (small sample: n 7, p 1, F(1, 6))>
```

`level=0.9` gives a 90 % profile set.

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
every [profile](#profile-likelihood) point inside the cut-off: along the profiles already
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
