# Checking the model

Whether the model describes the data: simulations from the fit against the data (the VPC,
NPDE), where the residuals miss systematically (residual patterns), and how well the fit
predicts data it was not fitted to (cross-validation, predictive checks). The doctor runs the
residual patterns at the end of every fit; the others cost simulations or refits and run when
asked. The [passport](doctor.md#the-passport) lists each one computed.

## The visual predictive check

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

## Normalised prediction distribution errors (NPDE)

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

## Residual patterns

Where the fit misses the data systematically. The residuals are grouped by

- **time**, in the VPC's bins (each distinct time when there are 12 or fewer);
- **time after dose**, when some unit has two doses or more;
- **the prediction**, in 8 bins with equal numbers of measurements;
- **the dose** (each unit's first dose amount), and **time within each dose level** (up to 5
  levels). For the latter, each residual is taken from the mean of its time bin over all
  doses, so only a misfit that differs between doses shows there;
- **the link**, with several `observe` lines;
- **covariates**: those the model uses, and the data's columns that it does not use and that
  are constant within each unit (where a missing covariate effect shows). A number with more
  than 5 values is cut into 4 groups with equal numbers of units.

With parameters that vary between units, each unit's normal score (`z(CL)`) is also grouped
by each covariate.

A group is a **warning** when its mean is more than 0.5 SD from 0 (the residuals are
standardised) **and** its p-value, after Holm's correction over every group tested, is below
0.05. Both conditions are needed: with many measurements, a bias too small to matter is
still significant. The p-value comes from a t-test whose standard error is clustered by unit,
so a unit's repeated measurements do not count as independent evidence. Groups with fewer
than 5 measurements or 3 units are not tested. For time and the prediction, the spread is
tested too: the residuals' SD beyond 1.5, or below 1/1.5, with a two-sided chi-square test on
as many degrees of freedom as units. A wrong error model shows there rather than in the mean.

**The residuals.** Without parameters that vary between units, IWRES, which is then the
weighted residual. With them (and after `nuts`), npd from 200 simulations, as `result.npde()`
computes them. Unlike IWRES, npd do not depend on how well each unit's own values are
determined (shrinkage). A run of `result.npde()` with as many simulations is reused. With
`options checks=quick` the doctor uses IWRES, and its note says that shrinkage can then make
patterns appear or hide them.

**What to do** is worked out from the fit itself, not from what the model means. For a
misfit in time, the finding gives the phase (before the peak of the predictions, at it,
after it) and the parameters the predictions in those bins depend on most: the shares of
their elasticities (*p* ∂f/∂*p*, summed over the bins' measurements and weighted by the
residual error), and which of them matter there at least twice as much as over the other
measurements. A covariate pattern in the scores names the covariate and the parameter.

Consecutive time bins that miss in the same direction are one finding. From a study with an
absorption lag and an effect of weight on clearance, fitted without either
(`docs/examples/patterns.py`):

```text
warning  residual patterns: time 0.25–0.5: the observations lie 1.7 SD below the predictions (80 obs, 40 units, p < 0.001) (before the peak of the predictions).
         what to do: the predictions there depend mostly on V (0.50) and ka (0.48), and on ka more than elsewhere (0.48 against 0.20); the part of the model acting through them may be wrong.
warning  residual patterns: time 1.5–4: the observations lie 0.6–0.9 SD above the predictions (160 obs, 40 units, p < 0.001) (around the peak of the predictions).
warning  residual patterns: z(CL) by WT: the units' scores average < 63.9 -0.8, 63.9–79.7 -0.3, 79.7–90.1 +0.3, >= 90.1 +0.9 (p = 0.038).
         what to do: try an effect of WT on CL.
note     residual patterns: npd: checked time, prediction, dose, time within each dose, WT, SEX, z(CL, V, ka) by WT, z(CL, V, ka) by SEX; no other pattern.
```

(The same fit also gets warnings on the spread by time and on the smallest predictions, both
from the missing lag.) `result.patterns()` returns all of it:

```python
p = result.patterns()   # by=None, bins=None, residual="auto", n=200, seed=0
p.table                 # per group: factor, link, group, statistic, n, units, value, se, p, p_holm, pattern
p.data                  # per measurement: the residual and each factor's value
p.plot()                # one panel per factor: the residuals, each group's mean and 95 % interval
```

`by=` adds data columns, including columns that change within a unit (a study, a site, an
assay batch). `residual="iwres"` or `"npd"` overrides the choice. `bins=` sets the time bins
as for the VPC.

![Residual patterns of the fit without a lag and without weight](../images/patterns_oral_lag.png)

The tests have little power with few units: on the 12 subjects of the theophylline
quickstart no group differs, although the NPDE normality test finds tails too heavy. Read
the patterns with the VPC and the NPDE plots.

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

### The doctor's findings

`result.loo()` and `result.ppc()` cost more than a fit's own checks, so the doctor does not
run them. Once you have run them, their findings join the doctor's:

- **Pareto k > 0.7** for some held-out groups (warning): the fit changes much without each
  of them. Such a unit, study or measurement differs from the others: an outlier, a data
  error, or something the model leaves out. The warning says whether their elpd came from
  exact refits or K-fold.
- **LOO-PIT not uniform** (warning, Kolmogorov–Smirnov p < 0.05 over at least 20
  measurements): with the direction, observations above or below the predictions (mean
  PIT), predictions too wide or too narrow (PIT variance against 1/12).
- **A statistic outside its replicates** (warning, Holm-adjusted over the statistics).
- Otherwise a note with the elpd, its SE and p_loo, and one that the statistics are within
  their replicates.
