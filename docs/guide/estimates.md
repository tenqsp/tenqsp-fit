# Estimates, distributions and error models

This page covers the lines that say what is estimated: `estimate`, `fix`, `correlate`,
formulas, `error`, `likelihood` and `prior`. A model parameter that none of them names keeps
its value from the model; the summary lists those under `from model`.

| Line | Means |
|---|---|
| `estimate ke = 0.08` | one value for all units, estimated from this start |
| `estimate ka ~ lognormal(median=1.5, sdlog=0.5)` | ka varies between units; its median and sdlog are estimated |
| `estimate F = 0.5 in (0, 1)` | one value, kept inside the bounds |
| `estimate n = 2 in (1, inf)` | one value, kept above 1 (`in (-inf, 0)`: below 0) |
| `fix V = 30` | held at 30 (NONMEM's FIX) |
| `correlate ka, CL` | the correlation of ka and CL between units is estimated |
| `CL = CL_pop*(WT/70)^beta` | a model parameter set by a formula, for this fit (NONMEM's $PK) |
| `error conc ~ combined(0.5, 0.1)` | the residual error model, its quantities estimated from these starts |
| `prior ke ~ lognormal(median=0.08, sdlog=0.5)` | a prior on an estimated quantity |
| `prior t_half = log(2)/ke ~ lognormal(median=6, sdlog=0.3)` | a prior factor on a formula of them ([below](#a-prior-on-a-formula)) |

## One value, or varying between units

`estimate ke = 0.08` estimates one value of `ke`, the same for every unit, from the start 0.08.
Several can share a line: `estimate g = 0.8, k = 1e-7`.

`estimate ka ~ lognormal(median=1.5, sdlog=0.5)` makes `ka` vary between units (it needs a
`unit` line and `method laplace` or `nuts`). Each number in the distribution is the start of
an estimated quantity, named after the parameter: `ka.median` (NONMEM's THETA, Monolix's
`ka_pop`) and `ka.sdlog` (the SD of log ka between units; NONMEM's OMEGA is its square). The
results show the spread also as a CV and a variance.

Every argument is named. The families and the ways of writing them are TenQSP's:

| Family | Arguments | Between units | As a prior |
|---|---|---|---|
| `lognormal` | `(median, sdlog)`, `(median, cv)`, `(meanlog, sdlog)`, `(meanlog, cv)`, `(mean, cv)`, `(mean, sdlog)` | yes | yes |
| `normal` | `(mean, sd)`, `(mean, var)`, `(mean, cv)` | yes | yes |
| `logitnormal` | `(median, sdlogit)`: a value in (0, 1), normal on the logit scale | yes | yes |
| `exponential` | `(mean)` or `(rate)` | yes | yes |
| `weibull` | `(shape, scale)` | yes | yes |
| `gamma` | `(shape, rate)`, `(shape, scale)`, `(mean, sd)`, `(mean, var)`, `(mean, cv)` | yes | yes |
| `beta` | `(alpha, beta)`, `(mean, concentration)`, `(mean, var)`, `(mean, sd)`: a value in (0, 1) | yes | yes |
| `boxcox` | `(median, sdlog, power)` | yes | no |
| `student` | `(mean, sd, df)` | yes | no |
| `logstudent` | `(median, sdlog, df)` | yes | no |
| `uniform` | `(lower, upper)` | no | yes |

In a lognormal, `median` is the typical value; `mean` is the arithmetic mean, higher by a
factor exp(sdlog²/2). `gamma(mean, cv=1)` is the exponential; as the CV falls, the gamma
approaches the normal. A beta's `concentration` is alpha + beta (larger: less spread).

### Skewness and heavy tails: `boxcox`, `student`, `logstudent`

When a lognormal does not describe how a parameter spreads between units, three families add
one number, a **shape**, to a location and a spread:

- `boxcox(median=1.5, sdlog=0.5, power=0.5)`: the lognormal with its log-scale effect Box-Cox
  transformed (Petersson et al. 2009, as in NONMEM), `median * exp(((e^eta)^power - 1) /
  power)` with `eta ~ normal(0, sdlog)`. `power=0` is the lognormal; a positive power skews
  further to the right (a long tail of high values), a negative one to the left. `median`
  stays the median.
- `student(mean=20, sd=4, df=5)`: a Student-t with `df` degrees of freedom. Its tails are
  heavier than the normal's, so a few units far from the rest pull the population values
  less. `sd` is its scale, the SD of the normal it approaches as `df` grows (its own SD is
  `sd * sqrt(df / (df - 2))`).
- `logstudent(median=2, sdlog=0.3, df=5)`: positive, a Student-t on the log scale (the
  lognormal with heavier tails).

The shape is estimated like the other numbers, or held: `power=fix(0.5)`, `df=fix(4)`. The
shape is often weakly determined. After the fit, the doctor reports its 95 % interval against
the simpler family it contains (power 0, the lognormal; many degrees of freedom, the normal or
lognormal), and, after `method laplace`, −2LL with the shape at that simpler value and the
other estimates held: at most what estimating the shape gained. `method saem` takes normal,
lognormal and logitnormal only; use `laplace` or `nuts` for the other families.

A family that is not usable where it is written says so:

```text
line 13: prior ka.median ~ student(mean=1, sd=1, df=4)
student is a distribution between units, not a prior; priors are normal, lognormal, exponential, logitnormal, weibull, gamma, beta and uniform.
```

### The scale of each estimate

Every quantity is estimated on a scale where it can take any value, so an optimizer cannot
step outside its range:

| Quantity | Estimated on |
|---|---|
| one value with a positive start, a median, an SD, a CV | the log scale (stays positive) |
| `normal`'s mean, `lognormal`'s meanlog, one value with a start of 0 or below | as is (any sign) |
| `student`'s mean, `boxcox`'s power | as is (any sign) |
| a value with bounds `in (lo, hi)`, a logitnormal's median, a beta's mean | within the bounds (a logit scale) |
| a value with one bound, `in (lo, inf)` or `in (-inf, hi)` | above lo as lo + e<sup>u</sup>, below hi as hi − e<sup>u</sup> |
| a correlation | within (−1, 1) |

A quantity without bounds and with a positive start is therefore estimated on the log scale and
can never become negative. That is right for a rate or a volume, but not for a quantity that may
take either sign (an offset, a shift on a log scale): give it bounds that span zero,
`estimate eta = 0.2 in (-1, 1)`, or a start of 0. Otherwise quantities of the same kind can end
up on different scales depending on the signs of their starts.

The summary lists the scales, and writes each one-value estimate in the long form that shows
its scale: `estimate ke = 0.08` is `ke ~ lognormal(median=0.08, sdlog=0)`, a lognormal that
does not vary. The long form can also be written, to choose the scale:

```text
estimate g ~ normal(mean=0.8, sd=0)
estimate k = 1e-7
estimate tau = 0.4 in (0, 2)
```

```text
estimated  3: g k tau
scales     as is: g; log scale: k; within bounds: tau
one value  g ~ normal(mean=0.8, sd=0)
           k ~ lognormal(median=1e-7, sdlog=0)
           tau = 0.4 in (0, 2)
```

The 95 % intervals of the results are symmetric on these scales: a positive quantity's
interval is wider above the estimate than below.

## Fixed values

- `fix V = 30` holds a model parameter (or a quantity used by a formula) at a value.
- `fix(...)` holds one argument of a distribution or of an error model:
  `lognormal(median=1.5, sdlog=fix(0.6))`, `additive(fix(0.01))`.

`estimate V = fix(30)` is refused with the form to write (`fix V = value`).

## Covariates and formulas

A model parameter can be set by a formula for this fit only, leaving the model unchanged, as
in NONMEM's $PK. The formula uses estimated or fixed quantities, model parameters and data
columns (covariates: read once per unit, or at every time when they change within a unit;
see [the data](data.md#covariates)):

```text
CL = CL_pop*(WT/70)^beta
estimate CL_pop = 0.04
fix beta = 0.75
```

```text
estimated  5: CL_pop ka.median ka.sdlog ke conc.proportional
one value  CL_pop ~ lognormal(median=0.04, sdlog=0)
           ke ~ lognormal(median=0.08, sdlog=0)
fixed      beta=0.75
from model none
formulas   CL = CL_pop*(WT/70)^beta (this fit)
```

A quantity such as `CL_pop` that is not a model parameter is allowed only when a formula of
the fit uses it. A formula the model itself has (`ka = mu` in the model) is listed as
`(model)`; its parameters are estimated directly (`estimate mu = 1`).

A parameter that varies between units can have a formula as its location: the covariate model
of a population fit.

```text
estimate CL_pop = 0.04
estimate CL ~ lognormal(median=CL_pop*(WT/70)^0.75, cv=0.3)
```

Each unit's CL is then lognormal around `CL_pop*(WT/70)^0.75` for its own weight.

## Models given by formulas

A model with no differential equations, its outputs written as formulas of `t` (NONMEM's
`$PRED`), is fitted like any other. No solver runs, so fits are fast and the doctor's
tolerance check is not needed. A dose is a parameter of the formula, set from a data column
by a formula line:

```text
model theoph_sd
param D = 4, ka = 1.6, CL = 0.04, ke = 0.086
observable conc = D*ka*ke/(CL*(ka - ke))*(exp(-ke*t) - exp(-ka*t))

fit theoph_sd_pop
data "theoph.csv" with ID=Subject, TIME=Time, DV=conc
unit ID
D = Dose
observe conc = DV
estimate ka ~ lognormal(median=1.5, sdlog=0.5)
estimate CL ~ lognormal(median=0.04, sdlog=0.5)
estimate ke = 0.08
error conc ~ additive(1)
method laplace
```

On R's theophylline data this gives the same estimates and standard errors as the model
written with equations and a `doses` line, about ten times faster. A `doses` line, or dose
rows in the data, are refused for such a model: there is no state to put a dose into. Several
doses are written into the formula ([TenQSP: models given by
formulas](https://tenqsp.github.io/tenqsp/guide/formulas/)).

## Correlations

`correlate ka, CL` estimates the correlation of ka and CL between units, from 0 (or from
`correlate ka, CL = -0.3`). Three or more names correlate every pair, as NONMEM's BLOCK.

A spread can be shared by several parameters (NONMEM's `SAME`) by naming it and estimating
the name once:

```text
estimate ka ~ lognormal(median=1.5, sdlog=w)
estimate CL ~ lognormal(median=0.04, sdlog=w)
estimate w = 0.4
```

## Variability between occasions

When each unit is studied over several periods (occasions: a dose and its samples, a week of
treatment), a parameter can also differ from one occasion to the next within a unit, as
NONMEM's inter-occasion variability (IOV). Name the occasion column and give the parameter a
spread between occasions:

```text
unit ID
occasion OCC
estimate CL ~ lognormal(median=0.13, sdlog=0.3, sdlog_occasion=0.1)
estimate V ~ lognormal(median=8, sdlog=0.2)        # no spread between occasions
```

Each occasion of each unit then has its own effect, drawn from the same distribution, on top
of the unit's own: on the log scale, \(\log \mathrm{CL}_{ik} = \log \mathrm{median} +
\text{sdlog}\, z_i + \text{sdlog\_occasion}\, \kappa_{ik}\), with \(z_i\) and every
\(\kappa_{ik}\) standard normal and independent (NONMEM's `$OMEGA BLOCK(1) SAME`, one per
occasion; Monolix's IOV). The spread between occasions is estimated like any other spread,
`CL.sdlog_occasion` in the results; it can be fixed, `sdlog_occasion=fix(0.1)`.

| Family | Spread between occasions |
|---|---|
| `lognormal` | `sdlog_occasion` or `cv_occasion` |
| `normal` | `sd_occasion` or `var_occasion` |
| `logitnormal` | `sdlogit_occasion` |

An occasion starts at its first record (a dose or a measurement) in the data; the value
changes there within the unit's one run, and the state carries over from the occasion
before, so a dose still in the body from an earlier occasion is accounted for. A
measurement recorded with the earlier occasion at the same time (a trough sampled before the
dose that opens the next occasion) keeps the earlier occasion's values, as in NONMEM. Within
a unit each occasion is one stretch of time; the occasions need not be numbered from 1, and
units may have different numbers of them ([the data](data.md#occasions)). A formula of the
fit that uses the parameter (`CL_i = CL*(WT/70)^0.75`) changes with it.

`laplace`, `saem` and `nuts` all fit occasions. `result.individual()` gives each unit's
values per occasion (`CL@1`, `CL@2`, ...), and `result.shrinkage` the shrinkage of the
occasion effects (`CL between occasions`), pooled over the occasions the units have. With
occasions, the units run on TenQSP's native backend, as other fits do.

## Variability between studies and sites

When the units come in groups (subjects in sites, sites in studies), a parameter can vary
between the groups of each level as well as between the units. Name the levels, outer to
inner, on a `group` line, and give the parameter a spread at each level that should have one,
named after the level (its column in lower case):

```text
unit ID
group STUDY, SITE
estimate CL ~ lognormal(median=1, sdlog=0.2, sdlog_study=0.2, sdlog_site=0.1)
estimate V ~ lognormal(median=10, sdlog=0.2)       # varies between units only
```

Each group then has its own effect, shared by everything in it: on the log scale,
\(\log \mathrm{CL}_i = \log \mathrm{median} + \text{sdlog\_study}\, \gamma_{s} +
\text{sdlog\_site}\, \gamma_{t} + \text{sdlog}\, z_i\) for unit \(i\) in site \(t\) of
study \(s\), with every \(\gamma\) and \(z\) standard normal and independent (nested random
effects; NONMEM has no direct form for them, Monolix and nlme do). The spreads are estimated
like any other, `CL.sdlog_study` and `CL.sdlog_site` in the results, and can be fixed or given
a prior. A parameter with spreads at the levels and none between units leaves out `sdlog`
(it is then `sdlog=fix(0)`).

| Family | Spread at the level STUDY |
|---|---|
| `lognormal` | `sdlog_study` or `cv_study` |
| `normal` | `sd_study` or `var_study` |
| `logitnormal` | `sdlogit_study` |

There can be any number of levels (`group REGION, STUDY, SITE`). The levels are nested: a
unit belongs to one group of each level, and a group to one group of the level above, so a
site number used in two studies is a data error (give the sites labels of their own). Crossed
levels (the same laboratory serving several studies) are not supported. With [several
experiments](experiments.md), `group experiment, SITE` takes the experiments as the outer
level; the sites of each experiment are then its own, so they may be numbered alike.

```python
fit = tf.fit(tf.load("nested.tq"))
print(fit.estimates)                     # CL.sdlog, CL.sdlog_study, CL.sdlog_site, ...
print(fit.group_effects())               # one row per group: its score and its effect
```

`laplace` integrates each outermost group (a study, with its sites and units) at once; its
cost grows with the units in a study, and with the cube of the groups' effects in one study.
`nuts` samples the groups' effects with the units'. `saem` samples them too, each group's
accepted on its units' data, and learns the typical value from the outermost groups (its
latent values are centred, with a parameter expansion of the M step: see
[SAEM](../methods/saem.md)); its −2LL and standard errors come from importance draws per
outermost group.
The doctor warns about a level with fewer than five groups: the data then say little about
its spread, and a prior or a fixed value is better than an estimate on its own.
`result.individual()` and the tables give each unit's groups and their scores
(`z(CL@STUDY)`), `result.shrinkage` the shrinkage per level (`CL@STUDY`), and the VPC and
`predict` draw a new study's and site's effects for a new unit. The example is
`examples/nested.tq`.

## Parameters per category

A model parameter with one value per category, such as `param k[strain] = {S: 1e-8, R: 1e-10}`
over a categorical axis `strain`, has one entry per category: `k[S]` and `k[R]`; over two
axes, `kp[liver, tissue]`. In a fit each entry is a parameter of its own: it is estimated,
fixed, set by a formula, given a prior or varies between units like any other. Entries not
named keep the model's values. `k[strain]`, with the axis in brackets, names every entry at
once.

| Fit text | What it does |
|---|---|
| `estimate k[strain] = {S: 3e-8, R: 3e-11}` | every category estimated, each from its own start |
| `estimate k[strain] = 1e-9` | every category estimated, all from the same start |
| `estimate k[R] = 3e-11` | one category estimated; S keeps the model's value |
| `fix k[S] = 1e-8` | one category held at a value other than the model's |
| `estimate k[strain] = {S: 3e-8, R: 3e-11} in (1e-14, 1e-5)` | the bounds hold for each entry on the line |
| `estimate kp[organ, sub] = {liver: {vascular: 1, tissue: 2}, gut: {vascular: 1, tissue: 1}}` | over two axes: nested braces, one level per axis |
| `estimate k[R] ~ lognormal(median=1e-10, cv=0.5)` | one category varies between units |
| `prior k[strain] ~ lognormal(median=1e-9, sdlog=3)` | the same prior on each entry |
| `correlate k[S], k[R]` | entries that vary between units, correlated |

In braces every category is given; to estimate some categories only, name them one by one.
Different bounds for different categories go on separate lines:

```text
estimate k[S] = 3e-8 in (1e-10, 1e-6)
estimate k[R] = 3e-11 in (1e-14, 1e-8)
```

The data often cannot tell every category apart. A formula of the fit then gives several
entries one estimate:

```text
k = k_all                  # every strain: one estimate (k[strain] = k_all says the same)
estimate k_all = 1e-9
```

```text
kp[muscle] = kp_ms         # muscle and skin share one estimate
kp[skin] = kp_ms
estimate kp_ms = 1
estimate kp[liver] = 2     # liver its own; the other organs keep the model's values
```

```text
k[S] = kS                  # R as a fraction of S
k[R] = kS*f
estimate kS = 1e-8, f = 0.01
```

In Python the names are the same: `p.estimate("k[strain]", {"S": 3e-8, "R": 3e-11})`,
`p.estimate("k[R]", 3e-11, bounds=(1e-14, 1e-8))`, `p.fix("k[S]", 1e-8)`,
`p.define("k", "k_all")`. The results name entries the same way: `k[R]` in the printout,
in the doctor's messages and in the tables, and `result.profile("k[R]")`.

## A worked example

The theophylline data in NONMEM layout ([the data](data.md#the-nonmem-layout-dose-rows)),
with a covariate on CL, a fixed spread of ka, a correlation, a bounded ke with a prior, and a
combined error:

```text
estimate ka ~ lognormal(median=1.5, sdlog=fix(0.6))
estimate CL_pop = 0.04
estimate CL ~ lognormal(median=CL_pop*(WT/70)^0.75, cv=0.3)
correlate ka, CL
estimate ke = 0.08 in (0.01, 1)
error conc ~ combined(0.5, 0.1)
prior ke ~ lognormal(median=0.08, sdlog=0.5)

method laplace
```

```text
errors     conc ~ combined(0.5, 0.1)   (sd = sqrt(a^2 + (b*f)^2), f = prediction)
varying    ka ~ lognormal(median=1.5, sdlog=fix(0.6))
           CL ~ lognormal(median=CL_pop*(WT/70)^0.75, cv=0.3)
correlated ka, CL (start 0)
estimated  7: ka.median CL_pop CL.cv ke corr(ka,CL) conc.additive conc.proportional
scales     log scale: ka.median CL_pop CL.cv conc.additive conc.proportional; within bounds: ke corr(ka,CL)
one value  CL_pop ~ lognormal(median=0.04, sdlog=0)
           ke = 0.08 in (0.01, 1)
fixed      ka.sdlog=0.6
...
prior      ke ~ lognormal(median=0.08, sdlog=0.5)  (used: the estimates are the posterior mode)
```

The fit (about 40 seconds):

```text
theoph_cov: method laplace (L-BFGS-B, FOCE-I), converged; -2LL 353.6949 (132 measurements, 12 units)
starts: 1; 1 at the best fit (within 0.1); redrawn 0; failed runs during the fit 0; 40 s

quantity                  estimate         SE  RSE %   95 % CI                 also
ka.median                    1.548     0.2839   18.3   (1.08, 2.218)
CL_pop                    0.040212    0.00295   7.34   (0.03483, 0.04643)
CL.cv                      0.23644    0.05199     22   (0.1537, 0.3638)        sdlog 0.2332, var 0.0544
ke                        0.085082   0.003922   4.61   (0.07775, 0.09314)
corr(ka,CL)                -0.1659      0.278    168   (-0.6217, 0.3739)
conc.additive              0.46948     0.1105   23.5   (0.296, 0.7446)
conc.proportional          0.10163    0.02663   26.2   (0.06081, 0.1698)

with the written priors: the estimates are the posterior mode; -2LL plus the priors' terms 349.2334
...
```

## Residual error models

`error conc ~ additive(1)` gives the residual error of a linked measurement. The numbers are
the starts of the estimated quantities, named `conc.additive`, `conc.proportional`,
`conc.exponent`; `fix(...)` holds one. With `f` the prediction:

| Model | SD of a measurement | Quantities |
|---|---|---|
| `additive(a)` | a | `.additive` |
| `proportional(b)` | b·f | `.proportional` |
| `combined(a, b)` | sqrt(a² + (b·f)²): the variances add, as NONMEM's `Y = F + F*EPS(1) + EPS(2)` (Monolix's `combined2`) | `.additive`, `.proportional` |
| `combined1(a, b)` | a + b·f: the SDs add, as Monolix's `combined1` (its default) | `.additive`, `.proportional` |
| `power(b, k)` | b·f^k (k = 1 is proportional) | `.proportional`, `.exponent` |

The error is normal on the link's scale: on `observe log10(bact) = DV`, an additive error is
an additive error on log10 counts, that is, the counts are lognormal around the prediction
(about a constant CV). The SD is on the log10 scale: an SD of 0.3 in log10 is 0.3 × ln 10 =
0.69 on the natural-log scale. −2LL is that of the measurements on the link's scale; a
likelihood written for the counts themselves differs from it by a constant (the Jacobian,
2 Σ log(y ln 10) for log10), which changes no estimate and no comparison on the same data. In the proportional,
combined and power models, `f` is kept above 0 by a smooth floor at the solver's absolute
tolerance, so the SD cannot reach 0 (the summary lists it under `near zero`).

**One SD for several links.** An error model's number may instead be a name, estimated (or
fixed) once; every link that names it shares that value, as NONMEM's `SAME` for residual
error:

```text
observe conc = DV where DVID == 1
observe conc_tissue = DV where DVID == 2
estimate s = 0.2
error conc ~ additive(s)
error conc_tissue ~ additive(s)
```

Any part can be shared this way (`combined(0.1, b)` shares only the proportional part). The
named quantity is one value: it cannot vary between units, and it cannot be a parameter of the
model.

**A log-normal (exponential) error** has no name of its own: it is an additive error on the
log scale. Put the logarithm of the measurements in a column of the data and link it on that
scale, `observe log(conc) = LNDV` with `error log(conc) ~ additive(0.2)`: the measurement is
then lognormal around the prediction, with sdlog 0.2 (NONMEM's `Y = LOG(F) + EPS(1)` with
log-transformed data).

### A likelihood written out

For a residual distribution that is not one of these, the log-density of one measurement can
be written in place of the `error` line, as NONMEM's `$ERROR` with `-2LL`. `DV` is the
measurement, the observable the prediction, and the other names estimated or fixed
quantities:

```text
estimate k = 0.3
estimate s = 0.05
likelihood amount: -0.5*((DV - amount)/s)^2 - log(s) - 0.5*log(2*3.141592653589793)
method optimize
```

```text
check_t: method optimize (L-BFGS-B), converged; -2LL -30.6710 (3 measurements)
...
quantity                  estimate         SE  RSE %   95 % CI                 also
k                          0.49487   0.001316  0.266   (0.4923, 0.4975)
s                        0.0014579  0.0005952   40.8   (0.000655, 0.003245)
```

−2LL is −2 times the sum of what is written, so constants left out of the formula are left out
of −2LL. A written likelihood cannot be combined with `censor`, and it does not see the data's
other columns (a BLQ flag, a limit, a weight), so the censored part cannot be written into it
either: for censored measurements, use an error model with `censor`. A written likelihood is
not available with `method laplace` yet.

## Priors

`prior ke ~ lognormal(median=0.08, sdlog=0.5)` puts a prior on an estimated quantity, by its
name in the results: `ke`, `CL.median`, `ka.sdlog`, `conc.additive`. The arguments are
numbers. With `method optimize` and `laplace` the written priors are used, and the estimates
are the posterior mode (the printout says so, and gives −2LL with and without the priors'
terms). With `method nuts` every quantity has a prior: written, or by default:

| Quantity | Default prior |
|---|---|
| positive (log scale) | `lognormal(median=start, sdlog=2)`: 95 % within a factor 50 of the start |
| any sign | `normal(mean=start, sd=2*abs(start))`; a start of 0 needs a written prior |
| bounded `in (lo, hi)` | `uniform(lower=lo, upper=hi)` |
| one bound, `in (lo, inf)` or `in (-inf, hi)` | the positive rule for x − lo or hi − x |
| correlations | LKJ(2) on each `correlate` block |

A prior must give density to every value the quantity can take: a lognormal prior on a
quantity of any sign is refused, with what to write instead. The defaults are listed by
`summary()` under `method nuts`. What data the priors expect can be checked before fitting
with the [prior predictive check](python.md#the-prior-predictive-check).

### A prior on a formula

Knowledge often concerns a combination rather than one quantity: a half-life of about 6 h
when the model has `ke`, a clearance-to-volume ratio. A `prior` line whose left side is a
formula of the estimated quantities says so:

```text
prior t_half = log(2)/ke ~ lognormal(median=6, sdlog=0.3)
prior CL/V ~ lognormal(median=0.1, sdlog=0.5)
```

- **What the formula reads.** The formula reads estimated quantities by name. A parameter
  that varies between units stands for its median, or its mean for a normal. Its name is
  optional (`t_half`).
- **What it does.** Its density at the formula's value is multiplied into the priors of the
  quantities it reads, as an extra factor:
    - with `optimize` and `laplace`, as written priors are, so the estimates are the posterior
      mode;
    - with `nuts`, in the posterior;
    - `saem` refuses it, as it refuses written priors.
- **What it is not.** It is a **soft constraint, not the prior of the formula**. The prior
  the formula ends up with is the product's: the factor and the priors of the quantities it
  reads together. With a wide prior on the rate constant the two are close. With a narrow
  one they meet in between. Take `prior k ~ lognormal(median=0.2, sdlog=0.3)` together with
  `prior t_half = log(2)/k ~ lognormal(median=6, sdlog=0.3)`: the half-life gets a prior
  median of about 4.4, not 6. The factor is the lognormal *density* of the half-life, which
  carries a 1/t term, so it is not quite the plain average on the log scale.

The printout and the passport say which kind of prior a line is. A named factor is also a
[named prediction](results.md#named-predictions), so
`tf.prior_predictive(problem, summaries=True)` shows the prior it actually gives beside the
one written (for the pair above):

```text
named predictions: prior, 2000 draws
  t_half = log(2)/k: median 4.352, 95 % 2.824 to 6.627; the factor as written 95 % 3.358 to 10.79
```

The prior draws are drawn from the quantities' priors and resampled by the factor's weight. A
warning says when few draws carry the weight: the factor and those priors then disagree
strongly.
