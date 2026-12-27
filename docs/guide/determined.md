# What the data determine

Which quantities the data pin down, which they do not, and what would: ridges in the fit,
the rank check before a fit, profile likelihoods, remedies with their expected consequences,
and candidate designs. How much a Bayesian fit's answer depends on its priors is in
[`nuts`](../methods/nuts.md#how-much-the-answer-depends-on-the-priors).

## Ridges: quantities the data cannot tell apart

The standard errors come from the curvature of −2LL at the estimates, on the scale each
quantity was estimated on (log for a positive quantity). The doctor looks at that curvature in
every direction. A direction whose curvature (as a ratio of singular values) is below 1/1000 of
the strongest is a **ridge**: along it the fit does not change, so the data do not say where on
it the estimates should be. A ridge is a **problem**.

The finding names the quantities that move along the ridge (those with a weight of at least
0.3 in it):

- one quantity: it is not determined at all;
- two quantities on the log scale: which combination *is* determined, as a product with
  powers. From the [QSP quickstart](../start/quickstart-qsp.md), with bacteria counts only:

  ```text
  problem  ridge: beta and k are not determined apart, only beta^0.88 x k is (curvature ratio 8.3e-04).
           what to do: measure what tells them apart, write a prior on some of them, or estimate the determined combination (a formula after fit).
  ```

- more quantities: how they move together along the ridge, on their estimation scales, as
  weights: "the fit does not change when log g, log k, log beta move together as
  +1.00 : -0.41 : -0.38".

Several flat directions that share quantities are one finding.

A direction along which −2LL curves *downward* is not a ridge: there the fit is not at a
minimum (it stopped at a saddle, or before the minimum). The doctor reports it as the problem
**not at a minimum**, naming the quantities of that direction; refit from the estimates or
with more starts.

Before saying that, the doctor **measures that one direction's curvature along itself** (two
model runs), because a nearly flat direction's curvature is not measured accurately by either
way of getting the Hessian — differences along each axis (`optimize`, `laplace`) or Louis'
formula over the draws (`saem`) — so its sign can be noise. The finding then
quotes the curvature measured, the step it was measured at, and the measurement's own error —
and where −2LL does fall, how far it falls. A direction whose curvature does not clear that
error is reported as **flat**, with the ridges above, which is what it is. See
[ADR 0008](../adr/0008-negative-curvature.md) for the numbers this was decided on.

What to do: measure what tells the quantities apart (another output, another design), write a
prior on one of them from other knowledge (see [estimates and distributions](estimates.md)), or
fix one and say so. The finding gives the expected RSEs after each of these, from the fit's
own curvature, and `result.remedies()` adds the one more sampling time that would help most
([below](#remedies-and-their-consequences)).

When the curvature is not positive in any direction, the fit did not reach a minimum
(**problem**, "not at a minimum"). When the standard errors could not be computed at all, the
doctor says why (**problem**, "standard errors").

**A ridge no longer costs the other quantities their standard errors.** The covariance is the
inverse of the Hessian, and a flat direction makes it uninvertible — which used to mean no
standard error for anything. After `method saem` the quantity a direction the draws cannot
resolve is mostly made of is now **held**, as a quantity at a bound is: it gets no standard
error, the status names what it could not be told apart from (also in
`result.not_determined`), and everything else keeps its own. Which directions those are is
measured, not assumed: the Monte Carlo error of each direction's curvature comes from the
same jackknife over rounds of draws that the standard errors use, and a direction whose
curvature is within three times that error of 0 is one more draws would not settle. The ridge
finding above still names the combination and prices the remedies. See
[ADR 0009](../adr/0009-unresolved-direction.md).

## Before fitting: the rank check

A ridge says that *these* data do not tell quantities apart. Whether *any* data of the same
kind could is a different question, and it can be asked before fitting, from the problem
alone:

```python
ident = tf.identifiability(problem)
print(ident)
```

```text
numerical rank check: 5 points drawn from the priors; Cp at 200 times from 0 to 24, 1 unit of the data (1 regimen)
  rank 3 of 4 (ka, CL, V, F); a direction counts below 1e-05 of the strongest
  not determined by any data of this design: F, V and CL are not determined apart: the curves do not change when log F, log V, log CL move together as +1.00 : +1.00 : +1.00
    ratio 1.4e-16 to 4.1e-16; at tolerances / 10 8.8e-17 to 1.2e-14; on a grid twice as fine 1.7e-16 to 6.4e-16; a step of 0.1 along it changes the outputs by at most 6.3e-08
  This is numerical evidence of structural non-identifiability, not a proof.
```

Here an oral model estimates F, V and CL from concentrations alone: doubling all three gives
the same curve. Intravenous data, or F fixed, would remove the direction.

How it works:

- **The design.** The check imagines dense, exact data: the typical unit's curves of every
  observed output, at 200 times from 0 to the last measurement. It takes units of the data,
  one for each regimen and set of outputs measured, and enough to cover the covariates, since a
  covariate's coefficient does nothing at its reference value.
- **The quantities checked** are those that set the typical unit's curves: every estimated
  quantity except the error models', the correlations, and a varying quantity's spreads and
  shape. Of a varying quantity, its median or mean is checked.
- **The points.** It checks 5 sets of values drawn from the priors (written, or the defaults of
  [`method nuts`](../methods/nuts.md)), each value within its prior's central 95 %. With the
  same `seed` it draws the same points.
- **The test.** At each point, the curves' sensitivities to the quantities (on their
  estimation scale, each output divided by its size) are split into singular values. A
  direction whose value is below 1e-8 of the largest, or 10 times the solver's `rtol` when that
  is larger, is weak.
- **The confirmation.** A weak direction is reported as **not determined by any data of this
  design** only if all of these hold:
    - it is weak at every point;
    - it stays weak on a grid twice as fine;
    - it shrinks when the tolerances are divided by 10, since a true zero is solver error,
      while a merely sloppy direction does not shrink;
    - a step of 0.1 along it changes no output by more than the threshold.

    Other weak directions are listed as **weak, but not confirmed as structural (sloppy)**. A
    Michaelis–Menten model far below Km is one: only Vmax/Km is well determined, but not
    exactly. A direction weak at some points only is listed as **weak at m of n points
    only**: there a quantity has no effect (a drug effect, say, where the drawn potency is
    far too low to act), which says where the values matter, not that the design fails.

It is numerical evidence, not a proof: other doses or outputs may determine a direction this
design leaves free, and a discrete symmetry (ka and ke swapping in an oral model) is not a
direction at all. It solves the model about 15 times with sensitivities, so it is not run with
every fit. `tf.identifiability(problem, points=5, seed=0, times=200)`; after a fit,
`result.identifiability()` checks the estimates as well. The result has `rank`, `q`, `names`,
`directions` and `weak` (each with its quantities and loadings), `ratios`, `points`,
`status(name)` and `to_dict()`, and the passport shows it.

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

## Remedies and their consequences

`result.remedies()` takes each ridge the doctor found and works out what each remedy would
give, as expected RSEs from the Fisher information at the estimates:

- **Fix a quantity.** The others' RSEs once it is fixed. They do not include the error of the
  value fixed, which is carried into them.
- **A prior on a quantity**, with SD 0.5 on its estimation scale (`prior_sd=`): the RSEs of
  the ridge's quantities. For a log-scale quantity, that is sdlog 0.5.
- **One more sampling time** for every unit and output: the one, of 50 up to the last
  measurement (`grid=`), that most lowers the largest RSE in the ridge. If no single added time
  determines them, the ridge is structural for this design: more samples of the same output
  will not help, and the design must change what it measures or how it doses.

The RSEs shown are those of the ridge's quantities. For a ridge of one quantity, they are
every quantity's, because fixing it or giving it a prior changes what the data say about the
others.

For the model y = a·b²·e^(−kt), where only a·b² is determined:

```text
remedies for the ridges, with their expected consequences (Fisher information at the estimates):
  a, b:
    fix a: b 0.695 % (the value fixed carries its own error into them)
    a prior on a (sdlog 0.5): a 50 %, b 25 %
    fix b: a 1.39 % (the value fixed carries its own error into them)
    a prior on b (sdlog 0.5): a 100 %, b 50 %
    one more sampling time (every unit) does not determine them: the ridge is structural for this design; change what is measured or dosed.
```

A prior on a with sdlog 0.5 leaves b at 25 %, because log b = (log a·b² − log a)/2.

## Comparing designs

`result.compare_designs({...})` (or `tf.compare_designs(problem, {...})` before a fit, at the
starting values) gives the expected RSE of every quantity under each candidate design. A
design is built with `tf.design(...)`:

- `times`: the sampling times, for every output, or a dict by output;
- `units`: how many units;
- `regimen`: a TenQSP regimen for every unit;
- `covariates`: one value per covariate for every unit.

What a design does not give is the data's. `None` stands for the data's own design.

```python
rich = [0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 24]
print(result.compare_designs({
    "current": None,
    "sparse": tf.design(times=[0.5, 2, 8, 24]),
    "rich": tf.design(times=rich),
    "rich, 24 units": tf.design(times=rich, units=24),
}))
```

```text
expected standard errors by design (Fisher information at the estimates; FO approximation of the population likelihood)
  current: the data's design
  sparse: measured at 0.5, 2, 8, 24
  rich: measured at 0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 24
  rich, 24 units: measured at 0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 24; 24 units
RSE % (a correlation: its SE); inf: not determined
                             current  sparse  rich  rich, 24 units
  ka.median                     8.35    12.5  8.31            5.88
  ka.sdlog                      22.2    24.2  22.2            15.7
  CL.median                     5.87    6.91  5.99            4.24
  CL.sdlog                      22.4    25.5  22.3            15.8
  ke                            4.89    6.77  4.96            3.51
  conc.additive                  6.8    14.4  7.22             5.1
  smallest eigenvalue ratio    0.247   0.172 0.229           0.229
  D-efficiency                     1   0.562  0.98            1.96
```

How to read it:

- **The two extra rows.** The *smallest eigenvalue ratio* is that of the information in
  correlation form; near 0 means a ridge. The *D-efficiency* is the information's
  determinant against the first design's, per quantity: 2 means as good as twice the units.
- **An output a design does not measure** gives its error model no information: its row
  reads `-`, and the D-efficiency is taken over the quantities every design measures. The
  other quantities' errors are not affected (a quantity with no information is uncoupled
  from the rest).
- **How the information is computed:**
    - *One set of parameters:* the measurements are normal around the predictions, with the
      error model's SD.
    - *Parameters that vary between units:* each unit's measurements are taken as normal
      around the typical unit's curve, with the variability between units added through the
      curve's derivatives. This is the first-order (FO) approximation PopED and PFIM use.
- **With `units=`**, the data's units are taken as a sample of the population, and their
  information is scaled to that many units.
- **Not covered:**
    - Censoring: every measurement counts as observed.
    - Problems with occasions, experiments or groups.
- **FO can be too optimistic** for a quantity that varies a lot between units and enters the
  model nonlinearly. In this example, refitting 100 studies simulated from the fit gave an RSE
  of 22 % for `ka.median` (the fit's own SE gives 20 %), against FO's 8 %. The other quantities
  agreed within a few points.

  Use the comparison to rank designs. Before trusting one number, check it by simulation, or
  against the fit's own SEs for the data's design.

## The identifiability panels

`result.plot_diagnostics(panels="identifiability")` draws, in one figure, what the data
determine. The figure uses only what is already computed; a panel without its input says how
to compute it.

- **The profiles computed** (`result.profile(name)`): −2LL above its minimum against the value
  held, with the cut-off.
- **The eigenvalue spectrum** the doctor reads: the curvature of −2LL at the estimates on the
  estimation scales (after `nuts`, the posterior precision), as the doctor's curvature ratio,
  with the 10⁻³ line below which it calls a ridge. A direction that is flat to round-off is
  marked "flat"; one that curves down, measured along itself, marks a fit not at a minimum.
- **The rank check's directions** (`result.identifiability()`): each direction's loadings.
- **Prior to posterior** (after `nuts`): each quantity's posterior SD over its prior's, and
  each named prediction's 95 % interval width over its prior's, on a log scale (1: the data
  add nothing).

`panels="fit"`, the default, is the goodness of fit, the VPC and the path of the fit.
