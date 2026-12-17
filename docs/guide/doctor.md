# The doctor and the passport

Every `tf.fit` ends by examining the fit: what the data determine, what they do not, and
whether the numbers can be trusted. The findings end the printout of the result;
`result.doctor()` returns them, and `result.doctor().table()` gives them as a DataFrame
(check, severity, finding, what to do).

```text
doctor: 5 notes
note     determination: condition number of the curvature 39.1; no ridge, every quantity determined within a factor 10.
eigenvalues of the correlation matrix of the estimates: 0.449, 0.929, 0.973, 1, 1.06, 1.59 (largest over smallest 3.53)
note     optima: one start: other optima were not looked for.
         what to do: options starts=8 looks from 8 starts.
note     residual patterns: npd: checked time, prediction, dose, Wt, z(ka, CL) by Wt; no pattern.
note     tolerance check: at rtol 1e-08 the -2LL changes by 2.2e-05 and the estimates by less than 0.001 SE; rtol 1e-06 is enough.
note     gradient check: the fit's gradients (differences at fixed modes) agree with differences (at rtol 1e-08) to 0.0014 % (3 directions).
```

Each finding has a check, a severity, what was found with its numbers, and often what to do.

| Severity | Means |
|---|---|
| **problem** | the results are wrong or meaningless as they stand: do not report them before acting on it |
| **warning** | read the results with care |
| **note** | for the record: what was checked, and that it passed |

The findings are listed most severe first.

## What the doctor looks at

### Ridges: quantities the data cannot tell apart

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

What to do: measure what tells the quantities apart (another output, another design), write a
prior on one of them from other knowledge (see [estimates and distributions](estimates.md)), or
fix one and say so. The finding gives the expected RSEs after each of these, from the fit's
own curvature, and `result.remedies()` adds the one more sampling time that would help most
([below](#remedies-and-their-consequences)).

When the curvature is not positive in any direction, the fit did not reach a minimum
(**problem**, "not at a minimum"). When the standard errors could not be computed at all, the
doctor says why (**problem**, "standard errors").

### Before fitting: the rank check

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
    exactly.

It is numerical evidence, not a proof: other doses or outputs may determine a direction this
design leaves free, and a discrete symmetry (ka and ke swapping in an oral model) is not a
direction at all. It solves the model about 15 times with sensitivities, so it is not run with
every fit. `tf.identifiability(problem, points=5, seed=0, times=200)`; after a fit,
`result.identifiability()` checks the estimates as well. The result has `rank`, `q`, `names`,
`directions` and `weak` (each with its quantities and loadings), `ratios`, `points`,
`status(name)` and `to_dict()`, and the passport shows it.

### Remedies and their consequences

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

### Comparing designs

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

### The grid audit (PDE models)

A field on an axis is solved on cells. A grid that is too coarse gives slightly wrong
predictions, and the fit absorbs the error into the estimates, as it would a wrong model. Their
intervals do not show it. `result.grid_audit()` checks the grid: it solves the model again on a
grid twice as fine in every continuous axis (`factor=`), at the estimates and at 20 draws from
what the fit knows (`draws=`). It reports:

- **The predictions:** per output, the largest change at a measurement, in residual SDs,
  over the estimates and the draws, and at the estimates alone. Over 0.2 means the grid is too
  coarse for these data.
- **Named predictions** (`predict` lines): the largest relative change, over `tolerance=`
  (1 %).
- **−2LL** at the estimates on both grids: a change over 0.2 is flagged.
- **The gradient** (one set of parameters): its change at the estimates, as the move of the
  estimates it implies (one Newton step with the fit's curvature), in standard errors. 0.2
  or more is flagged.
- With `refit=True`: the estimates refitted on the finer grid, and how far each moved in
  standard errors. One or more is flagged. When the grid is flagged on the other counts but no
  estimate moves by one SE, the report adds that the estimates stand.
- TenQSP's accuracy notes for the grid (`m.diagnostics()`).

The audit runs only when asked: a finer grid can cost minutes per solve.

The finer model is the model written out and read again with more cells. A model built in
Python that cannot be written out needs a builder, `problem.refine(lambda cells: build(cells))`,
taking a dict of cell counts by axis.

A drug diffusing into a 200 µm slab and broken down there, its mean concentration measured six
times (SD 0.01), fitted on 4 cells and on 40:

```text
grid audit: z 4 -> 8 cells; at the estimates and 4 draws
Cm: largest change 4.7 residual SD (draw 4, measurement 1); at the estimates 3.3  <- too coarse
-2LL at the estimates: -49.9121 (working), 2.32838 (refined), change +52.2  <- over 0.2
gradient at the estimates: its change would move an estimate by up to 15 SE (one Newton step)  <- 0.2 or more
refitted De: 6593.8 -> 6168.8 (-2.5 SE)
refitted kr: 0.61245 -> 0.60275 (-0.52 SE)
refitted Cm.additive: 0.0037791 -> 0.0036976 (-0.075 SE)
the working grid is too coarse: Cm: predictions move by up to 4.7 residual SD (draw 4, measurement 1); -2LL changes by +52.2; the gradient's change would move an estimate by 15 SE; De moves by -2.5 SE when refitted

grid audit: z 40 -> 80 cells; at the estimates and 4 draws
Cm: largest change 0.052 residual SD (draw 4, measurement 1); at the estimates 0.036
-2LL at the estimates: -50.1909 (working), -50.1844 (refined), change +0.00655
gradient at the estimates: its change would move an estimate by up to 0.028 SE (one Newton step)
refitted De: 6028.4 -> 6024 (-0.028 SE)
refitted kr: 0.59948 -> 0.59937 (-0.0056 SE)
refitted Cm.additive: 0.0036923 -> 0.0036923 (+2.2e-06 SE)
the working grid is fine for these data
```

On 4 cells the diffusion coefficient is 2.5 SE off, with an interval that does not say so. On
40 the Newton step predicts the refit's move (0.028 SE) exactly. With an SD of 0.002, the same
40 cells move the predictions by 0.26 residual SD and are flagged. How fine a grid must be
depends on how precise the data are.

The infection-age model of the [QSP quickstart](../start/quickstart-qsp.md), 100 cells of age,
`result.grid_audit(refit=True)` (11 minutes):

```text
grid audit: a 100 -> 200 cells; at the estimates and 20 draws
log10(bact): largest change 2 residual SD (draw 7, measurement 10); at the estimates 1.2  <- too coarse
log10(phage): largest change 0.022 residual SD (draw 14, measurement 1); at the estimates 0.0037
-2LL at the estimates: -34.5421 (working), -34.8791 (refined), change -0.337  <- over 0.2
gradient at the estimates: its change would move an estimate by up to 0.052 SE (one Newton step)
refitted g: 0.98104 -> 0.9811 (+0.0018 SE)
refitted k: 4.7291e-08 -> 4.817e-08 (+0.058 SE)
refitted beta: 36.579 -> 36.744 (+0.034 SE)
refitted tau: 0.41603 -> 0.42196 (+0.086 SE)
refitted log10(bact).additive: 0.095005 -> 0.093414 (-0.066 SE)
refitted log10(phage).additive: 0.11567 -> 0.11473 (-0.038 SE)
the working grid is too coarse: log10(bact): predictions move by up to 2 residual SD (draw 7, measurement 10); -2LL changes by -0.337
the refitted estimates move by at most 0.086 SE: the estimates stand; predictions away from them, or the -2LL, need the finer grid
TenQSP: [note] field 'I', axis 'a': fastest transport crosses a cell in 0.02 time units (|v| up to 1, cells 0.02 wide); with sharp the solver follows the front cell by cell, so its steps are at most about this long.
```

The estimates are as good on 100 cells as on 200. One bacteria count, the tenth, is predicted
1.2 residual SD apart on the two grids. Predictions of the counts, and a −2LL compared between
models, want 200 cells.

### Weakly determined quantities

A **warning** for each quantity, outside a ridge, whose 95 % interval

- spans more than a factor 10, for a quantity on the log scale;
- covers more than half of its range, for a quantity within bounds (a correlation, say);
- or, for others, whose RSE is above 50 %.

Quantities correlated with it above 0.9 are named as its partners.

### The condition number

A **note**: the largest curvature over the smallest. Without a ridge or a weak quantity it says
"no ridge, every quantity determined within a factor 10".

### Several optima

With several starts, the starts' final −2LL are grouped: starts within 0.1 of each other
reached the same fit. Two or more groups are a **warning**, with each group's −2LL and how
many starts reached it. From the QSP quickstart:

```text
warning  several optima: the starts ended at 2 different fits: -2LL -34.5421 (3 starts), -2LL -24.8131 (1 start); the best is reported.
         what to do: if few starts reached the best, run more starts (options starts=); compare the fits in result.starts.
```

When the next fit is within 3.84 of the best (the profile's cut-off), the data hardly prefer
one fit: the standard errors describe the best fit only, and the advice adds that a
[profile](results.md#profile-likelihood) gives an interval covering the values of both.

With one start, a note says other optima were not looked for. `result.plot_waterfall()` shows
the same.

### Convergence

A fit that ended at the iteration limit is a **problem**: the estimates are where it stopped,
not a minimum.

```text
problem  convergence: the fit ended with status 'max iterations': the estimates are where it stopped, not a minimum.
         what to do: more iterations (options maxiter=), better starts, or bounds; check result.plot_trace().
```

A fit stopped by Ctrl-C or `options timeout` gets a note instead, and the other findings are
about where it stopped.

### At a bound

A **warning** when an estimate ended near a bound written for it (`estimate k = 0.3 in
(0.01, 0.4)`), as NONMEM's "near its boundary": within 1 % of the bound's or the estimate's
size, or of the interval's width if that is smaller. A box several decades wide, as often
written for a rate constant (`in (1e-9, 100)`), does not make an estimate inside it "at a
bound": 0.5 is not near 1e-9. It is also a Python warning when the fit ends. Such an estimate
has no standard error, and the others' are computed with it held at the bound; the standard
errors' status says so (see [results](results.md)).

```text
warning  at a bound: k ended at 0.4, near its upper bound 0.4: the bound may be too tight, or the data do not determine k. Widen the bound, or fix k.
```

### A quantity held above 0 by its start

A quantity with no bounds and a positive start is estimated on the log scale, so it can never
become negative (see the estimates chapter). That is right for a rate, and a trap for a
quantity that may take either sign, such as an offset. A **note** names such a quantity when
its written prior puts more than 5 % of its weight below 0, or when quantities that share its
prior (or its table, `k[S]` and `k[R]`) are estimated as they are because their starts were
negative or 0:

```text
note     scales: e1 and e3 are estimated on the log scale (a positive start and no bounds), so they cannot become negative, while e2, with the same prior normal(mean=0, sd=0.3), is estimated as is.
         what to do: if they may be negative, give bounds spanning zero (estimate e1 = <start> in (-1, 1)) or a start of 0.
```

### A spread near 0, shrinkage

With parameters that vary between units:

- **spread near 0** (warning): a spread (`sd`, `sdlog`, `cv`, `sdlogit`) below 0.01, or a
  variance below 0.0001. The parameter hardly varies between units, and its interval is
  unreliable this close to the boundary. Consider a spread of 0.
- **shrinkage** (warning): above 30 % for a parameter. Each unit's own value is pulled
  towards the typical value, so plots of the units' values, and of their relation to
  covariates, are unreliable. Judge the model by the VPC instead.

### Profiles

When `result.profile(name)` has run, its findings join the doctor's:

- **profile in pieces** (warning): the 95 % set has more than one piece, so the likelihood has
  optima the data cannot tell apart. Report the whole set.
- **better fit in the profile** (problem): a profile point fits better than the estimate; the
  fit missed an optimum. Refit with more starts, or from that point.
- **ragged profile** (warning): a point of the profile lay above the line between its
  neighbours, and refitting it from their fits lowered −2LL: its first fit had missed the
  optimum its neighbours found. The profile already has the refit. If you drew a profile
  yourself by refitting each value from fixed starts, use `result.profile()` or
  `result.profile(name, values=[...])` instead: each fit starts from its neighbour, so the
  profile follows one branch of the likelihood, which more starts do not guarantee.
- **one-sided limit** (note): the quantity is at a bound written for it, and the profile gives
  the limit the data support, such as "ka at most 2.025 (95%, one-sided)". Report that
  inequality, not an estimate with a standard error.

See [profile likelihood](results.md#profile-likelihood).

### The tolerance check

The solver's tolerance decides how exactly the model is solved, and so −2LL and its gradient.
The doctor computes −2LL again at the estimates with `rtol` divided by 100 (and `atol`, when
one is written). It is a **problem** if −2LL changes by more than 0.1, or if the change of its
gradient would move an estimate by more than 0.1 SE; otherwise a note:

```text
note     tolerance check: at rtol 1e-08 the -2LL changes by 2.2e-05 and the estimates by less than 0.001 SE; rtol 1e-06 is enough.
```

What to do when it fails: fit again with a tighter `rtol`, as the finding says.

### The gradient check

The optimizers and the sampler use TenQSP's exact derivatives. The doctor checks them against
central differences, at `rtol` / 100, along 3 random directions, at 3 points drawn from the
estimates' approximate distribution where −2LL is within the 99 % chi-square bound of the best
(the region the data allow). A difference above 1 % is a **warning**: not consistent enough for
NUTS, which needs exact gradients; after `laplace`, the fit may have stopped short of the
minimum. A `laplace` fit's gradient follows the implicit function theorem; on the native
backend its terms are differences at the fit's `rtol` with the modes held fixed (the native
solver gives no second derivatives). The check compares it with differences at `rtol` / 100
with the modes found again at each point, so it finds the noise of the fit's differences as
well as an error in how the modes move.

The tolerance and gradient checks solve the model again: a few seconds for small models,
a minute or two for large ones. `options checks=quick` leaves them out, and a note says so.

### Jumps in the model

A **warning** for each part of the model that can make −2LL jump: an extinction group (a
population set to 0 when it crosses its threshold), a lag time on doses (−2LL jumps when a
dose time plus the lag passes a measurement time), and the jumps TenQSP's `validate()` notes
(`floor`, `ceil`, `rem`, conditions that switch cell by cell). The gradient methods are safe
only if nothing switches near the estimate: check a profile of the quantities involved.

### Failed runs

The model runs that failed during the fit (steps the optimizer refused), out of all the runs
it made, with their causes as TenQSP gives them (for the first 50). A few are normal: an
optimizer tries values far out of range. A **note** up to 1 % of the runs; above that a
**warning**: the fit spent much of its work where the model does not run, and may have
stopped at the edge of that region. The warning is kept for failed runs near the estimates:
when every failed run checked lies more than one step (a factor 100) from them, the fit went
out and came back, and it stays a note. `obj.status(x)` (with `obj = tf.objective(problem)`)
says why a run fails at given values.

### Residual patterns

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

### Cross-validation and predictive checks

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

See [results](results.md#cross-validation-and-predictive-checks).

### After `nuts`

- **convergence**: R-hat above 1.01 (problem), divergent transitions after warmup (problem),
  effective sample size below 400, energy BFMI below 0.3, draws at the maximum tree depth (10)
  (warnings); a note when all are within their limits.
- **prior and data** (warning): a quantity whose posterior SD is above half its prior's (on the
  estimation scale): the data say little about it, the prior decides it.
- **weakly determined** (warning), as above, from the posterior.
- the tolerance check at 20 draws, and the gradient check at 3 draws.

## The passport

```python
pp = result.passport()
print(pp)                     # as text
pp.markdown()                 # as Markdown
pp.to_dict()                  # as plain data
pp.save("passport.md")        # or "passport.json"
```

One document per fit: what was run, and what the data determine. `result.save(folder)` writes
it as `passport.md` and `passport.json`. Its sections:

| Section | Holds |
|---|---|
| The run | method, optimizer, status, −2LL, options, the SHA-256 of the problem text, the data file with its SHA-256, column map and rows (measured, linked, doses, left out by `ignore`), the SHA-256 of the data as read, versions, platform, time, what the smooth floor keeps above 0 |
| Likelihood contract | for each observed output: its sampling unit, the dependence it assumes, its likelihood (error model, scale, censoring, smooth floor; exact or not) and its effective sample size; and how the method computes the whole likelihood (see below) |
| Each quantity | estimate, SE, 95 % interval, whether it is determined (`yes`, `weakly`, `not (ridge)`), its profile's shape when one was computed, the [rank check](#before-fitting-the-rank-check)'s verdict (`determined`, `not determined (rank check)`, `sloppy (rank check)`, `-` for a quantity it does not check, or `not checked`), its prior; after `nuts`, its posterior SD over its prior's and its prior sensitivity |
| Ridges and determined combinations | the ridges, the condition number, the eigenvalues of the correlation matrix of the estimates, and the rank check (run after the fit, or on the problem before it) |
| Prior sensitivity | after `nuts`: how much each quantity depends on the priors and on the data ([power scaling](../methods/nuts.md#how-much-the-answer-depends-on-the-priors)) |
| The doctor's findings | the findings above, other than the numerical ones |
| Remedies and their consequences | for each ridge, the expected RSEs after fixing each quantity or a prior on it; with `result.remedies()` run, also after one more sampling time ([remedies](#remedies-and-their-consequences)) |
| Model checking | a line for each check computed (the VPC: how many data percentiles fall outside the simulated intervals; NPDE: the global test; residual patterns; LOO: what was held out, elpd, high Pareto k; PPC), and how to compute the others |
| Grid audit | for a model with continuous axes: the [grid audit](#the-grid-audit-pde-models) if run, else the cells and how to run it |
| Numerical checks | the tolerance and gradient checks, failed runs with their causes, starts redrawn |
| Named predictions | each `result.predict(..., name=...)` |
| Prior predictions | each `tf.prior_predictive(problem, times=..., name=...)` made before the fit (only when there are any) |
| TenQSP's reports | the model's `validate()`, `diagnostics()` of a run at the estimates with how well the ledger closed, and `explain()` with its list of numerical safeguards |

A profile's shape is `closed` (past the cut-off on both sides), or for a side that is not:
`flat` (−2LL rose by less than 1) or `not reached` (rising, but the profile stopped short:
profile further). A set in pieces says how many, and a better fit found is added.

The passport runs nothing expensive: the checks that need simulations or refits (the VPC,
NPDE, LOO, the grid audit, the sampling-time remedy) appear once they are computed on the
result.

### The identifiability panels

`result.plot_diagnostics(panels="identifiability")` draws, in one figure, what the data
determine. The figure uses only what is already computed; a panel without its input says how
to compute it.

- **The profiles computed** (`result.profile(name)`): −2LL above its minimum against the value
  held, with the cut-off.
- **The eigenvalue spectrum** the doctor reads: the curvature of −2LL at the estimates on the
  estimation scales (after `nuts`, the posterior precision), as the doctor's curvature ratio,
  with the 10⁻³ line below which it calls a ridge. A direction that is flat to round-off is
  marked "flat"; one that curves down marks a fit not at a minimum.
- **The rank check's directions** (`result.identifiability()`): each direction's loadings.
- **Prior to posterior** (after `nuts`): each quantity's posterior SD over its prior's, and
  each named prediction's 95 % interval width over its prior's, on a log scale (1: the data
  add nothing).

`panels="fit"`, the default, is the goodness of fit, the VPC and the path of the fit.

### The likelihood contract

What each observed output's likelihood assumes, declared so that data from different sources
are not combined unawares. Before a fit, `p.likelihood_contract()` gives it for the problem
(`print` shows it; `.links` holds one dict per output, `.to_dict()` plain data); the passport
adds how the method computes the whole likelihood.

| Part | Says |
|---|---|
| sampling unit | what one term of the likelihood is: an observation, one row of the data |
| dependence | residuals independent; with parameters that vary between units, correlated within a unit only through its values (named), and within an occasion through those that vary between occasions |
| likelihood | the error model and its formula, the scale of a link such as `log10(conc)`, censoring (M3, or between two limits), the smooth floor when it applies; exact, or exact given the units' values. A written `likelihood` is reported as written, not checked |
| effective sample size | the measurements used, censored ones counted and those left out by `ignore` not, in how many units |
| whole problem | `optimize`: exact; `laplace`: the Laplace approximation (FOCE-I), approximate; `saem`: the exact likelihood by stochastic EM, −2LL by importance sampling (Monte Carlo error); `nuts`: the exact joint posterior |

The declarations are recorded, not enforced: nothing is refused on their account yet.

The passport of the theophylline fit, after a named prediction (start and end):

```text
Passport: theoph_pop
====================

The run
-------
problem theoph_pop: method laplace (L-BFGS-B, FOCE-I), converged
-2LL 353.9837 (132 measurements, 12 units)
options: none written (rtol 1e-06 unless written)
problem text (model and fit) SHA-256 722cbb35c100a7808acc33040fe26d8ef91eace6d5ee787667b7777ee36f38eb
data file theoph.csv SHA-256 6536b3614f8d34de4de407a7f28b26657038e1e0239c704d7e42d04c9e1e19e0
columns: ID=Subject, TIME=Time, DV=conc
rows: 132; measurements 132, linked 132; doses 12
data as read SHA-256 a1d839ceef82514b7de1befce5e24e811ebcc9b2868a5dd238b68e2431a608f9
versions: tenqsp_fit 0.4.0, tenqsp 0.9.2, jax 0.12.1, numpy 2.5.5, pandas 3.1.1, python 3.12.15, scipy 1.18.1, numpyro 0.22.0, arviz_stats 1.3.3
platform Linux x86_64; 6 s
all units run as one build of the model (TenQSP pads the shorter ones with slots at t = +inf; this changes the results by about the solver's tolerance)

Likelihood contract
-------------------
conc = DV: sampling unit observation (one row of the data); effective sample size 132 measurements in 12 units
  dependence: residuals independent given the unit's values; within a unit, correlated through its values (ka, CL)
  likelihood: normal residuals, additive (sd = a); exact given the units' values
whole problem: -2LL by the Laplace approximation (FOCE-I) over the units' values: approximate

Each quantity
-------------
     quantity  estimate       SE  CI 2.5 %  CI 97.5 % determined profile prior
    ka.median  1.619522 0.320714  1.098551   2.387554        yes
     ka.sdlog  0.656426 0.150018  0.419422   1.027355        yes
    CL.median  0.039544 0.002353  0.035190   0.044436        yes
     CL.sdlog  0.167510 0.036433  0.109372   0.256553        yes
           ke  0.084964 0.004342  0.076865   0.093916        yes  closed
conc.additive  0.707771 0.048153  0.619413   0.808734        yes

Ridges and determined combinations
----------------------------------
no ridge: no direction weaker than 1e-3 of the strongest
condition number of the curvature 39.1; no ridge, every quantity determined within a factor 10.
eigenvalues of the correlation matrix of the estimates: 0.449, 0.929, 0.973, 1, 1.06, 1.59 (largest over smallest 3.53)

The doctor's findings
---------------------
note, optima: one start: other optima were not looked for. What to do: options starts=8 looks from 8 starts.

Numerical checks
----------------
note, tolerance check: at rtol 1e-08 the -2LL changes by 2.2e-05 and the estimates by less than 0.001 SE; rtol 1e-06 is enough.
note, gradient check: the fit's gradients (differences at fixed modes) agree with differences (at rtol 1e-08) to 0.0014 % (3 directions).
failed runs during the fit: 0 of 20 (0 %); starts redrawn: 0

Named predictions
-----------------
4 mg/kg q12h: conc from 0 to 48 (bolus 4 into depot at t = 0; bolus 4 into depot at t = 12; bolus 4 into depot at t = 24); approximate (from the standard errors), 200 draws

TenQSP's reports
----------------
validate(): 2 issue(s):
  [note] compartment 'depot': no initial condition given; starts at 0.
  [note] compartment 'centr': no initial condition given; starts at 0.
...
```

The hashes identify the run: the same problem text, the same data and the same versions give
the same fit. Keep the passport with a report of the results; a reviewer can see from it what
was estimated, what was fixed, what the data could and could not determine, and which checks
passed.
