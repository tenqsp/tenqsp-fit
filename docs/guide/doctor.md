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

### Ridges

A direction along which −2LL does not curve (below 1/1000 of the strongest, as a ratio of
singular values) is a **ridge**, a problem: the data do not say where on it the estimates
should be. The finding names the quantities in it, the combination that is determined, and
what fixing each or a prior on it would give. Ridges, the rank check, profiles, remedies and
candidate designs are in [what the data determine](determined.md); for PDE models, see
[the grid audit](grid.md).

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
[profile](determined.md#profile-likelihood) gives an interval covering the values of both.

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

See [profile likelihood](determined.md#profile-likelihood).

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

### Residual patterns, cross-validation and predictive checks

The doctor runs the residual patterns at the end of every fit, and reports on `result.loo()`
and `result.ppc()` once they have run: see [checking the model](checking.md).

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
| Each quantity | estimate, SE, 95 % interval, whether it is determined (`yes`, `weakly`, `not (ridge)`), its profile's shape when one was computed, the [rank check](determined.md#before-fitting-the-rank-check)'s verdict (`determined`, `not determined (rank check)`, `sloppy (rank check)`, `-` for a quantity it does not check, or `not checked`), its prior; after `nuts`, its posterior SD over its prior's and its prior sensitivity |
| Ridges and determined combinations | the ridges, the condition number, the eigenvalues of the correlation matrix of the estimates, and the rank check (run after the fit, or on the problem before it) |
| Prior sensitivity | after `nuts`: how much each quantity depends on the priors and on the data ([power scaling](../methods/nuts.md#how-much-the-answer-depends-on-the-priors)) |
| The doctor's findings | the findings above, other than the numerical ones |
| Remedies and their consequences | for each ridge, the expected RSEs after fixing each quantity or a prior on it; with `result.remedies()` run, also after one more sampling time ([remedies](determined.md#remedies-and-their-consequences)) |
| Model checking | a line for each check computed (the VPC: how many data percentiles fall outside the simulated intervals; NPDE: the global test; residual patterns; LOO: what was held out, elpd, high Pareto k; PPC), and how to compute the others |
| Grid audit | for a model with continuous axes: the [grid audit](grid.md) if run, else the cells and how to run it |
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
