# Changelog

All notable changes to this project are documented here. The project follows semantic
versioning; `0.x` releases may change the API.

## [Unreleased]

### Added
- **`method auto`: a cheap fit, and a recommendation of what to run next.** It fits
  `optimize`, or `laplace` where parameters vary, reads the evidence that fit already
  leaves, and comes back with a recommendation, the evidence for it, and an estimate of what
  following it would cost. Nothing expensive runs unasked: `result.proceed()` acts on the
  recommendation, and `tf.fit(problem, auto=True)` is the opt-in for both in one call.
  - **It recommends** `smc` (starts in several places with a barrier between them, or pilot
    chains that settled apart), `saem` (hierarchical, and FOCE-I disagrees with the exact
    likelihood), `nuts` (sloppy but one hill), "stage 1 sufficient" (every check passed), or
    **misspecification** -- which outranks everything else, because a model that does not
    describe its data is not a method choice.
  - **It abstains** when a check cannot be answered, naming what would answer it. One start
    cannot speak to whether there are several optima, so a single-start fit abstains rather
    than claim a sufficiency nothing tested.
  - **Several optima are distinguished from a ridge by asking the model**: -2LL at the
    midpoint between the two furthest end positions. Grouping by -2LL alone gets both cases
    wrong -- symmetric modes have equal -2LL, and so does a ridge (ADR 0011).
  - **The cost estimate** is measured seconds per gradient times the gradients a method
    needs, printed as an order of magnitude, with what is nominal said to be nominal.
  - `options budget=` (minutes, default 10) bounds the optional pilot chains; `options
    pilot=true|false` forces or skips them.
- **`method smc`: the posterior by sequential Monte Carlo**, for a posterior with more than
  one mode — and for the evidence, which no other method here returns. A cloud of particles
  starts at the quantities' priors and is carried to the posterior along a ladder of
  temperatures, each chosen to keep half the particles carrying weight, with HMC moves
  between the rungs (blackjax). It samples exactly the density `nuts` samples, so the same
  problem file can be fitted either way.
  - `method smc particles=1000 replicates=3 steps=10` on the method line; `options seed=` and
    `timeout=` as for every other method. `options starts=` is refused, with `replicates=` as
    the thing to use.
  - **The modes.** `result.clusters` gives each mode found, its weight and its median per
    quantity. More than one is reported by the doctor as a problem, because `result.table()`
    and every interval are computed over all the particles and so describe a point between
    the modes. `nuts` can sit in one mode without saying so, and `vi` can hold only one.
  - **The evidence.** `result.log_evidence`, with `result.log_evidence_se` from the spread
    between replicates — a measured error bar, not a formula. For comparing models fitted to
    the same data.
  - **Did it work?** The replicates' agreement on the evidence, whether they agree on the
    modes' weights (a cloud cannot cross between separated modes, so disagreement there means
    no weight can be believed), the acceptance over the ladder, and how many distinct
    ancestors the particles end with (a collapsed cloud gives intervals that are too narrow).
    No R-hat or effective sample size: particles are not a chain, and the ESS is half the
    particles at every rung by construction.
  - The step size of the HMC moves is **searched before every rung**, not set from the
    dimension: with two modes in the cloud the mass matrix is the distance between them while
    the move that must be accepted is within one, and a fixed rule leaves the particles
    resampled but never moved, at acceptance 0 (ADR 0010).
  - When the ladder reaches the posterior the cloud is **settled there** — further HMC moves
    at temperature 1 until its spread stops changing. blackjax's tempered step reweights the
    particles to the new temperature but moves them at the previous one, so the cloud that
    comes back from the last rung is spread as it was a rung earlier; without the settling
    every interval is a third too wide (measured against an exact answer in ADR 0010). The
    evidence is unaffected, and `result.smc` shows the settling passes.
  - Where a correlation block, a prior factor or a centred parameter ties the quantities
    together, that part cannot be drawn from directly: the path starts from the quantities'
    own priors and tempers the rest with the likelihood. The posterior at the end is the full
    one, and the result says in a note when this applies.
  - It is the most expensive method here: `particles` x `steps` x (temperatures + settling
    passes) model runs per replicate — about 27x `method nuts` on a three-parameter PK fit. `options timeout=` and Ctrl-C keep what the finished rungs hold.
- **`method vi`: an approximate posterior by variational inference**, for when `nuts` is the
  right method but too slow. It approximates exactly the density `nuts` samples — the same
  potential, priors and non-centred scores — by fitting one normal shape to it with NumPyro's
  SVI, so the same problem file can be fitted either way and the two compared quantity by
  quantity.
  - `method vi guide=full` (a dense multivariate normal, the default up to 30 dimensions) or
    `guide=lowrank rank=` for larger problems; `steps` (10000) and `draws` (4000) on the method
    line, `options starts=` and `seed=` as for every other method.
  - **Did it work?** The draws are importance-weighted against the true posterior and smoothed
    by PSIS: `result.pareto_k` above 0.7 is reported as a problem, with `method nuts` as the
    advice (Yao et al. 2018). Starts ending more than 10 apart in ELBO are reported as
    separate modes, which one normal shape cannot hold.
  - A VI result does everything a NUTS result does — `table()`, `draws`, `plot_corner()`,
    `individual()`, `vpc()`, `predict()`, `prior_sensitivity()`, `loo()`, `passport()` — and
    says **approximate** everywhere, because running VI longer does not make it exact. There
    is no R-hat or effective sample size: the draws come from a fitted shape, not a chain.
  - `result.convergence()` lists each start's final ELBO; `result.plot_trace()` shows the
    ELBO and the variational mean per start.

### Fixed
- **One undetermined direction cost a `method saem` fit every standard error.** The covariance
  is the inverse of the Hessian from Louis' formula, so a single direction the data do not
  determine left no standard error, no correlation and no interval for any quantity. There was
  already a remedy for the commonest case — a spread between units below 0.01 is held, as an
  estimate at a bound is — but it is decided from the estimate's own size: on Monolix's
  parent–metabolite demo (tutorial 6) the spread in question is 0.0120, just above that
  threshold, so all 18 quantities lost their standard errors under jax 0.12.2 and kept them
  under 0.12.1, from estimates that agree to four digits.
  Now, where the Hessian will not invert, each direction's curvature is measured against its
  own Monte Carlo error — the same jackknife over rounds of draws the standard errors already
  use, taken along that eigenvector — and a direction whose curvature is within three times
  that error of 0 is one no reachable number of draws would settle. The quantity it is mostly
  made of is held, `covariance_status` names what it could not be told apart from (also in
  `result.not_determined`), and every other quantity keeps its standard error. A direction
  that really curves downward is **not** held: that is a fit not at a minimum, and the doctor
  still reports it as one. The doctor's `ridge` finding is unchanged and still names the
  combination and prices the remedies. `covariance()` takes the held quantities as
  `undetermined=`. See [ADR 0009](docs/adr/0009-unresolved-direction.md).
- **The doctor called a flat direction a saddle.** A negative eigenvalue of the Hessian was
  reported as `not at a minimum: the fit stopped at a saddle or before the minimum`, on a fixed
  relative threshold. But neither way of getting the Hessian measures a nearly flat direction
  accurately: central differences (`optimize`, `laplace`) have an error of about `4e/h²` (`e` the
  error of evaluating -2LL), and Louis' formula (`saem`) carries Monte Carlo error from the
  draws. Either way the sign of a small eigenvalue can be noise. Tutorial 06's
  parent–metabolite fit reported it under jax 0.12.2 and not under 0.12.1 from the same
  estimates — an eigenvalue of -0.199 against a largest of 4.2e4, in a direction whose own
  curvature measures +1.78 with -2LL rising both ways. The doctor now measures that one
  direction's curvature along itself before reporting anything (two model runs, only when a
  negative eigenvalue appears), reports it as a **flat direction** with the ridges where the
  curvature does not clear the measurement's own error, and where it does, quotes the curvature
  measured and how far -2LL actually falls. See
  [ADR 0008](docs/adr/0008-negative-curvature.md).
- **The doctor's `replicates` check reported agreement it had not measured.** It compares each
  quantity's spread over the replicates that reached the best fit against that quantity's
  standard error. Where there is no standard error — a quantity at a bound, or an information
  matrix that is not positive definite — the ratio is not a number, and those quantities were
  dropped silently; when none had one, every quantity was dropped and the check still reported
  "the 3 replicates agree within the standard errors". Seen on the parent–metabolite fit of
  tutorial 06 with jax 0.12.2, where the replicates in fact disagree by up to 2.3 SE. Now a
  quantity with no standard error is named as unchecked (a warning, not a note), and where none
  has one the check says it cannot be made and gives the spread on the estimates' own scale.
- **`result.prior_sensitivity()` raised `TypeError: Prob not defined.`** with arviz 1.4.0
  (released 2026-12-21), which made `prob` a required argument of `power_scale_lw` and changed
  its return to `(log weights, Pareto k)`. Every install after that date, 0.8.1 included, hit it
  on the first call — and so did the passport, which reported "not computed" instead of the
  sensitivities. Both arviz-stats 1.3 and 1.4 are now accepted, with `prob=0.05`, the value 1.3
  held internally, so the numbers are unchanged on either version.

## [0.8.1] — 2026-12-18
What the data determine, and what to do about it: prior sensitivity after `nuts`, candidate
designs compared by the Fisher information, remedies priced for each ridge, the grid audit
for models with a continuous axis, the identifiability panels, and a passport that collects
all of it. Four fixes found while rewriting the documentation. Needs TenQSP 0.9.6.

### Added
- **Prior sensitivity after `nuts`.** `result.prior_sensitivity()` reports how far each
  quantity's posterior would move if the priors, or the likelihood, were a little stronger or
  weaker. It reweights the existing draws by power scaling, as the R package priorsense does,
  with Pareto k for each reweighting; there is no refit.
  - Each quantity is diagnosed as decided by the data, decided by the prior (weak
    likelihood), or a possible prior-data conflict.
  - Also flagged: a quantity whose posterior simply follows its prior, and one held at the
    edge of its prior.
  - `summaries=True` checks the named predictions too.
  - The passport shows the check.
- **Candidate designs.** `result.compare_designs({...})`, or `tf.compare_designs(problem,
  {...})` before a fit, compares the expected RSE of every quantity under candidate designs.
  - A design is built with `tf.design(times=, units=, regimen=, covariates=)`.
  - The RSEs come from the Fisher information: for parameters that vary between units, by the
    FO approximation, as PopED and PFIM do.
  - Two summary rows: the smallest eigenvalue ratio and the D-efficiency.
- **Remedies with their consequences.** A ridge finding now gives the expected RSEs after
  fixing each quantity in it, or after a prior on it. `result.remedies()` adds the one more
  sampling time that helps most, or says the ridge is structural for the design.
- **The grid audit for PDE models.** `result.grid_audit()` solves the model again on a grid
  twice as fine, at the estimates and at 20 draws. It reports:
  - the largest change in the predictions, in residual SDs (0.2 or more: too coarse);
  - the changes in the named predictions and in −2LL;
  - the move of the estimates that the gradient's change implies, as one Newton step in
    standard errors;
  - with `refit=True`, how far each refitted estimate moves.

  A model read from text is rebuilt with more cells; one built in Python can supply a
  builder with `problem.refine(...)`.
- **The full passport.** New sections:
  - *Remedies and their consequences:* for each ridge, the expected RSEs after fixing a
    quantity or a prior on it, and after one more sampling time once `result.remedies()` has
    run;
  - *Model checking:* one line for each check computed (VPC, NPDE, residual patterns, LOO,
    PPC), and how to compute the others;
  - *Grid audit:* for PDE models.

  After `nuts`, each quantity's row adds its prior sensitivity.
- **Identifiability panels.** `result.plot_diagnostics(panels="identifiability")` draws:
  - the profiles computed;
  - the doctor's eigenvalue spectrum;
  - the rank check's directions;
  - the prior-to-posterior contraction of the quantities and named predictions.

### Fixed
- **Candidate designs with an unmeasured output.** A design that measured nothing on one
  output reported an infinite expected error for *every* quantity, including those it
  measured well, because the Fisher information was singular as a whole. The quantities of
  an unmeasured output are now left out of the inversion and listed as unmeasured, and
  D-efficiency is computed over the rest.
- **Experiments that do not all give doses.** A fit whose experiments mixed the model's own
  doses with doses from the data was refused outright. An experiment with no `doses` line
  now simply gives no doses, and the genuine conflict — the model dosing itself while some
  experiments dose from the data — raises an error that names the experiments.
- **`predict(experiment=...)`** asked for the covariates of every experiment instead of the
  one named, so a prediction for one experiment failed when another used a covariate.
- **The plain optimizer's end message.** A run that stopped where the line search found no
  lower −2LL reported only "converged"; it now says so. With several starts, each message
  says which start it came from.

### Documentation
- Two new guide pages: *checking the model* (VPC, NPDE, residual patterns, cross-validation and
  predictive checks, from the results and doctor pages) and *what the data determine* (ridges,
  the rank check, profiles, remedies, candidate designs, the identifiability panels). The grid
  audit has its own page.
- The home page and the NONMEM page list what was added since 0.6.0. The NONMEM page no
  longer lists steady-state doses, resets and rates set by the model as unread: they are read
  since 0.6.0.

## [0.8.0] — 2026-12-17
Several experiments in one fit, variability between studies and sites (any depth, with
`laplace`, `nuts` and `saem`), the numerical rank check before fitting, named predictions
with their contraction from prior to fit, and priors on formulas. Fixes wrong results with
occasions on tables whose measurements are not in `DV` (since 0.5.0). Needs TenQSP 0.9.6.

### Added
- **Several experiments in one fit.** An `experiment NAME` line (`p.experiment("name")` in
  Python) starts an experiment with its own data, units, doses, links and error models; what
  the fit declares before the first experiment is shared, and what an experiment estimates,
  fixes or sets itself is its own (`ka@oral` in the results). Each experiment's links have
  their own error quantities (`conc@iv.additive`) unless an error names a shared one. Every
  method fits the experiments together, with one −2LL, the sum over them; a formula may read
  another experiment's quantity (`V = r*Va@first`). The results carry an `EXPERIMENT` column
  (tables, `individual()`, npde, LOO-PIT), plots and the VPC have a panel per experiment's
  link, residual patterns are checked by experiment, `predict(experiment=)` predicts for a
  unit of one experiment, the passport lists each experiment's data, and `held out
  experiment` holds out whole experiments when nothing in them is their own.
- **A prior on a formula.** `prior t_half = log(2)/ke ~ lognormal(median=6, sdlog=0.3)`
  multiplies the formula's density into the priors of the quantities it reads.
  - It is used with `optimize` and `laplace` (posterior mode) and with `nuts`.
  - It is a soft constraint, not the formula's prior; the printout and the passport say so.
  - A named one is a named prediction: `tf.prior_predictive(problem, summaries=True)` shows
    the prior it actually gives beside the one written. The prior draws are resampled by its
    weight.
- **Named predictions.** A `predict` line names one number from the model's curves:
  `predict cmax = max(conc) from 0 to 24 with dose 4` (`p.predict(...)`, or
  `tf.summary(...)` with any regimen). The functions are `min`, `max`, `tmin`, `tmax`, `auc`,
  `mean`, `at(X, t)`, `time_below` and `time_above`, combined with arithmetic.
  - `result.predict(summaries=True)` gives each with its interval (posterior or approximate),
    its interval from the priors, and how much the data narrowed it (the contraction).
  - After `optimize` and `laplace`, `bounds="profile"` gives confidence bounds along the
    profiles instead: bounds, not quantiles.
  - `tf.prior_predictive(problem, summaries=True)` gives them from the priors before
    fitting.
  - The passport lists them.
- **The numerical rank check.** `tf.identifiability(problem)`, before fitting, asks whether
  any data of the problem's design, however dense and exact, could tell the quantities apart.
  At 5 points drawn from the priors, it splits the sensitivities of the typical unit's curves
  into singular values. A direction is reported as not determined only when it is weak at
  every point, stays weak on a finer grid, shrinks at tighter tolerances, and a step along it
  leaves the outputs unchanged. Directions that are only sloppy are listed apart.
  `result.identifiability()` checks the estimates as well. The passport gives each quantity's
  verdict and the check's report.
- **Variability between studies and sites.** A `group STUDY, SITE` line (`p.group("STUDY",
  "SITE")`) names levels above the unit, outer to inner, any number of them, and a
  distribution takes a spread at each (`lognormal(median=1, sdlog=0.2, sdlog_study=0.2,
  sdlog_site=0.1)`; `cv_`, `sd_`, `var_` and `sdlogit_` alike): each group has its own
  effect, shared by its units. Nesting is checked against the data; `group experiment, SITE`
  takes the experiments as the outer level. `laplace` integrates each outermost group at
  once (the exact marginal likelihood for a linear normal model, checked with three and four
  levels), `nuts` samples the groups' effects, and `saem` fits them with centred latent
  values and a parameter-expanded M step (its −2LL and standard errors per outermost
  group). `result.group_effects()` lists each group's effect; the tables, `individual()`
  and the shrinkage show them per level; the VPC and `predict` draw new groups for new
  units; the doctor warns about a level with fewer than five groups.

### Fixed
- **Wrong results with occasions** (since 0.5.0). An `occasion` fit gave wrong results,
  with no warning, when all three of these held:
  - the measurements were in a column other than `DV` (`observe conc = CONC`);
  - the table had no `EVID` column;
  - the table had no dose records (no `AMT` column, or only zero amounts).

  The occasions were left out: the spread between occasions stayed at its start, and the
  other estimates were fitted without it. Fits like this need to be run again.
- The same tables with a `group` line stopped with a `KeyError` naming a unit, and the
  group checks (a unit in two groups, a site in two studies) did not run. The checks of
  missing times and unit ids did not run either.
- Every check now takes as a unit's records the rows the `observe` lines read, and the
  doses.

## [0.7.0] — 2026-12-15
Model checking: NPDE as the R package npde computes them, a prediction-corrected VPC with
strata, bins and the fraction below the limit, residual patterns in every diagnosis, and
leave-one-out cross-validation (PSIS-LOO by observation, unit, occasion or study, with exact
refits where it does not hold), LOO-PIT and posterior predictive checks. The VPC of a
censored link no longer draws data percentiles below the limit. Needs TenQSP 0.9.6.

### Added
- **Cross-validation and predictive checks.** `result.loo()` gives PSIS-LOO (Vehtari, Gelman
  & Gabry 2017) grouped by what is held out: a new `held out` line in the problem
  (`observation`, the unit, the occasion, or a column of whole units such as a study; the
  unit by default), or `held_out=` per call. A held-out unit is predicted as a new one, its
  values integrated out by importance sampling for each draw; a held-out observation keeps
  its unit's values. After `nuts` from the posterior draws, after `laplace`, `saem` and
  `optimize` from the estimates' normal approximation weighted to the likelihood. Groups with
  Pareto k > 0.7 are refitted without their data, or the LOO becomes grouped K-fold when more
  groups exceed it than there are folds. `loo.compare()` compares models by elpd with its SE;
  `loo.pit` and `loo.plot_pit()` give the LOO-PIT. `result.ppc()` runs posterior predictive
  checks with built-in (`max`, `min`, `tmax`, `last`, `mean`, `auc`) or your own statistics,
  by held-out group, with posterior predictive p-values. The doctor reports on both once
  they have run.
- **Residual patterns in the doctor.** Every fit's doctor now groups the residuals by time,
  time after dose, the prediction, the dose (and time within each dose level, against the
  other doses), the link and the covariates, including data columns the model does not use,
  and the units' normal scores by covariate. A group whose mean is more than 0.5 SD from 0
  with a Holm-corrected p-value below 0.05 (a t-test clustered by unit) is a warning; for
  time and the prediction the spread is tested too (an SD beyond 1.5 or below 1/1.5). The
  residuals are IWRES without parameters varying between units, npd from 200 simulations
  with them (IWRES under `options checks=quick`). What to do is worked out from the fit: for
  a misfit in time, the phase of the predictions and the parameters the predictions there
  depend on most (their elasticities), compared with the other measurements.
  `result.patterns(by=, bins=, residual=)` returns the table, the data and a plot.
- **Prediction-corrected VPC.** `result.vpc(corrected=True)` scales each measurement and
  simulated value by the bin's median PRED over its own PRED (Bergstrand et al. 2011; added
  instead of multiplied on a link observed on a log scale), as PsN's `-predcorr` and the R
  package vpc do.
- **Strata and bins.** `by=` takes a list of columns (every combination) or
  `{column: cut points}`, and `groups=` cuts a continuous column into equal-count groups;
  `bins=` takes a number of bins, `"distinct"` or the bin edges. The same in
  `tf.prior_predictive`.
- **The fraction below the limit.** A censored link's VPC gets a second panel, the fraction
  of measurements below the limit per bin against the simulated interval (`blq=False` leaves
  it out), and `v.table` its columns. The limit is drawn as a dotted line.
  On the same measurements and simulations, the percentiles, intervals and fractions below
  the limit equal the R package vpc's (`validation/vpc`).
- **NPDE.** `result.npde(n=1000, seed=0, blq="cdf")` computes normalised prediction
  distribution errors as the R package `npde` does: pd from data simulated with the same
  design and new units, npde after decorrelating each unit's measurements of one output by
  the inverse Cholesky factor of their simulated covariance, and censored measurements
  imputed from the simulations (`blq="cdf"`, Nguyen et al. 2017) or left out (`"omit"`).
  `.table` has unit, TIME, link, DV, PRED, EPRED, pd, npd, npde and CENS per measurement;
  `.tests` has the mean, variance, normality (Shapiro–Wilk) and global tests per link;
  `.plot()` draws a QQ plot, a histogram and npde against TIME and PRED.
  `result.tables(npde=nd)` adds the columns to `sdtab`. It works after every method (after
  `nuts`, a posterior draw per simulated study). On the same data and simulations it gives
  the R package's pd exactly and its npde to 1e-12 (`validation/npde`).

### Changed
- **The VPC of a censored link** no longer draws a data percentile that falls below the
  limit (it is not known; it used to be drawn as if every censored value were at the limit),
  and its simulated values are no longer raised to the limit. VPCs of links without
  censoring are unchanged.

## [0.6.0] — 2026-12-13
NONMEM data with steady-state doses, resets and model-set infusions; covariates that change
within a unit; gamma, beta, Box-Cox and Student-t distributions between units; a conditional
VPC; centred sampling under NUTS; prior predictions for a regimen; and the likelihood
contract in the passport. SAEM stops exploring sooner where the fit no longer improves
(the estimates can differ within their uncertainty). Needs TenQSP 0.9.6.

### Added
- **Steady-state doses, resets and model-set infusions from the data.** Dose records at
  steady state (`SS` 1 or 2, with `II`), resets (`EVID 3`, and `EVID 4` for a reset and a
  dose) and infusions whose rate or duration the model sets (`RATE -1`, `-2`, with
  `rate centr = R1` or `duration centr = D1` in the model, the parameter then estimable) are
  read instead of refused. `check()` names the rows of a `RATE -1`/`-2` record into a
  compartment where the model sets no rate or duration; `table()` writes the records back so
  that they read the same; a unit's summary counts its resets. Needs TenQSP 0.9.6.
- **The likelihood contract.** `problem.likelihood_contract()` declares, for each observed
  output, its sampling unit (an observation), the dependence it assumes (residuals
  independent; within a unit through its varying values, and within an occasion), its
  likelihood (error model, scale, censoring, smooth floor; exact or exact given the units'
  values; a written likelihood as written) and its effective sample size (measurements used,
  censored ones counted, in how many units). The passport shows it after "The run", with how
  the method computes the whole likelihood (exact, Laplace/FOCE-I, stochastic EM with −2LL by
  importance sampling, or the exact posterior), and `passport.json` holds it under
  `likelihood`. Recorded, not yet enforced.
- **Prior predictions for a regimen.** `tf.prior_predictive(problem, regimen=, times=,
  outputs=, covariates=, between_units=, n=, seed=, name=)` predicts before the fit, as
  `result.predict` does after it: the typical unit's outputs at `times` under `regimen`, the
  median and 95 % interval over draws from the priors, labelled `prior` (`.draws` holds the
  draws). `name=` keeps it in `problem.prior_predictions`, and a fit of the problem lists it in
  its passport under "Prior predictions". Without `times=`, `tf.prior_predictive` is the
  prior predictive check against the data, as before. Checked against the closed form run on
  each draw.
- **Centred sampling under NUTS.** `method nuts centred=CL,V` (`p.method("nuts",
  centred=["CL", "V"])`, or `centred=all`) samples those varying parameters as each unit's
  value on the scale where its family is normal, with the population distribution as its
  prior, instead of its normal score. Better when the data determine each unit well (low
  shrinkage); the non-centred default stays better when they do not. Normal, lognormal and
  logitnormal; a `correlate` block all centred or none; effects between occasions stay
  non-centred. After a NUTS run the doctor notes parameters with shrinkage below 20 % (for
  `centred=`) and centred ones above 30 %. Checked: the centred potential equals the
  non-centred one plus the log Jacobian of the change, to rounding.
- **Conditional VPC.** `result.vpc(conditional=True)` simulates the data's own units instead
  of new ones: each study draws every unit's scores given its data (after laplace, a normal at
  the conditional mode with the inverse FOCE-I curvature as covariance; after saem, the same at
  the conditional mean; after nuts, the units' scores of the study's posterior draw), then
  residual errors. It checks the structural and error models given the units. Labelled in the
  title; `VPC.conditional`. Checked against the closed-form distribution of the linear model's
  scores given the data.
- **More distributions between units: `gamma`, `beta`, `boxcox`, `student` and
  `logstudent`.** `gamma` and `beta` (already priors) now also describe how a parameter
  varies between units, in all their ways of writing (`gamma(mean, cv)`, `beta(mean,
  concentration)`, ...), with covariate formulas as for the other families. Three new
  families add a shape: `boxcox(median, sdlog, power)` (NONMEM's Box-Cox on the log scale,
  Petersson et al. 2009; `power=0` is the lognormal), `student(mean, sd, df)` and
  `logstudent(median, sdlog, df)` (heavier tails than the normal and the lognormal). The shape
  is estimated with the rest, or held with `fix()`. Each unit's value is still the family's
  quantile at its normal score, so `method laplace` and `nuts` take every family; the gamma,
  beta and Student-t quantiles and their derivatives by the score and the shapes (to second
  order, as the Laplace gradient needs) are computed here, as JAX has neither, and checked
  against SciPy to 1e-11 at scores from −8 to 8. `method laplace` fits a shape with its exact
  gradient: on the theophylline data, Box-Cox on ka reaches −2LL 351.62 at power 0.75
  (lognormal: 353.98), the minimum of a profile over the power. The doctor reports whether
  the data determine a shape, and −2LL at the simpler family it contains. `method saem`
  keeps normal, lognormal and logitnormal.
- **Covariates that change within a unit.** A covariate whose value changes within a unit
  (a weight at each visit, a creatinine clearance) is now read at every time, and the
  parameters computed from it change with time: each stretch of time has its own value, from
  the fit's formula at the covariate values that hold over it, and the states carry over.
  Every row of the unit gives a value at its time (dose rows and `EVID 2` rows included, as
  NONMEM reads covariates). A new statement, `interpolate` (`p.interpolate(...)` in Python),
  says how the value runs between rows: `next` (the default, as NONMEM: a row's value holds
  up to it), `previous` (as Monolix: from the row on) or `linear` (straight lines; the
  parameter is drawn as a straight line between its values at the rows, exact when the
  formula is a straight line in the covariate). A row's own time gives its own value. The
  switches are exact segment boundaries of the solver, as for occasions, and work together
  with occasions. Checked against the closed form of a one-compartment bolus for all three
  conventions. A covariate constant within every unit is read once per unit as before, so
  existing fits do not change. Two different values at one time are refused; `method saem`
  refuses such a covariate in a distribution's arguments; the per-unit tables leave the
  values that change with time empty, and `result.model()` is refused for a unit whose
  values change.

### Changed
- **SAEM's exploration is extended only while the fit to the data still improves**: the
  check is now on the chains' −2LL of the data given their units' values, not on every
  population value. With many population values, one of them crossed the line by chance in
  nearly every window, and on a ridge (a parent and its metabolite: ka, V and k) they wander
  without changing the fit, so the exploration ran to 450 iterations on most problems. The
  parent–metabolite tutorial now stops at 150 (217 s instead of 275 s, the same −2LL); a
  replicate still improving is still extended (warfarin, occasions: 250).
- **The doctor tells a replicate that did not reach the best fit from replicates that
  disagree.** A SAEM replicate whose −2LL ends more than 3.84 above the best has not reached
  it (on warfarin with sex on the volume and `combined1`, 4 replicates of 27, stuck where the
  error is nearly all proportional; FOCE-I from there goes straight to the best fit). It is
  named and left out of the comparison by standard errors, instead of a warning that the
  replicates disagree with the advice to run longer, which did not help. A warning remains
  when only one replicate reached the best.

### Fixed
- **A quantity with bounds can no longer come out a rounding error past its bound.** On
  the log scale within bounds, `exp(log(50))` of a point a rounding error beyond the bound
  gave 50.000000000000014; such a value (the end of a profile's scan, with TenQSP 0.9.5) is
  now clipped to the bound, the derivative unchanged.

## [0.5.0] — 2026-12-04
Variability between occasions (IOV) and sandwich standard errors, both checked against
NONMEM 7.6. Needs TenQSP 0.9.4, on whose native backend fits with occasions run.

### Added
- **Sandwich standard errors**: `options se=sandwich` gives NONMEM's default covariance step,
  \(H^{-1} S H^{-1}\) with S the sum of each unit's gradient of its term of −2LL times
  itself, for `laplace` (the units' gradients by the implicit function theorem, as the
  fit's) and `saem` (each unit's expected score from Louis' importance draws). Checked
  against the exact likelihood of a linear model and against NONMEM 7.6's default `$COV`
  (`validation/occasions`): FOCE-I's standard errors agree with NONMEM's to 0.02 %, SAEM's
  within 3 %. The default stays the Hessian (`se=hessian`, `MATRIX=R`).
- **Variability between occasions (IOV)**: `occasion OCC` names the occasion column, and a
  spread between occasions is one more argument of a distribution,
  `estimate CL ~ lognormal(median=0.13, sdlog=0.3, sdlog_occasion=0.1)` (`cv_occasion`;
  `sd_occasion` or `var_occasion` for a normal; `sdlogit_occasion` for a logitnormal). Each
  occasion of each unit has its own effect on top of the unit's own, as NONMEM's ETA per
  occasion with `$OMEGA BLOCK(1) SAME`. The value changes at the occasion's first record
  within the unit's one run, so the state carries over; a trough recorded with the earlier
  occasion at that time keeps its values, as in NONMEM. `laplace`, `saem` and `nuts` fit
  it; `result.individual()` gives each occasion's values (`CL@1`, `CL@2`), and
  `result.shrinkage` the occasion effects' shrinkage. Checked against NONMEM 7.6 (FOCE-I,
  `validation/occasions`): −2LL −76.236 against NONMEM's −76.226, the same estimates and
  standard errors to three digits. A fit with occasions runs on TenQSP's native backend
  (TenQSP 0.9.4): on that example FOCE-I takes 68 s and SAEM 139 s.

### Changed
- Needs TenQSP 0.9.4 or later.

## [0.4.0] — 2026-12-03
Population fits by SAEM, as Monolix, with standard errors by Louis' formula and the exact
−2LL by importance sampling; Monolix's `combined1` error model and censoring between two
limits, so that −2LL can be compared with Monolix's; profiles at chosen values and one-sided
limits at a bound; a fix to FOCE-I where a unit's conditional density has two modes. Two new
tutorials compare `saem` with Monolix (warfarin; a drug and its metabolite). Needs TenQSP
0.9.2; SAEM is faster with TenQSP's next release.

### Added
- **`combined1(a, b)`**: a residual error whose SD is `a + b·f` (the SDs add), Monolix's
  `combined1` and its default; `combined(a, b)`, `sqrt(a² + (b·f)²)`, is its `combined2`.
  With it, −2LL can be compared with Monolix's for the same model.
- **Censoring between two limits**: `censor conc where CENS == 1 below 0.1 above 0` (Python:
  `p.censor("conc", below=0.1, above=0, where="CENS == 1")`; `above` a number or a column).
  A censored value's term is then the probability of the interval, as Monolix's censoring
  with a `LIMIT` column (0 for a concentration). Without `above`, M3 as before. Monolix's
  parent–metabolite demo (80 subjects, 113 values below 0.1): at Monolix's estimates,
  −2LL 8406.2 ± 0.2 by importance sampling, Monolix's 8406.0 ± 0.4 (M3 would give 8300.7).
- **`method saem`**: population fits by stochastic approximation EM, as Monolix, with the
  same problem text as `laplace` (normal, lognormal and logitnormal parameters between
  units; covariate formulas; correlations). Markov chains of every unit's values, all chains
  of all replicates in one batched run per proposal; the distributions between units by an
  exact M step, the error parameters by an M step at the chains' predictions, the quantities
  the model reads by a Newton step from differences. Exploration extended while the traces
  drift; 3 replicates from dispersed starts by default, their agreement checked by the
  doctor. Options on the method line: `explore`, `smooth`, `replicates`, `chains`,
  `samples`. The −2LL by importance sampling (`result.m2ll` with `result.m2ll_se` and the
  lowest effective sample size), standard errors by Louis' formula (the observed
  information of the exact likelihood from the importance draws, as Monolix's; draws added
  until a jackknife puts each standard error's Monte Carlo error below 10 %; a spread near
  0 without information has none, as an estimate at a bound),
  conditional means (`result.individual(kind="mean")`). No profile after saem (refit with
  laplace). As f-SAEM, a proposal from each unit's Laplace approximation (mode and FOCE-I
  curvature) joins Monolix's kernels, so 150 + 100 iterations suffice by default (1.5–1.6×
  faster than 300 + 200 without it, replicates closer). Theophylline: the estimates of
  FOCE-I, −2LL 355.36 ± 0.10 (NONMEM's IMP 355.47).
- **`result.exact_m2ll()`** after `laplace`: the −2LL at the estimates by importance
  sampling (a defensive mixture around the conditional modes with FOCE-I's curvature,
  adapted twice to its own weighted draws, as NONMEM's IMP), with its Monte Carlo SE;
  the doctor then reports FOCE-I's gap to it (theophylline: FOCE-I 1.5 lower).
- **`result.plot_corner()`** after `nuts`: the posterior as a corner plot (histograms on the
  diagonal; each pair's draws with 39 % and 86 % contours; the posterior medians and,
  with `mark=`, other values marked; log axes for log-scale quantities). Tutorial 1 §2
  shows it for one subject.
- **`profile(name, values=[...])`**: the profile at values you choose, each side outward from
  the estimate and every fit from its neighbour, so it follows one branch of the likelihood
  (a loop of independent fits from fixed starts can jump between branches and draw a zigzag).
  No walk, no scan, no stop at the cut-off; `points`, `step`, `scan` and `scan_range` are
  refused with it.
- **A one-sided limit for a quantity at its bound**: `profile()` of a quantity that ended at a
  bound written for it (no standard error) goes away from the bound on a geometric grid of
  distances and halves to the crossing of the one-sided cut-off (2.71 at 95 %), and reports
  "ka at most 2.025": `Profile.one_sided`, a `doctor()` note, and the near-bound warning now
  says to profile it. Before, such a profile used the two-sided cut-off and the usual walk.
- **Ragged profiles repaired**: a point of the walk or of `values=` that lies above the line
  between its neighbours is refitted from their fits, and replaced where that lowers −2LL
  (its first fit had missed the optimum its neighbours found). `Profile.repaired` lists them,
  and `doctor()` reports a ragged profile, advising `profile()` over hand-made loops of fits
  from fixed starts, which can jump between branches of the likelihood.

### Changed
- **Every compiled function kept in the compilation cache**, not only those JAX took a
  second or more to compile (its default): a fit compiles dozens of small functions
  besides the likelihood, together several seconds that every fit paid again. SAEM with the
  default settings, 12 cores: theophylline 25.6 → 20.6 s, Friberg 34.6 → 28.4 s, warfarin
  58.7 → 53.6 s; theophylline with NONMEM's settings on one core 33.0 → 27.7 s; the same
  estimates and −2LL. A few MB more on disk. Only in tenqsp-fit's own cache directory, and
  not when `JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS` is set.
- **`saem` and the exact −2LL by importance sampling simulate without derivatives** where
  nothing is differentiated (the Markov chains, the chains' −2LL, importance sampling): a
  second batched function built with TenQSP's `derivatives=False`; the Laplace proposal
  keeps the derivatives. With TenQSP's native backend from its next release, SAEM with the
  default settings takes 32 s instead of 41 s on theophylline, 60 s instead of 69 s on
  Friberg and 104 s instead of 137 s on warfarin; −2LL agrees within its standard error.
  The first fit of a model structure also compiles the second function once.
- **`saem` updates its Laplace proposal less often and more cheaply**: every 10 iterations of
  the exploration as before, but every 50 of the smoothing, and each update by at most 4
  Fisher-scoring steps from the last modes (the first is still run to convergence; the
  acceptance step corrects an inexact proposal). With the default settings on 12 cores:
  theophylline 29 s instead of 31 s, Friberg 36 s instead of 60 s (its exploration now
  passes the drift check at 150 iterations instead of being extended to 450), warfarin 69 s
  instead of 105 s. The estimates agree with the previous ones within 1.1 % (warfarin's
  lag time 2.5 %, where another seed alone moves it 10 %); −2LL within its standard error.

### Fixed
- **`method laplace` (FOCE-I) could report a −2LL too high when a unit's conditional density
  has more than one local mode**, as with a lag time (a sampling time on either side of
  it). Each unit's inner fit started from zero, or from the modes carried along the fit, and
  could end in the poorer mode; the fit then reported, and optimized, a −2LL that depended
  on the path taken. Now the inner fit is also run from fixed random starts, per unit
  keeping the best, at the start and the end of a fit and wherever no starting modes are
  given (`obj(x)`, the final −2LL); a fit whose end this lowers goes on from there.
  Tutorial 5 (warfarin, lag time), one start: −2LL 689.58 → 647.62 (one subject had been in
  the poorer mode; the estimates barely move), and the drop for sex on V is 14.5, not 56.5.
  Theophylline, phenobarbital and myelosuppression: the same −2LL and estimates. Cost: two
  searches per fit, each about the time of a few evaluations.
- **The doctor checks the gradient of a `method laplace` fit.** It left laplace out ("its
  gradient is itself a difference"), which stopped being true in 0.3.0. The fit's gradient
  is now checked as for `optimize`: against central differences of -2LL at rtol / 100, with
  the modes found again at each point. On the native backend, which gives no second
  derivatives, the gradient's terms are differences at fixed modes, and the check finds their
  noise; with the JAX backend it is exact. Theophylline: agreement to 0.0014 % (native),
  0.0022 % (JAX); both reach the same -2LL, 353.9837. A gradient off by 10 % is a warning.
- **`profile(scan_range=...)` with an end its scale cannot hold** (0 or below for a quantity
  on the log scale, a bound itself): since 0.3.1, which maps a fit's value on a bound to a
  large finite one, such an end was taken as about 1e-308 and the scan ran towards it. That
  side is again left unscanned, as before 0.3.1. Found with `values=` (under Added),
  which refuses such values.
- The test of the exact laplace gradient ran on the native backend and so tested the
  differences instead; it now runs on JAX and checks that the exact path was used.

## [0.3.1] — 2026-11-27
A bug-fix release. Needs TenQSP 0.9.2, which fixes three cases where transport could make a
field negative and speeds up sparse solves for models with an inflow that depends on an
integral of a field.

### Fixed
- **A start that ends with a value exactly on its bound no longer loses the fit.** When one
  start of a multi-start fit ended with an estimate on a lower bound of 0 (for example an
  error term at 0 after exp(u) underflowed), mapping the endpoints back to the fit's scales
  raised `ValueError: math domain error` after the optimization had finished, and the best
  fit was lost. Such a value now maps to a large finite value on the fit's scale, as a
  value on a bound already did for bounded quantities.

## [0.3.0] — 2026-11-22
Faster fits: TenQSP's native solver, bounds kept as bounds and a stopping rule on -2LL.
Results can change: fits that stopped at a bound or before the minimum now reach it.
Needs TenQSP 0.9.1.

### Added
- **Models given by formulas of t** (NONMEM's `$PRED`): a model with no equations and
  outputs written as formulas, fitted by every method with no solver. A dose enters as a
  parameter set from a data column (`D = DOSE`); `doses` lines and dose rows are refused,
  with that way out in the message. The summary and `doctor()` say that no solver runs.

- **`options cache`** (`on` by default): JAX's compilation cache on disk, in
  `~/.cache/tenqsp-fit/jax` or the directory `TENQSP_FIT_CACHE` names, so a problem fitted
  again compiles nothing (a Friberg myelosuppression fit: ~23 s of compiling becomes ~2 s).
  `cache=off`, or `TENQSP_FIT_CACHE` set to empty, turns it off.

### Changed
- **TenQSP's native solver** (`options backend=auto`, the default): the units' simulations
  run on TenQSP's BDF compiled by numba wherever the model allows it (forward derivatives, no
  events or conditions on time), else on JAX; estimates agree with the JAX solver to
  round-off. A population fit of Friberg's model to 20 patients: 44 s with JAX, 9 s native.
  The first fit of a model compiles its solver once (cached on disk). `backend=jax` or
  `backend=native` chooses. Needs TenQSP 0.9.1 (0.9 brings the native solver, 0.9.1 fixes
  a ZeroDivisionError in it); numba is now a dependency.
- **The setup compiles less**: the fit's one compiled function (value, gradient and the
  run's steps, with the tolerances and the step limit as inputs) also serves the standard
  errors and the doctor's checks, and the step limit is set from the fit's first run instead
  of a separate run and build.
- **Profiles stay within the bounds** of the quantity profiled (walk and scan).
- **Bounds are kept as bounds** (ADR 0006): `method optimize` uses L-BFGS-B on −2LL (or
  trust-region least squares where −2LL is a sum of squares), and `method laplace` and
  profiles use the same optimizer, all from SciPy, instead of Optimistix and BFGS on scales
  that mapped bounds away (the logit). On those scales a quantity pushed near a bound could
  not come back: fits ended on a bound, with a near-bound warning, above the optimum (in one
  fit 4.3 above it in −2LL). **Fits can end at a lower −2LL than before, and estimates near
  a bound change.** A bounded quantity is now estimated on the log scale when its lower bound
  is 0 or above, else as it is; the summary says `log scale, bounded` or `as is, bounded`.
  Default priors and NUTS keep their scales.
- **A start ends when −2LL stops moving**: also when its last 5 steps lowered −2LL by less
  than 1e-4 in all (before, 1e-8 on −2LL and on the parameters, which a stiff model's −2LL,
  carrying an integration error of order 1 at the default tolerance, kept from being met:
  one fit spent most of its time lowering −2LL by less than 1).
- **A rejected step costs one run**, not two (the point was run again to ask whether the
  model ran there). A start whose derivatives are not finite is drawn again.
- **The doctor's ridges leave out quantities at a bound**: an active bound is a result, not
  something the data fail to determine.
- **Needs SciPy 1.16 or later; no longer needs Optimistix.**
- **`method laplace` is faster** (ADR 0005): the objective is compiled once for the fit, the
  standard errors, the modes and the doctor (it was compiled four times); the inner fit takes
  one run of the units per step (Fisher scoring) and starts from the modes predicted at the
  new point; the gradient is exact (second derivatives from the solver, forward over
  forward) instead of central differences. Estimates can change in the last digits.
- **One XLA thread**: on import, tenqsp-fit sets `XLA_FLAGS` to one thread unless it is
  already set (to anything) or JAX has started: the many small operations of a fit run
  faster that way. Set `XLA_FLAGS` yourself to choose otherwise.

### Fixed
- The doctor's tolerance check after `method laplace` compiled the gradient again (some 20 s
  on a Friberg myelosuppression problem), although the tolerances are an input of the compiled
  function so that it can be rerun at tighter ones.
- A fit whose estimates have two or more directions in which -2LL does not change (or
  hardly) stopped with "The truth value of an array with more than one element is
  ambiguous" when the doctor grouped them, instead of reporting them.

## [0.2.1] — 2026-11-10

### Added
- **Tutorials**, run by the test suite: 1, theophylline (one subject by `optimize` and
  `nuts`, each subject alone, then the population by `laplace`, each checked against R's
  `nls` and `nlme`); 2, a transit delay and absorption (what a sparse and a rich design
  determine; profile intervals against standard-error intervals over ten simulated studies);
  3, phenobarbital in newborns (covariates from sparse routine data, checked against
  NONMEM's run of the same model; shrinkage); 4, myelosuppression (a simulated
  dose-ranging study, a prediction for a new dose, and the dose a virtual population of the
  fitted model picks); 5, warfarin (checked against Monolix's fits; a sex effect that is a
  weight effect).
- **Example data:** phenobarbital (`nlme::Phenobarb`) and warfarin (the Monolix demo set),
  with `docs/examples/DATA.md` giving the source of every dataset.
- **Doses into one element of a field** over categorical axes: `doses DAMT at t=2 into
  Cpla[phage=mxp1001]`, and in the CMT form `doses CMT 1 into Cpla[phage=mxp1001]`. Doses
  given as a column may take several `doses` lines, one per place (two phages given together).
- **`result.vpc(rtol=, atol=)`**: the VPC's simulations at other solver tolerances than the
  fit's, without a rebuild. A fit's tolerances set for the last digits of −2LL can make the
  VPC far slower than it needs to be.
- **A VPC by group:** `result.vpc(by="GROUP")` draws one row of panels per value of a data
  column (dose groups, studies), each with its own time bins and percentiles; also
  `tf.prior_predictive(problem, by=...)`.

### Fixed
- **Standard errors with a wide box.** An estimate counted as "at a bound" when it lay within
  1 % of its box's width from it, so in a box several decades wide (`in (100, 1e8)`, as
  written for rate constants and burdens) an estimate well inside it (23,479) was "at the
  lower bound 100". It then got no standard error, and the others' were computed with it held
  fixed: **too small**, under a status "ok". Near a bound now means within 1 % of the
  estimate's or the bound's size (or of a narrower box's width); an estimate held at a bound
  is named in `result.covariance_status`, which then begins with "conditional".
- `tf.fit(problem, method="optimize")` refused a problem written without a `method` line
  ("no method"); `method=` now stands for it.
- A profile whose end was not reached printed it as `nan`; it now says "not reached".
- A profile that reached a bound went on refitting points next to it,
  and a value on a bound gave a divide-by-zero warning.
- A model whose formulas use the model's own notation, such as a field at a boundary
  (`Psen = Pdl(w=1)`, a transit delay), could not be fitted: building the units, the
  summary, and fixing or estimating a name the model defines all stopped at that formula.
  A test now fits a model using every notation TenQSP's formulas allow.
- `result.model()` after a population fit (method laplace) failed; it now writes the model
  with each varying parameter at its typical value.
- Estimating a named total or slice of the model's fields (`B_tot = sum_s(B)`) is refused
  with a message saying what it is, as for the model's other named formulas.

## [0.2.0] — 2026-11-09

### Added
- **Parameters per category.** Each entry of a model parameter with one value per category
  (`param k[strain]`) is a parameter of the fit: `estimate k[R] = 3e-11`, `fix k[S] = 1e-8`,
  or the whole table, `estimate k[strain] = {S: 3e-8, R: 3e-11}` (nested braces over several
  axes). Entries take bounds, priors, distributions between units and correlations, and
  formulas of the fit set them (`k = k_all` gives every category one estimate;
  `k[R] = k[S]*f`). The results, the doctor and the tables name entries as `k[R]`.
- **Models that read a table's entry by label** (TenQSP 0.8.0's `Vvas[organ=spleen]`,
  `iKp[phage, organ=liver]`): estimating or fixing `Vvas[spleen]` reaches every place the model
  reads it.
- **One residual SD for several links** (NONMEM's `SAME` for residual error): an error
  model's number may be a name estimated or fixed once, `error conc ~ additive(s)` and
  `error conc2 ~ additive(s)` with `estimate s = 0.2`; in Python `tf.additive("s")`. Any part
  of `combined` and `power` can be shared this way.
- **Estimates at a bound** are marked in `result.table()` (column `bound`, and "at its lower
  bound" in the printout). They have no standard error or interval, and the other quantities'
  standard errors are computed with them held at the bound.
- **`result.model()`**: the TenQSP model with the fitted values in (estimated, fixed and
  formula-set parameters, table entries included), written at full precision by
  `.to_text()`; `result.save()` writes it as `fitted_model.tq`.
- **A doctor note on scales:** a quantity held above 0 by the log scale only because its start
  was positive is named when its written prior puts weight below 0, or when quantities that
  share its prior (or its table) were estimated as they are.

### Changed
- **Needs TenQSP 0.8.0 or later** (for models that read a table's entry by label).
- **Shorter steps for `method optimize` and profiles:** one step moves no quantity by more than
  a factor 100 (on its log or logit scale). Along a nearly flat direction, Levenberg–Marquardt
  and BFGS could propose steps of hundreds of powers of ten, where the model does not run;
  each was refused and halved about ten times. In a two-strain phage fit this removes the 12 %
  of failed runs, makes the fit 2–4 times faster and, from poor starts, keeps a weakly
  determined rate from being thrown to 1e-195 and left there.
- **The doctor's failed-runs check** tells failed runs near the estimates from those far from
  them: when every failed run checked was far (an overshoot the fit came back from) it is a
  note, not a warning.

### Fixed
- A model parameter declared without a value (`param k`, `param k[s]`), its start given by the
  fit, made `tf.objective` and `tf.fit` fail with "No value for k".
- A dose row with `AMT` 0 (a placebo record) was refused as having no amount.
- `k = k_all` for a parameter per category was accepted when read and failed when the fit
  started; it now sets every category.
- A model with an observable or a named formula that reads a parameter per category
  (`observable whole = C*Vo[organ]`) could not be fitted at all, even when that observable was
  not linked: reading what each observable depends on refused `Vo[organ]`.
- `observe` refuses an observable with one value per category (or per point of a continuous
  axis) at that line, and says to write one observable per category; such an observable used
  to be accepted and the fit then failed inside the library. `observe conc[phage=p1]` says
  that an observable cannot be sliced there (it suggested `==`).
- The docs said to write the censored part of the data into a written likelihood, which cannot
  read the data's columns; they now say to use an error model with `censor`, and so does the
  message for a written likelihood given with `censor`. The estimates
  chapter says that a quantity which may be negative needs bounds spanning zero, and what an
  additive error on a log10 link means (lognormal measurements; the SD on the log10 scale).

## [0.1.0] — first release

tenqsp-fit's first release: fitting TenQSP models to data, with a diagnosis of what the data
can and cannot determine. It needs TenQSP 0.7.0 or later.

### Writing a fit
- **A fit as text** after the TenQSP model (`fit`, `data`, `observe`, `estimate`, `error`,
  `prior`, `method`, `options`), in the same file or apart, or **built in Python** with one
  call per line; the two give the same problem. Unknown words and impossible values are
  refused with a message that names the line.
- **Data** in the NONMEM layout (dose rows with `EVID`, `AMT`, `CMT`, `RATE`/`DUR`, `ADDL`/`II`,
  `MDV`) or the R layout (the dose as a column), long or wide; column names mapped in the
  `data` line; rows left out with `ignore`; measurements below a limit of quantification (M3);
  covariates read once per unit.
- **Estimates** with one value, or varying between units (`lognormal`, `logitnormal`,
  `normal`, `exponential`, `weibull`), with covariates and formulas, correlations
  (`correlate`), fixed values and bounds (`in (lo, hi)`).
- **Residual error models** (additive, proportional, combined, power; also on a transformed
  output such as `log(conc)`), or a likelihood written out.
- **Priors** (normal, lognormal, logitnormal, exponential, weibull, gamma, beta, uniform;
  LKJ(2) for correlations), used by `nuts` and, as penalties, by `optimize` and `laplace`.

### Methods
- `method optimize`: maximum likelihood for individual models and for parameters common to
  all units; Levenberg–Marquardt when every error is additive with a known size, BFGS on −2LL
  otherwise; several starts on request; standard errors from the curvature.
- `method laplace`: population models by the Laplace approximation (FOCE-I), with standard
  errors, each unit's estimates and shrinkage.
- `method nuts`: Bayesian fits by the No-U-Turn sampler (NumPyro), non-centred, chains in
  parallel, with R-hat, effective sample sizes and divergences.
- Exact derivatives from TenQSP throughout; BDF by default, with Radau as fallback.
- Ctrl-C stops a fit, a profile or a sampler and keeps what was done.

### Results
- A printout, the same as data, each unit's values, NONMEM-style tables (`sdtab`, `patab`),
  goodness-of-fit plots, individual plots and visual predictive checks.
- **Profile likelihood** for any quantity, with its shape (closed, flat, not reached).
- **Predictions for a new regimen**, with their uncertainty and, on request, a new unit's
  range.
- **The doctor**: ridges (quantities the data cannot tell apart), weakly determined
  quantities, the condition number, several optima, convergence, bounds, shrinkage, a
  tolerance check, a gradient check, jumps in the model and failed runs, each with what to
  do.
- **The passport**: one document per fit with what was run (hashes of the problem text and
  the data, versions, platform) and what the data determine. `result.save(folder)` writes the
  fit, its tables, plots and passport.

### Documentation
- Two quickstarts (a population PK fit; a QSP model with a structured population), a guide
  in seven chapters (including one for NONMEM users), a page per method, a page listing what
  0.1 does not do yet, and decision records for the defaults.
