# tenqsp-fit

**Fitting [TenQSP](https://tenqsp.github.io/tenqsp/) models to data, with a diagnosis of what
the data can and cannot determine.**

A fit is written as text after the model, in the way NONMEM, Monolix and nlmixr2 users write
one, or as the same statements in Python:

```text
model theoph
param ka=1.6, CL=0.04, ke=0.086
d_t(depot) = -ka*depot
d_t(centr) = ka*depot - ke*centr
observable conc = centr*ke/CL

fit theoph_pop
data "theoph.csv" with ID=Subject, TIME=Time, DV=conc
unit ID
doses Dose at t=0 into depot
observe conc = DV

estimate ka ~ lognormal(median=1.5, sdlog=0.5)     # varies between subjects
estimate CL ~ lognormal(median=0.04, sdlog=0.5)
estimate ke = 0.08                                  # one value for all subjects
error conc ~ additive(1)

method laplace
```

```python
import tenqsp_fit as tf

result = tf.fit(tf.load("theoph_pop.tq"))
print(result)          # estimates, standard errors, and what the doctor found
```

## What it does

- **Six methods, and one that chooses between them.** `optimize` fits one set of parameters (one experiment, or the data
  pooled) by least squares or maximum likelihood, from several starts. `laplace` fits a
  population, with parameters that vary between units, by the Laplace approximation
  (FOCE-I); `saem` fits the same population by stochastic approximation EM, as Monolix,
  with the exact −2LL by importance sampling. `nuts` samples the posterior with the
  No-U-Turn Sampler; [`vi`](methods/vi.md) approximates that same posterior by fitting one
  normal shape to it, for when `nuts` is too slow; and [`smc`](methods/smc.md) carries a
  cloud of particles from the priors to it, which is what finds a posterior's several modes
  and returns the evidence. [`auto`](methods/auto.md) fits the cheap method that suits the
  data and then **recommends** what to run next, with the evidence for it and an estimate of
  what it would cost -- including recommending that nothing more be run.
- **The model is any TenQSP model**: compartments, or structured populations over age, size
  or depth, with doses, events and categories. TenQSP gives exact derivatives of every
  output: `optimize`, `laplace` and `nuts` use exact gradients.
- **A diagnosis with every fit.** The doctor reports quantities the data cannot tell apart
  (ridges), quantities that are only weakly determined, several optima, estimates at a
  bound, shrinkage, and whether the solver's tolerance was tight enough. The passport writes
  all of it, with every default and version, into one document.
- **Results** as pharmacometricians expect them: a parameter table with standard errors,
  individual estimates, goodness-of-fit plots, visual predictive checks, NPDE, profile
  likelihoods, NONMEM-style tables, predictions for new regimens, and a results folder.
- **Model checking**: VPCs (prediction-corrected, stratified, with the fraction below the
  limit), NPDE, residual patterns in every diagnosis, leave-one-out cross-validation by
  subject, occasion or study (PSIS-LOO, with exact refits where it does not hold), LOO-PIT,
  and posterior predictive checks with statistics of your choice
  ([checking the model](guide/checking.md)).
- **What the data determine, and what would**: a rank check before fitting, profile
  likelihoods, the expected consequences of fixing a quantity, a prior or one more sampling
  time, candidate designs compared by their expected standard errors, and, after `nuts`, how
  much each answer depends on the priors ([what the data determine](guide/determined.md)).
  For PDE models, a [grid audit](guide/grid.md) says whether the grid is fine enough for the
  data.
- **Several experiments in one fit** (in vitro and in vivo, IV and oral), variability between
  studies and sites, priors on formulas of the estimates, and named predictions such as an AUC
  or a time to a threshold, with their intervals.

## Where to start

- [Install](start/install.md)
- [Quickstart: a population PK fit](start/quickstart-population.md), theophylline in
  12 subjects, about a minute
- [Quickstart: a QSP model with a structured population](start/quickstart-qsp.md), bacteria,
  phage and infected cells by infection age, and what the data cannot determine

tenqsp-fit is under active development; what is not done yet is listed in
[not yet](not-yet.md).
