# method saem

A population fit by stochastic approximation EM (SAEM), as in Monolix: parameters that vary
between units, estimated from Markov chains of each unit's values instead of the Laplace
approximation. The −2LL is computed afterwards by importance sampling, so it is exact up to
a Monte Carlo error that is reported.

```text
method saem
```

The problem text is the same as for [`laplace`](laplace.md); only the method line changes.
SAEM needs no derivatives of the model, and its cost does not grow with the square of the
number of varying parameters. It is the method for problems where FOCE-I stops at a poor
optimum: sparse data, many random effects, sloppy QSP models. On small, well-determined
problems `laplace` reaches the same estimates faster (theophylline: 8 s against about 70 s).

## Options

On the method line, as for `nuts`:

| Option | Default | |
|---|---|---|
| `explore` | 150 | iterations of the exploration (step 1); extended by 100 at a time, to 3 times, while the fit to the data still improves (the chains' −2LL of the data given their units' values still falls over the last 100 iterations) |
| `smooth` | 100 | iterations of the smoothing (step 1/k) |
| `replicates` | 3 | independent runs from dispersed starts, in the same batched runs |
| `chains` | ceil(50 / units) | chains per unit |
| `samples` | 1000 | importance-sampling draws per unit for the −2LL |

`options seed=` sets the random numbers; `options starts=` is refused (the replicates take
its place).

## What it fits

Each varying parameter is normal on a transformed scale: a `normal` on its own scale, a
`lognormal` on the log scale, a `logitnormal` on the logit scale. With \(\phi_i\) a unit's
values on those scales,

$$
\phi_i = m_i + s_i \circ z_i, \qquad z_i \sim N(0, R),
$$

with \(m_i\) the typical values (formulas of estimates and covariates allowed:
`median=CL_pop*(WT/70)^0.75`), \(s_i\) the spreads and \(R\) the correlation matrix of the
`correlate` lines. Exponential and Weibull distributions between units are refused (use
`laplace`), as is a distribution whose arguments read another varying parameter, and written
priors.

## Each iteration

1. **Simulation.** Markov chains on each unit's scores at the current population values,
   with Monolix's kernels: two proposals drawn from the distribution between units, two
   random-walk proposals on all the scores (step adapted to 40 % acceptance), one random walk
   per score; and, as in f-SAEM, one proposal drawn from each unit's Laplace approximation
   (a normal at its conditional mode with FOCE-I's curvature), which reaches a unit's
   likelihood in one step where random walks would take many. The proposal is updated from
   the last modes every 10 iterations of the exploration and every 50 of the smoothing, by
   at most 4 Fisher-scoring steps: a proposal need not be exact, since the acceptance step
   corrects it. Every chain of every replicate is in one batched run of the units per
   proposal.
2. **Stochastic approximation** of each unit's mean of \(\phi_i\) and of
   \(\phi_i\phi_i^\top\) over its chains, with step 1 during the exploration and \(1/k\)
   during the smoothing.
3. **Maximization.** The typical values, spreads, covariate coefficients and correlations
   that maximize the expected log-density of the \(\phi_i\) given those statistics: exact
   (a few Newton steps of a function that needs no run). The error parameters: the values
   that minimize −2LL at the chains' predictions (again no run), approached by the same step.
   Quantities that the model reads directly (one value for all units): a Newton step on the
   chains' −2LL by central differences (one run per quantity), scaled by the step.

During the exploration a spread or an error SD falls by at most 5 % per iteration
(simulated annealing), so the chains explore before the population values settle.

## Group levels

With [variability between studies and sites](../guide/estimates.md#variability-between-studies-and-sites)
(`group STUDY, SITE`) the units of a study share its effects, so the studies (the outermost
groups), not the units, are independent. The latent values are then centred: a study's is
the typical value plus its effect, \(\theta_s = m^* + \text{sd\_study}\,\gamma_s\), a site's
its effect, and a unit's \(\phi_i - \theta_{s(i)} - \theta_{t(i)}\), with \(m^*\) the units'
mean typical value. A unit's value is the sum along its groups, the same model as before; but
the typical value is now learnt from the studies, where the data determine it, rather than
from the units, against which a shift of every study's effect costs almost nothing.

- **Simulation.** A unit's scores are proposed with the kernels above, each accepted on the
  unit's own data with its groups' effects held; the Laplace proposal is the unit's given its
  groups' effects. A study's groups' effects are proposed from their distribution and by a
  random walk on all of them together, accepted on the study's data.
- **Maximization** with a parameter expansion (PX-EM): jointly with the population values,
  each group's latent value may shift by \(\delta\) while its children (its inner groups, or
  its units) shift by \(-\delta\). No unit's value changes, so neither does the data's
  likelihood, but an offset that the sites carry for their study, or the units for their
  site, moves to where the expected log-density puts it; without it SAEM crawls along these
  directions. The chains' latent values move with the best shift.
- **Chains.** As many per unit as give 50 chains of the units in all and also of the
  studies: the studies' latent values alone give the M step of the spread between studies,
  so with few studies there are many chains (with 6 studies, 9 per unit), and the fit costs
  more than without group levels.
- **Starts.** Every replicate starts the spreads at levels no lower than written: a spread
  started small keeps its groups' latent values small, and the spread with them.
- **−2LL and standard errors** by importance sampling and Louis' formula per study, all its
  sites' and units' scores drawn together.

## Results

- **−2LL by importance sampling.** At the estimates of each replicate, \(p(y_i)\) by
  `samples` draws per unit from a defensive mixture: multivariate t distributions (5 degrees
  of freedom) at the unit's conditional mode with FOCE-I's curvature, and at the mean and
  covariance of chains run at those estimates, with 10 % of the draws from the distribution
  between units, so no part of a unit's likelihood is left without draws. As in NONMEM's
  IMP, the proposal adapts: two rounds of weighted draws each give the unit's mean and
  covariance, added as a component of the next round; the last round alone gives the value.
  `result.m2ll` is labelled as such, with `result.m2ll_se` (Monte Carlo SE) and `result.ess`
  (the lowest effective sample size among the units). The printout also gives FOCE-I's −2LL
  at the same estimates (`result.foce_m2ll`).
- **The reported fit** is the replicate with the lowest −2LL. `result.starts` (one row per
  replicate) has each replicate's estimates, −2LL, its SE and lowest ESS.
- **Standard errors** by Louis' formula (Louis 1982), the observed information of the exact
  likelihood, as Monolix's standard errors by stochastic approximation. With \(C\) the −2
  log-density of the complete data (the data and the latent values \(\phi\), which do not
  move with the population values), the Hessian of −2LL is the sum over units of
  \(E[\nabla^2 C] - \tfrac12 \mathrm{Var}[\nabla C]\), each expectation and variance given
  the unit's data. They come from the importance draws at the estimates, weighted: the
  error model is differentiated exactly at each draw's predictions, the distribution
  between units through each unit's weighted moments of \(\phi\), and a quantity the
  model reads by central differences with runs at the shifted values (the same draws).
  Where the data barely determine a quantity, its information is a small difference of two
  Monte Carlo averages, so draws are added in rounds of `samples` (at least 4, at most 16)
  until a jackknife over the rounds puts the Monte Carlo error of every standard error
  below 10 % of it (for the quantities determined within about 50 %). The printout says how
  many draws were used and the largest Monte Carlo error left. A spread near 0 (below
  0.01) that the data give no information on has no standard error, as an estimate at a
  bound; the others are computed with it held there. So does a quantity whose direction the
  draws cannot resolve: where the Hessian will not invert, each direction's curvature is
  measured against its own Monte Carlo error (the same jackknife, along that eigenvector),
  and a direction whose curvature is within three times that error of 0 is one no reachable
  number of draws would settle. The quantity it is mostly made of is held, the status names
  what it could not be told apart from (`result.not_determined`), and the rest keep their
  standard errors instead of all of them being lost to one direction ([ADR
  0009](../adr/0009-unresolved-direction.md)). A direction that really curves downward is
  not held: that is a fit not at a minimum, and the doctor reports it as one.
  FOCE-I's curvature is not used: where
  a spread is weakly determined it can bend the wrong way at SAEM's estimates (not positive
  definite), as it did for Monolix's parent–metabolite demo.
- **Individual values:** `result.individual()` at the conditional modes (as `laplace`),
  `result.individual(kind="mean")` at the conditional means from the chains.
- `result.trace` and `result.plot_trace()`: each population value by iteration, one line
  per replicate (the trace's −2LL column is the chains' −2LL of the complete data).
- `result.profile()` is not available after `saem`: refit with `laplace` from the SAEM
  estimates and profile that fit.

The [doctor](../guide/doctor.md) checks that the replicates reach the same fit and agree
within the standard errors. A replicate whose −2LL ends more than 3.84 above the best has
not reached it: SAEM converges slowly from some starts (on warfarin with `combined1`, about
one replicate in seven stays where the error is nearly all proportional; FOCE-I from there
goes straight to the best fit, and running longer does not help). It is named, and left out
of the comparison; the doctor warns when only one replicate reached the best. Where a
quantity has no standard error — at a bound, or where the information matrix is not positive
definite — there is nothing to compare its spread against, so it is named as unchecked rather
than counted as agreeing; if no quantity has one, the comparison is reported as impossible and
the spread given on the estimates' own scale instead. It warns when a unit's effective sample
size is below 50, and reports the gap between FOCE-I's −2LL and the exact one.

## The exact −2LL after laplace

`result.exact_m2ll(samples=1000)` after a `laplace` fit gives the −2LL at its estimates by the
same importance sampling, with the proposal at each unit's conditional mode and FOCE-I's
curvature (and the between-unit and adapted components): `(value, SE, lowest ESS)`. The doctor then reports how far FOCE-I's −2LL is from
it. On theophylline: FOCE-I 353.98, exact 355.50 ± 0.07 (NONMEM's IMP at the same estimates,
355.47 ± 0.04).

## Validation

- **Linear model** (tests): where the likelihood is known in closed form, SAEM's estimates are
  within half a standard error of the maximum, and its −2LL within 3 Monte Carlo SE of the
  exact one.
- **Theophylline** (12 units): ka 1.61, CL 0.0396, ke 0.0852 (FOCE-I 1.62, 0.0395, 0.0850);
  −2LL 355.51 ± 0.07, as NONMEM's IMP.
