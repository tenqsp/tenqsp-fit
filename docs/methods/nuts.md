# method nuts

The posterior distribution of the estimated quantities, by draws from the No-U-Turn Sampler
(NUTS, [NumPyro](https://num.pyro.ai)'s), with convergence checks from
[ArviZ](https://python.arviz.org).

Use it when the curvature at the estimates is a poor summary of what the data allow (weakly
determined quantities, skewed or bounded posteriors), when prior knowledge should enter the
fit, or when the Laplace approximation is in doubt. It works with and without parameters
that vary between units.

## What it samples

The estimated quantities on their estimation scales \(u\) (log, logit or as is; as in
[`optimize`](optimize.md)) and, when parameters vary between units, each unit's standard-normal
scores (non-centred; see [`laplace`](laplace.md) for the scores). The potential, minus the log
posterior, is

$$
U = \tfrac12\,(-2LL) + \tfrac12 \lVert E \rVert^2 - \log p(x) - \log \left|\frac{dx}{du}\right|,
$$

with \(-2LL\) the likelihood given the units' values (error models, censored measurements),
\(E\) the units' independent scores (correlated through `correlate` by the Cholesky factor of
\(R\)), \(p(x)\) the priors and the last term the Jacobian of the estimation scales.

### Centred or non-centred

By default NUTS samples each unit's normal score, and the unit's value follows from it and
the population values (non-centred). `method nuts centred=CL,V` (`p.method("nuts",
centred=["CL", "V"])`; `centred=all` or `True` for every varying parameter) samples instead
each unit's value itself, on the scale where its family is normal (log CL for a lognormal,
logit for a logitnormal, as is for a normal), with the population distribution as its prior:
\(\log CL_i \sim N(\log \text{median}_i, \text{sdlog}^2)\), the median from its covariate
formula. The term \(\tfrac12 \lVert E \rVert^2\) then becomes, for those parameters, minus the
log density of the units' values under the population distribution (correlated as written).

Which samples better depends on how well the data determine each unit:

| The data per unit | Better | Why |
|---|---|---|
| many measurements (low shrinkage) | centred | the scores are tied tightly to the population values; NUTS crosses that narrow ridge in many small steps |
| few measurements (high shrinkage) | non-centred | the centred values and their spread form a funnel: divergences, a low ESS of the spread |

On theophylline (12 subjects, 11 samples each; ka and CL lognormal, shrinkage near 0; 4
chains of 500 warmup and 500 draws), centred ka and CL took 10 steps per draw instead of 21,
half the time, with no divergence instead of 1, and an effective sample size of ka's median of
1660 instead of 350; the two runs agree on the posterior. After a NUTS run the doctor names the parameters with shrinkage below
20 % at the starting fit (suggesting them for `centred=`), and any centred one with shrinkage
above 30 %.

- Only normal, lognormal and logitnormal parameters can be centred (the others are sampled
  from their scores).
- The parameters of one `correlate` line are all centred or all not.
- Effects between occasions stay non-centred around the unit's value.
- The results are the same either way: the draws, each unit's scores
  (`result.to_arviz()`, `result.modes`) and `result.vpc(conditional=True)`.

## Priors

Every estimated quantity has a prior: the one written (`prior ke ~ gamma(mean=0.08, cv=0.5)`)
or a default, centred on the starting value, by its estimation scale:

| Quantity | Default prior |
|---|---|
| positive (log scale) | `lognormal(median=start, sdlog=2)`: 95 % within a factor 50 of the start |
| any sign | `normal(mean=start, sd=...)`, the SD twice the start's size; a start of 0 needs a written prior |
| bounded, `in (lo, hi)` | `uniform(lower=lo, upper=hi)` |
| one bound, `in (lo, inf)` or `in (-inf, hi)` | `lognormal(median=start - lo, sdlog=2)` for x − lo, or the same for hi − x |
| the correlations of a `correlate` block | LKJ(2) on the block's correlation matrix |

`problem.summary()` lists every prior and marks the defaults; the result's table does too.
Written priors are also used by [`optimize`](optimize.md) and [`laplace`](laplace.md) (which
then give the posterior mode); the defaults by `nuts` only.

### How much the answer depends on the priors

`result.prior_sensitivity()` asks, for each quantity, how far its posterior would move if
the priors were a little stronger or weaker, and the same for the data. It reweights the
draws already made, as if the priors (or the likelihood) were raised to the power 0.99 and
1.01, so there is no refit. This is the power-scaling check of the R package priorsense, and
the numbers are those of arviz-stats' `psense_summary`.

With `summaries=True` the named predictions (`predict` lines and named prior factors) are
checked too; they are solved at up to 1000 of the draws. Below, a one-subject fit with a
third rate constant, `kb`, that no measured output depends on:

```text
prior sensitivity: power scaling of the priors and of the likelihood, 2000 draws, no refit
  k: prior 0.031, likelihood 0.194
  V: prior 0.029, likelihood 0.208
  kb: prior 1.984, likelihood 0.160; the prior decides it (weak likelihood); follows its prior (95 % width 99% of the prior's): the data say little about it; its spread is the prior's, a default prior: its reach is arbitrary
  C.proportional: prior 0.131, likelihood 0.865; prior-data conflict?
  Pareto k 0.06 (prior), -0.06 (likelihood): the reweighting is reliable
```

How to read it:

- **The two numbers.** Each is how far the quantity's distribution moves per unit of
  power, as a cumulative Jensen–Shannon distance. Above 0.05 the quantity is sensitive.
- **The diagnosis:**
    - *Sensitive to the likelihood only* is what a fit should give: the data decide it.
    - *Sensitive to the prior only* means the prior decides it: the likelihood is weak.
    - *Sensitive to both* is reported as a possible prior-data conflict: the prior and the
      data pull in different directions.
- **This example:**
    - `k` and `V` are decided by the data.
    - `kb` *follows its prior*: its posterior is as wide as its prior and centred where it
      is, so the data say nothing about it. With a default prior, its spread is arbitrary.
      Such a quantity is reported this way whatever its likelihood number, which the draws'
      autocorrelation inflates.
    - The error SD, from five measurements, is pulled both ways by its default prior and the
      data.
- **Held at the edge.** A quantity with 5 % or more of its draws beyond its prior's 0.5 %
  or 99.5 % quantile is reported as held there: the data push it to the edge of the prior,
  and the prior stops it.
- **Pareto k** says whether the reweighting can be trusted. Above about 0.7, the numbers
  are rough.

The passport has a section with the check: the one computed, or else the quantities' alone.

## How a run goes

1. **The starting point**: the fast fit, [`laplace`](laplace.md) when parameters vary,
   otherwise [`optimize`](optimize.md), with the written priors.
2. **The shape of the posterior there**: the curvature of \(U\) (central differences of its
   exact gradient). Its inverse is NUTS's mass matrix, held fixed through the run; the chains
   start one curvature-SD away from the starting point in random directions. Starting with the
   right shape saves the sampler from learning it during warmup, which is slow when quantities
   are correlated.
3. **Warmup**: the step size is tuned (dual averaging) so that a proposed step is accepted
   at the rate `target_accept` (0.9 by default).
4. **The draws**. Each chain runs in its own thread, so the chains use several cores. Ctrl-C
   (or `options timeout=`) stops the run and keeps the draws every chain has so far.

The maximum tree depth is 10.

## Convergence

Per quantity: rank-normalized split R-hat (with one chain, of its two halves) and bulk and tail
effective sample sizes (ArviZ).
Per chain: divergences after warmup, energy BFMI, how often a trajectory reached the maximum
tree depth, and the mean steps per draw (`result.convergence()`). The doctor reports a problem
when

| Check | Limit |
|---|---|
| R-hat | above 1.01 |
| effective sample size (bulk or tail) | below 400 |
| divergent transitions after warmup | any (the first remedy: a higher `target_accept`, e.g. 0.95) |
| energy BFMI | below 0.3 in a chain |
| maximum tree depth reached | any |

and notes how much the data narrowed each prior (a posterior almost as wide as its prior
means the prior, not the data, determines the quantity).

## An example

The exponential decay of [`optimize`](optimize.md#an-example), with the residual SD estimated
and a prior on k:

```text
estimate k = 0.3
error amount ~ additive(0.1)
prior k ~ lognormal(median=0.5, sdlog=1)
method nuts chains=4 warmup=500 samples=500
```

```text
decay: method nuts, sampled; 4 chains x 500 draws (after 500 warmup), 0 divergences, R-hat <= 1.003, ESS >= 677; 30 s
started from optimize: -2LL -40.4211 (6 measurements); -2LL at the posterior medians -39.9659

quantity                   median        SD   95 % interval           R-hat    ESS  prior
k                        0.49362   0.00871   (0.4775, 0.5112)       1.002    677  lognormal(median=0.5, sdlog=1)
amount.additive         0.010264   0.00472   (0.005923, 0.02407)    1.003    829  lognormal(median=0.1, sdlog=2) (default)

doctor: 4 notes
note     convergence: R-hat, effective sample sizes, divergences, BFMI and tree depth: all within their limits.
note     prior and data: the data narrowed every prior to less than 50 % of its width.
note     tolerance check: at rtol 1e-08, -2 log posterior changes by at most 0.00037 over 20 draws; rtol 1e-06 is enough.
note     gradient check: exact gradients agree with differences (at rtol 1e-08) to 0.013 % (3 directions).
```

The median of k agrees with the maximum-likelihood estimate (0.49354). The residual SD's
posterior is wider and higher than its estimate (0.0083, SE 0.0024): six measurements say
little about an SD, and the posterior shows the skew that a standard error cannot.

`result.draws` holds every draw after warmup; `result.to_arviz()` gives them as ArviZ data for
ArviZ's own plots and summaries; `result.plot_trace()` draws each chain's path.
`result.plot_corner()` draws the posterior as a corner plot: each quantity's histogram on the
diagonal and, below it, each pair's draws with the contours holding 39 % and 86 % of them
(1 and 2 SD of a two-dimensional normal), so skew, bounds and correlations show. The
posterior medians are marked; `mark=` marks other values (another fit's
`result.estimates`, say); `names=` picks the quantities; quantities estimated on the log
scale get log axes (`log=False` for linear ones).

## Options

On the `method` line:

| Option | Default | Means |
|---|---|---|
| `chains` | 4 | the number of chains |
| `warmup` | 1000 | warmup draws per chain (discarded) |
| `samples` | 1000 | draws per chain kept |
| `target_accept` | 0.9 | the acceptance rate warmup tunes the step size to, between 0 and 1. Higher means smaller steps: slower, with fewer divergent transitions |

On the `options` line: `seed` (the chains' random numbers and starting points), `rtol`, `atol`,
`timeout`, `progress`, `checks`; see [running a fit](../guide/running.md).

## What it reports

`result.table()`: the posterior median, mean, SD, 95 % interval (2.5th and 97.5th
percentiles), R-hat, effective sample sizes and the prior of each quantity. `result.estimates`
are the posterior medians; `individual()`, `plot_gof()`, `plot_individual()` and `tables()`
are at the posterior medians. `vpc()` simulates each study from a different draw, and
`predict()` gives posterior intervals. There is no profile likelihood after `nuts`: the
posterior itself gives each quantity's interval.

## Limits

- Slower than [`optimize`](optimize.md) and [`laplace`](laplace.md): each draw runs the model
  several times (the mean steps per draw), and a population adds every unit's scores to what
  is sampled. One subject of the theophylline data (2 chains of 300 warmup and 250 draws)
  takes about a minute; the whole theophylline population (12 subjects, the defaults: 4
  chains of 1000 warmup and 1000 draws, each chain on its own core) about 22 minutes, against
  under a minute for `laplace`. A model of a structured population (a PDE) costs more
  per run and can take hours: try `optimize` or `laplace` first, and `nuts` when their
  answer is not enough.
- The mass matrix is fixed from the curvature at the starting point; a posterior whose shape
  changes much across its range (a funnel, a banana) can still give divergences, and the
  doctor reports them.
- In a `correlate` block of three or more quantities, each correlation is sampled within
  (−1, 1) on its own, and some combinations of them are not a correlation matrix at all (for
  three quantities: 0.9, 0.9 and −0.9). The sampler cannot go there, and each time it tries,
  the step counts as a divergent transition. With strong correlations in such a block,
  divergences can come from this edge rather than from the shape of the posterior, and
  raising `target_accept` does not remove them. Blocks of two are not affected, and
  [`laplace`](laplace.md) does not have this limit.

## References

- Kallioinen N, Paananen T, Bürkner P-C, Vehtari A. Detecting and diagnosing prior and
  likelihood sensitivity with power-scaling. *Stat Comput* 2024;34:57.

- Hoffman MD, Gelman A. The No-U-Turn Sampler: adaptively setting path lengths in Hamiltonian
  Monte Carlo. *J Mach Learn Res* 2014;15:1593–1623.
- Phan D, Pradhan N, Jankowiak M. Composable effects for flexible and accelerated probabilistic
  programming in NumPyro. arXiv:1912.11554, 2019.
- Vehtari A, Gelman A, Simpson D, Carpenter B, Bürkner P-C. Rank-normalization, folding, and
  localization: an improved R-hat for assessing convergence of MCMC. *Bayesian Anal*
  2021;16:667–718.
- Betancourt M. Diagnosing suboptimal cotangent disintegrations in Hamiltonian Monte Carlo.
  arXiv:1604.00695, 2016 (energy BFMI).
- Lewandowski D, Kurowicka D, Joe H. Generating random correlation matrices based on vines and
  extended onion method. *J Multivar Anal* 2009;100:1989–2001 (the LKJ distribution).
