# method vi

An **approximate** posterior, by stochastic variational inference (SVI,
[NumPyro](https://num.pyro.ai)'s): instead of sampling the posterior, one normal shape is
fitted to it.

```
method vi
options starts=4 seed=1
```

Use it when [`nuts`](nuts.md) is the right method but too slow to run — a QSP model whose
every gradient costs a solver run, a first look before committing a night to sampling, or a
model fitted many times in a loop. Do not use it to *replace* `nuts` in a final analysis
without reading `result.pareto_k` first: running VI longer does not make it exact, and the
diagnostic is the only thing that says whether its intervals can be read at all.

## What it approximates

Exactly the density `nuts` samples — the same potential, the same priors written or by
default, the same non-centred scores per unit and group:

$$
U = \tfrac12\,(-2LL) + \tfrac12 \lVert E \rVert^2 - \log p(x) - \log \left|\frac{dx}{du}\right|.
$$

Nothing in the problem changes between `method vi` and `method nuts`: the same file, the same
priors, the same likelihood contract. Only how the posterior is obtained changes, which is why
the two can be compared quantity by quantity (and are, in `validation/vi/`).

## The shape

| `guide=` | The covariance | When |
|---|---|---|
| `full` (default) | one dense multivariate normal over everything | up to about 30 dimensions |
| `lowrank` with `rank=` (10) | low rank plus diagonal | more dimensions than a dense covariance affords |

The dimension is the number of estimated quantities plus one score per unit and varying
parameter (plus the groups' scores): twelve subjects with two varying parameters and six
quantities is 30. Above 30 the default becomes `lowrank` and the result says so in a note;
`method vi guide=full` asks for the dense covariance anyway.

A normal shape in these coordinates is not as restrictive as it sounds — the quantities are
on their estimation scales, so a quantity estimated on the log scale has a lognormal
posterior here, and bounded quantities a logit-normal one. What it cannot represent is
**several modes** (see below) or strong curvature between parameters.

## How a run goes

1. The fast fit, as `nuts` does it: `laplace` when parameters vary between units, `optimize`
   otherwise, with the written priors.
2. One start per `options starts=`: the first at the fast fit, the others one curvature
   standard deviation away in random directions, redrawn closer if the model does not run
   there. **`options starts=4` is worth the time** — one start cannot tell you that the
   posterior has more than one mode.
3. Adam on the ELBO for `steps` steps (10,000 by default), in chunks, between which the
   progress is shown; Ctrl-C or `options timeout=` keeps what the starts have so far.
4. The start with the best final ELBO (the mean over its last 100 steps, because the ELBO is
   noisy) is kept. `result.convergence()` lists every start's ELBO.
5. `draws` draws (4,000) from the fitted shape.

## Did it work?

Two checks, both in the doctor's findings and in `print(result)`:

**The Pareto k** (`result.pareto_k`). The draws are weighted against the true posterior
(\(\log p - \log q\), each weight costing one model run, on 1,000 of the draws) and smoothed
by PSIS; the Pareto k of those weights is the diagnostic of
[Yao et al. (2018)](https://arxiv.org/abs/1802.02538). At most 0.7, the shape is close enough
that its intervals can be read. Above 0.7 the fit is reported as a **problem**, not a note:
the intervals cannot be trusted, and the advice is `method nuts`.

**The starts' spread.** Starts that end more than 10 apart in ELBO have found different modes.
One normal shape holds one mode, so this is reported too, with `nuts` or (once it is built)
`smc` as the remedy.

What VI does *not* report, and `nuts` does: R-hat, effective sample sizes, divergences. They
are about a chain's exploration, and there is no chain here — the draws are independent draws
from a fitted shape. `result.table()` therefore has no R-hat or ESS columns.

## What it gets wrong, measured

`validation/vi/vi_vs_nuts.py` runs both methods on the same problems and compares them
quantity by quantity. On the theophylline population (12 subjects, ka and CL varying between
them: 30 dimensions), against NUTS with 4 chains x 1,000 draws and no divergences:

| | VI median − NUTS median, in NUTS SDs | VI SD / NUTS SD | NUTS draws inside VI's 95 % interval |
|---|---|---|---|
| `ka.median` | 0.02 | 0.74 | 0.87 |
| `CL.median` | 0.09 | 0.82 | 0.90 |
| `ke` | 0.005 | 1.00 | 0.95 |
| `conc.additive` | 0.18 | 0.96 | 0.94 |
| `ka.sdlog` | 0.14 | **0.49** | **0.70** |
| `CL.sdlog` | 0.14 | **0.48** | **0.73** |

**The typical values are right; the spreads' uncertainty is halved.** The medians all fall
within 0.25 posterior SD, the error and `ke` keep their widths — and the two between-subject
spreads come out about twice too narrow, so their intervals hold 70 % of the posterior instead
of 95 %. Raising the step count does not help: it is the normal family's limit. The posterior
of a spread estimated from twelve subjects has a long right tail, and a normal shape on the
log scale cannot grow one. The Pareto k on this problem is 0.82, so the diagnostic does report
the approximation as poor; on the three-dimensional oral-PK problem it is 0.41, and there
every SD ratio is 0.84 to 0.85 with coverage near 0.90.

**So:** read `vi`'s typical values, and check any interval on a variability parameter against
`nuts` before reporting it.

**And it is not always faster.** On theophylline VI took 64 seconds against NUTS's 274 (4.3x);
on the three-dimensional problem, 66 seconds against 55 — slower, because 10,000 Adam steps
cost more than sampling a posterior that NUTS finds easy. The method earns its place on
problems that are expensive or high-dimensional, which is where `nuts` hurts.

## What a VI result can do

Everything a NUTS result can, all of it approximate, and all of it labelled so: `table()`,
`draws`, `plot_corner()`, `plot_trace()` (the ELBO and the variational mean per start),
`individual()`, `tables()`, `plot_gof()`, `vpc()`, `predict()` with named predictions,
`prior_sensitivity()`, `to_arviz()`, `passport()`, `loo()`. `result.x` and `result.estimates`
are the medians of the draws.

## Options

| Option | Default | What |
|---|---|---|
| `guide` | `full` | the variational family (`full` or `lowrank`) |
| `rank` | 10 | the rank, with `guide=lowrank` |
| `steps` | 10000 | Adam steps per start |
| `draws` | 4000 | draws from the fitted shape |
| `options starts=` | 1 | starts (4 recommended) |
| `options seed=` | 0 | the seed of the starts, Adam and the draws |
| `options timeout=` | none | a time limit; what the starts have is kept |

Adam's step size is fixed at 0.003, chosen by measurement (ADR 0007): 0.01 misplaced a median
by 0.39 posterior SD on the problem above and 0.03 by a whole SD.
