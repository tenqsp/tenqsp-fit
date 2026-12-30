# method smc

The posterior by **sequential Monte Carlo**: a cloud of particles is carried from the priors
to the posterior along a ladder of temperatures.

```
method smc particles=1000 replicates=3 steps=10
options seed=1
```

Use it for the two things no other method here does:

- **a posterior with more than one mode.** [`nuts`](nuts.md) can sit in one mode for a whole
  run and report a tight, confident, wrong interval; [`vi`](vi.md) fits one normal shape and
  cannot hold two. SMC starts spread across the priors and keeps whatever it finds, so two
  modes come out as two, with the weight of each.
- **the evidence** (`result.log_evidence`), for comparing two models fitted to the same data.

Do not reach for it first. It is the most expensive method here by a wide margin, and on a
posterior with one hill `nuts` gives the same answer sooner.

## What it samples

The same density `nuts` samples and `vi` approximates: the same potential, the same priors
written or by default, the same non-centred scores per unit and group. Nothing in the problem
changes between the three methods.

## The path, and what "from the priors" means

Tempered SMC needs a starting density that can be **sampled exactly** and whose normalising
constant is known. The quantities' own priors give one; the scores are standard normal. Three
things cannot be drawn from directly, because they tie the quantities together: an LKJ
density over a [correlation block](../guide/estimates.md#correlations), a
[prior factor](../guide/estimates.md#a-prior-on-a-formula) over a formula of several
quantities, and a parameter sampled centred, whose population distribution moves with the
quantities.

So the reference the particles start from is

$$
\pi_0 = \prod_i p_i(x_i) \times \mathcal{N}(0, I) \text{ over every score},
$$

and everything else — the data, the LKJ density, the prior factors — rides in the tempered
term. When nothing ties the quantities together, \(\pi_0\) **is** the prior and the path is
the textbook one from prior to posterior; when something does, the result says so in a note.
Either way the density at the end of the ladder is the full posterior, and the evidence is
still the evidence, because \(\pi_0\) is normalised.

A quantity with no prior of its own — an entry of a correlation block — gets the uniform
density over the values it can take, and its LKJ density is tempered with the rest.

## How a run goes

1. The fast fit (`laplace` when parameters vary, `optimize` otherwise) — **not** a starting
   point, since the particles start at the reference, but the −2LL to compare against, as
   every other method prints.
2. `replicates` independent runs (3 by default). Each draws `particles` from the reference,
   discarding and redrawing any at which the model does not run.
3. Each run climbs a ladder: the next temperature is chosen so that half the particles still
   carry weight, the particles are resampled systematically, and then moved by `steps` HMC
   moves whose mass matrix is the cloud's variance and whose step size is **searched before
   every rung** — tried on 32 particles and halved or doubled until they accept between 40 %
   and 90 % of the moves. A rule from the dimension is not enough here: with two modes in the
   cloud the mass matrix is the distance *between* them while the move that must be accepted
   is *within* one, and the two can differ fifty-fold, which leaves the particles resampled
   but never moved (ADR 0010). The ladder ends when the temperature reaches 1.
4. The cloud is then **settled at the posterior**: `steps` more moves to a pass, with a
   freshly searched step size, until a pass changes its spread by less than 1 % — normally
   two or three passes, shown in `result.smc` as rows with a `settling` number. This is not
   a refinement but a correction: the particles that come back from the last rung are
   weighted for the posterior yet still *spread* as they were at the temperature before it,
   which is wider, so without it every interval is reported too wide (by a third, measured).
5. The replicates' particles are pooled, and clustered into modes.

`options timeout=` and Ctrl-C stop it. A replicate that had reached the posterior keeps its
evidence; one stopped part way keeps its particles, with a note that they are wider than the
posterior — they are at a temperature between the priors and the posterior — and its evidence
is not reported.

## The modes

`result.clusters` has one row per mode: its weight, how many particles it holds, and the
median of each quantity within it.

The clustering is single linkage on the particles, whitened by their pooled covariance, cut
at a **jump** in the merge heights rather than at a distance. One cloud joins up smoothly, so
its last merges are all about the same size; two separated clouds join at the end by a height
far above the rest. A cut at a fixed multiple of the typical spacing cannot do this job: the
spacing between particles shrinks as the cloud grows, so any such rule splits a single mode
into as many pieces as there are particles. Clusters holding less than 2 % of the particles
are merged into the nearest, so a handful of strays is not a mode.

More than one mode is reported by the doctor as a **problem**, not a note: `result.x`,
`result.table()` and every interval are computed over all the particles, so with two modes
they describe a point between them where the posterior has little mass. Read
`result.clusters` first and report the modes separately.

## The evidence

`result.log_evidence` is the log marginal likelihood — the probability of the data under the
model, with the priors integrated out — accumulated along the ladder. `result.log_evidence_se`
is the standard error of the mean over the replicates, which is the honest error bar: it is
measured, not derived from a formula.

Two cautions. It is only comparable **between models fitted to the same data**, and it
depends on the priors, including the default ones — a vague default prior on a quantity the
data do not determine lowers the evidence of the model that has it. And where the reference
is not the joint prior (above), the constant of the LKJ density is not in it, so compare only
models whose correlation structure matches.

## Did it work?

Three checks, in the doctor's findings and in `print(result)`:

**The replicates' evidence.** They are independent runs of the same thing; if their log
evidences span more than 1, the ladder has not converged and the number is not yet reliable.
More particles, or more moves per rung, is the remedy.

**The distinct ancestors.** Resampling makes copies, and the HMC moves separate them again.
If fewer than a quarter of the particles are distinct ancestors at the end, the cloud has
collapsed onto a few points and every interval is too narrow.

**The modes**, as above — and, when there is more than one, whether the replicates agree on
the weights. A cloud cannot cross between modes that are far apart: each replicate keeps
whatever share of them its own path gave it. If their weights differ by more than 0.1 the
doctor says so, and no weight in `result.clusters` can be believed. `result.clusters` carries
that disagreement as a column, `spread between replicates`.

There is no R-hat and no effective sample size in `result.table()`: particles are not a
chain. The effective sample size at each rung is not reported either, because every rung is
*chosen* to keep it at half the particles — it is the same by construction everywhere. What
varies, and is in `result.smc`, is the temperature reached, the acceptance, the step size, the
distinct ancestors, and the settling passes at the end with the change each made.

## The cost

`particles` × `steps` × (temperatures + settling passes) model runs, and the number of
temperatures is not known before the run — it depends on how far the posterior is from the
priors. A thousand particles, ten moves a rung, fifteen rungs and three settling passes is
180,000 model runs **per replicate**. For a QSP model whose every run is a solve, that is
hours to days.

Measured, on the one-compartment PK fit in `validation/smc/` (3 quantities, 2,000 particles
× 3 replicates, 9 rungs): **1,573 s against 59 s for `method nuts`** on the same problem —
about 27 times. SMC is not the method to reach for when NUTS will do; it is the method for
what NUTS cannot report. On that fit the two agree: medians within 0.04 of a posterior SD,
SD ratios 0.99 to 1.05, and SMC's 95 % intervals covering NUTS's draws 95 to 96 % of the
time. The comparison is in `validation/smc/results/`.

Ways to spend less: fewer `particles` (the evidence gets noisier, the modes do not disappear),
`replicates=1` for a first look (then nothing checks the run, and the result says so), and
`options timeout=` to put a bound on it.

## What an SMC result can do

Everything a NUTS result can: `table()`, `draws`, `plot_corner()`, `plot_trace()` (the
temperature against the rung), `individual()`, `tables()`, `plot_gof()`, `vpc()`, `predict()`
with named predictions, `prior_sensitivity()`, `to_arviz()`, `passport()`, `loo()`. Plus
`clusters`, `log_evidence`, `log_evidence_se` and `smc`. `result.x` and `result.estimates`
are the medians of the pooled particles.

## Options

| Option | Default | What |
|---|---|---|
| `particles` | 1000 | particles per replicate |
| `replicates` | 3 | independent runs, pooled; their spread is the evidence's error bar |
| `steps` | 10 | HMC moves per particle at each rung |
| `options seed=` | 0 | the seed of the draws, the resampling and the moves |
| `options timeout=` | none | a time limit; what the rungs hold is kept |

`options starts=` does nothing here: a cloud spread over the priors is what SMC starts from,
and running it again is `replicates=`.
