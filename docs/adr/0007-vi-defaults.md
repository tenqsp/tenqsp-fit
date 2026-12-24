# ADR 0007 — The defaults of `method vi`, and the check that it worked

- **Status:** Accepted 2026-12-24.
- **Code:** `src/tenqsp_fit/vi.py`, `src/tenqsp_fit/doctor.py` (`_approximation`).

## Context

`method vi` fits one normal shape to the density `method nuts` samples, for problems where
NUTS is the right method but too slow — every gradient is a solver run, and a QSP model can
need a night. The method is only worth having if a user can tell, from the result itself,
whether its intervals may be read. The decisions below are the family, the optimizer's
settings, and that check.

## Options considered

1. The variational family: mean field (a diagonal covariance), **full rank**, or **low rank
   plus diagonal**.
2. Adam's step size: 0.03, 0.01, **0.003**, 0.001.
3. The number of steps and of draws.
4. The dimension above which a dense covariance is given up.
5. The check that it worked: the ELBO alone, the Pareto k of the importance weights against
   the true posterior (Yao et al. 2018), or per-quantity agreement with a NUTS run.
6. `starts`: one, or several dispersed as `nuts` disperses its chains.

## Measurements

The theophylline population (12 subjects, `ka` and `CL` varying between units: 6 quantities
and 24 unit scores, 30 dimensions), against NUTS with 4 chains x 1,000 draws, no divergences,
R-hat at most 1.01. "Worst shift" is the largest |VI median − NUTS median| / NUTS SD over the
six quantities; "min SD ratio" the smallest VI SD / NUTS SD. 5,000 steps, same seed, about
35 s each:

| Adam step | ELBO | Worst shift | Min SD ratio | Pareto k |
|---|---|---|---|---|
| 0.03 | −183.04 | 1.05 | 0.44 | 1.36 |
| 0.01 | −177.43 | 0.39 | 0.47 | 0.88 |
| **0.003** | **−175.48** | **0.22** | **0.46** | 0.90 |
| 0.001 | −175.43 | 0.18 | 0.40 | 0.88 |

- The ELBO, the objective itself, is flat between 0.003 and 0.001 and clearly worse above;
  0.03 misplaces a median by a whole posterior SD.
- **The SD ratio of the spread parameters (`ka.sdlog`, `CL.sdlog`) is ~0.46 at every step
  size.** It is not an optimization failure: the posterior of a spread estimated from twelve
  subjects has a long right tail, and a normal shape on the log scale cannot grow one. This is
  the family's limit and is documented as such.
- Cost at the chosen defaults: VI 64 s against NUTS 274 s on this problem (4.3x) — but on the
  three-dimensional problem below, 66 s against 55 s, **slower**, because 10,000 Adam steps cost
  more than sampling a posterior NUTS finds easy. The method is for the expensive end.

**How many steps**, on the closed-form one-compartment model with three priors and no varying
parameters (3 dimensions, the oracle of `tests/test_vi.py`), each run in its own process:

| Adam step | Steps | ELBO | Pareto k | Worst shift | SD ratios | Seconds |
|---|---|---|---|---|---|---|
| 0.01 | 5,000 | −10.519 | 0.43 | 0.195 | 0.72–0.92 | 31 |
| 0.003 | 5,000 | −10.127 | 0.47 | **0.27** | 0.68–0.87 | 29 |
| **0.003** | **10,000** | −9.895 | 0.36 | 0.141 | 0.79–0.95 | 57 |
| 0.003 | 20,000 | −9.738 | 0.31 | 0.222 | 0.94–1.02 | 118 |

At 0.003 the ELBO is still rising at 5,000 steps — a smaller step needs more of them, and
5,000 leaves a median 0.27 SD out, past the criterion. At 10,000 both problems pass and the
Pareto k falls to 0.36; at 20,000 the SDs come within a few percent of NUTS's, which is this
family's best on a posterior it can hold, for twice the time. **10,000 steps** is the default.
The shifts of 0.14 to 0.22 that remain are the Monte Carlo error of a median over 4,000 draws,
not a bias.

With those defaults the three-dimensional problem meets the PRD's F13.3 criterion — medians
within 0.25 posterior SD of an independent NumPyro NUTS run, SDs within a factor 1.5 — at
Pareto k 0.36.

The Pareto k's sign convention was checked against cases with a known answer, because
arviz-stats' `psislw` negates what it is given (for LOO it takes the log-likelihood, not the
log weights), and the first implementation here had it the wrong way round and called every
fit poor:

| q against p | k | reads as |
|---|---|---|
| q wider than p | −1.78 | weights bounded: fine |
| q = p | 0.0 | exact |
| q narrower than p (the VI failure) | 0.64 | heavy-tailed: flagged |

## Decision

- **A full-rank multivariate normal** over the whole flat vector (quantities, units' scores,
  groups' scores), so correlations between a quantity and a unit's score are kept; **low rank
  plus diagonal** (`guide=lowrank rank=`, 10) above **30 dimensions**, where the dense
  covariance stops being affordable, with a note saying so. `guide=full` asks for the dense
  one anyway. Mean field was not built: it throws away exactly the correlations the fast fit
  has already measured.
- **Adam at 0.003**, 10,000 steps, 4,000 draws from the fitted shape.
- **`options starts=`** as for every other method (default 1, and the result says "one start:
  other optima were not looked for"); the dispersion of starts 2.. is one curvature SD from
  the fast fit, as `nuts` disperses its chains. Starts further apart than **10** in final ELBO
  are reported as separate modes, which one normal shape cannot hold.
- **The check is the Pareto k** of log p − log q over 1,000 of the draws, smoothed by PSIS,
  flagged as a **problem** above **0.7**, with `method nuts` as the advice. It is kept even
  though it is a diagnostic of the whole joint density: on our two problems it ranked them
  correctly (0.40 where the criterion passes, 0.88 where the spreads are halved), so it earns
  its place. No R-hat or effective sample size is reported: there is no chain.
- **The method's knobs go on the method line** (`method vi guide=full steps=5000 draws=4000`),
  `starts` and `seed` stay on `options`, as for `nuts` and `saem`. The D proposal sketched
  them all under `options`; that would have collided with the existing global `starts`.

## Consequences

- A VI result says **approximate** everywhere — the repr, the table's interval heading, the
  likelihood contract, the passport — because running longer does not make it exact.
- Everything a NUTS result does works on a VI result (`table`, `draws`, `plot_corner`,
  `individual`, `vpc`, `predict`, named predictions, `prior_sensitivity`, `loo`, `passport`),
  which is what `Result.draw_based` now selects instead of `method == "nuts"`.
- `prior_sensitivity()` after `vi` has no sampler's log density per draw, so it runs the
  potential at each draw once (one model run per draw) and says nothing about it: the cost is
  paid only when it is called.
- Variability parameters' intervals from `vi` are not to be reported without a NUTS check.
  The documentation says this with the numbers above.
