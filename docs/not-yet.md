# Not yet

What tenqsp-fit does not do yet. Where a problem needs one of these, tenqsp-fit stops with a
message that says so and, where there is one, what to do instead; it does not quietly do
something else.

## Methods

| Not yet | Instead, for now |
|---|---|
| FO (NONMEM's `METHOD=0`); importance sampling as an estimation method (NONMEM's `IMP` without `EONLY`) | [`laplace`](methods/laplace.md) (FOCE-I), [`saem`](methods/saem.md), or [`nuts`](methods/nuts.md); the exact −2LL by importance sampling: `result.exact_m2ll()` |
| a written likelihood that reads data columns (a BLQ flag, a limit, a weight), so it cannot hold the censored part | an error model with `censor` for censored measurements |
| a written likelihood (`likelihood` lines) with parameters that vary between units | an error model; a written likelihood works with [`optimize`](methods/optimize.md), and with [`nuts`](methods/nuts.md) when no parameter varies between units |
| a profile likelihood after `nuts` | not needed: the posterior gives each quantity's interval |
| rebuilding TenQSP's derivative function when a run needs more room than its record has, and retrying | such a run counts as a failed run (the doctor counts them, with their causes); start values nearer the estimates help |
| choosing the method from the evidence (a recommendation after a first fit) | choose the method yourself; the doctor's findings say when a fit by `optimize` or `laplace` is not enough. Variational inference is now [`vi`](methods/vi.md), an approximate posterior for when `nuts` is too slow, and sequential Monte Carlo is [`smc`](methods/smc.md), which finds a posterior's modes and returns the evidence |
| centring and scaling each quantity to order one before optimizing or sampling | quantities are estimated on the log or logit scale; `nuts` adapts its step to the curvature at the start |

## The population model

| Not yet | Instead, for now |
|---|---|
| a spread between occasions for a quantity that does not vary between units, or for one entry of a parameter per category | a small spread between units; a formula of the fit for the entry |
| `gamma`, `beta`, `boxcox`, `student` and `logstudent` under `method saem` | `method laplace` or `nuts` |
| `boxcox`, `student` and `logstudent` as priors | `normal`, `lognormal`, `gamma`, ... |
| crossed levels (a laboratory serving several studies), and correlated effects at a group level | nested levels, each with independent effects |
| mixture models | — |
| priors on correlations other than LKJ(2) | — |
| `nuts` sampling a `correlate` block of three or more without an edge (by the Cholesky factor of its correlation matrix) | blocks of two, or `laplace`; see [the limits of `nuts`](methods/nuts.md#limits) |

## Data

| Not yet | Instead, for now |
|---|---|
| measurements above an upper limit (censoring from above) | censoring below a limit (M3) only |

## Results

| Not yet | Instead, for now |
|---|---|
| CWRES | IWRES, NPDE (`result.npde()`) and the VPC (`result.vpc()`) |
| a variability-corrected VPC (PsN's `-varcorr`) | the prediction-corrected VPC (`result.vpc(corrected=True)`) |
| a VPC of a link with a written likelihood | — |
| ArviZ data after `optimize` and `laplace` | `result.table()`, `result.cov`, `result.corr`; `result.to_arviz()` after `nuts` |
| expected standard errors of designs beyond FO (FOCE-type information), with occasions, experiments or groups, or with censoring | [`compare_designs`](guide/determined.md#comparing-designs) by FO without them; or simulate the design and fit the simulated data |
| confidence bounds of whole curves after `optimize` and `laplace` | `result.predict()` gives intervals from the estimates' normal approximation, labelled approximate (after `nuts`, posterior intervals); for one number from a curve, [named predictions](guide/results.md#named-predictions) with `bounds="profile"` |
| the sandwich covariance for `optimize` (one set of parameters) | standard errors from the Hessian; `options se=sandwich` works with `laplace` and `saem` |
| `result.loo()`, `result.ppc()` and `options se=sandwich` with group levels | the VPC, NPDE and the exact −2LL; standard errors from the Hessian |
| bootstrap, stochastic simulation and estimation | — |

See also [for NONMEM users](guide/nonmem.md).
