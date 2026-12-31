# Decision records

One file per decision, `NNNN-short-title.md`, with: Context, Options considered, Measurements
(where there are any), Decision, Consequences. A record is not rewritten after it is accepted;
a later record supersedes an earlier one.

| Record | Decision | Status |
|---|---|---|
| [0001](0001-optimize-defaults.md) | `method optimize`: Levenberg–Marquardt or BFGS, multi-start, scales | accepted |
| [0002](0002-laplace-defaults.md) | `method laplace`: FOCE-I with the full outer gradient | accepted |
| [0003](0003-nuts-defaults.md) | `method nuts`: a mass matrix from the fast fit, chains in threads, acceptance target 0.9 | accepted |
| [0004](0004-profile-likelihood.md) | Profiles: small-sample cut-off, scan past the walk | accepted |
| [0005](0005-fast-laplace.md) | `method laplace`: one compile, an exact gradient, one run per inner step; the compilation cache; one XLA thread | accepted |
| [0006](0006-bounded-optimizers.md) | Bounds kept as bounds: L-BFGS-B and trust-region least squares; a stopping rule on −2LL; ridges leave out quantities at a bound | accepted |
| [0007](0007-vi-defaults.md) | `method vi`: a full-rank normal (low rank above 30 dimensions), Adam at 0.003, and the Pareto k as the check | accepted |
| [0008](0008-negative-curvature.md) | A negative eigenvalue of the Hessian is checked by measuring that direction's own curvature | accepted |
| [0009](0009-unresolved-direction.md) | A direction the draws cannot resolve: one quantity held, not every standard error lost | accepted |
| [0010](0010-smc-defaults.md) | `method smc`: the step size searched before every rung, and the cloud settled at the posterior after the ladder arrives | accepted |
| [0011](0011-routing.md) | `method auto`: several optima are different places **with a barrier**, scaled by the standard error; a check that cannot be answered abstains | accepted |
