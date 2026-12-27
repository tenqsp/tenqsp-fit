# ADR 0008 — A negative eigenvalue is checked along its own direction

- **Status:** Accepted 2026-12-26.
- **Code:** `src/tenqsp_fit/doctor.py` (`_determination`, `_one_direction`).
- **Supersedes nothing**; refines the `not at a minimum` finding of
  [0006](0006-bounded-optimizers.md), which leaves quantities at a bound out of the curvature.

## Context

The standard errors come from the Hessian of −2LL: after `optimize` and `laplace`, assembled
from central differences along each axis at `FD_STEP` (1e-3 on the estimation scale); after
`saem`, from Louis' formula over the draws, whose error is Monte Carlo and which is already
given further rounds of draws until it comes out positive definite. The doctor then takes its
eigenvalues:
a direction whose curvature is a small fraction of the largest is a ridge (something the data
do not determine), and a direction whose curvature is **negative** was reported as
`not at a minimum: the fit stopped at a saddle or before the minimum`.

That claim turned out to be wrong on a real fit. Tutorial 06 (a parent–metabolite model, SAEM,
80 subjects) reports it under jax 0.12.2 and not under 0.12.1, from the same estimates: the
two versions agree to four digits on every value and to 1 on −2LL, and differ only in the
last bits of the differences the Hessian is built from. A finding that tells a user to throw
away a converged fit cannot turn on that.

Neither way of getting the Hessian measures a nearly flat direction accurately. A central
second difference has an error of about `4e/h²`, where `e` is the error of evaluating −2LL
itself: at `h` = 1e-3 and the `e` = 1.3e-4 measured on that fit, ±520 per entry, and an
eigenvalue is a weighted sum of all of them. Louis' formula carries Monte Carlo error from the
draws instead, which is why it is given more rounds until the Hessian comes out positive
definite — on this fit it exhausts them. Either way, the eigenvalue in question was −0.199
with the largest 4.2e4: one part in 200,000, far inside the error of its own measurement. The
existing guard, `w < −RIDGE² × top` (= −0.042 here), is a fixed relative threshold and knows
nothing about how accurately the curvature was measured.

## Options considered

1. **Tighten the relative threshold** (`RIDGE²` → smaller), or scale it with the problem.
2. **Estimate the eigenvalue's error** from `4e/h²` and the eigenvector, and require the
   eigenvalue to clear it.
3. **Measure that one direction's curvature directly**, by a central difference along the
   eigenvector at a step chosen to put the answer above the evaluation error.
4. Drop the finding, and report every negative direction as flat.

## Measurements

Tutorial 06's fit under jax 0.12.2. It is a `method saem` fit, so the Hessian is Louis' and the
curvature below is of FOCE-I's −2LL — the objective the fit itself minimises, and the one the
doctor reports as agreeing with the exact −2LL at these estimates (8406.18 against
8406.50 ± 0.40). −2LL is 8406.18 with an evaluation error of 1.3e-4 between the problem's
tolerances and 100× tighter; the suspect direction is 0.77 `k.sdlog`, −0.56 `Kpm.sdlog`,
−0.27 `k12.sdlog`, its eigenvalue −0.199, the largest 4.2e4:

| step along the direction | −2LL(+t) − f₀ | −2LL(−t) − f₀ | curvature measured there | its error, 4e/t² | predicted by the eigenvalue |
|---|---|---|---|---|---|
| 0.001 (`FD_STEP`) | +0.00050 | −0.00050 | +1.74 | 520 | −1e-7 |
| 0.114 | +0.069 | −0.046 | **+1.78** | 0.040 | −0.0013 |
| 0.359 | +0.358 | −0.084 | +2.12 | 0.004 | −0.013 |
| 1.136 | +6.42 | +0.83 | +5.62 | 0.0004 | −0.128 |
| 3.591 | +192.6 | +57.4 | +19.4 | 4e-5 | −1.28 |

- Along its own direction the curvature is **positive at every step**, by a factor of 9 at the
  first step where the measurement is resolved at all (+1.78 against an error of 0.040).
- At `FD_STEP` itself the error is ±520: along this direction a second difference at the step
  the `optimize` and `laplace` Hessians are built with would say **nothing at all**. (This fit's
  own Hessian is Louis', whose −0.199 is Monte Carlo error of the same order of smallness.)
- −2LL **rises** both ways: +146 and +36 at the step where the eigenvalue predicts a fall of 1.
  There is no descent to find, so the fit is not at a saddle.

## Decision

**Option 3.** When an eigenvalue is below `−RIDGE² × top`, that direction's curvature is
measured on its own before anything is reported:

- The step is `t = sqrt(2 · CURV_SIGNAL · e / |w|)` with **`CURV_SIGNAL` = 100** — the step at
  which a quadratic of that eigenvalue would move −2LL by 100 times its own evaluation error.
  The second difference's error is then `4e/t² = 2|w|/CURV_SIGNAL`, i.e. a fiftieth of the
  eigenvalue being tested: enough to settle the sign without leaving the neighbourhood of the
  estimates. `e` is measured per fit, as the tolerance check measures it (the change in −2LL at
  tolerances `TIGHTEN` = 100 times tighter). The step is quartered, up to three times, if the
  model cannot be run out there.
- The direction counts as curving downward only if its measured curvature is below
  **`−CURV_MARGIN × 4e/t²`**, with **`CURV_MARGIN` = 3**: three times the measurement's own
  error, the usual bar for calling a difference real. Otherwise it is reported as a **flat
  direction**, with the ridges, which is what it is — the data do not determine it.
- Where the finding does stand, it now carries the measured curvature, the step, the
  measurement's error, and **how far −2LL actually falls** at a step where a quadratic of that
  curvature would be 1 lower. A saddle is then a statement about −2LL, not about an eigenvalue.
- The cost is two model runs per negative direction (four where the finding stands), against
  the p² the Hessian already cost, and only when a negative eigenvalue appears at all.

Option 1 was rejected because no fixed ratio is right: the error of the eigenvalue depends on
`e` and on `FD_STEP`, both of which vary by problem and by tolerance. Option 2 bounds the error
of the eigenvalue but still never looks at −2LL, so a genuine shallow saddle and a flat
direction stay indistinguishable. Option 4 would lose a real diagnostic: a fit stopped before
the minimum is worth reporting, and with the measurement it can be reported honestly.

## Consequences

- `standard errors: failed: the Hessian of -2LL is not positive definite` is **unchanged** and
  still reported: there are no standard errors either way, and that is a fact about the fit.
  What changes is only the second finding, which told the user the fit had failed.
- A fit whose flattest direction is round-off now reports a ridge — the quantities the data do
  not determine — instead of a saddle. Tutorial 06 is such a fit on every jax version; it
  stops failing on one of them.
- A genuine saddle is still a problem, and now says by how much −2LL falls.
- The doctor runs the model a few more times after a fit with a negative eigenvalue. Every
  other fit is unaffected.
