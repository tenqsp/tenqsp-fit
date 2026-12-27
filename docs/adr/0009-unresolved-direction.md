# ADR 0009 — A direction the draws cannot resolve is held, not every standard error lost

- **Status:** Accepted 2026-12-27.
- **Code:** `src/tenqsp_fit/saem.py` (`louis_covariance`, `_unresolved`),
  `src/tenqsp_fit/optimize.py` (`covariance`, `_from_hessian`).
- **Follows** [0008](0008-negative-curvature.md), which measures a negative eigenvalue along
  its own direction before the doctor calls the fit a saddle. This one decides what the
  standard errors do about such a direction.

## Context

After `method saem` the Hessian of −2LL comes from Louis' formula over the importance draws,
and `louis_covariance` adds rounds of draws until it is positive definite and the Monte Carlo
error of every standard error is below `LOUIS_TOL`. The covariance is `2 H^-1` over the
quantities kept; `_inverse` returns nothing at all if that part of `H` is not positive
definite, so **one** direction the data do not determine costs **every** quantity its standard
error.

There is already a remedy for the commonest case: a spread between units near 0 is a boundary
the data say nothing about, so a spread below `SPREAD_NEAR_0` (0.01) is held, as an estimate
at a bound is, and the others' standard errors are computed with it held there.

Tutorial 06 (Monolix's parent–metabolite demo, 80 subjects, `method saem`) shows both the
gap and how fine the edge is. Under jax 0.12.2 that fit reports
`failed: the Hessian of -2LL is not positive definite`: **no standard error for any of its
18 quantities**, no correlations, and the notebook that reads them stops. Under 0.12.1, from
estimates that agree to four digits, it reports them all.

The reason is a threshold, not a difference in the data. `Kpm.sdlog` is estimated at
**0.01195** — just above `SPREAD_NEAR_0` = 0.01 — so the spread-near-0 hold does not fire,
and nothing else catches the direction. The decision whether the data inform a quantity is
being taken from the quantity's own size, on a fixed absolute scale, rather than from
anything measured.

## Measurements

Tutorial 06's Hessian under jax 0.12.2, 18 quantities. One eigenvalue is negative; the next
is barely positive; both are combinations of the same three spreads:

| | eigenvalue | ratio to the largest | what the direction is |
|---|---|---|---|
| 0 | **−0.199** | −4.8e−6 | +0.77 `k.sdlog`, −0.56 `Kpm.sdlog`, −0.27 `k12.sdlog` |
| 1 | **+0.729** | +1.8e−5 | +0.83 `Kpm.sdlog`, +0.50 `k.sdlog`, −0.23 `k12.sdlog` |
| 2 | +10.6 | 2.5e−4 | +0.90 `k12.sdlog`, +0.37 `k.sdlog` |
| … | … | … | |
| 17 | +4.16e4 | 1 | |

ADR 0008 measured direction 0's curvature along itself and found it **+1.78 against an error
of 0.040**: the −0.199 is the error of Louis' estimate, not a downward curve. Two of the
three spreads are therefore not determined, and the Hessian will not invert.

What holding quantities does to the rest (smallest eigenvalue of what is left, and the
standard error on the estimation scale of the typical absorption rate):

| held | smallest eigenvalue | ratio | `ka.median` SE |
|---|---|---|---|
| nothing | −0.199 | −4.8e−6 | none: the covariance fails |
| `Kpm.sdlog` | 0.0906 | 2.2e−6 | 0.226 |
| **`k.sdlog`** | **0.451** | 1.1e−5 | **0.054** |
| `k.sdlog`, `Kpm.sdlog` | 9.16 | 2.2e−4 | 0.053 |
| all three spreads | 28.6 | 6.9e−4 | 0.052 |

Holding the quantity the flattest direction is **mostly made of** — `k.sdlog`, its largest
loading — is enough on its own: what is left inverts, and holding more changes the other
standard errors in the third digit (0.054 to 0.052). So the rule holds one quantity at a
time and stops as soon as the Hessian inverts, rather than clearing out every quantity a
flat direction touches.

## Options considered

1. **Lower `SPREAD_NEAR_0`**, or scale it with the problem.
2. **A pseudo-inverse**: drop the flat directions and invert on the rest, giving every
   quantity a standard error conditional on those directions being fixed.
3. **Hold one quantity per direction the draws cannot resolve**, decided by measuring that
   direction's curvature against its own Monte Carlo error; the held quantity gets no
   standard error, the others' are computed with it held there.
4. Leave it: report no standard errors and let the doctor's ridge finding explain why.

## Decision

**Option 3.** Once there are at least `LOUIS_MIN_ROUNDS` rounds, `louis_covariance` already
has the leave-one-round-out Hessians it jackknifes the standard errors with. Where the
covariance has failed, the same jackknife is taken **along each eigenvector**: the Rayleigh
quotient `v' H₍−k₎ v` over the rounds gives the Monte Carlo error of that direction's
curvature. The direction measured is the **flattest**, the one that blocks the inverse:

- curvature **below `−LOUIS_FLAT × error`** (`LOUIS_FLAT` = 3, the usual bar for calling a
  difference real): −2LL really does curve downward. Nothing is held — that is a fit not at a
  minimum, and the doctor reports it as one (ADR 0008). Hiding it would be the worst outcome.
- curvature **above `+LOUIS_FLAT × error`** (and above `SINGULAR` of the largest): the
  flattest direction is resolved, so the Hessian's trouble is not a direction the draws
  cannot see. Nothing is held, and the covariance fails as before.
- otherwise the draws do not resolve it, and no reachable number of them would: the quantity
  with the largest loading is held, the others above `LOUIS_LOADING` (0.3) are recorded as
  what it is confounded with, and the inverse is tried again **without spending more draws**.
  If it still fails, the next flattest direction is measured the same way, and so on.

The reported status uses the grammar already there for a bound and for a spread near 0:

```
conditional: k.sdlog is not determined apart from Kpm.sdlog: no standard error; the
others' are computed with it held there
```

Which quantities are held is decided again from **every** round's Hessian, never carried
over: the first rounds' picture of a nearly flat direction is the roughest, and on this fit
the holds chosen at four rounds (`k.median`, `k.sdlog`) are not the ones the full draws
support. For the same reason a fit that held anything is not settled until **one more round
of draws holds the same quantities**: that the draws agree on which direction they cannot
resolve is part of the answer having converged.

`SPREAD_NEAR_0` stays as it is. It catches the same thing earlier and more cheaply, from the
estimate alone; what changes is that it is no longer the only thing that catches it.

Option 1 was rejected because no fixed value is right: the question is whether the data
inform the quantity, which its own size does not answer — here 0.012 and 0.010 are the same
fit. Option 2 was rejected because a standard error conditional on an arbitrary linear
combination being fixed is the one number a reader will not know how to discount; the
quantities in a ridge get **no** standard error, as everywhere else in the library, and the
doctor's ridge finding says what would tell them apart. Option 4 is where we were.

## Consequences

- A fit with one undetermined direction now reports standard errors, correlations and
  intervals for everything else, and names what it could not separate. Tutorial 06 reports
  17 of its 18, holding only `k.sdlog`; `Kpm.sdlog` keeps one, at 210 % RSE, which is the
  honest answer for a spread of 0.012 the data barely see.
- The escalation to `LOUIS_MAX_ROUNDS` stops being spent on a direction extra draws cannot
  settle. The loop only ever left early on a covariance that had not failed, so a fit like
  this one ran every one of the 16 rounds and failed anyway; now it stops when the standard
  errors it can give have settled.
- The held quantities appear in `result.not_determined`, beside `result.no_information` (the
  spreads near 0). The doctor keeps them in its curvature scan, so the **ridge** finding still
  names the combination and prices the remedies; only the `standard errors` note's remedy
  changes, to point at that ridge rather than at a bound.
- A fit that really is not at a minimum is unaffected: nothing is held, and the covariance
  still fails, which is the honest answer there.
- `optimize` and `laplace` are unchanged. Their Hessian is built from central differences,
  whose error is not measured per fit, so there is no error to compare a curvature with;
  `covariance(undetermined=...)` takes the held quantities but nothing supplies them yet.
