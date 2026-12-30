# ADR 0011 — What `method auto` routes on, and when it refuses to

- **Status:** Accepted 2026-12-30.
- **Code:** `src/tenqsp_fit/routing.py`.

## Context

`method auto` fits the cheap method and recommends what to run next. The recommendation is
advice a user will act on without repeating the reasoning, so the decisions that matter are
less about which method is best in theory than about **what evidence is strong enough to
advise on, and what to do when it is not**.

## Options considered

1. Telling several optima from one: by the spread of the starts' −2LL, by where the starts
   ended, or **by both, with the model asked about the gap between them**.
2. What counts as "different places": a fixed distance, a multiple of the spread of the end
   positions, or **a multiple of the standard error**.
3. A check that cannot be answered: treat as passed, treat as failed, or **abstain**.
4. Running the recommendation: automatically, or **only when asked** (`proceed()`).
5. Misspecification: one finding among others, or **ahead of every other route**.

## Measurements

Three problems whose answer is known by construction, in `tests/test_routing.py`:

| Problem | Truth | Route |
|---|---|---|
| `y = E0 + 2t`, six points | one hill, well determined | stage 1 sufficient |
| `y = (A − 5)²` observed at 4 | two hills, at A = 3 and A = 7, **equal −2LL** | `smc` |
| `y = a·b²` | one hill, a ridge: only the product is determined | `nuts` |

### Grouping by −2LL is wrong on both of the cases that matter

The quad problem's two hills have the *same* −2LL, so "all starts reached the same fit" is
said of starts sitting at 3 and at 7 — the doctor's `optima` finding groups by −2LL, which is
right for what that finding is for, and wrong as a routing signal. A ridge also has nearly
the same −2LL all along it, with the starts spread out, and that is one hill.

Measured: with the −2LL grouping, the two-hill problem routed to **stage 1 sufficient** — the
worst possible answer, since it is the one problem in the set that most needs a sampler.

**The decision:** cluster the starts by where they ended, and where they sit in different
places, evaluate −2LL at the midpoint between the two furthest. One model run. Along a ridge
it hardly rises; between two hills it rises steeply. `BARRIER = 10` on the −2LL scale, the
same figure as `ONE_OPTIMUM`.

### The scale of "different places" must be the standard error

Scaled by the spread of the end positions, the well-determined line fit reported **three
places and a ridge**, and routed to `nuts`. When the starts all converge to the same point
that spread is numerical noise, and dividing by it makes every start its own place.

The standard error is what the data can resolve, so `APART = 0.25` SE. Where the curvature is
singular there is no standard error, and 1 on the estimation scale — a factor of e for a
log-scaled quantity — is the honest unit; that is also exactly the case (a true ridge) where
the starts are genuinely spread.

### A check that cannot be answered is not a check that passed

`options starts=1` cannot speak to whether there are several optima. Reported as passed, a
single-start fit claims a sufficiency nothing tested. The routing abstains instead, and names
`options starts=8` as the remedy.

The same rule caught a second case: a singular curvature has no condition number, and
reporting that as "unknown" let the *worst*-conditioned fits through as sufficient. A fit with
no standard errors is the clearest case of needing a sampler, so it fails the check.

## Decision

- **Several optima** = starts in different places (≥ `APART` standard errors) **with a
  barrier between them** (midpoint −2LL ≥ `BARRIER` above the ends). Different places with
  no barrier is a ridge, which is sloppiness, which is `nuts`.
- **Abstain** whenever a check cannot be answered, naming what would answer it. Abstaining is
  a real outcome, not a failure to decide.
- **Misspecification outranks every other route.** A model that does not describe its data is
  not a method choice, and "stage 1 sufficient" would be wrong however well the rest passes
  (B10's criterion).
- **Nothing expensive runs unasked.** `method auto` returns the stage-1 fit and a
  recommendation; `result.proceed()` acts on it. `tf.fit(problem, auto=True)` is the opt-in
  for both in one call.
- **The cost estimate is an order of magnitude, never a figure.** Seconds per gradient are
  measured in stage 1; the gradients a method needs are not knowable in advance for two of
  them (SMC's rungs, NUTS's tree depth), so those are nominal and the printout says so.
- **Pilot chains** (4 × 150 draws) run only under `options budget=` minutes, default 10. They
  decide sloppy-versus-several-modes when the cheap evidence cannot, and replace the nominal
  NUTS figure with a measured one.

## Consequences

`proceed()` drops options the recommended method does not take. This is not housekeeping:
`options starts=` is how several optima are found, several optima is what recommends `smc`,
and `smc` refuses `starts=`. Without the drop, the route that most needs proceeding is the
one that fails. The problem carries a note saying what was left behind.

The routing's own accuracy is not established here — this ADR is about what it routes on.
D5 measures how often it is right, on benchmark families, against the PRD's criteria.
