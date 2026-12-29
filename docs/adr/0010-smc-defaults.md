# ADR 0010 — The defaults of `method smc`, and settling the cloud at the posterior

- **Status:** Accepted 2026-12-29.
- **Code:** `src/tenqsp_fit/smc.py`, `src/tenqsp_fit/doctor.py` (`_particles`).

## Context

`method smc` carries a cloud of particles from a reference density to the posterior along a
tempering ladder, and reports three things no other method here reports: the modes, the
weight on each, and the marginal likelihood. It exists for posteriors with more than one
hill, where NUTS gives one chain per mode and no weights.

Three decisions had to be measured rather than assumed: how the step size of the HMC move
is chosen, how fine the ladder is, and what happens to the cloud when the ladder arrives.

## Options considered

1. The step size: a fixed rule from the dimension, a controller nudged rung to rung, or
   **searched by measurement before every rung**.
2. `target_ess`, which sets how far each rung moves: **0.5**, 0.8, 0.95.
3. `steps`, the HMC moves per rung: 10, 30, 100.
4. What to do at λ = 1: take blackjax's cloud as it comes, or **settle it with further
   moves at the posterior itself**.
5. The check that it worked: the evidence's spread between replicates, the acceptance over
   the ladder, the distinct ancestors, and **whether the replicates agree on the modes'
   weights**.

## Measurements

Two problems with an exact answer by quadrature, written out in `tests/test_smc.py` and
`validation/smc/smc_check.py`:

- **line** — one hill: `y = E0 + 2t`, six observations, σ fixed at 0.3. Posterior median
  40.0413, SD 0.12247, log evidence −4.8425.
- **quad** — two hills: `y = (A − 5)²` observed at 4, so A ≈ 3 and A ≈ 7. Exact weight on
  the left mode 0.6345, log evidence −2.248.

### The step size (quad, 2,000 particles × 3)

Starting from `0.5 · d^(−1/4)` and nudging it between rungs, the acceptance fell to **0.00
from about the third rung on**: the particles were resampled at every rung and never moved.
The cause is the mass matrix — it is the whole cloud's variance, which with two modes in the
cloud is the distance *between* them, while the move that has to be accepted is *within* one
mode. Here the two differ by about fifty times. Searching the step size before each rung,
by trying one move on 32 particles and halving or doubling until the acceptance is inside
(0.4, 0.9), holds the acceptance at 0.55–0.93 across the whole ladder.

### `target_ess` (quad, 2,000 particles × 3)

| `target_ess` | rungs | time |
|---|---|---|
| 0.5 | 7 | 30 s |
| 0.8 | 13 | 52 s |
| 0.95 | 28 | 110 s |

The cost is proportional to the rungs and nothing else measured here improved with a finer
ladder, so **0.5**. (A first reading of this table appeared to show the modes being lost and
a finer ladder not helping. That reading was wrong: the mode weights behind it were computed
by passing a column of particles to `to_x`, which maps one parameter *vector* and so read
only the first particle, returning 0 or 1 by construction. The library's own `clusters`
always used the vectorised conversion. The table above is kept because the rung counts and
times are sound; no conclusion about modes should be drawn from it.)

### Settling at the posterior (line, 800 particles × 2)

The cloud that blackjax returns from the last rung is **distributed at the temperature
before it**. Its tempered step reweights the particles to the new temperature and then moves
them with `state.tempering_param` — the temperature the step began at:

```python
def tempered_logposterior_fn(position):
    logprior = logprior_fn(position)
    tempered_loglikelihood = state.tempering_param * loglikelihood_fn(position)
    return logprior + tempered_loglikelihood
```

The evidence is unaffected, because the weights carry the increments correctly. The reported
cloud is not. On the line problem the last rung arrived from λ = 0.618 and the cloud came
back at SD 0.1558, which is 0.1225/√0.618 — the tempered width at that temperature, to four
figures.

More moves per rung cannot mend this, because they equilibrate to that same wider target:

| `steps` per rung | SD | ratio to exact | acceptance |
|---|---|---|---|
| 10 | 0.1592 | 1.300 | 0.77 |
| 30 | 0.1654 | 1.350 | 0.79 |
| 100 | 0.1558 | 1.272 | 0.76 |

Three hundred plain HMC moves applied to the finished cloud, at λ = 1, brought it from
0.1490 to 0.1265 — which is what identified the cause. So after the ladder arrives the
particles are moved at the posterior itself, `steps` moves to a pass with a freshly searched
step size, until a pass changes the cloud's mean log spread by less than 1 %:

| | before | after | exact |
|---|---|---|---|
| SD | 0.1592 (ratio 1.300) | **0.1193 (ratio 0.974)** | 0.12247 |
| median | 40.0552 | **40.0406** | 40.0413 |
| log evidence | −4.815 | −4.815 | −4.8425 |

Three passes, the spread changing −0.29, −0.05, −0.008 and then stopping. The fit is no
slower — the per-rung moves that were doing their work at the wrong temperature are the same
runs, spent where they count.

### What the defaults give (quad, 2,000 particles × 3)

| replicate | left weight | left mode | right mode | log evidence |
|---|---|---|---|---|
| 1 | 0.6055 | 3.001 | 7.004 | −2.262 |
| 2 | 0.6185 | 2.998 | 6.995 | −2.216 |
| 3 | 0.6140 | 3.002 | 6.997 | −2.320 |

Exact: 0.6345 on the left, modes at 3 and 7, log evidence −2.248.

## Decision

- The step size is **searched before every rung** (32 particles, acceptance inside
  (0.4, 0.9), at most 12 halvings or doublings), not carried by a rule or a controller.
- `target_ess` **0.5**, `particles` **1000**, `replicates` **3**, `steps` **10**.
- When the ladder reaches λ = 1 the cloud is **settled at the posterior**: up to 12 passes
  of `steps` moves, stopping when a pass moves the spread by under 1 %. The ladder table
  records these as rows with a `settling` number and the `spread change` they made, so the
  settling is visible rather than implicit.
- The doctor reports, from `warnings()`: a replicate that never reached the posterior,
  replicates that disagree on the evidence, a mean acceptance under 0.1, few distinct
  ancestors, more than one mode, and **replicates that disagree on the modes' weights by
  more than 0.1**. That last one is the honest check for this method: a cloud cannot cross
  between well-separated modes, so if the replicates do not agree on the weights, no weight
  in the table can be believed.

## Consequences

The evidence and the posterior were already right before the settling pass; the intervals
were not, and were reported about a third too wide. Any SMC interval from a build before
this change should be read as too wide, and the evidence as sound.

The mode weights depend on the ladder, which a single run cannot check. `replicates` is
therefore 3 by default and not 1, and the per-replicate weight spread is reported as a
column of `result.clusters` rather than being left for the reader to work out.
