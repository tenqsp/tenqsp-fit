# `method auto`

```
method auto
options budget=10
```

```python
r = tf.fit(problem)        # the cheap fit, the diagnosis, the recommendation
print(r.routing)           # what it recommends, on what evidence, and what that would cost
r2 = r.proceed()           # run the recommendation
r = tf.fit(problem, auto=True)   # both in one call
```

`method auto` does not choose the expensive method behind your back. It fits the cheap one
that suits the data, reads what that fit already says about the problem, and comes back with
a recommendation and an estimate of what following it would cost. Running it is a separate
step, because an hours-long fit should be something you agreed to.

## What it runs

Stage 1 is `method optimize` when nothing varies between units, and `method laplace` when
something does. The result you get back **is that fit** — estimates, standard errors, the
doctor's findings, everything a fit of that method gives — with `result.routing` added.

## What it reads

Nothing new is computed for the routing beyond one model run (below). Every signal is one the
doctor already produces:

| Check | What it asks |
|---|---|
| one optimum | did the starts end in one place, or in several with a barrier between them? |
| condition number | is the curvature well enough conditioned for a standard error to mean anything? |
| shrinkage | are the units' own values determined, or pulled to the typical value? |
| FOCE-I against exact | does the approximation the population fit rests on hold here? (hierarchical only) |

**The one extra run.** Grouping the starts by −2LL is not enough, and gets wrong both of the
cases that matter. A symmetric pair of modes has the *same* −2LL at each — `(A-5)²` observed
at 4 puts `A` at 3 or at 7, equally well — so starts in different hills look like one fit.
A ridge also has nearly the same −2LL all along it, with the starts spread out, and that is
one hill, not many. So where the starts end in different places, −2LL is evaluated at the
midpoint between the two furthest: along a ridge it hardly rises, between two hills it rises
steeply. One run settles it.

## The pilot chains

Four short NUTS chains, run only when their estimated cost is under `budget=` (minutes,
default 10). `options pilot=true` forces them; `pilot=false` skips them.

They answer what the cheap evidence cannot: whether chains that start apart settle in the
same place. That is the difference between a sloppy posterior, where `nuts` is the answer,
and several modes, where it is not. They also measure the steps a draw really takes, which
replaces the nominal figure in the cost estimate.

## What it recommends

In order; the first match wins.

| Recommendation | When | What to do |
|---|---|---|
| misspecification | a residual or VPC finding stands | fix the model: no method choice helps |
| `smc` | starts in several places with a barrier, or pilot chains apart | `r.proceed()` |
| `saem` | hierarchical, and FOCE-I disagrees with the exact likelihood | `r.proceed()` |
| `nuts` | sloppy but one hill: ill-conditioned, a ridge, or weakly determined quantities | `r.proceed()` |
| stage 1 sufficient | all four checks pass | nothing; you already have the answer |
| abstain | a check could not be answered, or failed with no route | the remedies it names |

**Misspecification comes first on purpose.** A model that does not describe its data is not a
method choice, and "stage 1 sufficient" would be the wrong thing to say however well the
other checks pass.

**Abstaining is a real outcome.** "Insufficient evidence to recommend", with the failing
checks named, is more use than a confident route that is wrong. One start, for instance,
cannot speak to whether there are several optima: with `options starts=1` the routing says
so and abstains rather than claiming a sufficiency it has not tested. `options starts=8`
is what answers it.

## The cost estimate

Measured, not assumed: stage 1 records its own seconds and the steps its starts took, giving
the seconds a gradient costs **on this machine, for this model**. Each candidate method's
estimate is that number times the gradients it needs.

It is printed as an order of magnitude — "about 40 minutes", "about 9 hours" — and never as
a precise figure, because two of the numbers it rests on are not knowable before the run: how
many temperatures an SMC ladder will take, and how deep a NUTS tree will go. Where a nominal
figure is used the printout says so. Pilot chains, when they run, replace the nominal NUTS
figure with a measured one.

## What is on the result

`result.routing` has `recommend`, `method` (what to run, or `None`), `how` ("recommended",
"forced" or "auto"), `stage1`, `why`, `checks` (the evidence as a table), `estimate` (seconds
per candidate method), `remedies`, and `pilot` when the chains ran.

`result.proceed()` runs the recommendation on the same problem and carries the routing onto
the new result, so what was chosen and why is never lost. Where nothing is recommended it
returns the result unchanged — there is nothing it would be honest to run.
