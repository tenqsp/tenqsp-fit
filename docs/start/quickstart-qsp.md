# Quickstart: a QSP model with a structured population

Bacteria in a flask with a lytic phage, counted every half hour for 6 hours. An infected
cell bursts after a delay, so the infected cells are tracked by their **infection age**: the
time since the phage entered. The data are synthetic, simulated from the model itself, so
the true values are known. The files are in the repository's `docs/examples` folder:
`infection_age.tq`, `infection_age_bacteria.tq`, `timekill.csv` (made by `make_timekill.py`);
`quickstart_qsp.py` runs the whole page in about 10 minutes.

This page shows a fit of a model with a structured population, what the doctor says when
the data cannot determine the parameters, and what better data would be worth.

## The model

```text
model infection_age
axis a in [0, 2] n=100 kind=one_way
param g=1, k=5e-8, beta=50, tau=0.5, s=0.05
param K=1e9, delta=0.1, hmax=30
h(a) = hmax/(1 + exp(-(a - tau)/s))
field I(a)
d_t(S) = g*S*(1 - S/K) - k*S*P
d_t(I) = -d_a(I) - h*I        using sharp
    at a=0: I = k*S*P
    at a=2: outflow
d_t(P) = beta*int_a(h*I) - k*S*P - delta*P
S(0) = 1e6
P(0) = 1e4
observable bact = S + int_a(I)
observable phage = P
```

| Symbol | Means | True value |
|---|---|---|
| `S` | uninfected bacteria (per mL), growing logistically at rate `g` | g = 1 /h |
| `P` | free phage (per mL), adsorbing at rate `k` per bacterium | k = 5×10⁻⁸ mL/h |
| `I(a)` | infected cells by infection age `a` (h); newly infected cells enter at age 0 | |
| `h(a)` | the bursting hazard: near 0 before age `tau`, then `hmax` | tau = 0.5 h |
| `beta` | phage released per burst | beta = 50 |
| `bact` | what a plate count sees: uninfected and infected cells | |

This is an ordinary [TenQSP](https://tenqsp.github.io/tenqsp/) model, a partial differential
equation in infection age next to ordinary ones; TenQSP turns it into 102 ordinary
differential equations and gives exact derivatives of every output.

## The data and the fit

`timekill.csv` holds the log10 counts of bacteria and phage, one row per measurement, with
`DVID` saying which. Bacteria at or below 100 per mL (log10 2) are reported as below the limit
(`BLQ` 1):

```text
TIME,DV,DVID,BLQ
0.5,6.217,bact,0
0.5,4.038,phage,0
1.0,6.478,bact,0
...
```

The fit part of `infection_age.tq`, after the model:

```text
fit timekill
data "timekill.csv"
observe log10(bact) = DV where DVID == "bact"
observe log10(phage) = DV where DVID == "phage"
censor log10(bact) where BLQ == 1 below 2

estimate g = 0.8, k = 1e-7, beta = 30, tau = 0.4
error log10(bact) ~ additive(0.2)
error log10(phage) ~ additive(0.2)

method optimize
options starts=4 seed=1 rtol=1e-8
```

| Line | Means |
|---|---|
| `observe log10(bact) = DV where DVID == "bact"` | the rows with `DVID` bact measure the log10 of the observable `bact` |
| `censor log10(bact) where BLQ == 1 below 2` | those rows say only that the count was at or below 10²: they enter the likelihood as a probability (the M3 method), not as a value |
| `estimate g = 0.8, ...` | four parameters estimated, from these starting values; the others stay at the model's values |
| `error ... ~ additive(0.2)` | normal error on the log10 scale, its SD estimated, one per kind of measurement |
| `method optimize` | maximum likelihood for one experiment |
| `options starts=4 seed=1 rtol=1e-8` | four starts (the given values and three drawn around them), a tighter solver tolerance, for counts that span six orders of magnitude |

```python
import tenqsp_fit as tf

result = tf.fit(tf.load("infection_age.tq"))
print(result)
```

```text
timekill: method optimize (L-BFGS-B), converged; -2LL -34.5421 (24 measurements)
starts: 4; 4 at the best fit (within 0.1); redrawn 0; failed runs during the fit 0; 140 s

quantity                  estimate         SE  RSE %   95 % CI                 also
g                         0.98104    0.03524   3.59   (0.9143, 1.053)
k                      4.7291e-08  1.519e-08   32.1   (2.52e-08, 8.875e-08)
beta                       36.579      4.911   13.4   (28.12, 47.59)
tau                       0.41603    0.06882   16.5   (0.3008, 0.5753)
log10(bact).additive     0.095005    0.02395   25.2   (0.05797, 0.1557)
log10(phage).additive     0.11567    0.02486   21.5   (0.07591, 0.1762)
note: start 3: ended where the line search found no lower -2LL (flat to the solver's precision there); counted as converged

doctor: 4 notes
note     determination: condition number of the curvature 1.56e+04; no ridge, every quantity determined within a factor 10.
note     optima: all 4 starts reached the same fit.
note     tolerance check: at rtol 1e-10 the -2LL changes by 1.6e-06 and the estimates by less than 0.001 SE; rtol 1e-08 is enough.
note     gradient check: exact gradients agree with differences (at rtol 1e-10) to 0.054 % (3 directions).
```

The fit takes a little over two minutes. The estimates are near the true values (g 1,
k 5×10⁻⁸, beta 50, tau 0.5), each within two standard errors; with 24 measurements of one
experiment, a 95 % interval that just misses the true value, as beta's does here, happens
one time in twenty.

**The doctor** reports only notes: all four starts reached the same fit, the solver
tolerance is tight enough, and the exact gradients agree with differences. The note above
it is the optimizer's: one start ended where its line search could find nothing lower,
which is how a converged fit at the solver's precision reads.

```python
result.plot_individual()
```

![The data and the fitted curves](../images/timekill_fit.png)

The bacteria rise, then crash as the phage multiply. The three counts below the limit are
drawn as crosses at the limit; the model only has to lie below them. Below about 10⁻⁶ per mL
the model's counts are held up by a smooth floor at the solver's absolute tolerance (the
summary lists it as `near zero`), so the curve levels off at −6 instead of falling to minus
infinity.

## What bacteria counts alone cannot tell

Phage counts cost an extra plate per sample. What if only the bacteria had been counted?
`infection_age_bacteria.tq` is the same model and data, with the phage rows ignored, and one
start, near the estimates of the first fit:

```text
fit timekill_bacteria
data "timekill.csv"
observe log10(bact) = DV where DVID == "bact"
ignore DV where DVID == "phage"
censor log10(bact) where BLQ == 1 below 2

estimate g = 1, k = 5e-8, beta = 37, tau = 0.4
error log10(bact) ~ additive(0.1)

method optimize
options rtol=1e-8
```

```python
bacteria = tf.fit(tf.load("infection_age_bacteria.tq"))
print(bacteria)
```

```text
timekill_bacteria: method optimize (L-BFGS-B), max iterations; -2LL -31.5120 (12 measurements)
starts: 1; 1 at the best fit (within 0.1); redrawn 0; failed runs during the fit 0; 188 s

quantity                  estimate         SE  RSE %   95 % CI                 also
g                         0.91417    0.01711   1.87   (0.8812, 0.9483)
k                      4.4389e-10  4.218e-10     95   (6.892e-11, 2.859e-09)
beta                       1795.4       1819    101   (246.4, 1.308e+04)
tau                       0.13278    0.06454   48.6   (0.05122, 0.3442)
log10(bact).additive     0.042228    0.01001   23.7   (0.02654, 0.06719)
note: max iterations

doctor: 1 problem, 1 warning, 4 notes
problem  convergence: the fit ended with status 'max iterations': the estimates are where it stopped, not a minimum.
         what to do: more iterations (options maxiter=), better starts, or bounds; check result.plot_trace().
warning  weakly determined: k (its 95 % interval spans a factor 41.5), which moves with beta (correlation -0.96); and beta (its 95 % interval spans a factor 53.1), which moves with k (correlation -0.96).
         what to do: a written prior, or fix the quantity and say so; or measurements that inform it.
note     determination: condition number of the curvature 9.81e+05.
note     optima: one start: other optima were not looked for.
         what to do: options starts=8 looks from 8 starts.
note     tolerance check: at rtol 1e-10 the -2LL changes by 5.9e-07 and the estimates by less than 0.001 SE; rtol 1e-08 is enough.
note     gradient check: exact gradients agree with differences (at rtol 1e-10) to 0.0085 % (3 directions).
```

The fit starts near the right answer and leaves it: by step 90 it fits the bacteria counts
as well as it ever will, with k about 100 times too small and beta about 40 times too large.
For the last 110 steps it walks along a valley, k rising and beta falling together, while
−2LL changes by less than 0.1. It stops at the iteration limit, still walking. **The doctor**
says why: k and beta each span a factor of 40 or more and move together with a correlation
of −0.96. Bacteria counts determine how fast phage kill, and not how much of that comes from
infecting (k) and how much from bursting (beta). More iterations would not help; the data
cannot settle it. What does help is what the doctor lists: measure something that tells them
apart (the phage counts of the first fit), write a prior on one of them (for example, the
burst size from a one-step growth experiment), or report the combination.

```python
bacteria.plot_trace()
```

![The path of the fit](../images/timekill_bacteria_trace.png)

The path of the fit: −2LL flat after step 90 while k and beta (on log axes) move in
opposite directions, and tau drifts with them: the delay to bursting trades off against them
too, more weakly.

## Could any bacteria counts have settled it?

The fit above says these counts did not determine k and beta apart. A different question is
whether *any* bacteria counts could — however many, however exact. That is the
[rank check](../guide/determined.md#before-fitting-the-rank-check), and it needs no data, only the model
and the design:

```python
print(tf.identifiability(tf.load("infection_age_bacteria.tq")))
```

```text
numerical rank check: 5 points drawn from the priors; log10(bact) at 200 times from 0 to 6, 1 unit of the data (1 regimen)
  rank 4 of 4 (g, k, beta, tau); a direction counts below 1e-07 of the strongest
  no direction is structurally undetermined: dense, exact data of this design would determine every quantity checked
  weak at 1 of 5 points only, so not structural: there beta has no effect (ratio 7.2e-42)
  weak at 1 of 5 points only, so not structural: there tau has no effect (ratio 7.1e-37)
```

So the ridge is **not structural**: dense, exact bacteria counts would tell k and beta
apart. What defeats this fit is the amount and the precision of the data, not the design —
a distinction worth having before anyone reparameterizes the model. (At one of the five
points drawn from the priors the phage never take off, so beta and tau do nothing there;
that is a statement about those values, not about the design.)

## How many phage plates would be enough?

Phage counts broke the ridge, and they cost a plate per sample. How much of that gain
survives if only a few are taken? `compare_designs` answers with the expected standard
errors of candidate designs, from the Fisher information at the estimates — no new fits:

```python
counts = [0.5 * i for i in range(1, 13)]
print(result.compare_designs({
    "as measured": None,
    "bacteria only": tf.design(times={"log10(bact)": counts}),
    "phage every hour": tf.design(times={"log10(bact)": counts,
                                         "log10(phage)": [1, 2, 3, 4, 5, 6]}),
    "phage at 1, 2, 3 h": tf.design(times={"log10(bact)": counts, "log10(phage)": [1, 2, 3]}),
}))
```

```text
expected standard errors by design (Fisher information at the estimates; measurements normal around the predictions)
  as measured: the data's design
  bacteria only: log10(bact) at 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6
  phage every hour: log10(bact) at 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6; log10(phage) at 1, 2, 3, 4, 5, 6
  phage at 1, 2, 3 h: log10(bact) at 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6; log10(phage) at 1, 2, 3
RSE % (a correlation: its SE); inf: not determined; -: an output the design does not measure (D-efficiency without log10(phage).additive)
                             as measured  bacteria only  phage every hour  phage at 1, 2, 3 h
  g                                 3.07           4.83              3.13                3.51
  k                                 28.8            159              35.9                92.1
  beta                              12.6            152              16.1                52.7
  tau                               15.2           34.8              19.2                29.3
  log10(bact).additive              20.4           20.4              20.4                20.4
  log10(phage).additive             20.4              -              28.9                40.8
  smallest eigenvalue ratio      4.5e-05       1.61e-06          2.93e-05            5.49e-06
  D-efficiency                     1          0.238             0.788               0.453
```

How to read it:

- **Bacteria only** puts numbers on the ridge: k and beta to about 150 %, against 29 % and
  13 % as measured, and the smallest eigenvalue ratio falls by a factor of 28. The row for
  the phage assay's SD is `-`: that design never measures the phage, so nothing informs it.
- **Six phage counts, one an hour**, recover most of what twelve gave: k 36 % against 29 %,
  beta 16 % against 13 %, D-efficiency 0.79. Half the phage plates cost little.
- **Three phage counts in the first three hours** do not: k 92 %, beta 53 %. The phage
  counts that tell k from beta are the later ones, after bursting has run.

The information is computed at the estimates, so it answers "if the truth is near what we
have estimated, what would this design give?" — the standard first-order (FO) answer PopED
and PFIM give, in the same terms.

## What to take from this

- A structured population is fitted like any other model: the fit text does not change.
- **Read the doctor before the estimates.** It reported a fit that stopped at its iteration
  limit and two quantities spanning a factor of 40, before anyone could quote k to three
  digits.
- **A weakly determined quantity is not the same as an undetermined one.** The rank check
  separates them: here dense, exact bacteria counts would have settled k and beta, so the
  answer is more or better data, not a different model.
- **Ask what the next experiment would buy** before running it: `compare_designs` priced six
  phage plates at nearly the information of twelve, and three early ones at almost none.
