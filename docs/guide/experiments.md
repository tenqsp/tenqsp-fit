# Several experiments in one fit

Often the information about one model comes from different experiments: an intravenous and
an oral study of a drug, a growth curve in flasks and a time-kill study in wells, mice and
rats. Each has its own table, its own units, its own assay and its own error. Some of the
model's quantities are the same in all of them, and some are not. One fit of all of them
estimates the shared quantities from all the data, and each experiment's own from its data.

An `experiment` line starts an experiment. What the fit declares before the first one is
shared; what follows an experiment line belongs to that experiment.

```text
fit iv_oral
estimate CL ~ lognormal(median=1.5, sdlog=0.3)
estimate V ~ lognormal(median=15, sdlog=0.3)
method laplace

experiment iv
data "iv.csv"
unit ID
doses DOSE at t=0 into centr
observe conc = DV
error conc ~ combined(0.1, 0.1)

experiment oral
data "oral.csv"
unit ID
doses DOSE at t=0 into depot
observe conc = DV
error conc ~ proportional(0.1)
estimate ka ~ lognormal(median=1, sdlog=0.3)
estimate F = 0.5 in (0, 1)
```

The model is one-compartment with absorption (`docs/examples/iv_oral.tq`; the data are
simulated by `docs/examples/make_iv_oral.py`): 8 subjects with a dose into the blood and
rich sampling, 12 others with an oral dose and four samples each, measured by another assay.
Clearance and volume, and how they vary between subjects, are those of one population and
are estimated from both studies. Absorption and bioavailability exist only in the oral study:
the intravenous one keeps the model's own `ka` and `F` (no absorption, `F` = 1).

## What goes where

| In an experiment | For the whole fit (before the first experiment) |
|---|---|
| `data`, `unit`, `occasion`, `interpolate`, `doses`, `observe`, `ignore`, `censor` | `method`, `options`, `correlate`, `held out` |
| `error`, `likelihood`: each experiment's links are its own | `estimate`, `fix`, formulas, `prior`: shared |
| `estimate`, `fix`, formulas, `prior`: the experiment's own | |

- **The data lines are the experiment's.** Each experiment has its own table, its own column
  names, its own units and doses; an experiment without a `unit` line is one unit (a single
  culture, one pooled curve). A data line before the first experiment is an error.
- **Units are the experiment's.** Unit 1 of one study and unit 1 of another are different
  units: the results call them `iv/1` and `oral/1`.
- **Each experiment has its own error model.** Two assays rarely share their error, so each
  experiment's links have their own error quantities: `conc@iv.additive`,
  `conc@oral.proportional`. To share one, name it, and the experiments that name it share it:

  ```text
  estimate s = 0.1
  experiment a
  ...
  error conc ~ proportional(s)
  experiment b
  ...
  error conc ~ proportional(s)
  ```

  An `error` line before the first experiment is the default for every experiment observing
  that link; each still gets its own quantities, unless they are named.
- **An experiment's own quantity is named after it.** `estimate ka` in the experiment `oral`
  is `ka@oral` in the results, in `estimated()` and in priors; its population quantities
  are `ka@oral.median` and `ka@oral.sdlog`. A quantity the fit declares and an experiment
  declares again is the experiment's own there, and shared in the others: an experiment
  that writes `fix ka = 1` uses 1, the others the estimated `ka`. A formula in an experiment
  is its own too; a formula can name another experiment's quantity, `V@rats`.
- **The fit is one.** One method, one set of options, one −2LL: the sum over the
  experiments. Every method fits it (`optimize`, `laplace`, `saem`, `nuts`); a quantity
  varying between units in one experiment varies only between that experiment's units.

`summary()` lists each experiment's data, links, doses, error models and its own quantities,
then what the fit estimates and how each quantity is set in each experiment:

```text
iv_oral: model pk (2 states), 2 experiments: 20 units, 128 observations
experiment iv: data "iv.csv": 8 units, 80 observations, 8 doses
  units      ID: 8 units
  links      conc <- DV (all rows)   80 rows, 8 units
  doses      column DOSE at t=0 -> centr   8 doses (one per unit)
  errors     conc ~ combined(0.1, 0.1)   (sd = sqrt(a^2 + (b*f)^2), f = prediction)
experiment oral: data "oral.csv": 12 units, 48 observations, 12 doses
  ...
  its own    estimate ka ~ lognormal(median=1, sdlog=0.3)
             estimate F = 0.5 in (0, 1)
varying    CL ~ lognormal(median=1.5, sdlog=0.3)
           V ~ lognormal(median=15, sdlog=0.3)
           ka@oral ~ lognormal(median=1, sdlog=0.3)
...
formulas   ka = ka@oral in oral; the model's ka elsewhere (this fit); F = F@oral in oral; the model's F elsewhere (this fit)
```

## In Python

```python
p = tf.Problem(model, name="iv_oral")
p.estimate("CL", tf.lognormal(median=1.5, sdlog=0.3))
p.estimate("V", tf.lognormal(median=15, sdlog=0.3))
p.method("laplace")

iv = p.experiment("iv")
iv.data("iv.csv")
iv.unit("ID")
iv.doses(column="DOSE", at=0, into="centr")
iv.observe("conc", "DV")
iv.error("conc", tf.combined(0.1, 0.1))

oral = p.experiment("oral")
...
oral.estimate("ka", tf.lognormal(median=1, sdlog=0.3))
oral.estimate("F", 0.5, bounds=(0, 1))
```

`p.experiment(name)` returns the experiment, which takes the same statements as a problem,
except those for the whole fit (`method`, `options`, `correlate`, `held_out`). Asking for it
again gives it back.

## The results

```text
quantity                  estimate         SE  RSE %   95 % CI
CL.median                  2.0421      0.192    9.4   (1.698, 2.455)
CL.sdlog                  0.35242     0.0615   17.4   (0.2503, 0.4961)
V.median                   20.247      1.076   5.32   (18.24, 22.47)
V.sdlog                   0.15317    0.02822   18.4   (0.1068, 0.2198)
ka@oral.median             1.0971      0.129   11.8   (0.8712, 1.381)
ka@oral.sdlog             0.31461     0.1049   33.3   (0.1636, 0.6049)
F@oral                    0.58868    0.04321   7.34   (0.5022, 0.67)
conc@iv.additive         0.045521    0.03916     86   (0.008431, 0.2458)
conc@iv.proportional     0.076823    0.00965   12.6   (0.06006, 0.09827)
conc@oral.proportional     0.11448    0.02042   17.8   (0.08071, 0.1624)
```

(The data were simulated with clearance 2, volume 20, absorption 1.2 and bioavailability
0.6.)

- **Tables** have an `EXPERIMENT` column after the unit's: `tables()` (sdtab, patab),
  `individual()`, the npde table and the LOO-PIT. An experiment's own varying quantity is
  blank for the other experiments' units; the model's parameters (`ka`, `F`) are each unit's
  value, from its experiment.
- **Plots** split by link, and the links are the experiments' (`conc@iv`, `conc@oral`):
  goodness of fit, individual fits and the VPC show each experiment in its own panels.
- **Residual patterns** are checked by experiment as by any column, and the units' normal
  scores by experiment.
- **Predictions** are for a unit of one experiment, which takes that experiment's own
  values: `result.predict(regimen=..., times=..., experiment="oral")`. With more than one
  experiment, `experiment=` is required.
- **The passport** lists the experiments with their data.

## Cross-validation by experiment

`held out experiment` (or `held_out="experiment"`) holds out whole experiments, each
predicted from the others. That works only when the others say everything the held-out one
needs: an experiment with its own quantities (its own `ka`, or its own error model) cannot
be predicted without its own data, and `loo` says so. To hold out experiments, share the
error models by name and estimate nothing in one experiment only. Otherwise hold out units
(the default) or observations, which work with any experiment.
