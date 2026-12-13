# NPDE: reference results

- `reference_npde.csv`, `reference_tests.csv`: the R package `npde` 3.5 (Comets, Brendel
  and Mentré) on the data and simulations of `simulate.py`, with its defaults for
  uncensored data (Cholesky decorrelation, `ties = TRUE`): pd, npde and the mean of the
  simulations per measurement; the p-values of `gof.test` (mean, variance, normality,
  global). Made by

      python validation/npde/simulate.py && Rscript validation/npde/reference.R

  (`obs.csv` and `sim.csv` are written by `simulate.py`, not kept.)
