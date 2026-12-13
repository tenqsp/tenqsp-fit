# VPC: reference results

- `reference_conc.csv`, `reference_pc_conc.csv`, `reference_blq_conc.csv`,
  `reference_pc_lnconc.csv`: the R package `vpc` 1.3.11 (Keizer) on the measurements and
  simulated studies of `make.py`, the same draws `result.vpc(n=100, seed=7)` makes. The data
  are binned at the distinct times and stratified by dose group. The tables have the
  percentiles 5, 50 and 95 of the data and of the simulations, with 95 % intervals:
  - `reference_conc.csv`: concentrations censored below 0.5 (M3), not corrected;
  - `reference_pc_conc.csv`: the same, prediction-corrected (multiplicative);
  - `reference_blq_conc.csv`: the fraction below 0.5 (`vpc_cens`);
  - `reference_pc_lnconc.csv`: log-concentrations, prediction-corrected (additive).

  An NA is a percentile below the limit, which is not drawn. Made by

      python validation/vpc/make.py && Rscript validation/vpc/reference.R

  (`obs_*.csv` and `sim_*.csv` are written by `make.py`, not kept.)
