# Parent and metabolite: reference results

Monolix's fit of its parent–metabolite demo, as distributed with the R package
`monolix2rx` (`theo/pm`, project `parent_metabolite_project.mlxtran`, Monolix 2023R1), with
the data in `docs/examples/parent_metabolite.csv`:

- `reference_monolix.csv`: a two-compartment parent (ka, V, k, k12, k21) with a
  one-compartment metabolite in the same volume (km), the parent turned into the
  metabolite at rate Kpm; all seven lognormal between subjects; errors `combined1`
  (sd = a + b f) on both; parent values below 0.1 censored between 0 and 0.1 (the data's
  `LIMIT`). −2LL 8406.011668 by importance sampling, with standard error 0.368383.

Estimates by SAEM (329 + 118 iterations, autostop; 120 s); standard errors by stochastic
approximation (`se_sa`).

## Likelihood profiles (tenqsp-fit)

`method laplace` on the same problem (FOCE-I −2LL 8404.09; the exact −2LL at SAEM's
estimates is within 0.3 of FOCE-I's), then `result.profile(name, scan=False)` for the
three quantities on the ridge (absorption about as fast as the parent's elimination);
95 % intervals, cut-off 3.84:

| quantity | estimate | 95 % profile interval | minutes |
|---|---|---|---|
| ka.median | 0.1947 | 0.1744 to 0.2653 | 8.5 |
| V.median | 11.72 | 10.38 to 15.95 | 7.8 |
| k.median | 0.1031 | not reached below, to 0.1284 | 7.2 |

Monolix's standard errors (0.0060, 0.380, 0.0063) give intervals about a quarter as wide;
SAEM's in tenqsp-fit (Louis' formula: 0.0119, 0.775, 0.0151) about half.
