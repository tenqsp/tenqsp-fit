# Warfarin: reference results

Monolix's fits of the warfarin concentrations (`dvid` 1), as distributed with the R package
`monolix2rx` (`cov/w1` and `cov/w3`, projects `warfarin_covariate1_project.mlxtran` and
`warfarin_covariate3_project.mlxtran`), with the data in `docs/examples/warfarin.csv`:

- `reference_monolix_base.csv`: one compartment, first-order absorption with a lag time;
  Tlag, ka, V and Cl lognormal between subjects; error `combined1` (sd = a + b f).
  −2LL 657.358 (importance sampling).
- `reference_monolix_sex_on_V_CL.csv`: the same with sex on V and on Cl
  (`beta_*_tSex_F`, log scale, males the reference). −2LL 641.683 (importance sampling).

Estimates by SAEM; standard errors by stochastic approximation (`se_sa`); −2LL standard
error 0.131 (base). With the same error model and method (`combined1`, `method saem`),
tenqsp-fit's −2LL can be compared with Monolix's (tutorial 5, section 3); with its
defaults (`combined`, sd = sqrt(a² + (b f)²); FOCE-I) only the estimates can, within their
standard errors.
