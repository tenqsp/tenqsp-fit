# Indomethacin: reference fits

R's `datasets::Indometh` (6 subjects, one intravenous dose, 11 concentrations each), the
example of Pinheiro and Bates (2000), *Mixed-Effects Models in S and S-PLUS*, section 6.2.
`reference.csv` holds, per model, the estimates and −2LL of:

- R's `nlme` by maximum likelihood: one exponential (A and lrc normal between subjects), and
  the biexponential `SSbiexp` with A1, lrc1 and A2 normal between subjects, and with A1 and
  A2 only;
- the biexponential with A1 and A2 varying, by the **exact** likelihood: the model is linear
  in A1 and A2, so each subject's measurements are multivariate normal; the −2LL is written
  out and maximized by `optim` from three starts. Also the exact −2LL at `nlme`'s estimates.

Made by

    Rscript validation/indometh/reference.R

(R 4.5.2, nlme 3.1.168), which also writes `docs/examples/indometh.csv`. Tutorial 7 checks its
fits against these.
