# Occasions: reference results

`iov.csv` is simulated by `simulate.py`: one compartment with first-order absorption, 40
subjects, two occasions 48 h apart (100 mg at 0 h and at 48 h, seven samples after each, and
a trough at 48 h recorded before the second dose, with the first occasion). CL varies between
subjects (sdlog 0.3) and between occasions (sdlog 0.25); proportional error 10 %.

`reference_nonmem.csv`: NONMEM 7.6.0, FOCE with interaction, `iov.ctl` (the occasion effects
`ETA(4)` and `ETA(5)` with `$OMEGA BLOCK(1) SAME`). Variances as NONMEM reports them (OMEGA,
SIGMA: `Cp.var` is the square of the proportional SD); standard errors from the R matrix
(`$COVARIANCE MATRIX=R`), as tenqsp-fit's default; `se_sandwich` from NONMEM's default
covariance step (`$COVARIANCE`, the sandwich \(R^{-1} S R^{-1}\)), as tenqsp-fit's
`options se=sandwich`. OFV −1178.952; −2LL with the constant (+ 600 log 2π) −76.226.

The same fit in tenqsp-fit:

```
fit pk1
unit ID
occasion OCC
doses into depot
observe Cp = DV
estimate ka ~ lognormal(median=1, sdlog=0.3)
estimate CL ~ lognormal(median=2, sdlog=0.3, sdlog_occasion=0.2)
estimate V ~ lognormal(median=20, sdlog=0.3)
error Cp ~ proportional(0.1)
method laplace
```

gives −2LL −76.236 and the same estimates and standard errors to three digits
(`tests/test_occasions.py`).
