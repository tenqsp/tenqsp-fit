# PDE models: the grid audit

A field on an axis is solved on cells. A grid that is too coarse gives slightly wrong
predictions, and the fit absorbs the error into the estimates, as it would a wrong model. Their
intervals do not show it. `result.grid_audit()` checks the grid: it solves the model again on a
grid twice as fine in every continuous axis (`factor=`), at the estimates and at 20 draws from
what the fit knows (`draws=`). It reports:

- **The predictions:** per output, the largest change at a measurement, in residual SDs,
  over the estimates and the draws, and at the estimates alone. Over 0.2 means the grid is too
  coarse for these data.
- **Named predictions** (`predict` lines): the largest relative change, over `tolerance=`
  (1 %).
- **−2LL** at the estimates on both grids: a change over 0.2 is flagged.
- **The gradient** (one set of parameters): its change at the estimates, as the move of the
  estimates it implies (one Newton step with the fit's curvature), in standard errors. 0.2
  or more is flagged.
- With `refit=True`: the estimates refitted on the finer grid, and how far each moved in
  standard errors. One or more is flagged. When the grid is flagged on the other counts but no
  estimate moves by one SE, the report adds that the estimates stand.
- TenQSP's accuracy notes for the grid (`m.diagnostics()`).

The audit runs only when asked: a finer grid can cost minutes per solve.

The finer model is the model written out and read again with more cells. A model built in
Python that cannot be written out needs a builder, `problem.refine(lambda cells: build(cells))`,
taking a dict of cell counts by axis.

A drug diffusing into a 200 µm slab and broken down there, its mean concentration measured six
times (SD 0.01), fitted on 4 cells and on 40:

```text
grid audit: z 4 -> 8 cells; at the estimates and 4 draws
Cm: largest change 4.7 residual SD (draw 4, measurement 1); at the estimates 3.3  <- too coarse
-2LL at the estimates: -49.9121 (working), 2.32838 (refined), change +52.2  <- over 0.2
gradient at the estimates: its change would move an estimate by up to 15 SE (one Newton step)  <- 0.2 or more
refitted De: 6593.8 -> 6168.8 (-2.5 SE)
refitted kr: 0.61245 -> 0.60275 (-0.52 SE)
refitted Cm.additive: 0.0037791 -> 0.0036976 (-0.075 SE)
the working grid is too coarse: Cm: predictions move by up to 4.7 residual SD (draw 4, measurement 1); -2LL changes by +52.2; the gradient's change would move an estimate by 15 SE; De moves by -2.5 SE when refitted

grid audit: z 40 -> 80 cells; at the estimates and 4 draws
Cm: largest change 0.052 residual SD (draw 4, measurement 1); at the estimates 0.036
-2LL at the estimates: -50.1909 (working), -50.1844 (refined), change +0.00655
gradient at the estimates: its change would move an estimate by up to 0.028 SE (one Newton step)
refitted De: 6028.4 -> 6024 (-0.028 SE)
refitted kr: 0.59948 -> 0.59937 (-0.0056 SE)
refitted Cm.additive: 0.0036923 -> 0.0036923 (+2.2e-06 SE)
the working grid is fine for these data
```

On 4 cells the diffusion coefficient is 2.5 SE off, with an interval that does not say so. On
40 the Newton step predicts the refit's move (0.028 SE) exactly. With an SD of 0.002, the same
40 cells move the predictions by 0.26 residual SD and are flagged. How fine a grid must be
depends on how precise the data are.

The infection-age model of the [QSP quickstart](../start/quickstart-qsp.md), 100 cells of age,
`result.grid_audit(refit=True)` (11 minutes):

```text
grid audit: a 100 -> 200 cells; at the estimates and 20 draws
log10(bact): largest change 2 residual SD (draw 7, measurement 10); at the estimates 1.2  <- too coarse
log10(phage): largest change 0.022 residual SD (draw 14, measurement 1); at the estimates 0.0037
-2LL at the estimates: -34.5421 (working), -34.8791 (refined), change -0.337  <- over 0.2
gradient at the estimates: its change would move an estimate by up to 0.052 SE (one Newton step)
refitted g: 0.98104 -> 0.9811 (+0.0018 SE)
refitted k: 4.7291e-08 -> 4.817e-08 (+0.058 SE)
refitted beta: 36.579 -> 36.744 (+0.034 SE)
refitted tau: 0.41603 -> 0.42196 (+0.086 SE)
refitted log10(bact).additive: 0.095005 -> 0.093414 (-0.066 SE)
refitted log10(phage).additive: 0.11567 -> 0.11473 (-0.038 SE)
the working grid is too coarse: log10(bact): predictions move by up to 2 residual SD (draw 7, measurement 10); -2LL changes by -0.337
the refitted estimates move by at most 0.086 SE: the estimates stand; predictions away from them, or the -2LL, need the finer grid
TenQSP: [note] field 'I', axis 'a': fastest transport crosses a cell in 0.02 time units (|v| up to 1, cells 0.02 wide); with sharp the solver follows the front cell by cell, so its steps are at most about this long.
```

The estimates are as good on 100 cells as on 200. One bacteria count, the tenth, is predicted
1.2 residual SD apart on the two grids. Predictions of the counts, and a −2LL compared between
models, want 200 cells.
