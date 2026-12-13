# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
#
# NPDE reference: the R package npde (Comets et al.) on the data and simulations written by
# simulate.py, with its defaults for uncensored data (Cholesky decorrelation, ties = TRUE).
# Writes reference_npde.csv (pd, npde, ypred per measurement) and reference_tests.csv (the
# four p-values of gof.test) next to this file:
#
#   python validation/npde/simulate.py && Rscript validation/npde/reference.R

suppressPackageStartupMessages(library(npde))
here <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))))
obs <- read.csv(file.path(here, "obs.csv"))
sim <- read.csv(file.path(here, "sim.csv"))
x <- autonpde(obs, sim, iid = 1, ix = 2, iy = 3, boolsave = FALSE, verbose = FALSE,
              ties = TRUE, decorr.method = "cholesky", cens.method = "omit")
r <- x@results@res
write.csv(data.frame(pd = r$pd, npde = r$npde, ypred = r$ypred),
          file.path(here, "reference_npde.csv"), row.names = FALSE)
g <- gof.test(r$npde, verbose = FALSE)
write.csv(data.frame(test = c("mean", "variance", "normality", "global"), p = unname(g$p.value)),
          file.path(here, "reference_tests.csv"), row.names = FALSE)
cat("npde", as.character(packageVersion("npde")), "\n")
