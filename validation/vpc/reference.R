# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
#
# VPC reference: the R package vpc (Keizer) on the measurements and simulations written by
# make.py, binned at the distinct times, stratified by dose group, percentiles 5, 50, 95 and
# 95 % intervals. Writes next to this file:
#   reference_conc.csv        censored below 0.5, not corrected
#   reference_pc_conc.csv     prediction-corrected, censored below 0.5 (multiplicative)
#   reference_blq_conc.csv    fraction below 0.5 (vpc_cens)
#   reference_pc_lnconc.csv   prediction-corrected on the log scale (additive)
#
#   python validation/vpc/make.py && Rscript validation/vpc/reference.R

suppressPackageStartupMessages(library(vpc))
here <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))))
times <- c(0.5, 1, 2, 4, 6, 8, 12, 24)
seps <- c(0, (head(times, -1) + tail(times, -1)) / 2, 30)
cols <- list(dv = "DV", idv = "TIME", id = "ID", pred = "PRED")
scols <- list(dv = "DV", idv = "TIME", id = "ID", pred = "PRED", sim = "SIM")
tidy <- function(db) {
  v <- as.data.frame(db$vpc_dat); o <- as.data.frame(db$aggr_obs)
  m <- merge(o[, c("strat", "bin", grep("^obs", names(o), value = TRUE))],
             v[, c("strat", "bin", grep("^q", names(v), value = TRUE))], by = c("strat", "bin"))
  m$GROUP <- as.numeric(sub("GROUP=", "", as.character(m$strat)))
  m$strat <- NULL
  m[order(m$GROUP, m$bin), ]
}
for (w in c("conc", "lnconc")) {
  obs <- read.csv(file.path(here, paste0("obs_", w, ".csv")))
  sim <- read.csv(file.path(here, paste0("sim_", w, ".csv")))
  args <- list(sim = sim, obs = obs, bins = seps, obs_cols = cols, sim_cols = scols,
               stratify = "GROUP", pred_corr = TRUE, pi = c(0.05, 0.95), ci = c(0.025, 0.975),
               vpcdb = TRUE, verbose = FALSE)
  if (w == "conc") args$lloq <- 0.5 else args$pred_corr_method <- "additive"
  db <- suppressWarnings(do.call(vpc, args))
  write.csv(tidy(db), file.path(here, paste0("reference_pc_", w, ".csv")), row.names = FALSE)
}
obs <- read.csv(file.path(here, "obs_conc.csv")); sim <- read.csv(file.path(here, "sim_conc.csv"))
db <- vpc(sim = sim, obs = obs, bins = seps, obs_cols = cols, sim_cols = scols, stratify = "GROUP",
          lloq = 0.5, pi = c(0.05, 0.95), ci = c(0.025, 0.975), vpcdb = TRUE, verbose = FALSE)
write.csv(tidy(db), file.path(here, "reference_conc.csv"), row.names = FALSE)
db <- vpc_cens(sim = sim, obs = obs, bins = seps, obs_cols = cols, sim_cols = scols,
               stratify = "GROUP", lloq = 0.5, ci = c(0.025, 0.975), vpcdb = TRUE)
write.csv(tidy(db), file.path(here, "reference_blq_conc.csv"), row.names = FALSE)
cat("vpc", as.character(packageVersion("vpc")), "\n")
