# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
#
# Reference fits: indomethacin (R's datasets::Indometh, 6 subjects, one intravenous dose;
# Kwan, Breault, Umbenhauer, McMahon and Duggan 1976), as in Pinheiro and Bates (2000),
# Mixed-Effects Models in S and S-PLUS, section 6.2. Writes the data and the reference
# results as CSV next to this file:
#
#   Rscript validation/indometh/reference.R
#
# 1. nlme, maximum likelihood: one exponential, conc = A exp(-exp(lrc) t), A and lrc normal
#    between subjects; the biexponential (SSbiexp) with A1, lrc1 and A2 normal between
#    subjects, and with A1 and A2 only.
# 2. The biexponential with A1 and A2 normal between subjects is linear in A1 and A2, so each
#    subject's measurements are exactly multivariate normal: its -2LL is written out and
#    maximized by optim, from three starts. nlme's estimates are evaluated on it too.

suppressPackageStartupMessages(library(nlme))
here <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))))

data <- as.data.frame(Indometh)
data$Subject <- as.integer(as.character(data$Subject))
data <- data[order(data$Subject, data$time), c("Subject", "time", "conc")]
write.csv(data, file.path(here, "..", "..", "docs", "examples", "indometh.csv"), row.names = FALSE)

out <- list()
add <- function(model, fit, extra = c()) {
  vc <- VarCorr(fit)
  sd <- setNames(as.numeric(vc[rownames(vc) != "Residual", "StdDev"]), rownames(vc)[rownames(vc) != "Residual"])
  est <- c(fixef(fit), setNames(sd, paste0(names(sd), ".sd")), conc.additive = fit$sigma, extra)
  out[[model]] <<- data.frame(model = model, quantity = names(est), estimate = unname(est),
                              m2ll = -2 * as.numeric(logLik(fit)))
}
mono <- nlme(conc ~ A * exp(-exp(lrc) * time), data = Indometh, fixed = A + lrc ~ 1,
             random = pdDiag(A + lrc ~ 1), method = "ML", start = c(A = 2, lrc = 0))
add("one exponential, nlme", mono)
bi3 <- nlme(conc ~ SSbiexp(time, A1, lrc1, A2, lrc2), data = Indometh,
            fixed = A1 + lrc1 + A2 + lrc2 ~ 1, random = pdDiag(A1 + lrc1 + A2 ~ 1),
            method = "ML", start = c(A1 = 2.8, lrc1 = 0.8, A2 = 0.6, lrc2 = -1.3))
add("biexponential, A1 lrc1 A2 vary, nlme", bi3)
bi2 <- nlme(conc ~ SSbiexp(time, A1, lrc1, A2, lrc2), data = Indometh,
            fixed = A1 + lrc1 + A2 + lrc2 ~ 1, random = pdDiag(A1 + A2 ~ 1),
            method = "ML", start = c(A1 = 2.8, lrc1 = 0.8, A2 = 0.6, lrc2 = -1.3))
add("biexponential, A1 A2 vary, nlme", bi2)

ids <- unique(data$Subject)
m2ll <- function(p) {  # A1, lrc1, A2, lrc2, log sd(A1), log sd(A2), log sigma
  tot <- 0
  for (i in ids) {
    t <- data$time[data$Subject == i]; y <- data$conc[data$Subject == i]
    e1 <- exp(-exp(p[2]) * t); e2 <- exp(-exp(p[4]) * t)
    V <- exp(p[5])^2 * outer(e1, e1) + exp(p[6])^2 * outer(e2, e2) + diag(exp(p[7])^2, length(t))
    L <- chol(V); r <- backsolve(L, y - p[1] * e1 - p[3] * e2, transpose = TRUE)
    tot <- tot + length(t) * log(2 * pi) + 2 * sum(log(diag(L))) + sum(r^2)
  }
  tot
}
best <- NULL
for (st in list(c(2.8, 0.8, 0.6, -1.3, log(0.5), log(0.2), log(0.08)),
                c(2.78, 0.94, 0.66, -1.02, log(0.54), log(0.19), log(0.083)),
                c(2.7, 1.1, 0.8, -0.8, log(0.6), log(0.2), log(0.08)))) {
  o <- optim(st, m2ll, method = "BFGS", control = list(reltol = 1e-14, maxit = 5000))
  o <- optim(o$par, m2ll, method = "Nelder-Mead", control = list(reltol = 1e-14, maxit = 20000))
  if (is.null(best) || o$value < best$value) best <- o
}
p <- best$par
est <- c(A1 = p[1], lrc1 = p[2], A2 = p[3], lrc2 = p[4], A1.sd = exp(p[5]), A2.sd = exp(p[6]),
         conc.additive = exp(p[7]))
out[["biexponential, A1 A2 vary, exact"]] <- data.frame(
  model = "biexponential, A1 A2 vary, exact", quantity = names(est), estimate = unname(est),
  m2ll = best$value)
f <- fixef(bi2); vc <- VarCorr(bi2); s <- setNames(as.numeric(vc[, "StdDev"]), rownames(vc))
at_nlme <- m2ll(c(f[["A1"]], f[["lrc1"]], f[["A2"]], f[["lrc2"]], log(s[["A1"]]), log(s[["A2"]]),
                  log(bi2$sigma)))
out[["nlme's estimates, exact"]] <- data.frame(model = "nlme's estimates, exact",
                                               quantity = "m2ll", estimate = at_nlme, m2ll = at_nlme)
res <- do.call(rbind, out)
write.csv(res, file.path(here, "reference.csv"), row.names = FALSE)
print(res, row.names = FALSE)
