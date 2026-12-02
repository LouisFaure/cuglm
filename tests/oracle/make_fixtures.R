# Build the frozen R reference data for the cuglm tests.
#
#   cd tests/oracle && pixi run fixtures      # writes ../data/r/<case>/<name>.npy
#
# Every array is float64 in .npy format, written by write_npy() below, so no R-to-Python
# bridge is needed. Matrices keep the cuglm orientation: observations x features for
# counts, features x coefficients for coefficients. Indices are 0-based. NA becomes NaN.
#
# Parameterisation: alpha is the NB overdispersion, Var = mu + alpha * mu^2.
# MASS uses theta = 1 / alpha; glmGamPoi calls alpha "overdispersion"; edgeR and DESeq2
# call it "dispersion". DESeq2 coefficients are log2 and are saved as such.

suppressPackageStartupMessages({
  library(MASS)
  library(glmGamPoi)
  library(edgeR)
  library(DESeq2)
})

args <- commandArgs(trailingOnly = TRUE)
out_root <- if (length(args) >= 1) args[[1]] else "../data/r"

write_npy <- function(x, path) {
  if (is.logical(x)) x <- as.numeric(x)
  x <- as.array(x)
  storage.mode(x) <- "double"
  d <- dim(x)
  shape <- if (length(d) == 1) sprintf("(%d,)", d) else sprintf("(%s)", paste(d, collapse = ", "))
  header <- sprintf("{'descr': '<f8', 'fortran_order': True, 'shape': %s, }", shape)
  pad <- (64 - ((10 + nchar(header) + 1) %% 64)) %% 64
  header <- paste0(header, strrep(" ", pad), "\n")
  con <- file(path, "wb")
  on.exit(close(con))
  writeBin(as.raw(0x93), con)
  writeChar("NUMPY", con, eos = NULL)
  writeBin(as.raw(c(1, 0)), con)
  writeBin(as.integer(nchar(header)), con, size = 2, endian = "little")
  writeChar(header, con, eos = NULL)
  writeBin(as.vector(x), con, size = 8, endian = "little")
}

save_case <- function(case, arrays) {
  dir <- file.path(out_root, case)
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  for (nm in names(arrays)) write_npy(arrays[[nm]], file.path(dir, paste0(nm, ".npy")))
  message(sprintf("%-22s %d arrays", case, length(arrays)))
}

per_gene <- function(G, f) lapply(seq_len(G), function(g) tryCatch(f(g), error = function(e) NULL))
# One row per gene; a vector when width is 1. Failed fits give NA.
pick <- function(fits, getter, width = 1) {
  out <- vapply(fits, function(fit) if (is.null(fit)) rep(NA_real_, width) else as.numeric(getter(fit)),
                numeric(width))
  if (width == 1) out else t(out)
}

# ----------------------------------------------------------------------------------------
# Shared count data: n samples, G genes, design = intercept + group + x + batch.
# ----------------------------------------------------------------------------------------
set.seed(20261202)
n <- 120
G <- 60
group <- rep(c(0, 1), length.out = n)
x <- rnorm(n)
batch <- rep(c(0, 0, 1), length.out = n)
X <- cbind(intercept = 1, group = group, x = x, batch = batch)
X_reduced <- X[, c("intercept", "x", "batch")]
p <- ncol(X)

sf <- exp(rnorm(n, sd = 0.3))
sf <- sf / exp(mean(log(sf)))
log_sf <- log(sf)

log_mean <- log(exp(runif(G, log(0.5), log(200))))
beta_true <- cbind(log_mean, rnorm(G, sd = 0.5), rnorm(G, sd = 0.3), rnorm(G, sd = 0.3))
alpha_true <- exp(runif(G, log(0.01), log(1)))
mu_true <- exp(X %*% t(beta_true) + log_sf)               # n x G
Y <- matrix(rnbinom(n * G, mu = mu_true, size = 1 / rep(alpha_true, each = n)), n, G)

# Edge cases, recorded in `edge`: 0 = all zero, 1 = zero in the whole group-1 arm
# (the group coefficient diverges), 2 = very low counts.
Y[, 1] <- 0
Y[group == 1, 2] <- 0
Y[, 3] <- rnbinom(n, mu = 0.05 * sf, size = 1 / 0.5)
edge <- c(0, 1, 2)

storage.mode(Y) <- "double"
save_case("counts", list(Y = Y, X = X, X_reduced = X_reduced, sf = sf, alpha_true = alpha_true,
                         beta_true = beta_true, edge = edge))

# ----------------------------------------------------------------------------------------
# Gaussian: stats::glm(family = gaussian) with an offset.
# ----------------------------------------------------------------------------------------
Gg <- 40
beta_g <- matrix(rnorm(Gg * p, sd = 2), Gg, p)
sigma_g <- exp(runif(Gg, log(0.2), log(5)))
offset_g <- rnorm(n, sd = 0.5)
Yg <- X %*% t(beta_g) + offset_g + matrix(rnorm(n * Gg), n, Gg) * rep(sigma_g, each = n)
fits <- per_gene(Gg, function(g) glm(Yg[, g] ~ X - 1, family = gaussian(), offset = offset_g))
fits0 <- per_gene(Gg, function(g) glm(Yg[, g] ~ X_reduced - 1, family = gaussian(), offset = offset_g))
save_case("gaussian_glm", list(
  Y = Yg, X = X, X_reduced = X_reduced, offset = offset_g,
  coef = pick(fits, coef, p),
  se = pick(fits, function(f) summary(f)$coefficients[, 2], p),
  deviance = pick(fits, deviance),
  dispersion = pick(fits, function(f) summary(f)$dispersion),
  f_pvalue = vapply(seq_len(Gg), function(g) anova(fits0[[g]], fits[[g]], test = "F")[2, "Pr(>F)"], 0)
))

# ----------------------------------------------------------------------------------------
# Poisson and NB at a fixed alpha: stats::glm, MASS::negative.binomial.
# glm.control(epsilon = 1e-12) so the oracle itself is converged well past cuglm's tolerance.
# ----------------------------------------------------------------------------------------
ctrl <- glm.control(epsilon = 1e-12, maxit = 200)
glm_case <- function(case, family_for) {
  fits <- per_gene(G, function(g) glm(Y[, g] ~ X - 1, family = family_for(g), offset = log_sf, control = ctrl))
  fits0 <- per_gene(G, function(g) glm(Y[, g] ~ X_reduced - 1, family = family_for(g), offset = log_sf,
                                       control = ctrl))
  save_case(case, list(
    coef = pick(fits, coef, p),
    se = pick(fits, function(f) summary(f, dispersion = 1)$coefficients[, 2], p),
    deviance = pick(fits, deviance),
    loglik = pick(fits, function(f) as.numeric(logLik(f))),
    deviance_reduced = pick(fits0, deviance),
    converged = pick(fits, function(f) f$converged)
  ))
}
glm_case("poisson_glm", function(g) poisson())
glm_case("nb_fixed_mass", function(g) negative.binomial(theta = 1 / alpha_true[g]))

# glmGamPoi at a fixed alpha (no dispersion estimation, no shrinkage).
gp <- glm_gp(t(Y), design = X, size_factors = FALSE, offset = log_sf,
             overdispersion = alpha_true, overdispersion_shrinkage = FALSE)
save_case("nb_fixed_glmgampoi", list(coef = gp$Beta, deviance = gp$deviances, Mu = t(gp$Mu)))

# edgeR at a fixed alpha. prior.count = 0 gives the unshrunk MLE.
efit <- glmFit(t(Y), design = X, dispersion = alpha_true, offset = log_sf, prior.count = 0)
elrt <- glmLRT(efit, coef = 2)
save_case("nb_fixed_edger", list(coef = efit$coefficients, deviance = efit$deviance,
                                 lrt_stat = elrt$table$LR, lrt_pvalue = elrt$table$PValue))

# DESeq2 at a fixed alpha. minmu is lowered from 0.5 so no mean is clamped; coefficients
# and SEs are log2. DESeq2's "deviance" column is -2 * log-likelihood.
dds <- DESeqDataSetFromMatrix(t(Y), colData = data.frame(row.names = seq_len(n)), design = ~1)
sizeFactors(dds) <- sf
dispersions(dds) <- alpha_true
dds <- nbinomWaldTest(dds, modelMatrix = X, betaTol = 1e-10, maxit = 1000, minmu = 1e-8, quiet = TRUE)
mc <- mcols(dds)
save_case("nb_fixed_deseq2", list(
  coef_log2 = as.matrix(mc[, colnames(X)]),
  se_log2 = as.matrix(mc[, paste0("SE_", colnames(X))]),
  minus2loglik = mc$deviance,
  converged = mc$betaConv
))

# ----------------------------------------------------------------------------------------
# Targets for dispersion estimation.
# ----------------------------------------------------------------------------------------
nbfits <- per_gene(G, function(g) glm.nb(Y[, g] ~ X - 1 + offset(log_sf), control = glm.control(maxit = 200)))
save_case("nb_mle_mass", list(
  alpha = 1 / pick(nbfits, function(f) f$theta),
  coef = pick(nbfits, coef, p),
  se = pick(nbfits, function(f) summary(f)$coefficients[, 2], p),
  twologlik = pick(nbfits, function(f) f$twologlik)
))

for (cr in c(TRUE, FALSE)) {
  gp <- glm_gp(t(Y), design = X, size_factors = FALSE, offset = log_sf,
               overdispersion = TRUE, overdispersion_shrinkage = FALSE, do_cox_reid_adjustment = cr)
  save_case(if (cr) "nb_mle_glmgampoi_cr" else "nb_mle_glmgampoi_nocr",
            list(alpha = gp$overdispersions, coef = gp$Beta, deviance = gp$deviances))
}

gp <- glm_gp(t(Y), design = X, size_factors = FALSE, offset = log_sf,
             overdispersion = TRUE, overdispersion_shrinkage = TRUE)
de <- test_de(gp, reduced_design = X_reduced)
save_case("nb_shrunk_glmgampoi", list(
  alpha = gp$overdispersions, alpha_trend = gp$overdispersion_shrinkage_list$dispersion_trend,
  ql_disp = gp$overdispersion_shrinkage_list$ql_disp_shrunken,
  ql_df0 = gp$overdispersion_shrinkage_list$ql_df0,
  coef = gp$Beta, deviance = gp$deviances,
  test_pvalue = de$pval, test_f = de$f_statistic
))

# ----------------------------------------------------------------------------------------
# Binary response (binarized peak counts). Drawn after everything above so the earlier
# cases keep their random numbers. Peaks follow the cloglog model: y = [count > 0] with
# count ~ Poisson(sf * exp(X beta)), so log(sf) is an exact offset for cloglog.
# ----------------------------------------------------------------------------------------
nb_obs <- 300
P <- 80
bgroup <- rep(c(0, 1), length.out = nb_obs)
bx <- rnorm(nb_obs)
bbatch <- rep(c(0, 0, 1), length.out = nb_obs)
Xb <- cbind(intercept = 1, group = bgroup, x = bx, batch = bbatch)
Xb_reduced <- Xb[, c("intercept", "x", "batch")]
bsf <- exp(rnorm(nb_obs, sd = 0.4))
bsf <- bsf / exp(mean(log(bsf)))
log_bsf <- log(bsf)
bbeta <- cbind(log(-log1p(-exp(runif(P, log(0.01), log(0.6))))),  # P(open) from 1% to 60%
               rnorm(P, sd = 0.7), rnorm(P, sd = 0.3), rnorm(P, sd = 0.3))
Yb <- matrix(as.numeric(rpois(nb_obs * P, bsf * exp(Xb %*% t(bbeta))) > 0), nb_obs, P)
# Edge peaks, recorded in `edge`: 0 = all zero, 1 = all one, 2 = zero in the whole group-1
# arm (quasi-separation), 3 = a single one.
Yb[, 1] <- 0
Yb[, 2] <- 1
Yb[bgroup == 1, 3] <- 0
Yb[, 4] <- 0
Yb[7, 4] <- 1
save_case("binary", list(Y = Yb, X = Xb, X_reduced = Xb_reduced, sf = bsf, edge = 0:3))

ctrl <- glm.control(epsilon = 1e-12, maxit = 100)
for (link in c("logit", "cloglog")) {
  off <- if (link == "cloglog") log_bsf else rep(0, nb_obs)
  fam <- binomial(link)
  fits <- per_gene(P, function(g) suppressWarnings(glm(Yb[, g] ~ Xb - 1 + offset(off), family = fam, control = ctrl)))
  red <- per_gene(P, function(g) suppressWarnings(glm(Yb[, g] ~ Xb_reduced - 1 + offset(off), family = fam, control = ctrl)))
  save_case(paste0("binomial_", link), list(
    coef = pick(fits, coef, p),
    se = pick(fits, function(f) summary(f)$coefficients[, 2], p),
    deviance = pick(fits, deviance),
    loglik = pick(fits, function(f) as.numeric(logLik(f))),
    deviance_reduced = pick(red, deviance),
    converged = pick(fits, function(f) f$converged)
  ))
}

writeLines(c(
  R.version.string,
  sprintf("%s %s", c("MASS", "glmGamPoi", "edgeR", "DESeq2"),
          vapply(c("MASS", "glmGamPoi", "edgeR", "DESeq2"), function(p) as.character(packageVersion(p)), ""))
), file.path(out_root, "VERSIONS.txt"))
