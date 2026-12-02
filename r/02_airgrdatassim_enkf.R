# ---------------------------------------------------------------------------
# Independent reference: EnKF and particle filter with airGRdatassim on the
# selected catchment, around Cyclone Gabrielle (July 2022 - June 2023).
#
# What it does
#   1. reads parameters from r/01_airgr_crosscheck.R;
#   2. builds a perturbed forcing ensemble (CreateInputsPert: multiplicative
#      factors uniform on [0.35, 1.65] for rainfall and PET);
#   3. runs open loop ("none"), EnKF (updating Prod and Rout) and PF, each in
#      its own tryCatch so one failure does not stop the others;
#   4. writes ensemble mean and 5-95% range per day to results/tables and
#      prints the KGE of the ensemble mean for each method that ran.
#
# Known issue (2026-11-09, airGRdatassim 0.1.4 with airGR 1.7.9)
#   With DaMethod = "PF" and StatePert = "Rout", the run stopped with
#     "missing value where TRUE/FALSE needed" (inside airGR::CreateIniStates).
#   Reading the package source: DA_PF adds Gaussian noise (sd 1.2 to 3 mm) to
#   the routing store of resampled particles and caps it at X3, but sets no
#   lower bound. Hangaroa has a small routing store (X3 ~ 33 mm), so in dry
#   spells a perturbed store can go negative; GR4J then computes
#   (R/X3)^3.5 of a negative number, which is NaN, and airGR's state check
#   fails. A negative initial routing store reproduces the same message in
#   plain airGR. DA_EnKF does floor Rout at 1e-3, so the EnKF is not affected.
#   Workaround here: PF without state perturbation (StatePert = NULL).
#   Set REPRODUCE_PF_BUG <- TRUE to run the original configuration.
#
# Run from the repository root (or open enkf-streamflow-nz.Rproj):
#   Rscript r/02_airgrdatassim_enkf.R
# ---------------------------------------------------------------------------

suppressPackageStartupMessages({
  library(airGR)
  library(airGRdatassim)
})
source("r/camels_nz.R")

STATION <- 21437
NB_MBR <- 100L
SEED <- 2023L
REPRODUCE_PF_BUG <- FALSE

df <- camels_load_daily(STATION)
df <- df[df$date >= as.Date("1994-01-01") & df$date <= as.Date("2023-12-31"), ]
dates <- as.POSIXct(df$date, tz = "UTC")

par_file <- sprintf("results/tables/r_airgr_calibration_%d.csv", STATION)
if (!file.exists(par_file)) stop("run r/01_airgr_crosscheck.R first")
pp <- read.csv(par_file)
Param <- c(X1 = pp$X1, X2 = pp$X2, X3 = pp$X3, X4 = pp$X4)

InputsModel <- CreateInputsModel(FUN_MOD = RunModel_GR4J, DatesR = dates,
                                 Precip = df$P, PotEvap = df$E)
InputsPert <- CreateInputsPert(FUN_MOD = RunModel_GR4J, DatesR = dates,
                               Precip = df$P, PotEvap = df$E, NbMbr = NB_MBR,
                               Seed = SEED)

IndRun <- which(df$date >= as.Date("2022-07-01") & df$date <= as.Date("2023-06-30"))

run <- function(method, ...) {
  RunModel_DA(InputsModel = InputsModel, InputsPert = InputsPert,
              Qobs = df$Q, IndRun = IndRun,
              FUN_MOD = RunModel_GR4J, Param = Param,
              DaMethod = method, NbMbr = NB_MBR, Seed = SEED, ...)
}

# Run one method; on error, report it and return NULL instead of stopping.
safe_run <- function(label, method, ...) {
  t0 <- Sys.time()
  out <- tryCatch(run(method, ...), error = function(e) {
    cat(sprintf("%-10s FAILED: %s\n", label, conditionMessage(e)))
    NULL
  })
  if (!is.null(out)) {
    cat(sprintf("%-10s ok (%.1f s)\n", label, as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  }
  out
}

pf_pert <- if (REPRODUCE_PF_BUG) "Rout" else NULL
res <- list(
  open_loop = safe_run("open_loop", "none"),
  enkf      = safe_run("enkf", "EnKF", StateEnKF = c("Prod", "Rout"), StatePert = c("Prod", "Rout")),
  pf        = safe_run("pf", "PF", StatePert = pf_pert)
)
res <- res[!vapply(res, is.null, logical(1))]   # keep the methods that ran

kge <- function(sim, obs) {
  ok <- is.finite(sim) & is.finite(obs)
  s <- sim[ok]; o <- obs[ok]
  1 - sqrt((cor(s, o) - 1)^2 + (sd(s) / sd(o) - 1)^2 + (mean(s) / mean(o) - 1)^2)
}

cat("\n")
out <- data.frame(date = df$date[IndRun], Q_obs = df$Q[IndRun])
for (m in names(res)) {
  ens <- res[[m]]$QsimEns           # days x members
  out[[paste0(m, "_mean")]] <- rowMeans(ens)
  out[[paste0(m, "_q05")]] <- apply(ens, 1, quantile, 0.05)
  out[[paste0(m, "_q95")]] <- apply(ens, 1, quantile, 0.95)
  cat(sprintf("%-10s KGE of ensemble mean: %.3f\n", m, kge(rowMeans(ens), out$Q_obs)))
}
dir.create("results/tables", showWarnings = FALSE, recursive = TRUE)
write.csv(out, sprintf("results/tables/r_airgrdatassim_%d.csv", STATION), row.names = FALSE)

# Quick look at the Gabrielle window.
w <- out$date >= as.Date("2023-02-05") & out$date <= as.Date("2023-02-25")
dir.create("results/figures", showWarnings = FALSE, recursive = TRUE)
png(sprintf("results/figures/r_airgrdatassim_gabrielle_%d.png", STATION),
    width = 1600, height = 900, res = 200)
plot(out$date[w], out$Q_obs[w], type = "b", pch = 16, ylim = c(0, max(out$Q_obs[w], na.rm = TRUE)),
     xlab = "", ylab = "Q [mm/day]", main = "airGRdatassim around Cyclone Gabrielle")
cols <- c(open_loop = "grey40", enkf = "darkorange", pf = "steelblue")
for (m in names(res)) lines(out$date[w], out[[paste0(m, "_mean")]][w], col = cols[m], lwd = 2)
legend("topright", c("observed", names(res)), col = c("black", cols[names(res)]),
       lwd = c(NA, rep(2, length(res))), pch = c(16, rep(NA, length(res))), bty = "n")
invisible(dev.off())
cat("\nwrote results/tables and results/figures\n")
