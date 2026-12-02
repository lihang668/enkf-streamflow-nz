# Generate reference GR4J output with airGR for tests/test_gr4j.py.
#
# Uses synthetic forcing (generated here with a fixed seed), so no
# third-party data is redistributed. Run once; the CSV files are committed.
#
#   Rscript tests/data/make_airgr_reference.R
#
# Produced with airGR 1.7.9 (built from the CRAN GitHub mirror).

library(airGR)
set.seed(20261106)

nt <- 3 * 365
dates <- seq(as.POSIXct("2000-01-01", tz = "UTC"), by = "day", length.out = nt)

# Intermittent gamma rainfall plus a few large storms; seasonal PET.
wet <- rbinom(nt, 1, 0.45)
P <- wet * rgamma(nt, shape = 0.7, scale = 12)
storms <- sample(seq_len(nt), 6)
P[storms] <- P[storms] + c(80, 120, 150, 60, 200, 95)
E <- pmax(0, 2.5 + 2.0 * sin(2 * pi * (seq_len(nt) - 80) / 365) + rnorm(nt, 0, 0.3))

forcing <- data.frame(date = format(dates, "%Y-%m-%d"), P = P, E = E)
write.csv(forcing, "tests/data/airgr_forcing.csv", row.names = FALSE)

param_sets <- list(
  c(350, 0.0, 90, 1.7),
  c(800, -2.0, 150, 3.3),
  c(150, 1.5, 40, 0.8),
  c(1200, -5.0, 300, 5.6)
)

out <- data.frame(date = forcing$date)
for (i in seq_along(param_sets)) {
  X <- param_sets[[i]]
  InputsModel <- CreateInputsModel(FUN_MOD = RunModel_GR4J, DatesR = dates,
                                   Precip = P, PotEvap = E)
  IniStates <- CreateIniStates(FUN_MOD = RunModel_GR4J, InputsModel = InputsModel,
                               ProdStore = 0.6 * X[1], RoutStore = 0.4 * X[3],
                               UH1 = rep(0, 20), UH2 = rep(0, 40))
  RunOptions <- suppressWarnings(CreateRunOptions(
    FUN_MOD = RunModel_GR4J, InputsModel = InputsModel,
    IndPeriod_Run = seq_len(nt), IndPeriod_WarmUp = 0L,
    IniStates = IniStates))
  res <- RunModel_GR4J(InputsModel = InputsModel, RunOptions = RunOptions, Param = X)
  out[[paste0("Q_", i)]] <- res$Qsim
  out[[paste0("S_", i)]] <- res$Prod
  out[[paste0("R_", i)]] <- res$Rout
}
write.csv(out, "tests/data/airgr_reference.csv", row.names = FALSE)

params_df <- do.call(rbind, param_sets)
colnames(params_df) <- c("x1", "x2", "x3", "x4")
write.csv(params_df, "tests/data/airgr_params.csv", row.names = FALSE)
cat("done, airGR", as.character(packageVersion("airGR")), "\n")
