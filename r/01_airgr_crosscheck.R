# ---------------------------------------------------------------------------
# Cross-check: calibrate GR4J with airGR on the selected catchment and compare
# with the Python calibration (notebooks/02_catchments.py).
#
# Same periods as in Python: warm-up 1994, calibration 1995-2009,
# validation 2010-2023, objective KGE (Gupta et al. 2009).
#
# Two different optimisers (airGR's Calibration_Michel: a grid screening plus
# steepest descent in transformed parameter space; Python: differential
# evolution) should land on similar parameters and scores. If they do not,
# the objective surface is flat or multi-modal, which is worth knowing
# before doing data assimilation with fixed parameters.
#
# Run from the repository root:  Rscript r/01_airgr_crosscheck.R
# ---------------------------------------------------------------------------

suppressPackageStartupMessages(library(airGR))
source("r/camels_nz.R")

STATION <- 21437  # Hangaroa at Doneraille Park

df <- camels_load_daily(STATION)
df <- df[df$date >= as.Date("1994-01-01") & df$date <= as.Date("2023-12-31"), ]
dates <- as.POSIXct(df$date, tz = "UTC")   # airGR wants POSIXct/POSIXlt dates

# 1. Inputs: precipitation and PET in mm/day.
InputsModel <- CreateInputsModel(FUN_MOD = RunModel_GR4J, DatesR = dates,
                                 Precip = df$P, PotEvap = df$E)

idx <- function(from, to) which(df$date >= as.Date(from) & df$date <= as.Date(to))
i_warm <- idx("1994-01-01", "1994-12-31")
i_cal  <- idx("1995-01-01", "2009-12-31")
i_val  <- idx("2010-01-01", "2023-12-31")

# 2. Run options for the calibration period, with a one-year warm-up.
RunOptions <- CreateRunOptions(FUN_MOD = RunModel_GR4J, InputsModel = InputsModel,
                               IndPeriod_WarmUp = i_warm, IndPeriod_Run = i_cal)

# 3. Criterion: KGE on observed flow (NA days are ignored by airGR).
InputsCrit <- CreateInputsCrit(FUN_CRIT = ErrorCrit_KGE, InputsModel = InputsModel,
                               RunOptions = RunOptions, Obs = df$Q[i_cal])

# 4. Calibrate.
CalibOptions <- CreateCalibOptions(FUN_MOD = RunModel_GR4J, FUN_CALIB = Calibration_Michel)
OutCal <- Calibration_Michel(InputsModel = InputsModel, RunOptions = RunOptions,
                             InputsCrit = InputsCrit, CalibOptions = CalibOptions,
                             FUN_MOD = RunModel_GR4J, verbose = FALSE)
Param <- OutCal$ParamFinalR
names(Param) <- c("X1", "X2", "X3", "X4")

# 5. Validation run (warm-up = everything before 2010).
RunVal <- CreateRunOptions(FUN_MOD = RunModel_GR4J, InputsModel = InputsModel,
                           IndPeriod_WarmUp = c(i_warm, i_cal), IndPeriod_Run = i_val)
OutVal <- RunModel_GR4J(InputsModel = InputsModel, RunOptions = RunVal, Param = Param)
CritVal <- ErrorCrit_KGE(CreateInputsCrit(FUN_CRIT = ErrorCrit_KGE, InputsModel = InputsModel,
                                          RunOptions = RunVal, Obs = df$Q[i_val]),
                         OutputsModel = OutVal, verbose = FALSE)

cat(sprintf("\nairGR   X1=%.1f X2=%.3f X3=%.1f X4=%.3f  KGE cal %.3f  val %.3f\n",
            Param[1], Param[2], Param[3], Param[4], OutCal$CritFinal, CritVal$CritValue))

py <- "results/tables/02_calibration_check.csv"
if (file.exists(py)) {
  p <- read.csv(py)
  p <- p[p$sid == STATION, ]
  cat(sprintf("Python  X1=%.1f X2=%.3f X3=%.1f X4=%.3f  KGE cal %.3f  val %.3f\n",
              p$x1, p$x2, p$x3, p$x4, p$kge_cal, p$kge_val))
}

dir.create("results/tables", showWarnings = FALSE, recursive = TRUE)
write.csv(data.frame(station = STATION, t(Param), kge_cal = OutCal$CritFinal,
                     kge_val = CritVal$CritValue),
          sprintf("results/tables/r_airgr_calibration_%d.csv", STATION), row.names = FALSE)
