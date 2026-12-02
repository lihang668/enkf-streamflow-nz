# ---------------------------------------------------------------------------
# Read CAMELS-NZ daily data straight from the downloaded zip files.
# R mirror of src/enkfnz/data.py; see that file for the data quirks.
#
#   source("r/camels_nz.R")
#   df <- camels_load_daily(21437)    # data.frame: date, P, E, Q_cms, Q (mm/day)
# ---------------------------------------------------------------------------

camels_root <- function() {
  root <- Sys.getenv("CAMELS_NZ_ROOT", unset = "data/CAMELS_NZ")
  normalizePath(root, winslash = "/", mustWork = TRUE)
}

# Read one CSV member of a zip without unzipping. unz() opens a connection to
# a single file inside the archive; read.csv closes it when done.
.read_member <- function(zip_name, member) {
  zf <- file.path(camels_root(), zip_name)
  df <- read.csv(unz(zf, member), stringsAsFactors = FALSE)
  if (nrow(df) == 0) stop("no data in ", member)
  d <- as.Date(df[[1]], format = "%Y-%m-%d")
  if (all(is.na(d))) d <- as.Date(df[[1]], format = "%d/%m/%Y")  # station 57521
  out <- data.frame(date = d, value = suppressWarnings(as.numeric(df[[2]])))
  out <- out[!is.na(out$date), ]
  out[!duplicated(out$date), ]
}

camels_attributes <- function() {
  zf <- file.path(camels_root(), "CAMELS_NZ_Catchment_Atrributes.zip")
  a <- read.csv(unz(zf, "1.CAMELS_NZ_Catchment_information.csv"),
                stringsAsFactors = FALSE, check.names = FALSE)
  # The CSVs start with a UTF-8 byte-order mark, which ends up glued to the
  # first column name. fileEncoding = "UTF-8-BOM" does not work on unz()
  # connections, so we simply rename the first column (it is Station_ID).
  names(a)[1] <- "Station_ID"
  a
}

camels_load_daily <- function(station_id) {
  sid <- as.integer(station_id)
  q <- .read_member("CAMELS_NZ_daily_Streamflow.zip",
                    sprintf("daily_flow_station_id_%d.csv", sid))
  p <- .read_member("CAMELS_NZ_daily_Precipitation.zip",
                    sprintf("daily_precipitation_station_id_%d.csv", sid))
  e <- .read_member("CAMELS_NZ_daily_PET.zip",
                    sprintf("CAMELS_NZ_daily_PET/daily_PET_station_id_%d.csv", sid))
  cal <- data.frame(date = seq(min(p$date), max(p$date), by = "day"))
  df <- data.frame(date = cal$date,
                   P = p$value[match(cal$date, p$date)],
                   E = e$value[match(cal$date, e$date)],
                   Q_cms = q$value[match(cal$date, q$date)])
  a <- camels_attributes()
  area <- a$uparea[a$Station_ID == sid]
  df$Q <- df$Q_cms * 86.4 / area   # m3/s -> mm/day
  df
}
