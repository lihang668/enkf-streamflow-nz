# ---------------------------------------------------------------------------
# One-time setup for the R part of the project.
#
# Run in RStudio (Ctrl+Shift+Enter runs the whole file) or in a terminal:
#     Rscript r/00_setup.R
#
# airGR         GR family of hydrological models (INRAE); the reference that
#               our Python GR4J is tested against.
# airGRdatassim EnKF and particle filter for GR models (Piazzi et al. 2021);
#               an independent implementation to cross-check our Python EnKF.
#
# Both are on CRAN and come as Windows binaries, so Rtools is not needed.
# ---------------------------------------------------------------------------

pkgs <- c("airGR", "airGRdatassim")
missing <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing) > 0) {
  install.packages(missing, repos = "https://cloud.r-project.org")
}

for (p in pkgs) {
  cat(sprintf("%-14s %s\n", p, as.character(packageVersion(p))))
}
cat(sprintf("%-14s %s.%s\n", "R", R.version$major, R.version$minor))
