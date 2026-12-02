# PEST++ IES parameter ensembles for GR4J, station 21437 (variant b)

Produced with PEST++ IES (driven through pyEMU) in a separate calibration workflow that is not part of this repository; GR4J was run through `enkfnz.gr4j.run_gr4j`.

## Files
- `21437_prior_par.csv`, `21437_posterior_par.csv`: one row per realisation, columns `real, X1, X2, X3, X4` in natural units (mm, mm/day, mm, day).

## Set-up
- Data: daily flow 1995-01-01 to 2009-12-31, days with observed flow only (n = 5450). Model run continuously from 1994-01-01 (1994 = warm-up), default initial state. Validation period 2010-2023 not used.
- Prior: Gaussian, X1, X3, X4 in log10 space, X2 in natural space. Ranges X1 100-1200 mm, X2 -5 to 3 mm/day, X3 20-300 mm, X4 1.1-2.9 day treated as central 80 % intervals (literature default GR4J ranges, commonly attributed to Perrin et al. 2003). Not centred on the deterministic calibration. Hard bounds X1 1-1e4, X2 -20 to 20, X3 1-5000, X4 0.5-10.
- Observations: square root of flow.
- Noise sd 2.304 (all observations equal): residual sd of the deterministic calibration 0.401, inflated by sqrt(tau) = 5.74 with tau = 33.0 days the integrated autocorrelation time of the residuals (effective sample size 165).
- IES: 100 realisations, 4 iterations, lambda multipliers 0.1/1/10, no bad-phi cut. Realisations dropped: 0 (posterior has 100).

## Results
| | prior median | posterior median | posterior 5-95 % | posterior CV | KGE calibration |
|---|---|---|---|---|---|
| X1 | 412 | 245 | 192 - 289 | 0.129 | 73 |
| X2 | -1.41 | 1.05 | 0.751 - 1.42 | 0.215 | 1.13 |
| X3 | 83 | 27.5 | 18.9 - 42.5 | 0.260 | 34.1 |
| X4 | 1.94 | 1.36 | 1.24 - 1.58 | 0.076 | 1.23 |

- **X4: posterior median 1.359 day, CV 0.076** -> X4 varies between members, so the EnKF needs a unit hydrograph per member (X4 would have been fixed if its CV were below about 5 %).
- Mean phi by iteration: {0: 490.4, 1: 304.9, 2: 161.3, 3: 135.4, 4: 129.6} (about 165 expected for a good fit).
- KGE of the posterior-median run: calibration 0.714, validation 0.528 (deterministic KGE calibration: 0.868 / 0.711).
- 90 % band coverage, parameter-only: calibration 0.34, validation 0.33; with daily error: 0.95 / 0.91.

## Caveats
- The error model (sd, tau) is estimated from the deterministic calibration on the same 1995-2009 data, a common shortcut.
- Noise draws are independent from day to day; the autocorrelation enters only through the inflated sd (effective sample size), not through a full covariance.
- Residual sd still grows with flow on the square-root scale (about four-fold from the lowest to the highest flow quartile); one sd is used for all days.
- The square-root least-squares objective is not the KGE used in the deterministic calibration, so the posterior need not be centred on the KGE parameters.
- Four parameters do not need an ensemble method; the point is to practise the method and the interface with the EnKF.

## Sensitivity check: variant e (AR(1) prewhitening), 2026-11-21
Not exported; the CSVs above are variant b. Variant e: square root, then AR(1) prewhitening with rho = 0.63; noise sd 0.851 (residual sd 0.311 after prewhitening, inflated by sqrt(7.5)). 95 of 100 realisations kept: 5 runs were stopped by the PEST++ run manager as overdue during a short stall of all workers (not model failures; their prior values were unremarkable).

| | b: median (5-95 %) | b: CV | e: median (5-95 %) | e: CV |
|---|---|---|---|---|
| X1 | 245 (192-289) | 0.129 | 243 (198-278) | 0.100 |
| X2 | 1.05 (0.75-1.42) | 0.215 | 1.17 (0.91-1.43) | 0.138 |
| X3 | 27.5 (18.9-42.5) | 0.260 | 29.9 (25.0-35.3) | 0.117 |
| X4 | 1.36 (1.24-1.58) | 0.076 | 1.29 (1.25-1.34) | 0.021 |

- The posterior centre hardly depends on the error model; the width does (CV ratio b/e from 1.3 for X1 to 3.6 for X4).
- Part of the narrowing is the larger effective sample size in e (about 730 vs 165, i.e. about 2.1 times narrower if the information were the same). X4 narrows more than that: prewhitening weights day-to-day changes, which carry the timing information X4 controls. X1, which mainly controls the slow water balance, narrows least.
- KGE of the posterior-median run is about the same (0.719 / 0.532); parameter-only 90 % coverage 0.24 / 0.25; with daily error 0.95 / 0.91.
- In both variants the final mean phi is about 0.8 of the expected value (b: 130 vs 165; e: 663 vs 730). The residual sd was estimated at the KGE-calibrated parameters (0.401); at the square-root least-squares optimum it is about 0.35. So the noise sd is about 15 % larger than it would be if re-estimated at the optimum, and the posteriors are slightly wider than necessary. Not corrected.
