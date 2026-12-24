# enkf-streamflow-nz

A Python workflow for ensemble data assimilation and 1 to 7 day probabilistic streamflow hindcasts on a New Zealand catchment: a GR4J rainfall-runoff model, a stochastic ensemble Kalman filter (EnKF) and a serial ensemble square root filter (EnSRF), verified with CRPS skill, Brier skill and reliability diagrams. A second rainfall-runoff model, the Probability Distributed Model (PDM; Moore 2007), is run through the same workflow for comparison.

The catchment is Hangaroa at Doneraille Park (CAMELS-NZ station 21437, 596 km2, eastern North Island). Every day, the filter compares a 100-member GR4J ensemble with the observed river flow and updates the model states; from each updated state the ensemble is run 1 to 7 days ahead and scored against the gauge. The GR4J code and calibration are cross-checked against the R package airGR, and the assimilation results are compared with the R package airGRdatassim.

Last updated: 2026-12-24. PDM comparison: added (notebook 12). LSTM benchmark: planned.

## Scope and limitations

- This is a learning and research project. It does not run in real time and is not used to issue forecasts.
- Data assimilation was done for **one catchment**, at a **daily** time step. This also applies to the PDM, which in UK forecasting systems usually runs at 15-minute to hourly steps; the PDM results below should not be carried over to hourly forecasting.
- The hindcasts use **observed rainfall** for the forecast days ("hindcasts with observed rainfall"), perturbed with a rainfall error model. Real rainfall forecasts are less accurate, so the skill shown here measures what better initial states are worth under ideal rainfall input; with forecast rainfall it would be lower.
- All forcing is daily. CAMELS-NZ also provides hourly rainfall, but it is disaggregated from daily totals rather than observed hourly; it is not used here.
- Known open points: the unit hydrograph buffers are often truncated at zero when they are updated (the water added back is small, 41 mm over 15 years), and the assimilated runs have a flow bias of about -2% whose cause has not been identified.

## Results

Hindcasts 2010-2023 (validation period), 100 members. "S R" updates the two GR4J stores; "all" also updates the unit hydrograph buffers. Skill scores are relative to an open-loop ensemble (the same ensemble without assimilation).

| Quantity | Open loop | EnKF, S R | EnKF, all |
|---|---|---|---|
| CRPSS, day 1 / 3 / 7 | 0 | 0.28 / 0.20 / 0.14 | 0.21 / 0.19 / 0.13 |
| Brier skill score, day 1, Q > Q95 (8.1 mm/d) | 0.45 | 0.56 | 0.52 |
| Cyclone Gabrielle, 14 Feb 2023, day-1 median (gauge 104 mm/d) | 19 mm/d | 30 mm/d | 50 mm/d |

- A persistence forecast (tomorrow's flow = today's) is worse than every ensemble from day 1 (CRPS 1.07 mm/d, open loop 0.81).
- In a synthetic twin experiment, day-1 RMSE fell by 18% when only the stores were updated and by 37% when the unit hydrograph buffers were updated as well, relative to the open loop; the ranking was the same for five different synthetic truths.
- With real data the ranking reverses on average. In 17 of the 30 largest floods the modelled peak is one day early or late, so adding water to the buffers often puts it on the wrong day. For Gabrielle, where the timing was right and the signal strong, updating the buffers gave the best day-1 forecast.
- Gabrielle also shows the limit of state updating: the catchment rainfall in the forcing data (about 99 mm over 12-17 February) is about half the observed runoff (about 184 mm), and no state update can make up for rain that is missing from the input.
- A PEST++ IES parameter ensemble was used inside the EnKF. When parameters differ between members, the state update has to act on store fill ratios (R/X3, S/X1) rather than millimetres. With the square-root objective used for IES, the parameter centre damped flood peaks, and for 1-7 day forecasts the calibration objective mattered more than parameter spread.

### Second model: PDM

The PDM represents soil storage as a population of stores whose capacities follow a Pareto distribution, so part of the catchment produces saturation-excess runoff before the whole catchment is full. Here it has seven free parameters, two linear surface stores and a cubic groundwater store, and was calibrated exactly like GR4J on the same 15 catchments: its validation KGE differs from GR4J's by less than 0.05 in every catchment (median difference -0.001). The runoff-production part matches an independent implementation of the same store (HyMod in SPOTPY 1.6.7) to 1e-9 mm; there is no official open-source PDM to compare the whole model with.

| Quantity | GR4J | PDM |
|---|---|---|
| Hangaroa validation KGE | 0.71 | 0.69 |
| CRPSS, day 1 / 3 / 7, best update | 0.28 / 0.20 / 0.14 | 0.06 / 0.06 / 0.05 |
| Gabrielle day-1 median, open / slow states / all states | 19 / 30 / 50 mm/d | 15 / 20 / 39 mm/d |

- The two models fit equally well, but state updating improved the PDM hindcasts far less. In a twin experiment with the PDM as truth the filter works (day-1 RMSE down 46%), so the difference comes from how the model meets real data.
- Two causes were found. The PDM's daily peak is a day late in 15 of the 30 largest floods, so water added to its fast stores on the peak day leaves a day too late. And only about 16% of its flow passes through the slow groundwater store, while about 90% of GR4J's effective rainfall passes through its routing store, which keeps a correction alive for several days.
- Fixing the baseflow constant anywhere from 1e2 to 1e6, or inflating the ensemble spread, did not close the gap (`results/tables/12_pdm_kb_sensitivity.csv`, `12_pdm_inflation_test.csv`).
- Before any PDM result was produced, the expectation was a similar skill to GR4J. That expectation was not met; notebook 12 lists each expectation and the outcome.

![Validation fit of PDM and GR4J on 15 catchments](results/figures/12_pdm_vs_gr4j_fit.png)

![Cyclone Gabrielle at Hangaroa: gauge and day-1 and day-3 hindcasts](results/figures/11_gabrielle.png)

![CRPS skill score against the open loop by lead time](results/figures/11_crpss_by_lead.png)

![Reliability diagram, day 1, flow above the 95th percentile](results/figures/11_reliability_q95.png)

## Installation

With conda:

```bash
git clone https://github.com/lihang668/enkf-streamflow-nz.git
cd enkf-streamflow-nz
conda env create -f environment.yml
conda activate enkfnz
pip install -e .
```

Or with pip in a virtual environment (Python 3.11 or later):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Running the tests

```bash
pytest
```

Tested with Python 3.11 at both ends of the pinned ranges (numpy 2.0, scipy 1.13, pandas 2.2, matplotlib 3.9; and numpy 2.4, scipy 1.17, pandas 3.1, matplotlib 3.11).

There are 62 tests. Without the CAMELS-NZ data, 9 data tests are skipped and the other 53 pass; with the data in place (next section), all 62 pass. `tests/test_gr4j.py` compares GR4J with airGR 1.7.9 reference output generated by `tests/data/make_airgr_reference.R`. `tests/test_pdm.py` checks the PDM water balance, its storage formulas, its routing stores against analytical and numerical solutions, and its soil store against SPOTPY 1.6.7 reference output generated by `tests/data/make_hymod_reference.py`.

## Data

The CAMELS-NZ data are not included. Download the daily zip files (`CAMELS_NZ_daily_Streamflow.zip`, `CAMELS_NZ_daily_Precipitation.zip`, `CAMELS_NZ_daily_PET.zip`) and `CAMELS_NZ_Catchment_Atrributes.zip` (the file name is spelled this way in the archive) from https://doi.org/10.26021/canterburynz.28827644. Do not unzip them. Put them in `data/CAMELS_NZ/` inside the repository (ignored by git), or anywhere else and set the environment variable `CAMELS_NZ_ROOT` to that folder.

The data are published under CC BY 4.0. Streamflow for 14 stations requires permission from the data owner and is left empty in the archive (station 21437 is not one of them).

Data citation: Bushra, S., Shakya, J., Cattoën, C., Fischer, S., Pahlow, M. (2025). CAMELS-NZ: hydrometeorological time series and landscape attributes for New Zealand. Earth System Science Data 17, 5745-5760. https://doi.org/10.5194/essd-17-5745-2025. Dataset: https://doi.org/10.26021/canterburynz.28827644.

## Notebooks

`notebooks/` holds thirteen notebooks, saved with their outputs so they can be read on GitHub. 00 to 09 build the method step by step; 10 to 12 are the experiments behind the results above.

| Notebook | Content |
|---|---|
| `00_start_here` | overview, environment and data check |
| `01_kalman_filter_1d` | Kalman filter with one variable |
| `02_ensembles_and_covariance` | correcting unobserved variables through covariance; sampling error |
| `03_enkf_and_ensrf` | perturbed observations vs square root; one EnSRF update by hand |
| `04_lorenz63_lab` | ensemble size, inflation and divergence on Lorenz-63 |
| `05_gr4j_physics` | GR4J stores and unit hydrographs, one day by hand |
| `06_gr4j_as_da_target` | state vector, predicted observation, which states have leverage |
| `07_open_loop_ensemble` | rainfall perturbations and the open-loop ensemble |
| `08_verification` | CRPS, rank histograms, calibration and sharpness, reliability |
| `09_data_and_catchments` | CAMELS-NZ quirks, catchment screening, Cyclone Gabrielle |
| `10_twin_experiment` | synthetic twin experiment: which states to update |
| `11_hindcast_real_data` | 2010-2023 hindcasts, skill by lead time, Gabrielle, IES parameter ensemble |
| `12_pdm` | the PDM: structure, checks, calibration on 15 catchments, hindcasts compared with GR4J |

The notebooks are generated from the scripts in `nb_src/` (jupytext "percent" format): edit the script, then run `python tools/build_notebooks.py --execute` (the CAMELS-NZ data are needed for 06, 07 and 09 to 12; notebooks 11 and 12 take under a minute each). The PDM calibrations read by notebook 12 come from `scripts/12_pdm_calibration.py` (about a minute per catchment). Running notebooks 10 to 12 rewrites the files in `results/`; the numbers agree with the committed ones to floating-point precision.

## Repository layout

```
src/enkfnz/          the Python package
  gr4j.py            GR4J: whole-series simulate(), one-day step_ensemble(), batch run_gr4j()
  pdm.py             PDM: simulate(), one-day step_ensemble(), water_balance()
  pdm_assim.py       daily filter loop and hindcasts for the PDM
  da.py              stochastic EnKF, serial EnSRF, inflation (multiplicative, additive, RTPS)
  assim.py           daily forecast-analysis loop and 1-7 day hindcasts
  perturb.py         forcing perturbations (AR(1) log-normal multipliers), observation error model
  verify.py          NSE, KGE, CRPS, rank histogram, Brier score, reliability, spread/error
  calibrate.py       GR4J and PDM calibration (KGE, differential evolution)
  data.py            CAMELS-NZ reader (reads the zip files directly)
  selection.py       catchment screening
  lorenz63.py        Lorenz-63 test model
  paths.py           finds the repository root
tests/               pytest suite; tests/data holds the airGR and SPOTPY reference output
nb_src/, notebooks/  notebook sources and notebooks
scripts/             scripts for the Lorenz-63, GR4J and catchment-selection figures, and the PDM calibrations
r/                   R cross-checks with airGR and airGRdatassim
results/figures/, results/tables/   outputs used above
results/ies_gr4j/    PEST++ IES prior and posterior GR4J parameters, with a note on the set-up
tools/               build and check the notebooks
```

## Catchment selection

All 369 CAMELS-NZ catchments were screened in code with fixed criteria (flow data available, natural flow, no snow or lake influence, rating curve flagged reliable, 100 to 1000 km2, less than 10% missing flow in 1990-2023, plausible runoff ratio), which left 69 (`enkfnz.selection.screen`; result in `results/tables/02_screened_catchments.csv`). From these, a shortlist of 15 was picked by hand by region, not by a further automatic filter: the eastern North Island (where ENSO has a strong influence and Cyclone Gabrielle struck), the Canterbury foothills, and the West Coast and north-west Nelson. GR4J was calibrated (1995-2009, KGE) and validated (2010-2023) on these 15 (`enkfnz.selection.calibration_check`; result in `results/tables/02_calibration_check.csv`). Both steps are run by `scripts/02_catchments.py`, and notebook 09 walks through them. Hangaroa was chosen for an adequate fit (validation KGE 0.71) and because Cyclone Gabrielle falls in the validation period with usable flow data.

## R cross-checks

`r/01_airgr_crosscheck.R` calibrates the same catchment with airGR: X1 = 74.3, X2 = 1.129, X3 = 33.5, X4 = 1.240 (KGE 0.868 calibration, 0.710 validation), against X1 = 73.0, X2 = 1.129, X3 = 34.1, X4 = 1.235 (0.868, 0.711) from the Python code. GR4J in Python matches airGR to below 1e-5 mm/day, and to about 1e-13 when the 0.9 split between the two unit hydrographs is set to its single-precision value, as airGR stores it. `r/02_airgrdatassim_enkf.R` runs the EnKF and particle filter of airGRdatassim around Cyclone Gabrielle. `r/00_setup.R` installs the R packages.

## References

- Moore, R. J. (2007). The PDM rainfall-runoff model. Hydrology and Earth System Sciences 11, 483-499.
- Houska, T., Kraft, P., Chamorro-Chavez, A., Breuer, L. (2015). SPOTting model parameters using a ready-made Python package. PLoS ONE 10, e0145180.
- Perrin, C., Michel, C., Andréassian, V. (2003). Improvement of a parsimonious model for streamflow simulation. Journal of Hydrology 279, 275-289.
- Burgers, G., van Leeuwen, P. J., Evensen, G. (1998). Analysis scheme in the ensemble Kalman filter. Monthly Weather Review 126, 1719-1724.
- Whitaker, J. S., Hamill, T. M. (2002). Ensemble data assimilation without perturbed observations. Monthly Weather Review 130, 1913-1924.
- Katzfuss, M., Stroud, J. R., Wikle, C. K. (2016). Understanding the ensemble Kalman filter. The American Statistician 70, 350-357.
- Gneiting, T., Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. Journal of the American Statistical Association 102, 359-378.
- Bushra, S., Shakya, J., Cattoën, C., Fischer, S., Pahlow, M. (2025). CAMELS-NZ: hydrometeorological time series and landscape attributes for New Zealand. Earth System Science Data 17, 5745-5760.

## Licence

Code: MIT (see `LICENSE`). The CAMELS-NZ data keep their own licence (CC BY 4.0).
