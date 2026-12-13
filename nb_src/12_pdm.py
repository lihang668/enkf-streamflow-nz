# %% [markdown]
# # 12 A second model: the PDM in the same workflow
#
# **Goals**
# 1. Understand the Probability Distributed Model (PDM; Moore 2007), the
#    rainfall-runoff model used in many UK flood forecasting systems, and how
#    its structure differs from GR4J.
# 2. Check the implementation: water balance, the soil store against an
#    independent code, and the routing stores.
# 3. Calibrate it on the same 15 catchments as GR4J and compare the fits.
# 4. Run the same EnKF/EnSRF hindcasts on Hangaroa and compare the skill with
#    GR4J, including Cyclone Gabrielle.
#
# **Scope.** PDMs in UK forecasting systems usually run at 15-minute to hourly
# steps. Here, as for GR4J, the step is one day. All forecasts are
# **hindcasts with observed rainfall** (lesson 11), and assimilation is done
# for one catchment only.
#
# Reading: Moore, R. J. (2007). The PDM rainfall-runoff model. Hydrology and
# Earth System Sciences 11, 483-499 (open access). Equation numbers below
# refer to that paper. The code is in `src/enkfnz/pdm.py` and
# `src/enkfnz/pdm_assim.py`; the expectations written down before any PDM
# result was produced are checked in section 9.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from enkfnz.assim import FilterConfig, hindcast, run_filter
from enkfnz.data import CALIBRATED_PARAMS, load_forcing
from enkfnz.gr4j import GR4JParams, simulate as simulate_gr4j
from enkfnz.paths import figures_dir, repo_root, tables_dir
from enkfnz.pdm import PDMParams, simulate, smax, storage_from_cstar, water_balance
from enkfnz.pdm_assim import hindcast_pdm, run_filter_pdm
from enkfnz.perturb import AR1LogNormal, perturb_observation
from enkfnz.verify import brier_score, crps_ensemble, kge, nse, spread_error

# %% [markdown]
# ## 1. PDM and GR4J side by side
#
# | | GR4J | PDM (this configuration) |
# |---|---|---|
# | soil store | one store of capacity X1; the fraction of rain stored depends on S/X1 through tanh functions | a *population* of stores with Pareto-distributed capacities (cmax, b); stores smaller than the critical capacity C* are full and pass rain straight on (saturation excess) |
# | runoff generation | effective rainfall = rain not stored + percolation | direct runoff V from the full stores; drainage d = S1/kg to groundwater |
# | evaporation | from the soil store, tanh function | Ea = E (1 - ((Smax - S1)/Smax)^2) |
# | fast routing | two unit hydrographs (time base X4, 2 X4) | two linear stores in series (k1, k2) |
# | slow routing | nonlinear routing store R (X3), 90% of the effective rainfall passes through it | cubic groundwater store S3 (kb), fed only by drainage |
# | water balance correction | exchange term F = X2 (R/X3)^3.5 | rainfall factor fc |
# | parameters | 4 | 7 free here (fc, cmax, b, kg, k1, k2, kb); cmin = 0, be = 2, bg = 1, St = 0 fixed |
# | states the filter can update | S, R, UH buffers | S1, S2a, S2b, S3 |
#
# Two differences matter for assimilation. One: PDM's fast water sits in
# two ordinary stores rather than in unit-hydrograph buffers. Two: most of
# GR4J's flow passes through one slow nonlinear store (R), whereas in the PDM
# direct runoff never touches the groundwater store.

# %% [markdown]
# ## 2. The probability-distributed soil store
#
# Each point of the catchment is a small store of capacity c. Order the stores
# by capacity: once the catchment has absorbed enough water that every store
# smaller than C* is full, those stores spill. With the Pareto distribution
#
# $$F(c) = 1 - (1 - c/c_{max})^b, \qquad S_1 = S_{max}\left[1 - (1 - C^*/c_{max})^{b+1}\right],
# \qquad S_{max} = \frac{c_{max}}{b+1}$$
#
# (Eqs. 18 and 20). Over a day with net rain pi, C* rises by pi (capped at
# cmax), and the direct runoff is what does not fit into the stores:
# V = pi - (S1(new) - S1(old)) (Eqs. 16, 17, 20d).
#
# The figure reproduces the shape of Moore's Fig. 5 (cmax = 140 mm, b = 0.4):
# direct runoff against net rain, for several initial storages.

# %%
cmax, b = 140.0, 0.4
sm = smax(0.0, cmax, b)
pi = np.linspace(0, 220, 221)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
c = np.linspace(0, cmax, 200)
for bb in (0.2, 0.5, 1.0, 2.0):
    ax[0].plot(c, 1 - (1 - c / cmax) ** bb, label=f"b = {bb}")
ax[0].set_xlabel("store capacity c [mm]"); ax[0].set_ylabel("F(c): fraction of stores smaller than c")
ax[0].set_title("Pareto distribution of capacities", fontsize=9); ax[0].legend(fontsize=7)
for s0 in (0, 20, 40, 60, 80, 99.9):
    c0 = cmax * (1 - (1 - s0 / sm) ** (1 / (b + 1)))
    c1 = np.minimum(c0 + pi, cmax)
    V = pi - (storage_from_cstar(c1, 0.0, cmax, b) - s0)
    ax[1].plot(pi, V, label=f"S1 = {s0:.0f} mm")
ax[1].axvline(sm, color="k", lw=0.6, ls=":")
ax[1].set_xlabel("net rain in the interval [mm]"); ax[1].set_ylabel("direct runoff V [mm]")
ax[1].set_title(f"cmax = {cmax:g} mm, b = {b}, Smax = {sm:.0f} mm", fontsize=9); ax[1].legend(fontsize=7)
fig.tight_layout()

# %% [markdown]
# A wetter catchment turns more of the same rain into runoff; once the store
# is full (S1 = Smax), every extra millimetre runs off. **Try it:** set b to
# 0.05 (almost equal stores) and to 3 (many small stores) and rerun. How does
# the runoff from a dry catchment change?
#
# ## 3. Is the code right?
# There is no official open-source PDM to compare with (the CEH software is
# commercial), so the tests in `tests/test_pdm.py` check each part separately:
#
# * the water balance closes to rounding error;
# * the storage formula equals a direct numerical integral over the Pareto
#   distribution;
# * the soil store gives the same daily runoff and storage as the HyMod model
#   in the SPOTPY package, an independent implementation of the same
#   probability-distributed store (agreement better than 1e-9 mm);
# * the linear stores reach the right steady state, the cubic store matches a
#   finely integrated solution, and the scalar and ensemble versions agree.
#
# One check here, on 30 years of Hangaroa data:

# %%
pdm_tab = pd.read_csv(tables_dir() / "12_pdm_calibration_check.csv", index_col="sid")
gr_tab = pd.read_csv(tables_dir() / "02_calibration_check.csv", index_col="sid")
PDM_PAR = PDMParams(**{k: float(pdm_tab.loc[21437, k]) for k in PDMParams.FREE})
GR_PAR = GR4JParams.from_array(CALIBRATED_PARAMS[21437])
print(PDM_PAR)

f30 = load_forcing(21437).loc["1994-01-01":"2023-12-31"]
q_pdm, out = simulate(f30.P.values, f30.E.values, PDM_PAR, return_all=True)
wb = water_balance(out, q_pdm)
print({k: round(float(v), 6) for k, v in wb.items()}, "mm over 30 years")

# %% [markdown]
# ## 4. Calibration on the 15 catchments
# `scripts/12_pdm_calibration.py` calibrated the PDM exactly as GR4J was
# calibrated in `scripts/02_catchments.py`: KGE on 1995-2009 after a 1994
# warm-up, differential evolution with the same settings, validation on
# 2010-2023. (It takes about a minute per catchment, so the notebook reads the
# saved table.)
#
# **Predict:** with seven parameters instead of four, will the PDM fit better
# in validation?

# %%
cmp = pd.DataFrame({
    "catchment": gr_tab["name"].str.split(" at ").str[0],
    "KGE cal GR4J": gr_tab.kge_cal, "KGE cal PDM": pdm_tab.kge_cal,
    "KGE val GR4J": gr_tab.kge_val, "KGE val PDM": pdm_tab.kge_val,
    "NSE val GR4J": gr_tab.nse_val, "NSE val PDM": pdm_tab.nse_val,
    "GR4J X2": gr_tab.x2, "PDM fc": pdm_tab.fc, "PDM at bound": pdm_tab.at_bound.fillna(""),
})
print(cmp.round(3).to_string())
d = cmp["KGE val PDM"] - cmp["KGE val GR4J"]
print(f"\nvalidation KGE, PDM minus GR4J: median {d.median():+.3f}, range {d.min():+.3f} to {d.max():+.3f}; "
      f"PDM better in {(d > 0).sum()} of {d.size}")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
for a, col in zip(ax, ("KGE", "NSE")):
    a.plot([0, 1], [0, 1], "k:", lw=0.8)
    a.scatter(cmp[f"{col} val GR4J"], cmp[f"{col} val PDM"], s=20)
    for sid, r in cmp.iterrows():
        a.annotate(r.catchment, (r[f"{col} val GR4J"], r[f"{col} val PDM"]), fontsize=6, xytext=(3, 2),
                   textcoords="offset points")
    lo = min(cmp[f"{col} val GR4J"].min(), cmp[f"{col} val PDM"].min()) - 0.05
    a.set_xlim(lo, 0.9); a.set_ylim(lo, 0.9)
    a.set_xlabel(f"GR4J {col}, validation 2010-2023"); a.set_ylabel(f"PDM {col}")
fig.suptitle("Same 15 catchments, same calibration set-up", fontsize=10)
fig.tight_layout()
fig.savefig(figures_dir() / "12_pdm_vs_gr4j_fit.png", dpi=150)

# %% [markdown]
# * The two models fit almost equally well: the validation KGE differs by
#   less than 0.05 in every catchment, and the PDM is better in about half.
#   Three extra parameters buy a slightly better calibration score, not a
#   better validation score.
# * Mangaone (23019) collapses in validation for both models (KGE about
#   0.2), so the problem is in that catchment's data or behaviour, not in
#   one model's structure.
# * Both models ask for extra water: the PDM's rainfall factor fc is above 1
#   in 12 of 15 catchments, as GR4J's exchange X2 is positive in 14 of 15.
#   Two different models agreeing on this points at the gridded rainfall,
#   which under-catches in hill country.
# * Many parameters end on a search bound. A surface store at 0.1 day means
#   that, at a daily step, one linear store is enough. The baseflow time
#   constant kb often sits at its lower bound; section 8 shows that the
#   calibration cannot tell kb at all. Rerunning all 15 calibrations with much
#   wider bounds (outside this notebook) changed the calibration KGE by at most
#   0.003 and the validation KGE by at most 0.005, so the bounds do not drive
#   the comparison.
#
# ## 5. Hangaroa: the two models on the same storm

# %%
q_gr = simulate_gr4j(f30.P.values, f30.E.values, GR_PAR)
win = slice("2023-02-08", "2023-02-22")
w = f30.loc[win].index
i0 = f30.index.get_loc(w[0])
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.bar(w, f30.loc[win, "P"], color="C0", alpha=0.35, label="catchment rain (input)")
ax.plot(w, f30.loc[win, "Q"], "k-o", ms=3, label="gauge")
ax.plot(w, q_gr[i0:i0 + w.size], "C1-o", ms=3, label="GR4J (no assimilation)")
ax.plot(w, q_pdm[i0:i0 + w.size], "C2-s", ms=3, label="PDM (no assimilation)")
ax.set_ylabel("mm/day"); ax.legend(fontsize=7); ax.tick_params(axis="x", rotation=45)
ax.set_title("Cyclone Gabrielle at Hangaroa", fontsize=9)
fig.tight_layout()
ev = slice("2023-02-12", "2023-02-17")
j = (f30.index >= "2023-02-12") & (f30.index <= "2023-02-17")
print(f"12-17 Feb totals: rain {f30.loc[ev, 'P'].sum():.0f} mm (PDM sees {PDM_PAR.fc * f30.loc[ev, 'P'].sum():.0f} "
      f"after fc), gauge {f30.loc[ev, 'Q'].sum():.0f} mm, GR4J {q_gr[j].sum():.0f} mm, PDM {q_pdm[j].sum():.0f} mm")

# %% [markdown]
# Both models stay far below the gauge. The PDM's rainfall factor scales all
# rain up by about a quarter, but the storm is missing about half of its
# rain in the input, so no calibrated constant can make up for it.
#
# ## 6. A twin experiment with the PDM
# Before real data, the same check as lesson 10: the truth is made with the
# PDM itself, from rain that differs from the observed rain by one hidden
# realisation of the members' error model. If the filter does not help here,
# it will not help with real data.

# %%
f6 = load_forcing(21437).loc["2009-01-01":"2014-12-31"]
P6, E6 = f6.P.values, f6.E.values
SC6 = f6.index >= "2010-01-01"
twin = []
for seed in (2026, 1, 2):
    rng = np.random.default_rng(seed)
    tp, te = AR1LogNormal(1, 0.3, 0.6, rng), AR1LogNormal(1, 0.1, 0.9, rng)
    Pt = P6 * np.array([tp.sample()[0] for _ in P6])
    Et = E6 * np.array([te.sample()[0] for _ in E6])
    qt = simulate(Pt, Et, PDM_PAR)
    y = perturb_observation(qt, np.random.default_rng(seed + 100))
    row = {"truth seed": seed}
    for name, (meth, up) in {"open": ("open", "all"), "EnKF, S1 S3": ("enkf", "S1S3"),
                             "EnKF, all": ("enkf", "all")}.items():
        o = run_filter_pdm(P6, E6, y, PDM_PAR, FilterConfig(n_ens=50, seed=1, method=meth, update=up))
        row[name] = np.sqrt(np.mean((o["Q_prior"].mean(1)[SC6] - qt[SC6]) ** 2))
    twin.append(row)
twin = pd.DataFrame(twin).set_index("truth seed")
print("day-1 RMSE of the ensemble mean against the truth [mm/d]\n", twin.round(3).to_string())
print("\nchange vs open loop:", (twin.drop(columns="open").div(twin["open"], axis=0) - 1).mean().round(2).to_dict())

# %% [markdown]
# With a perfect model the filter works, and as for GR4J, updating the fast
# water helps most: the surface stores hold the flood that is already on its
# way. (GR4J in lesson 10: -18% for S R, -37% for all.)
#
# ## 7. Real-data hindcasts, 2010-2023
# Exactly the settings of lesson 11: 100 members, rain sigma 0.3, observation
# error 0.05 + 0.1 Q, the same seed (so the same rainfall ensemble as GR4J),
# 1-7 day hindcasts from every day of 2010-2023.

# %%
df = load_forcing(21437).loc["2009-01-01":"2023-12-31"]
P, E, Q = df.P.values, df.E.values, df.Q.values
LEADS = 7
INIT = np.where(df.index >= "2010-01-01")[0]
INIT = INIT[INIT + LEADS < P.size]
BASE = FilterConfig(n_ens=100, seed=1)
MODES = {"open": BASE.but(method="open", update="all"),
         "EnKF, S1 S3": BASE.but(update="S1S3"),
         "EnKF, all": BASE.but(update="all"),
         "EnSRF, all": BASE.but(method="ensrf", update="all")}
runs = {}
for m, c in MODES.items():
    o = run_filter_pdm(P, E, Q, PDM_PAR, c, keep_states=True)
    F, _ = hindcast_pdm(o["X_post"], P, E, PDM_PAR, c, LEADS, INIT)
    runs[m] = (o, F)
    print(f"{m:12s} clips {o['clips']}, water added by clipping {o['clip_mm']:.0f} mm over 15 years")


def scores(F, seed=9):
    rng = np.random.default_rng(seed)
    rows = []
    for L in range(1, LEADS + 1):
        obs = Q[INIT + L]
        ok = np.isfinite(obs)
        ens = perturb_observation(F[L - 1][ok], rng)
        rows.append({"lead": L, "CRPS": np.mean(crps_ensemble(ens, obs[ok])),
                     "spread/error": spread_error(ens, obs[ok])["ratio"]})
    return pd.DataFrame(rows).set_index("lead")


S = {m: scores(F) for m, (o, F) in runs.items()}
for m in S:
    S[m]["CRPSS"] = 1.0 - S[m]["CRPS"] / S["open"]["CRPS"]
pd.concat(S, names=["mode"]).to_csv(tables_dir() / "12_pdm_scores_by_lead.csv")
gr = pd.read_csv(tables_dir() / "11_scores_by_lead.csv").set_index(["mode", "lead"])
tab = pd.DataFrame({"PDM open CRPS": S["open"]["CRPS"], "GR4J open CRPS": gr.loc["open", "CRPS"],
                    "PDM CRPSS S1 S3": S["EnKF, S1 S3"]["CRPSS"], "PDM CRPSS all": S["EnKF, all"]["CRPSS"],
                    "GR4J CRPSS S R": gr.loc["EnKF, S R", "CRPSS"], "GR4J CRPSS all": gr.loc["EnKF, all", "CRPSS"]})
print(tab.round(3).to_string())

fig, ax = plt.subplots(figsize=(5.8, 3.6))
ax.plot(tab.index, tab["GR4J CRPSS S R"], "C1-o", ms=4, label="GR4J, EnKF S R")
ax.plot(tab.index, tab["GR4J CRPSS all"], "C1--s", ms=4, label="GR4J, EnKF all")
ax.plot(tab.index, tab["PDM CRPSS S1 S3"], "C2-o", ms=4, label="PDM, EnKF S1 S3")
ax.plot(tab.index, tab["PDM CRPSS all"], "C2--s", ms=4, label="PDM, EnKF all")
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("lead time [days]"); ax.set_ylabel("CRPSS vs each model's open loop")
ax.set_title("Hangaroa 2010-2023, hindcasts with observed rain", fontsize=9)
ax.legend(fontsize=7); fig.tight_layout()
fig.savefig(figures_dir() / "12_crpss_pdm_vs_gr4j.png", dpi=150)

# %%
ok1 = np.isfinite(Q[INIT + 1])
q1 = Q[INIT + 1][ok1]
thr = np.nanpercentile(Q[INIT], 95)
base_rate = np.mean(q1 > thr)
rng = np.random.default_rng(9)
for m, (o, F) in runs.items():
    ens = perturb_observation(F[0][ok1], rng)
    bss = 1 - brier_score(ens, q1, thr) / (base_rate * (1 - base_rate))
    print(f"{m:12s} day-1 Brier skill score (Q > {thr:.1f} mm/d) = {bss:.2f}")
pers = np.nanmean(np.abs(Q[INIT] - Q[INIT + 1]))
print(f"persistence day-1 CRPS {pers:.2f} mm/d")

# %% [markdown]
# **Predict before reading on:** the PDM fits Hangaroa about as well as GR4J
# and does well in its own twin experiment. Did assimilation help it as much?
#
# It did not. The open loops are similar (day-1 CRPS about 0.87 for the PDM
# against 0.81 for GR4J), but the PDM's state updates remove only about 5-6%
# of the open loop's CRPS at every lead, against 14-28% for GR4J. The
# high-flow Brier skill rises from 0.45 to about 0.50 (GR4J: 0.45 to 0.56).
#
# ## 8. Why does the PDM gain so much less?
# Three diagnostics.

# %%
# (a) Timing of the deterministic peaks in the 30 largest floods
qdet = simulate(P, E, PDM_PAR)
qdet_gr = simulate_gr4j(P, E, GR_PAR)
sc = np.where((df.index >= "2010-01-01") & np.isfinite(Q))[0]
peaks = []
for i in sc[np.argsort(Q[sc])[::-1]]:
    if all(abs(i - j) > 5 for j in peaks):
        peaks.append(i)
    if len(peaks) == 30:
        break
for name, qd in (("PDM", qdet), ("GR4J", qdet_gr)):
    shift = pd.Series([int(np.argmax(qd[i - 2:i + 3])) - 2 for i in peaks]).value_counts().sort_index()
    print(f"{name:5s} model peak day minus gauge peak day: {shift.to_dict()}")

# (b) Where the flow comes from, and (c) how much the open-loop ensemble spreads on dry days
_, o15 = simulate(P, E, PDM_PAR, return_all=True)
v = (df.index >= "2010-01-01") & np.isfinite(Q)
print(f"\nPDM: share of 2010-2023 flow from the groundwater store: {o15['qb'][v].sum() / qdet[v].sum():.2f}")
dry = v & (P < 0.5)
og = run_filter(P, E, Q, GR_PAR, BASE.but(method="open"))["Q_prior"]
for name, Fp in (("PDM", runs["open"][0]["Q_prior"]), ("GR4J", og)):
    sp, err = Fp.std(1), np.abs(Fp.mean(1) - Q)
    print(f"{name:5s} dry days: median ensemble spread {np.median(sp[dry]):.3f} mm/d, "
          f"median error of the mean {np.median(err[dry]):.3f} mm/d")

kb_tab = pd.read_csv(tables_dir() / "12_pdm_kb_sensitivity.csv")
print("\nHangaroa, kb fixed and the other six parameters recalibrated:\n",
      kb_tab[["kb", "kge_cal", "kge_val", "baseflow_share", "CRPSS_d1_S1S3", "CRPSS_d1_all",
              "CRPSS_d7_S1S3"]].round(3).to_string(index=False))

infl = pd.read_csv(tables_dir() / "12_pdm_inflation_test.csv")
print("\nInflation test on 2000-2009 (outside the verification period):\n", infl.round(3).to_string(index=False))

# %% [markdown]
# * **Timing.** The PDM's daily peak is a day late in about half of the 30
#   largest floods (GR4J: 12 late, 5 early). On the gauge's peak day the filter
#   sees too little water and fills the surface stores, which release it the
#   next day, when the gauge is already falling. In the twin the timing was
#   perfect by construction, so filling the surface stores was always right.
#   This is the same mechanism as for GR4J's buffers, only stronger.
# * **No slow store in the main flow path.** Only about 15% of the PDM's flow
#   passes through the groundwater store; the rest goes from the soil straight
#   to two fast linear stores (time constants of about 0.1 and 1 day). A
#   correction to a fast store is gone a day or two later. In GR4J, 90% of the
#   effective rainfall passes through the routing store R, which drains over
#   days, so a correction to R keeps improving the forecast; and the soil
#   store S feeds R every day through percolation. In the PDM the soil store
#   S1 affects the flow only through the next rain and a small drainage term.
# * **Less spread on dry days.** With the same rainfall perturbations, the
#   PDM ensemble spreads about half as much as GR4J's in recessions, while its
#   errors are as large. The filter trusts an overconfident ensemble and moves
#   it little. Inflating the spread does not fix this: in a test on 2000-2009
#   (outside the verification period) the best inflation factor raised the
#   day-1 skill to about 0.12, still half of GR4J's 0.25 without inflation,
#   and every factor above 1 made the day-3 forecasts worse than the open
#   loop, because the inflated members hit the store limits.
# * **The baseflow time constant is not identified.** Fixing kb anywhere
#   between 100 and 10^6 day mm^2 and recalibrating the rest gives the same
#   calibration KGE (to 0.001) and nearly the same filter skill. So the
#   result is not an artefact of kb sitting on its bound.
#
# So, for this catchment and a daily step, the model structure does matter
# for data assimilation even though it hardly matters for the fit. A model
# that routes most of its flow through a slow nonlinear store (GR4J) gives
# the filter a state with memory; the PDM as calibrated here does not. At an
# hourly step, as used in UK forecasting systems, the surface stores would have time
# constants of many time steps and the timing errors would be resolved, so
# this conclusion should not be carried over to hourly forecasting.
#
# ## 9. Cyclone Gabrielle, forecast by forecast

# %%
days = pd.date_range("2023-02-11", "2023-02-18")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
rows = []
show = ["open", "EnKF, S1 S3", "EnKF, all"]
for a, L in zip(ax, (1, 3)):
    for k, m in enumerate(show):
        F = runs[m][1]
        med, lo, hi = [], [], []
        for dday in days:
            bb = np.where(INIT == df.index.get_loc(dday) - L)[0][0]
            fx = F[L - 1, bb]
            med.append(np.median(fx)); lo.append(np.percentile(fx, 5)); hi.append(np.percentile(fx, 95))
            rows.append({"lead": L, "mode": m, "day": dday.date(), "median": np.median(fx)})
        x = np.arange(days.size) + (k - 1) * 0.22
        a.errorbar(x, med, yerr=[np.subtract(med, lo), np.subtract(hi, med)], fmt="o", ms=4, capsize=2, label=m)
    a.plot(np.arange(days.size), Q[[df.index.get_loc(dd) for dd in days]], "k*-", ms=8, label="gauge")
    a.set_xticks(np.arange(days.size)); a.set_xticklabels([f"{dd:%d %b}" for dd in days], rotation=45)
    a.set_title(f"PDM, lead {L} day(s): median and 5-95%", fontsize=9)
ax[0].set_ylabel("Q [mm/d]"); ax[0].legend(fontsize=7)
fig.suptitle("Cyclone Gabrielle at Hangaroa, PDM hindcasts with observed rain", fontsize=10)
fig.tight_layout()
fig.savefig(figures_dir() / "12_gabrielle_pdm.png", dpi=150)
gab = pd.DataFrame(rows).pivot_table(index="day", columns=["lead", "mode"], values="median", sort=False)
print(gab.round(1).to_string())

# %% [markdown]
# On the peak day (14 February, gauge about 104 mm/d) the day-1 medians are
# about 15 (open loop), 20 (S1 S3) and 39 (all), against 19, 30 and 50 for
# GR4J. As with GR4J, updating the fast water is best for this flood (the
# timing was right and the signal was strong), and at day 3 every mode gives
# a similar, much too low forecast: the rainfall input caps both models.
#
# ## 10. Checking the expectations written before the runs
#
# | Expectation (12-09, before any PDM result) | Outcome |
# |---|---|
# | Validation KGE/NSE close to GR4J, mostly within 0.05 | yes: KGE within 0.05 in all 15 catchments |
# | Mangaone also fails with the PDM | yes (validation KGE about 0.2) |
# | fc > 1 in most catchments, like X2 > 0 | yes: 12 of 15 (X2 > 0 in 14 of 15) |
# | CRPSS of the same order as GR4J (day 1 about 0.2-0.3, day 7 about 0.1) | **no**: about 0.05-0.06 at every lead |
# | Updating the fast stores worse on average than the slow stores | partly: about equal at day 1, worse at day 2-3, equal after |
# | Gabrielle capped by the rainfall input | yes |
# | Model structure is not the main error source | true for the fit, **not** for what assimilation can do |
#
# The wrong expectation is the interesting result: two models that fit a
# catchment equally well can differ a lot in how much a filter can correct
# them, depending on whether they carry their flow through a store with memory.
#
# ## Self-check
# <details><summary>1. What does C* mean, and why does runoff start before the catchment is "full"?</summary>
# C* is the critical capacity: every store smaller than C* is full. The
# smallest stores fill up before the others, so part of the catchment spills while the mean
# storage S1 is still below Smax.
# </details>
# <details><summary>2. Why could the PDM's fast water be updated more naturally than GR4J's?</summary>
# It sits in two linear stores, each a single number with a simple outflow
# law, rather than in a vector of unit-hydrograph buffers that must keep a
# shape. But in daily data, the timing errors make that update harmful on
# average for both models.
# </details>
# <details><summary>3. Two models have the same validation KGE. Why can one gain three times more from assimilation?</summary>
# The gain depends on whether the filter can change a state that keeps
# affecting the flow for days, and on whether the ensemble spread is
# realistic. The fit to the hydrograph says little about either.
# </details>
# <details><summary>4. What would you change to make the PDM comparison fairer to UK practice?</summary>
# Run it hourly (with hourly flow and, ideally, real hourly rainfall rather
# than disaggregated daily totals), and calibrate the routing on recessions
# and events, as Moore (2007) describes for forecasting set-ups.
# </details>
