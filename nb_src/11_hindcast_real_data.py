# %% [markdown]
# # 11 Real data: 1 to 7 day hindcasts on Hangaroa, 2010 to 2023
#
# **Goals**
# 1. Turn the daily filter into forecasts: from every analysis, run 1 to 7
#    days ahead (`enkfnz.assim.hindcast`).
# 2. Verify against the real gauge with CRPS skill, a Brier skill score for
#    high flows and coverage, by lead time.
# 3. See where the twin experiment (lesson 10) was right and where real data
#    disagree, and find out why.
# 4. Look at Cyclone Gabrielle (February 2023) forecast by forecast.
# 5. Use a PEST++ IES parameter ensemble for GR4J and
#    separate "where the parameters are centred" from "how spread out they are".
#
# **What "hindcast with perfect rain" means.** For a start day t0 we take the
# analysis ensemble (after the gauge of day t0 was used) and run it over the
# next 7 days with the rainfall that was *later observed*, still perturbed
# with the usual error model. A real forecaster would have a rainfall
# forecast instead, which is much less accurate beyond a day or two. So the
# skills here measure what better *initial states* buy, and they are an
# upper bound for an operational system. Always say this when quoting them.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from enkfnz.assim import FilterConfig, hindcast, run_filter
from enkfnz.data import CALIBRATED_PARAMS, load_forcing
from enkfnz.gr4j import GR4JParams, simulate
from enkfnz.paths import figures_dir, repo_root, tables_dir
from enkfnz.perturb import perturb_observation
from enkfnz.verify import brier_score, crps_ensemble, reliability_curve, spread_error

PAR = GR4JParams.from_array(CALIBRATED_PARAMS[21437])
df = load_forcing(21437).loc["2009-01-01":"2023-12-31"]     # 2009 = spin-up
P, E, Q = df.P.values, df.E.values, df.Q.values
LEADS = 7
INIT = np.where(df.index >= "2010-01-01")[0]
INIT = INIT[INIT + LEADS < P.size]                             # start days 2010-01-01 .. 2023-12-24
print(f"{INIT.size} start days, {np.isnan(Q[INIT]).sum()} without a gauge reading")

# %% [markdown]
# ## 1. Filter, then forecast
# Same settings as the twin (100 members, rain sigma 0.3, observation error
# 0.05 + 0.1 Q), now with the real gauge. For each mode we keep the analysis
# ensemble of every day and start a 7-day forecast from it.
#
# `hindcast` runs all ~5000 start days at once: start days times members
# become the columns of one big ensemble, so each lead is one vectorised
# GR4J step. Read it in `src/enkfnz/assim.py`; `F[L-1, b]` is the forecast
# for day `INIT[b] + L`.

# %%
BASE = FilterConfig(n_ens=100, seed=1)
MODES = {"open": BASE.but(method="open"),
         "EnKF, S R": BASE.but(update="SR"),
         "EnKF, all": BASE.but(update="all")}

def run_and_forecast(par, cfg, **kw):
    out = run_filter(P, E, Q, par, cfg, keep_states=True, **kw)
    F, _ = hindcast(out["X_post"], P, E, par, cfg, LEADS, INIT, **kw)
    return out, F

runs = {m: run_and_forecast(PAR, c) for m, c in MODES.items()}
for m, (out, F) in runs.items():
    print(f"{m:10s} clips {out['clips']}, UH clip {out['uh_clip_mm']:.0f} mm over 15 years")

# %% [markdown]
# ## 2. Scores by lead time
# * **CRPS** of the ensemble, with observation error added to the members
#   first (like with like, lesson 07). Lower is better, units mm/d.
# * **CRPSS** = 1 - CRPS / CRPS_open: the fraction of the open loop's error
#   removed by assimilation (0 = no gain, 1 = perfect).
# * **Persistence** (tomorrow = today's gauge) as a naive benchmark; it is
#   one number, so its CRPS is its absolute error.
#
# **Predict:** at day 1, will the twin's ranking (all > S R > open) hold?
# How fast does the gain fade with lead time?

# %%
def scores(F, seed=9):
    rng = np.random.default_rng(seed)
    rows = []
    for L in range(1, LEADS + 1):
        obs = Q[INIT + L]
        ok = np.isfinite(obs)
        ens = perturb_observation(F[L - 1][ok], rng)
        lo, hi = np.percentile(ens, [5, 95], axis=1)
        rows.append({"lead": L, "CRPS": np.mean(crps_ensemble(ens, obs[ok])),
                     "spread/error": spread_error(ens, obs[ok])["ratio"],
                     "90% cover": np.mean((obs[ok] >= lo) & (obs[ok] <= hi))})
    return pd.DataFrame(rows).set_index("lead")

S = {m: scores(F) for m, (out, F) in runs.items()}
for m in S:
    S[m]["CRPSS"] = 1.0 - S[m]["CRPS"] / S["open"]["CRPS"]
pers = {L: np.nanmean(np.abs(Q[INIT] - Q[INIT + L])) for L in range(1, LEADS + 1)}
crps_tab = pd.DataFrame({m: S[m]["CRPS"] for m in S})
crps_tab["persistence"] = pd.Series(pers)
print("CRPS [mm/d]\n", crps_tab.round(3).to_string())
print("\nCRPSS vs open loop\n", pd.DataFrame({m: S[m]["CRPSS"] for m in S}).round(3).to_string())

fig, ax = plt.subplots(figsize=(5.5, 3.4))
for m, st in (("EnKF, S R", "C1-o"), ("EnKF, all", "C0-s")):
    ax.plot(S[m].index, S[m]["CRPSS"], st, ms=4, label=m)
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("lead time [days]"); ax.set_ylabel("CRPSS vs open loop")
ax.set_title("Hangaroa 2010-2023, hindcasts with observed rain", fontsize=9)
ax.legend(); fig.tight_layout()
fig.savefig(figures_dir() / "11_crpss_by_lead.png", dpi=150)
pd.concat(S, names=["mode"]).to_csv(tables_dir() / "11_scores_by_lead.csv")

# %% [markdown]
# What the numbers say:
# * **Assimilation pays, at every lead.** Updating S and R removes about 28%
#   of the open loop's CRPS at day 1 and still about 14% at day 7. The
#   stores (especially S) remember for days to weeks, so a corrected soil
#   store keeps helping after the routing has emptied.
# * **Persistence is far worse** than any GR4J ensemble here, already at day
#   1, because Hangaroa is flashy and the hindcast knows the rain.
# * **The twin's ranking is reversed at day 1.** Updating S and R beats
#   updating everything (CRPSS about 0.28 against 0.21); from day 3 on the
#   two are the same. Section 3 finds out why.
#
# ## 3. Why does the buffer update help in the twin but not here?
# Two diagnostics: the day-1 CRPS by flow class, and the timing of the
# model's peaks relative to the gauge's peaks.
#
# **Predict:** if the model's flood peak is often a day late, what does a
# filter that edits the UH buffers do on the gauge's peak day, and what
# happens the next day?

# %%
ok1 = np.isfinite(Q[INIT + 1])
q1 = Q[INIT + 1][ok1]
cls = pd.cut(q1, [0, *np.percentile(q1, [50, 90, 99]), np.inf], labels=["<50%", "50-90%", "90-99%", ">99%"])
byclass = {}
rng = np.random.default_rng(9)
for m, (out, F) in runs.items():
    c = crps_ensemble(perturb_observation(F[0][ok1], rng), q1)
    byclass[m] = pd.Series(c).groupby(np.asarray(cls)).mean()
print("day-1 CRPS by observed-flow class\n", pd.DataFrame(byclass).round(2).to_string())

qdet = simulate(P, E, PAR)
sc = np.where((df.index >= "2010-01-01") & np.isfinite(Q))[0]
peaks = []
for i in sc[np.argsort(Q[sc])[::-1]]:
    if all(abs(i - j) > 5 for j in peaks):
        peaks.append(i)
    if len(peaks) == 30:
        break
shift = [int(np.argmax(qdet[i - 2:i + 3])) - 2 for i in peaks]
print("\nmodel peak day minus gauge peak day, 30 largest events:",
      pd.Series(shift).value_counts().sort_index().to_dict())

# %% [markdown]
# * The buffer update loses only in the **high flows** (90-99%), where it is
#   no better than the open loop; in low and medium flows the two modes tie.
# * In the 30 largest events, the model peak falls on the gauge's peak day
#   only 13 times; it is a day late 12 times and a day early 5 times.
#
# Put together: when the model is a day late, on the gauge's peak day the
# filter sees "far too little water" and loads the UH buffers, which release
# that water *tomorrow*, when the gauge is already falling. The forecast
# overshoots. Editing S and R is gentler: R drains slowly and S only acts
# through the next rain. In the twin the timing was perfect by construction,
# so loading the buffers was always right.
#
# Is it a fixed offset between the rain day and the flow day (for example a
# 9 am rainfall day against a midnight flow day)? We checked outside this
# notebook: moving the rain one day earlier and recalibrating gives the same
# KGE (0.864 against 0.868), with X4 absorbing the shift (1.2 to 2.5 days).
# So the timing error varies from event to event (storm timing within the
# day), and a daily model cannot resolve it. Hourly data would be the real
# fix (CAMELS-NZ also provides disaggregated hourly series); a damped buffer
# update is a cheaper one. Both are left for later.
#
# ## 4. Cyclone Gabrielle, forecast by forecast
# Gabrielle hit Hangaroa on 13 to 14 February 2023. Recall from lesson 09
# that the gauge saw more runoff (about 184 mm) than the gridded rainfall
# (about 99 mm) over the event, so every rain-driven forecast will be too low.
#
# **Predict:** which mode gives the best day-1 forecast of the 14 February
# peak? And at day 3?

# %%
days = pd.date_range("2023-02-11", "2023-02-18")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
rows = []
for a, L in zip(ax, (1, 3)):
    for k, (m, (out, F)) in enumerate(runs.items()):
        med, lo, hi = [], [], []
        for d in days:
            b = np.where(INIT == df.index.get_loc(d) - L)[0][0]
            f = F[L - 1, b]
            med.append(np.median(f)); lo.append(np.percentile(f, 5)); hi.append(np.percentile(f, 95))
            if L == 1 or L == 3:
                rows.append({"lead": L, "mode": m, "day": d.date(), "median": np.median(f), "p95": np.percentile(f, 95)})
        x = np.arange(days.size) + (k - 1) * 0.22
        a.errorbar(x, med, yerr=[np.subtract(med, lo), np.subtract(hi, med)], fmt="o", ms=4, capsize=2, label=m)
    a.plot(np.arange(days.size), Q[[df.index.get_loc(d) for d in days]], "k*-", ms=8, label="gauge")
    a.set_xticks(np.arange(days.size)); a.set_xticklabels([f"{d:%d %b}" for d in days], rotation=45)
    a.set_title(f"lead {L} day(s): median and 5-95%", fontsize=9)
ax[0].set_ylabel("Q [mm/d]"); ax[0].legend(fontsize=7)
fig.suptitle("Cyclone Gabrielle at Hangaroa, hindcasts with observed rain", fontsize=10)
fig.tight_layout()
fig.savefig(figures_dir() / "11_gabrielle.png", dpi=150)
gab = pd.DataFrame(rows).pivot_table(index="day", columns=["lead", "mode"], values="median", sort=False)
print(gab.round(1).to_string())

# %% [markdown]
# * **Day 1, peak on 14 February** (gauge about 104 mm/d): open loop about
#   19, S R about 30, all about 50. Here the buffer update is clearly best:
#   the gauge on the 13th (36 mm/d against a forecast of about 7) was a
#   clean signal that much more water was on its way, and that water sits in
#   the buffers. This is the twin's mechanism, working on a real flood.
# * **Day 3**: all modes give about 17. A forecast started on the 11th knew
#   nothing about the storm except the (too low) rain, and no state update
#   can fix rain that has not yet fallen.
# * Every forecast is far below the gauge: the rainfall input is the main
#   error in this event, which is why rainfall bias, not the filter, is the
#   first thing to fix for extreme events.
#
# So "S R or all?" has no single answer: "all" is best when the timing is
# right and the signal is strong (Gabrielle), "S R" is safer on average
# because many events have a one-day timing error.
#
# ## 5. High flows: Brier skill and reliability
# Event: flow above the 95th percentile of 2010-2023 (about 8 mm/d).
# BSS = 1 - BS / BS_climatology, where climatology always forecasts the base rate.

# %%
thr = np.nanpercentile(Q[INIT], 95)
fig, ax = plt.subplots(figsize=(4.2, 4.0))
ax.plot([0, 1], [0, 1], "k:", lw=0.8)
rng = np.random.default_rng(9)
for m, (out, F) in runs.items():
    ens = perturb_observation(F[0][ok1], rng)
    base_rate = np.mean(q1 > thr)
    bss = 1 - brier_score(ens, q1, thr) / (base_rate * (1 - base_rate))
    rel = reliability_curve(ens, q1, thr, n_bins=10)
    print(f"{m:10s} day-1 BSS (Q > {thr:.1f} mm/d) = {bss:.2f}")
    ax.plot(rel["p_mean"], rel["o_freq"], "o-", ms=3, label=m)
ax.set_xlabel("forecast probability"); ax.set_ylabel("observed frequency")
ax.set_title(f"Reliability, day 1, Q > Q95", fontsize=9); ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(figures_dir() / "11_reliability_q95.png", dpi=150)

# %% [markdown]
# Assimilation raises the day-1 Brier skill for high flows (S R the most).
# Read the reliability curve with care: there are few cases in the high
# probability bins, so those points are noisy.
#
# ## 6. Parameter uncertainty from PEST++ IES
# PEST++ IES was run separately on GR4J for 1995-2009 (square-root
# flow, noise inflated for autocorrelation; see
# `results/ies_gr4j/ies_note_21437.md`). Three groups, everything else equal
# (forcing perturbations, seed, R, 100 members):
#
# | group | parameters |
# |---|---|
# | (i) | every member: KGE calibration (73, 1.13, 34.1, 1.23) |
# | (iii) | every member: IES posterior median (245, 1.05, 27.5, 1.36) |
# | (ii) | member j: posterior realisation j (X1-X4 all differ, incl. X4) |
#
# (iii) - (i) is the effect of *where* the parameters are centred (a
# different objective function). (ii) - (iii) is the effect of their *spread*.

# %%
post = pd.read_csv(repo_root() / "results" / "ies_gr4j" / "21437_posterior_par.csv")
theta = post[["X1", "X2", "X3", "X4"]].values
med = np.median(theta, axis=0)
PAR_MED = GR4JParams.from_array(med)
ENS = dict(x1=theta[:, 0], x2=theta[:, 1], x3=theta[:, 2], x4=theta[:, 3])
print("posterior median:", med.round(3))

groups = {"(i) KGE": (PAR, {}), "(iii) IES median": (PAR_MED, {}), "(ii) IES ensemble": (PAR_MED, ENS)}
res = {}
for g, (par, kw) in groups.items():
    for m in ("open", "EnKF, S R"):
        res[(g, m)] = scores(run_and_forecast(par, MODES[m], **kw)[1])
tab = pd.DataFrame({k: v.loc[[1, 3, 7], "CRPS"] for k, v in res.items()}).T
tab.columns = [f"CRPS d{L}" for L in (1, 3, 7)]
tab["cover d1"] = [v.loc[1, "90% cover"] for v in res.values()]
print(tab.round(3).to_string())

# %% [markdown]
# Open loop: the parameter ensemble (ii) is slightly better than a single
# parameter set and covers more observations, as you would hope.
# With the filter, (ii) is clearly *worse* than (iii). Is that a bug in the
# per-member code? No: per-member arrays that all hold the median give
# bit-for-bit the same result as (iii) (checked in `tests/` and outside this
# notebook). Letting one parameter at a time vary showed the culprit: X3.
#
# **Predict:** GR4J's routing outflow depends on R/X3, the fill ratio, not on
# R in mm. Across members with different X3, is R in mm a good predictor of
# the flow? Is R/X3?

# %%
out_ii, _ = run_and_forecast(PAR_MED, MODES["open"], **ENS)
X3m = theta[:, 2]
wet = np.where((df.index >= "2010-01-01") & (out_ii["Q_prior"].mean(1) > np.percentile(out_ii["Q_prior"].mean(1), 75)))[0]
Rpost = out_ii["X_post"][:, 1, :]                       # (T, N) R at the end of each day
c_mm, c_rel = [], []
for t in wet:
    c_mm.append(np.corrcoef(Rpost[t - 1], out_ii["Q_prior"][t])[0, 1])
    c_rel.append(np.corrcoef(Rpost[t - 1] / X3m, out_ii["Q_prior"][t])[0, 1])
print(f"wet days, mean correlation with tomorrow's flow across members: R in mm {np.mean(c_mm):.2f}, R/X3 {np.mean(c_rel):.2f}")

# %% [markdown]
# Across the parameter ensemble, a member with a big routing store holds
# more water but does not necessarily produce more flow. On wet days the
# correlation between R in mm and tomorrow's flow is only about 0.3, against
# about 0.5 for the fill ratio R/X3. The Kalman update of R in mm therefore
# rests on a covariance that mostly reflects parameter differences, and it
# moves R in a misleading direction. The fill ratio is what drives the flow.
#
# Fix: `FilterConfig(relative=True)` updates S/X1 and R/X3 instead of S and
# R. With a single parameter set this is a pure rescaling (identical
# results, a test checks it); with a parameter ensemble it changes the gain.

# %%
for g, (par, kw) in groups.items():
    res[(g, "EnKF, S R, relative")] = scores(run_and_forecast(par, MODES["EnKF, S R"].but(relative=True), **kw)[1])
tab = pd.DataFrame({k: v.loc[[1, 3, 7], "CRPS"] for k, v in res.items()}).T
tab.columns = [f"CRPS d{L}" for L in (1, 3, 7)]
tab["cover d1"] = [v.loc[1, "90% cover"] for v in res.values()]
tab["spread/error d1"] = [v.loc[1, "spread/error"] for v in res.values()]
print(tab.round(3).to_string())
tab.to_csv(tables_dir() / "11_parameter_groups.csv")

# %% [markdown]
# Reading the table (EnKF S R, relative update):
# * (iii) - (i): the IES median is worse than the KGE parameters at every
#   lead. The IES objective (square-root least squares over 15 years) gives
#   parameters that fit the bulk of the flows well but damp the flood peaks
#   (validation KGE 0.53 against 0.71); assimilation recovers part of that
#   but not all.
# * (ii) - (iii): with the relative update, the parameter spread no longer
#   hurts much, but it does not help either: the CRPS is slightly worse at
#   every lead, and the day-1 coverage slightly lower. Daily state updating already absorbs most of what the
#   parameter spread would represent.
# * So in this catchment, for 1 to 7 day forecasts, the parameter *centre*
#   matters more than the parameter *spread*. That is a statement about this
#   catchment and this set-up, not a general law.
#
# ## 7. What we can and cannot claim
# Can claim (Hangaroa, 2010-2023, 100 members, hindcasts with observed rain):
# * a stochastic EnKF updating GR4J's stores reduced the CRPS of 1 to 7 day
#   streamflow hindcasts by about 28% (day 1) to 14% (day 7) relative to an
#   open-loop ensemble, and raised the day-1 Brier skill for high flows;
# * updating the routing buffers helps when timing is right (twin, Gabrielle)
#   but hurts on average at day 1 because of event-to-event timing errors in
#   daily data;
# * with an IES parameter ensemble, the state update must work on fill ratios.
#
# Cannot claim: operational skill (the rain was known), skill at other
# catchments, or anything about sub-daily timing.
#
# **In one sentence:** *On a New Zealand catchment, an EnKF updating GR4J's stores cut the CRPS of 1-7
# day streamflow hindcasts by 14 to 28% against open loop, with observed rain. The twin experiment said
# updating the routing buffers was key; real data showed one-day timing errors make that harmful on
# average, though it was the best option for Cyclone Gabrielle's peak.*
#
# ## Self-check
# <details><summary>1. Why must any skill from these hindcasts be called an upper bound?</summary>
# The rainfall of the next 7 days was the observed one. Real forecasts use rainfall forecasts with much larger
# errors, which dominate beyond a day or two; the state gain we measure would shrink.
# </details>
# <details><summary>2. The S R update beats "all" at day 1 but they tie from day 3. Why?</summary>
# The UH buffers empty within 2 to 3 days (X4 is about 1.2 days), so whatever the filter put there, right or wrong,
# has left the catchment by day 3. Beyond that only S and R, updated equally in both modes, still matter.
# </details>
# <details><summary>3. Why did a parameter ensemble make the filter worse before the relative update?</summary>
# The gain uses cov(R, Q) across members. With different X3, members with more water in R do not produce more
# flow, so that covariance reflects parameter differences, not state error, and the update pushes R the wrong way.
# </details>
# <details><summary>4. For Gabrielle, would a perfect filter have caught the peak at day 3?</summary>
# No. The forecast started before the storm and only had the gridded rain, which was about half the runoff.
# State updating cannot create rain; better rainfall input (or radar nowcasts) is needed.
# </details>
# <details><summary>5. How would you test whether the damped peaks of the IES parameters come from the objective function?</summary>
# Rerun IES with an objective that weights high flows more (no square root, or a KGE-like term), or compare
# the deterministic optima of the two objectives on the validation period.
# </details>
