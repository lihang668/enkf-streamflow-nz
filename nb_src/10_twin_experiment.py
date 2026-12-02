# %% [markdown]
# # 10 Twin experiment: does the filter work, and which states must it update?
#
# **Goals**
# 1. Understand why we test a filter on synthetic data before real data.
# 2. Run the full forecast-analysis loop (`enkfnz.assim.run_filter`) and
#    compare open loop, EnKF and EnSRF.
# 3. Answer the stage 3 question: is it enough to update the two stores
#    S and R (as airGRdatassim's EnKF does), or must the filter also update
#    the unit-hydrograph (UH) buffers?
# 4. Check the result honestly: clipping, bias, and other truth realisations.
#
# **Where this fits.** Lesson 03 wrote the update step, lesson 06 made GR4J
# a state vector, lesson 07 built the spread with perturbed forcing. Here the
# pieces run together for six years of daily cycles.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from enkfnz.assim import FilterConfig, run_filter
from enkfnz.da import ensemble_stats
from enkfnz.data import CALIBRATED_PARAMS, load_forcing
from enkfnz.gr4j import GR4JLayout, GR4JParams, simulate, step_ensemble
from enkfnz.paths import figures_dir, tables_dir
from enkfnz.perturb import AR1LogNormal, obs_error_std, perturb_observation
from enkfnz.verify import crps_ensemble

PAR = GR4JParams.from_array(CALIBRATED_PARAMS[21437])
LAY = GR4JLayout.from_x4(PAR.x4)
print(PAR)
print(f"state vector: S, R, {LAY.n1} UH1 cells, {LAY.n2} UH2 cells -> n_state = {LAY.n_state}")

# %% [markdown]
# ## 1. Why a twin experiment?
# With real data, a poor result can come from many places at once: a bug,
# a wrong error model, model structure error, biased rainfall. In a *twin*
# (or "identical twin") experiment we create the truth ourselves with the
# same model, so:
#
# * we know the true states, not only the true flow, and can score S and R;
# * the model is perfect by construction, so if the filter does not help
#   here, it will not help on real data either;
# * if it does help, we still have to show it on real data (lesson 11),
#   because real errors are larger and not Gaussian.
#
# **The design.** The filter is given the observed CAMELS-NZ rainfall and PET.
# The truth used rainfall that differs from what was observed by one unknown
# realisation of the same AR(1) log-normal error that the members use
# (sigma = 0.3, phi = 0.6; PET sigma = 0.1). So the filter's error model is
# exactly right, which is the most favourable case.
#
#     P_true(t) = P_obs(t) * m_true(t)        filter sees P_obs only
#     Q_true    = GR4J(P_true, E_true)        true states S, R, UH too
#     y(t)      = Q_true(t) + N(0, (0.05 + 0.1 Q_true)^2)   synthetic gauge
#
# Period: 2009 to 2014 (2009 is spin-up, 2010 to 2014 is scored).

# %%
df = load_forcing(21437).loc["2009-01-01":"2014-12-31"]
P_obs, E_obs = df.P.values, df.E.values
SCORE = df.index >= "2010-01-01"

def make_truth(seed):
    """Return (P_true, E_true, Q_true, true states, synthetic observations)."""
    rng = np.random.default_rng(seed)
    tp = AR1LogNormal(1, 0.3, 0.6, rng)       # one hidden "member": the truth
    te = AR1LogNormal(1, 0.1, 0.9, rng)
    P_true = P_obs * np.array([tp.sample()[0] for _ in P_obs])
    E_true = E_obs * np.array([te.sample()[0] for _ in E_obs])
    Q_true, st = simulate(P_true, E_true, PAR, return_states=True)
    y = perturb_observation(Q_true, rng)       # a = 0.05, b = 0.10 as in the filter
    return P_true, E_true, Q_true, st, y

P_true, E_true, Q_true, ST, Y = make_truth(2026)
print(f"rain: truth / observed over 2009-2014 = {P_true.sum() / P_obs.sum():.3f}")
print(f"mean true flow (scored) {Q_true[SCORE].mean():.2f} mm/d, max {Q_true[SCORE].max():.1f} mm/d")

# %% [markdown]
# ## 2. The filter loop
# Open `src/enkfnz/assim.py` and read `run_filter`. Each day:
# 1. **forecast**: every member steps with its own perturbed rain and PET;
#    the flow it produces, `Q_prior[t]`, is its prediction of today's gauge;
# 2. **analysis**: update the end-of-day states with today's observation;
# 3. **clip** states to physical ranges and count the clips.
#
# `Q_prior` is made *before* the filter sees that day's observation, using
# the analysis of the previous day. So it is an honest 1-day-ahead forecast
# (with known rain), and it is what we score. Scoring the analysis against
# the same observation it was fitted to would flatter the filter.
#
# A `FilterConfig` holds every setting; `cfg.but(...)` changes one field.
# The same `seed` gives every configuration the same rainfall ensemble, so
# differences between runs come from the method, not from luck.

# %%
BASE = FilterConfig(n_ens=50, seed=1)
print(BASE)

def score(out, Q_true, st):
    """Verification of the 1-day-ahead flow ensemble against the truth."""
    Qp, qt = out["Q_prior"][SCORE], Q_true[SCORE]
    top = qt > np.percentile(qt, 95)          # the 5% highest flows
    m = Qp.mean(axis=1)
    rmse = np.sqrt(np.mean((m - qt) ** 2))
    spread = np.sqrt(np.mean(Qp.var(axis=1, ddof=1)))
    return {
        "Q rmse": rmse,
        "Q rmse top 5%": np.sqrt(np.mean((m[top] - qt[top]) ** 2)),
        "spread": spread,
        "CRPS": np.mean(crps_ensemble(Qp, qt)),
        "flow bias %": 100 * (m.sum() - qt.sum()) / qt.sum(),
        "S rmse": np.sqrt(np.mean((out["S"][SCORE] - st["S"][SCORE]) ** 2)),
        "R rmse": np.sqrt(np.mean((out["R"][SCORE] - st["R"][SCORE]) ** 2)),
        "UH clips": out["clips"]["UH_low"],
        "UH clip mm": out["uh_clip_mm"],
    }

# %% [markdown]
# ## 3. Four runs
# * **open**: no assimilation (lesson 07);
# * **EnKF, S R**: stochastic EnKF, update only S and R;
# * **EnKF, all**: stochastic EnKF, update S, R and the UH buffers;
# * **EnSRF, all**: square-root filter, all states.
#
# **Predict** before running:
# 1. Will the EnKF beat the open loop on the 1-day forecast? By how much?
# 2. Updating S and R only, or everything: which is better, and why?
# 3. EnKF versus EnSRF with 50 members and one observation per day: big
#    difference or small?

# %%
CONFIGS = {
    "open": BASE.but(method="open"),
    "EnKF, S R": BASE.but(method="enkf", update="SR"),
    "EnKF, all": BASE.but(method="enkf", update="all"),
    "EnSRF, all": BASE.but(method="ensrf", update="all"),
}
runs = {name: run_filter(P_obs, E_obs, Y, PAR, cfg) for name, cfg in CONFIGS.items()}
table = pd.DataFrame({name: score(out, Q_true, ST) for name, out in runs.items()}).T
table.round(3)

# %% [markdown]
# What to read in the table (seed 2026):
# * **Open loop to EnKF S R**: the 1-day RMSE falls by roughly a fifth, and
#   the state errors fall a lot (S about halved, R to a third). Updating the
#   stores clearly works for the *stores*.
# * **S R to all**: the flow RMSE falls much further (about 35 to 40% below
#   open loop), and most of the extra gain is in the highest flows. The S and
#   R errors are almost unchanged: the extra skill comes from the buffers.
# * **EnKF versus EnSRF**: practically the same. With one scalar observation
#   per day and 50 members, the sampling noise of the perturbed observations
#   is small. The square-root filter matters more with many observations or
#   small ensembles (lesson 03).
# * **Spread versus RMSE**: close to each other in every run. The filter is
#   neither over- nor under-confident here, as it should be in a perfect twin.
#
# ## 4. A flood, day by day
# **Predict:** on the rising limb of a flood, where in the state vector is the
# water that will reach the outlet tomorrow?

# %%
peak = int(np.argmax(np.where(SCORE, Q_true, -1)))
win = slice(peak - 6, peak + 9)
d = df.index[win]
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
for a, name in zip(ax, ["open", "EnKF, S R", "EnKF, all", "EnSRF, all"]):
    lo, hi = np.percentile(runs[name]["Q_prior"][win], [5, 95], axis=1)
    a.fill_between(d, lo, hi, color="C0", alpha=0.3, label="1-day forecast 5-95%")
    a.plot(d, runs[name]["Q_prior"][win].mean(1), "C0", lw=1.2, label="forecast mean")
    a.plot(d, Q_true[win], "k", lw=1.2, label="truth")
    a.plot(d, Y[win], "r.", ms=6, label="observation")
    a.set_title(name)
    a.tick_params(axis="x", rotation=45)
ax[0].set_ylabel("Q [mm/d]")
ax[0].legend(fontsize=7)
fig.suptitle(f"Largest flood in the scored period ({df.index[peak]:%d %b %Y}), twin experiment", fontsize=10)
fig.tight_layout()
fig.savefig(figures_dir() / "10_twin_flood_event.png", dpi=150)
print(f"day before the peak: observed rain {P_obs[peak - 1]:.0f} mm, true rain {P_true[peak - 1]:.0f} mm")

# %% [markdown]
# Two things to see in the figure:
# * **The rising day is missed by every run.** That day's error comes from
#   that day's rain, and no earlier observation can know about it. Data
#   assimilation corrects what is already in the catchment; it cannot
#   foresee rain (that is the job of the rainfall forecast).
# * **The peak day is where the runs differ.** Having seen the rising-day
#   gauge, "all" forecasts the peak well; "S R" stays far too low; the open
#   loop has no way to know.
#
# ## 5. Why: the Kalman gain, row by row
# The update of state row i is $K_i\,(y - \bar Y)$ with
# $K_i = \mathrm{cov}(x_i, Y) / (\mathrm{var}(Y) + r)$ (lesson 03). A state
# variable can only be corrected if, *in the ensemble*, it co-varies with
# today's flow.
#
# Below we rebuild the prior ensemble on three days (the rising limb, the
# peak, a dry day), compute K for each row by hand, and print the increment.
#
# **Predict:** on the rising limb, which rows get a large gain? On a dry day?

# %%
ref = run_filter(P_obs, E_obs, Y, PAR, CONFIGS["EnKF, all"], keep_states=True)
names = ["S", "R"] + [f"uh1[{i}]" for i in range(LAY.n1)] + [f"uh2[{i}]" for i in range(LAY.n2)]

def gain_on_day(t, seed=5):
    """Prior ensemble for day t (from the analysis of day t-1), then K by row."""
    rng = np.random.default_rng(seed)
    pp, pe = AR1LogNormal(50, 0.3, 0.6, rng), AR1LogNormal(50, 0.1, 0.9, rng)
    Xf, q = step_ensemble(ref["X_post"][t - 1], P_obs[t] * pp.sample(), E_obs[t] * pe.sample(), PAR)
    r = obs_error_std(Y[t]) ** 2
    _, A = ensemble_stats(Xf)
    b = q - q.mean()
    N = q.size
    K = (A @ b / (N - 1)) / (b @ b / (N - 1) + r)
    inc = K * (Y[t] - q.mean())
    return pd.DataFrame({"prior mean": Xf.mean(1), "K": K, "increment": inc}, index=names), q.mean()

q20 = np.percentile(Q_true[SCORE], 20)
dry = int(np.argmin(np.where(SCORE, np.abs(Q_true - q20), np.inf)))
for label, t in [("rising limb (day before peak)", peak - 1), ("peak", peak), ("dry day", dry)]:
    g, qbar = gain_on_day(t)
    print(f"\n{label}, {df.index[t]:%Y-%m-%d}: forecast {qbar:.2f}, observed {Y[t]:.2f} mm/d")
    print(g.round(3).T.to_string())

# %% [markdown]
# What we found (seed 2026, April 2011 flood): on the rising limb the gauge
# read about twice the forecast, because the observed rain (73 mm) missed
# much of the true rain (121 mm). The gain is about 0.7 on `uh1[0]` and 0.5
# on `uh1[1]`, but below 0.1 on S and R, so the filter put about 37 mm into
# the UH1 buffer and less than 4 mm into the two stores.
#
# That is the whole story of this lesson. In GR4J, the water of a flood that
# is already on its way sits in the UH buffers (lesson 06: R never rose far
# above X3). A filter that may only touch S and R can add a little to R, and
# R drains slowly, so it cannot deliver tomorrow's missing flood water. The
# same reason explains why airGRdatassim's EnKF (Prod and Rout only) was close
# to the open loop on Hangaroa (lesson 09, R cross-checks), while its particle filter,
# which resamples whole members including their buffers, did better.
#
# On the dry day all buffers are empty, so their gain is zero and only S and R
# can change; the innovation is tiny anyway.
#
# ## 6. Honesty checks
# **(a) Clipping.** Updating the buffers pushes some of them slightly below
# zero (mostly cells that hold almost nothing), and `clip_states` sets them
# back to zero. Clipping a negative value *adds* water. Could that be the
# real reason the "all" run looks better? Look at the "UH clip mm" and
# "flow bias %" columns.

# %%
total = Q_true[SCORE].sum()
for name in ("EnKF, all", "EnSRF, all"):
    print(f"{name}: {table.loc[name, 'UH clips']:.0f} clips, {table.loc[name, 'UH clip mm']:.1f} mm added "
          f"over 6 years (total true flow in the scored years {total:.0f} mm); flow bias {table.loc[name, 'flow bias %']:.1f}%")

# %% [markdown]
# A few millimetres in six years, against thousands of millimetres of flow,
# and the flow bias is not positive. Clipping is frequent but tiny, so it is
# not the source of the skill. It is still worth reporting.
#
# Note also that the filter runs have a small negative flow bias (about -2%)
# that the open loop does not have. A linear update of a bounded, skewed
# store (S near empty, clipped at zero) is one candidate; we have not proven
# the cause. Keep an eye on it with real data.
#
# **(b) One truth is one sample.** Repeat with five different truth
# realisations (different hidden rainfall errors, different filter seeds).

# %%
rows = []
for k in range(5):
    Pt, Et, Qt, st, y = make_truth(100 + k)
    for name, cfg in CONFIGS.items():
        out = run_filter(P_obs, E_obs, y, PAR, cfg.but(seed=10 + k))
        s = score(out, Qt, st)
        rows.append({"truth": k, "config": name, "Q rmse": s["Q rmse"], "flow bias %": s["flow bias %"]})
rob = pd.DataFrame(rows).pivot(index="truth", columns="config", values="Q rmse")[list(CONFIGS)]
rob["gain S R %"] = 100 * (1 - rob["EnKF, S R"] / rob["open"])
rob["gain all %"] = 100 * (1 - rob["EnKF, all"] / rob["open"])
print(rob.round(3).to_string())
summary = table.copy()
summary.to_csv(tables_dir() / "10_twin_summary.csv")
rob.to_csv(tables_dir() / "10_twin_robustness.csv")

# %% [markdown]
# In every realisation the ranking is the same: open loop, then S R, then
# all. Averaged over the five, updating S and R reduces the 1-day RMSE by
# roughly 10 to 15%, updating everything by roughly 30%. The size of the gain
# varies with the truth (how badly the rain was observed in the big events),
# the ranking does not.
#
# ## 7. What the twin does not tell us
# * The model here is perfect and the rain error has exactly the assumed
#   statistics. On real data neither is true: GR4J has structural error, and
#   the gridded rainfall can be biased in a storm (Gabrielle: the gauge saw
#   more runoff than the catchment rainfall). Expect smaller gains (lesson 11).
# * The forecast here is 1 day ahead with known rain. Over 1 to 7 days the
#   value of a corrected state fades as new rain dominates; the buffers empty
#   within about 2 to 3 days (X4 = 1.2 days), the stores remember longer.
#   Lesson 11 measures this.
# * We updated the buffers with a linear, Gaussian update. It works here
#   because flood-time buffers are large and well correlated with Q. Near
#   zero the ensemble is skewed, which is where the clips come from.
#
# **In one sentence:** *In a twin experiment on a New Zealand catchment, updating only GR4J's two
# stores gave a modest gain over open loop, while also updating the unit-hydrograph buffers cut the
# 1-day forecast error by about a third, because in a flood the water already on its way sits in
# the routing buffers, not in the stores.*
#
# ## Self-check
# <details><summary>1. Why score Q_prior and not the flow after the update?</summary>
# The analysis has already seen today's observation; comparing it with the same observation measures
# the fit, not forecast skill. Q_prior is made from yesterday's analysis and today's (perturbed) rain only.
# </details>
# <details><summary>2. The S R run improves S and R almost as much as the all run. Why is its flow so much worse?</summary>
# Tomorrow's flood flow comes mostly out of the UH buffers, not out of the stores. Correct stores give
# better flow a few days later and in recessions; the next-day flood peak needs the buffer correction.
# </details>
# <details><summary>3. On the dry day the gain on S was large, yet S hardly changed. How?</summary>
# The increment is K times the innovation. On a dry day the innovation is a few hundredths of a mm/d,
# so even a large gain gives a tiny change. A large gain only says "if the flow were off, S would take
# most of the blame".
# </details>
# <details><summary>4. Why give the truth a rain error drawn from the filter's own error model?</summary>
# It is the fair, best-case test of the method: any failure is then due to the filter (or a bug), not to a
# wrong error model. Real data will add error-model mismatch, which is lesson 11's job to expose.
# </details>
# <details><summary>5. A colleague says: "EnKF and EnSRF gave the same RMSE, so the square-root filter is pointless". Do you agree?</summary>
# Only for this set-up (one observation per day, 50 members). The perturbed observations add sampling noise
# of order 1/sqrt(N) to the analysis spread; it matters more with few members or many observations per cycle.
# </details>
