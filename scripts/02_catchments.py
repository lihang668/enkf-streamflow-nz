# %% [markdown]
# # Stage 2: choosing catchments in CAMELS-NZ
#
# Steps
# 1. Hard filters (data exist, natural flow, no snow, 100-1000 km2, complete record).
# 2. Calibrate GR4J on a shortlist and keep catchments where it validates well.
# 3. Look closely at the chosen catchment: hydrograph, flow duration curve,
#    seasonal regime, and the Cyclone Gabrielle event (February 2023).
#
# Data: set CAMELS_NZ_ROOT, or edit ROOT below. The zips are read directly.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from enkfnz.calibrate import calibrate_gr4j
from enkfnz.data import CamelsNZ, default_root
from enkfnz.gr4j import simulate
from enkfnz.selection import calibration_check, screen

ROOT = default_root()
REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "results" / "figures"
TAB = REPO / "results" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

ds = CamelsNZ(ROOT)
attrs = ds.attributes()

# The catchment used for the minimum viable version, and a backup.
STATION = 21437   # Hangaroa at Doneraille Park
BACKUP = 16502    # Motu at Waitangirua

# %% [markdown]
# ## 1. Hard filters

# %%
survivors, log = screen(ds)
for label, n in log:
    print(f"{label:48s}{n:4d}")
survivors[["name", "lat", "lon", "uparea", "P_annual", "QP", "missing_frac"]].to_csv(
    TAB / "02_screened_catchments.csv")

# %% [markdown]
# ## 2. GR4J calibration check on a shortlist
#
# Shortlist: eastern North Island (ENSO-sensitive, Gabrielle region),
# Canterbury foothills, and the West Coast. About 25 s per catchment; the
# result is cached in results/tables.

# %%
SHORTLIST = [23207, 21437, 23104, 21409, 23019, 23106, 16502, 15901,   # east North Island
             66204, 69618, 69505, 68001,                               # Canterbury
             91407, 52003, 93206]                                      # West Coast / NW Nelson
cache = TAB / "02_calibration_check.csv"
if cache.exists():
    cc = pd.read_csv(cache, index_col="sid")
else:
    cc = calibration_check(ds, SHORTLIST)
    cc.to_csv(cache)
print(cc.round(3).sort_values("kge_val", ascending=False).to_string())

# %% [markdown]
# Reading the table:
# * KGE drops from calibration to validation everywhere; a drop of 0.1-0.2 is
#   normal, a collapse (Mangaone 23019: 0.86 -> 0.20) disqualifies.
# * X2 > 0 (net water import) in almost every catchment, and X1 sometimes at
#   its lower bound of 10 mm: GR4J needs extra water or a very small soil
#   store. A plausible cause is that the gridded rainfall (VCSN) under-catches
#   in hill country; worth keeping in mind when interpreting the EnKF.

# %%
# Label offsets (points) for gauges that sit close together.
OFFSETS = {16502: (4, 4), 15901: (-62, 4), 23104: (-75, 6), 23106: (-72, -10),
           23019: (5, -2), 21409: (5, -6), 66204: (5, 2), 68001: (5, -8)}
fig, ax = plt.subplots(figsize=(5.5, 7))
ax.scatter(attrs.lon, attrs.lat, s=6, color="0.8", label="all CAMELS-NZ gauges")
ax.scatter(survivors.lon, survivors.lat, s=12, color="C0", label="pass hard filters")
for sid, r in cc.iterrows():
    a = attrs.loc[sid]
    good = r.kge_val >= 0.65
    ax.scatter(a.lon, a.lat, s=40, facecolor="C2" if good else "none",
               edgecolor="C2" if good else "C3", zorder=3)
    ax.annotate(f"{a['name'].split(' at ')[0]} ({r.kge_val:.2f})", (a.lon, a.lat),
                fontsize=6.5, xytext=OFFSETS.get(sid, (3, 2)), textcoords="offset points")
sel = attrs.loc[STATION]
ax.scatter(sel.lon, sel.lat, s=120, marker="*", color="k", zorder=4, label="selected")
ax.set_aspect(1.3)
ax.set_xlabel("longitude")
ax.set_ylabel("latitude")
ax.set_title("Shortlist: validation KGE in brackets\n(green >= 0.65, red outline < 0.65)", fontsize=9)
ax.legend(fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "02_catchment_map.png", dpi=150)

# %% [markdown]
# ## 3. The selected catchment

# %%
df = ds.load_daily(STATION)
a = attrs.loc[STATION]
print(f"{STATION} {a['name']}: {a.uparea:.0f} km2, mean elevation {a.elevation:.0f} m, "
      f"land cover {a.LANDCOVER}, climate zone {a['Climate Zone']}")
print(f"flow record {df.Q.first_valid_index():%Y-%m-%d} to {df.Q.last_valid_index():%Y-%m-%d}")

# Calibrate once here (same periods as the check) for the plots below.
cal = df.loc["1994-01-01":"2009-12-31"]
params, k_cal = calibrate_gr4j(cal.P.values, cal.E.values, cal.Q.values, warmup=365,
                               maxiter=60, popsize=10)
full = df.loc["1994-01-01":"2023-12-31"].copy()
full["Qsim"] = simulate(full.P.values, full.E.values, params)
print(params, f"KGE cal {k_cal:.3f}")

# %%
fig, axes = plt.subplots(2, 2, figsize=(11, 7))

ax = axes[0, 0]
ax.plot(full.index, full.Q, "k", lw=0.5, label="observed")
ax.plot(full.index, full.Qsim, "C1", lw=0.5, alpha=0.8, label="GR4J")
ax.axvspan(pd.Timestamp("1995-01-01"), pd.Timestamp("2009-12-31"), color="C0", alpha=0.08,
           label="calibration")
ax.set_yscale("log")
ax.set_ylabel("Q [mm/day]")
ax.legend(fontsize=7)
ax.set_title("Daily flow (shaded: calibration, after: validation)", fontsize=9)

ax = axes[0, 1]
for col, c, lab in [("Q", "k", "observed"), ("Qsim", "C1", "GR4J")]:
    v = np.sort(full.loc["2010":, col].dropna().values)[::-1]
    ax.plot(np.linspace(0, 100, v.size), v, color=c, label=lab)
ax.set_yscale("log")
ax.set_xlabel("exceedance [%]")
ax.set_ylabel("Q [mm/day]")
ax.set_title("Flow duration curve, validation period", fontsize=9)
ax.legend(fontsize=7)

ax = axes[1, 0]
m = full.loc["1995":"2023"].groupby(full.loc["1995":"2023"].index.month).mean()
ax.bar(m.index - 0.2, m.P, width=0.4, color="C0", label="P")
ax.bar(m.index + 0.2, m.E, width=0.4, color="C8", label="PET")
ax.plot(m.index, m.Q, "k-o", ms=3, label="Q obs")
ax.plot(m.index, m.Qsim, "C1-o", ms=3, label="Q GR4J")
ax.set_xticks(range(1, 13))
ax.set_xlabel("month")
ax.set_ylabel("mm/day")
ax.set_title("Seasonal regime: winter-wet, summer PET > P", fontsize=9)
ax.legend(fontsize=7)

ax = axes[1, 1]
ev = full.loc["2023-02-08":"2023-02-22"]
ax.bar(ev.index, ev.P, color="C0", alpha=0.6, label="P (catchment mean)")
ax.plot(ev.index, ev.Q, "k-o", ms=3, label="Q observed")
ax.plot(ev.index, ev.Qsim, "C1-o", ms=3, label="Q GR4J (open loop)")
ax.set_title("Cyclone Gabrielle, Feb 2023", fontsize=9)
ax.set_ylabel("mm/day")
ax.tick_params(axis="x", labelrotation=45, labelsize=7)
ax.legend(fontsize=7)
fig.suptitle(f"{a['name']} ({STATION}), {a.uparea:.0f} km2")
fig.tight_layout()
fig.savefig(FIG / "02_selected_catchment.png", dpi=150)

# %%
ev = full.loc["2023-02-12":"2023-02-17"]
print(ev[["P", "Q", "Qsim"]].round(1))
print(f"event totals 12-17 Feb: P {ev.P.sum():.0f} mm, Q obs {ev.Q.sum():.0f} mm, "
      f"Q GR4J {ev.Qsim.sum():.0f} mm")

# %% [markdown]
# Observed runoff during Gabrielle exceeds the catchment rainfall in the
# forcing data. Either the gridded rainfall misses much of the storm, or the
# extrapolated rating curve overestimates the peak flow (or both). No model
# driven by this rainfall can reproduce the peak. Assimilating flow can only
# correct the states once the rise is observed. This is an honest limit of
# state updating, and a good test case to discuss.
#
# Timing note: correlation between daily rainfall and the next rise in flow is
# about equal at lag 0 and lag 1 day in all shortlisted catchments. Daily
# rainfall totals straddle two calendar days of flow; GR4J absorbs this with
# X4 ~ 1.1-1.3 days. No shift is applied.

# %%
if __name__ == "__main__":
    plt.show()
