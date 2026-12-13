"""
PDM, the Probability Distributed Model (Moore 1985, 2007), daily version.

The PDM is the rainfall-runoff model behind many UK flood forecasting
systems. Its central idea: the catchment is a population of small soil
stores whose capacities c follow a probability distribution. A store
overflows (makes direct runoff) once it is full, so the fraction of the
catchment producing runoff grows as the catchment wets up. This gives
saturation-excess runoff without a spatial grid.

This module implements the configuration commonly used in practice
(Moore 2007, sections 2-3):

          fc * P (rain)          E (potential evaporation)
              |                     |
    +---------v---------------------v-----------------+
    | soil S1: a population of stores, capacities c  |   S1 = mean storage [mm]
    | ~ Pareto(cmin, cmax, b). Stores with c < C*    |   C* = critical capacity:
    | are full and pass rain straight through.       |   every store smaller than
    +------+-----------------------+-----------------+   C* is full
           | direct runoff V       | drainage d = (S1 - St)^bg / kg
           v                       v
    surface store S2a (k1)    groundwater store S3
           |                  q_b = S3^3 / kb  (cubic)
    surface store S2b (k2)         |
           |  q_s                  |
           +----------> Q = q_s + q_b  [mm/day]

Actual evaporation: Ea = E * (1 - ((Smax - S1) / Smax)^be).
Names follow Moore (2007): S1 soil, S2 surface storage (here the cascade of
two linear stores S2a, S2b), S3 groundwater.

Parameters (PDMParams), as in Moore (2007, Table 1), with time in days
    fc    rainfall factor [-]: multiplies the catchment rainfall. Plays the role
          of GR4J's exchange term X2 in absorbing a systematic rainfall bias.
    cmin, cmax  minimum and maximum store capacity [mm]
    b     shape of the Pareto distribution [-] (b = 0: all stores equal;
          b = 1: uniform; large b: many small stores, runoff starts early)
    be    evaporation exponent [-]
    kg    drainage time constant [day * mm^(bg-1)]
    bg    drainage exponent [-]
    st    drainage threshold [mm]: no drainage below this storage
    k1, k2  time constants of the two surface stores [day]
    kb    baseflow time constant [day * mm^2]: q_b = S3^3 / kb

State variables (what the EnKF can update), state vector rows:
    0  S1   soil storage [mm], 0 <= S1 <= Smax
    1  S2a  surface store 1 [mm], >= 0
    2  S2b  surface store 2 [mm], >= 0
    3  S3   groundwater store [mm], >= 0
Unlike GR4J's unit-hydrograph buffers, all fast water sits in real stores
with a simple law, so every state is physically meaningful.

Daily time step and numerical choices
    In UK forecasting systems the PDM usually runs at 15-minute to hourly steps. Here the
    step is one day, to match CAMELS-NZ daily data and GR4J. Within a day:
    1. losses (Ea, d) are computed from the start-of-day storage S1
       (Moore 2007, Eqs. 8, 10) and limited so they cannot exceed the water
       available;
    2. net input pi = fc*P - Ea - d (Eq. 14) moves the critical capacity C*
       and gives the direct runoff V exactly (Eqs. 6, 16, 17, 20);
    3. each surface store is a linear reservoir with constant inflow over the
       day, solved exactly; store 2 receives the day-mean outflow of store 1;
    4. the cubic groundwater store is advanced with the trapezoidal rule
       (implicit, second order), solved by Newton iteration.
    Outflows are day-mean volumes, computed as inflow minus storage change,
    so the water balance closes to rounding error (tests/test_pdm.py).
    Moore (2007) instead uses a discrete transfer function for the surface
    cascade (Eqs. 26-27) and an approximate recursive solution for the cubic
    store (Eq. 24), and reports end-of-interval flows. Both schemes approximate
    the same storage equations; day-mean volumes suit daily gauged data.

Two versions, like gr4j.py:
    simulate(...)       scalar, plain Python floats, for one run;
    step_ensemble(...)  vectorised over members (and per-member parameters),
                        for the filter and for population-based calibration.
A test asserts that they agree.

Reference: Moore, R. J. (2007). The PDM rainfall-runoff model. Hydrology
and Earth System Sciences 11, 483-499.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace

import numpy as np

__all__ = [
    "PDMParams",
    "N_STATE",
    "STATE_NAMES",
    "smax",
    "storage_from_cstar",
    "cstar_from_storage",
    "simulate",
    "init_state",
    "prepare_params",
    "step_ensemble",
    "clip_states",
    "water_balance",
]

N_STATE = 4  # rows: S1, S2a, S2b, S3
I_S1, I_S2A, I_S2B, I_S3 = 0, 1, 2, 3
STATE_NAMES = ("S1", "S2a", "S2b", "S3")


@dataclass(frozen=True)
class PDMParams:
    """PDM parameters (time in days). Fixed parameters default to common practice."""

    cmax: float
    b: float
    kg: float
    k1: float
    k2: float
    kb: float
    fc: float = 1.0
    cmin: float = 0.0
    be: float = 2.0
    bg: float = 1.0
    st: float = 0.0

    # The seven parameters estimated in calibration, in this order.
    FREE = ("fc", "cmax", "b", "kg", "k1", "k2", "kb")

    def free_array(self) -> np.ndarray:
        return np.array([getattr(self, k) for k in self.FREE], dtype=float)

    @classmethod
    def from_free(cls, a, **fixed) -> "PDMParams":
        return cls(**dict(zip(cls.FREE, (float(v) for v in a))), **fixed)

    def but(self, **kw) -> "PDMParams":
        return replace(self, **kw)

    def as_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


# ---------------------------------------------------------------------------
# The probability-distributed soil store (works on floats and on arrays)
# ---------------------------------------------------------------------------
def smax(cmin, cmax, b):
    """Total storage when every store is full: the mean capacity (Moore 2007, Eq. 9)."""
    return (b * cmin + cmax) / (b + 1.0)


def storage_from_cstar(c, cmin, cmax, b):
    """Mean storage S1 when all stores with capacity below C* = c are full.

    S1 = c                                                        for c <= cmin
    S1 = cmin + (Smax - cmin) [1 - ((cmax - c)/(cmax - cmin))^(b+1)]  otherwise
    With cmin = 0 this is Moore (2007) Eq. 20b.
    """
    c = np.asarray(c, dtype=float)
    sm = smax(cmin, cmax, b)
    span = np.maximum(cmax - cmin, 1e-12)
    frac = np.clip((cmax - c) / span, 0.0, 1.0)
    s = cmin + (sm - cmin) * (1.0 - frac ** (b + 1.0))
    return np.where(c <= cmin, c, s)


def cstar_from_storage(s, cmin, cmax, b):
    """Inverse of storage_from_cstar: critical capacity C* for a storage S1 (Eq. 20c)."""
    s = np.asarray(s, dtype=float)
    sm = smax(cmin, cmax, b)
    rel = np.clip((sm - s) / np.maximum(sm - cmin, 1e-12), 0.0, 1.0)
    c = cmax - (cmax - cmin) * rel ** (1.0 / (b + 1.0))
    return np.where(s <= cmin, s, c)


# ---------------------------------------------------------------------------
# Scalar model (one run)
# ---------------------------------------------------------------------------
def _cubic_step(s3, inflow, kb):
    """One day of dS3/dt = inflow - S3^3 / kb with the trapezoidal rule (scalar).

    Solves x = s3 + inflow - (s3^3 + x^3) / (2 kb) for the end-of-day storage x
    by Newton iteration. Second-order accurate and unconditionally stable; the
    day's outflow is then inflow - (x - s3), so no water is lost or created.
    """
    a = 0.5 / kb
    rhs = s3 + inflow - a * s3 * s3 * s3
    if rhs <= 0.0:
        return 0.0
    x = rhs if s3 <= 0.0 else min(s3, rhs)
    for _ in range(60):
        g = x + a * x * x * x - rhs
        x_new = x - g / (1.0 + 3.0 * a * x * x)
        if x_new <= 0.0:
            x_new = 0.5 * x
        if abs(x_new - x) <= 1e-13 * (1.0 + x):
            return x_new
        x = x_new
    return x


def default_initial_state(params: PDMParams, q0: float = 1.0) -> tuple[float, float, float, float]:
    """S1 at half of Smax, empty surface stores, S3 giving a baseflow of q0 [mm/day]."""
    sm = smax(params.cmin, params.cmax, params.b)
    return 0.5 * sm, 0.0, 0.0, (q0 * params.kb) ** (1.0 / 3.0)


def simulate(
    P: np.ndarray,
    E: np.ndarray,
    params: PDMParams,
    state0: tuple[float, float, float, float] | None = None,
    return_all: bool = False,
):
    """Run the PDM over a daily series, plain Python floats.

    Parameters
    ----------
    P, E : daily rainfall and potential evaporation [mm/day].
    params : PDMParams.
    state0 : (S1, S2a, S2b, S3) at the start [mm]; default
        `default_initial_state`. Discard a warm-up year, as for GR4J.
    return_all : if True, also return a dict of daily fluxes and end-of-day
        states (for tests, plots and the water balance).

    Returns
    -------
    Q : (T,) simulated flow [mm/day] (day-mean).
    (optionally) dict with fluxes "qs", "qb", "ea", "d", "V", "rain" (fc*P),
        end-of-day states "S1", "S2a", "S2b", "S3", and "state0".
    """
    p = params
    cmin, cmax, b, be = p.cmin, p.cmax, p.b, p.be
    sm = smax(cmin, cmax, b)
    span = cmax - cmin
    e1 = math.exp(-1.0 / p.k1)
    e2 = math.exp(-1.0 / p.k2)
    s1, s2a, s2b, s3 = default_initial_state(p) if state0 is None else map(float, state0)
    st0 = (s1, s2a, s2b, s3)

    P = np.asarray(P, dtype=float)
    E = np.asarray(E, dtype=float)
    T = P.size
    Q = np.empty(T)
    if return_all:
        out = {k: np.empty(T) for k in ("qs", "qb", "ea", "d", "V", "rain") + STATE_NAMES}

    for t in range(T):
        rain = p.fc * P[t]

        # 1. losses from the start-of-day storage, limited to the water available
        ea = E[t] * (1.0 - ((sm - s1) / sm) ** be)               # Eq. 8
        d = (s1 - p.st) ** p.bg / p.kg if s1 > p.st else 0.0     # Eq. 10
        loss = ea + d
        avail = s1 + rain
        if loss > avail:
            f = avail / loss
            ea *= f
            d *= f
        pi = rain - ea - d                                        # Eq. 14

        # 2. soil store: move the critical capacity, direct runoff V
        if pi > 0.0:
            if s1 <= cmin:
                c = s1
            else:
                c = cmax - span * ((sm - s1) / (sm - cmin)) ** (1.0 / (b + 1.0))
            c_new = min(c + pi, cmax)                             # Eq. 5, capped
            if c_new <= cmin:
                s1_new = c_new
            else:
                s1_new = cmin + (sm - cmin) * (1.0 - ((cmax - c_new) / span) ** (b + 1.0))
            V = pi - (s1_new - s1)                                # Eqs. 16-17, 20d
            if V < 0.0:          # rounding only
                V = 0.0
                s1_new = s1 + pi
        else:
            s1_new = max(s1 + pi, 0.0)                            # Eq. 15
            V = 0.0
        s1 = s1_new

        # 3. two linear surface stores in series (exact for constant inflow)
        s2a_new = V * p.k1 + (s2a - V * p.k1) * e1
        o1 = V - (s2a_new - s2a)
        s2a = s2a_new
        s2b_new = o1 * p.k2 + (s2b - o1 * p.k2) * e2
        qs = o1 - (s2b_new - s2b)
        s2b = s2b_new

        # 4. cubic groundwater store
        s3_new = _cubic_step(s3, d, p.kb)
        qb = d - (s3_new - s3)
        s3 = s3_new

        Q[t] = qs + qb
        if return_all:
            for k, v in (("qs", qs), ("qb", qb), ("ea", ea), ("d", d), ("V", V), ("rain", rain),
                         ("S1", s1), ("S2a", s2a), ("S2b", s2b), ("S3", s3)):
                out[k][t] = v

    if return_all:
        out["state0"] = st0
        return Q, out
    return Q


def water_balance(out: dict, Q: np.ndarray) -> dict:
    """Totals over a run [mm] and the closure rain - Ea - Q - change in storage."""
    s0 = out["state0"]
    d_store = sum(out[k][-1] - s0[i] for i, k in enumerate(STATE_NAMES))
    rain, ea, q = out["rain"].sum(), out["ea"].sum(), float(np.sum(Q))
    return {"rain": rain, "evap": ea, "flow": q, "d_storage": d_store,
            "closure": rain - ea - q - d_store}


# ---------------------------------------------------------------------------
# Ensemble (vectorised) version
# ---------------------------------------------------------------------------
def prepare_params(params: PDMParams, overrides: dict | None, N: int) -> dict:
    """Parameter values as (N,) arrays, with optional per-member overrides.

    Pass the result as `prepared=` to `step_ensemble` to skip this work on
    every day of a long run.
    """
    return _per_member(params, overrides, N)


def _per_member(params: PDMParams, overrides: dict | None, N: int) -> dict:
    """Parameter values as (N,) arrays, with optional per-member overrides."""
    d = params.as_dict()
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                d[k] = np.asarray(v, dtype=float)
    return {k: np.broadcast_to(np.asarray(v, dtype=float), (N,)) for k, v in d.items()}


def init_state(params: PDMParams, n_ens: int, q0: float = 1.0, overrides: dict | None = None) -> np.ndarray:
    """(4, N) ensemble with every member at the default initial state."""
    p = _per_member(params, overrides, n_ens)
    X = np.zeros((N_STATE, n_ens))
    X[I_S1] = 0.5 * smax(p["cmin"], p["cmax"], p["b"])
    X[I_S3] = (q0 * p["kb"]) ** (1.0 / 3.0)
    return X


def _cubic_step_vec(s3, inflow, kb):
    """Vectorised `_cubic_step`."""
    a = 0.5 / kb
    rhs = s3 + inflow - a * s3 ** 3
    active = rhs > 0.0
    x = np.where(s3 > 0.0, np.minimum(s3, rhs), rhs)
    x = np.maximum(x, 1e-300)
    for _ in range(60):
        g = x + a * x ** 3 - rhs
        x_new = x - g / (1.0 + 3.0 * a * x * x)
        x_new = np.where(x_new <= 0.0, 0.5 * x, x_new)
        done = np.abs(x_new - x) <= 1e-13 * (1.0 + x)
        x = x_new
        if (done | ~active).all():
            break
    return np.where(active, x, 0.0)


def step_ensemble(
    X: np.ndarray,
    P: np.ndarray | float,
    E: np.ndarray | float,
    params: PDMParams,
    overrides: dict | None = None,
    return_fluxes: bool = False,
    prepared: dict | None = None,
):
    """Advance every member by one day.

    Parameters
    ----------
    X : (4, N) states at the start of the day (rows S1, S2a, S2b, S3).
    P, E : today's rainfall and PET, scalar or (N,).
    params : PDMParams, the default for every member.
    overrides : optional {name: (N,) array} of per-member parameters, e.g.
        {"cmax": ..., "kb": ...}. Used for population-based calibration and
        parameter ensembles.
    return_fluxes : also return a dict of today's fluxes (N,).
    prepared : optional output of `prepare_params(params, overrides, N)`;
        if given, `params` and `overrides` are not read.

    Returns
    -------
    X_new : (4, N) end-of-day states.
    Q : (N,) flow today [mm/day], the predicted observation for the filter.

    Same equations as `simulate`, written with numpy.
    """
    N = X.shape[1]
    p = _per_member(params, overrides, N) if prepared is None else prepared
    cmin, cmax, b, be = p["cmin"], p["cmax"], p["b"], p["be"]
    sm = smax(cmin, cmax, b)
    s1, s2a, s2b, s3 = (X[i].astype(float) for i in range(N_STATE))
    rain = p["fc"] * np.broadcast_to(np.asarray(P, dtype=float), (N,))
    E = np.broadcast_to(np.asarray(E, dtype=float), (N,))

    # 1. losses
    ea = E * (1.0 - np.clip((sm - s1) / sm, 0.0, 1.0) ** be)
    excess = np.maximum(s1 - p["st"], 0.0)
    d = np.where(s1 > p["st"], excess ** p["bg"] / p["kg"], 0.0)
    loss = ea + d
    avail = s1 + rain
    f = np.where(loss > avail, avail / np.where(loss > 0, loss, 1.0), 1.0)
    ea, d = ea * f, d * f
    pi = rain - ea - d

    # 2. soil store
    c = cstar_from_storage(s1, cmin, cmax, b)
    c_new = np.minimum(c + np.maximum(pi, 0.0), cmax)
    s1_wet = storage_from_cstar(c_new, cmin, cmax, b)
    V_wet = pi - (s1_wet - s1)
    bad = V_wet < 0.0
    s1_wet = np.where(bad, s1 + pi, s1_wet)
    V_wet = np.where(bad, 0.0, V_wet)
    wet = pi > 0.0
    s1_new = np.where(wet, s1_wet, np.maximum(s1 + pi, 0.0))
    V = np.where(wet, V_wet, 0.0)

    # 3. surface stores
    e1, e2 = np.exp(-1.0 / p["k1"]), np.exp(-1.0 / p["k2"])
    s2a_new = V * p["k1"] + (s2a - V * p["k1"]) * e1
    o1 = V - (s2a_new - s2a)
    s2b_new = o1 * p["k2"] + (s2b - o1 * p["k2"]) * e2
    qs = o1 - (s2b_new - s2b)

    # 4. groundwater
    s3_new = _cubic_step_vec(s3, d, p["kb"])
    qb = d - (s3_new - s3)

    X_new = np.vstack([s1_new, s2a_new, s2b_new, s3_new])
    Q = qs + qb
    if return_fluxes:
        return X_new, Q, {"qs": qs, "qb": qb, "ea": ea, "d": d, "V": V, "rain": rain}
    return X_new, Q


def clip_states(X: np.ndarray, params: PDMParams, overrides: dict | None = None):
    """Keep states physical after an update: 0 <= S1 <= Smax, other stores >= 0.

    Returns (X_clipped, counts, water_added_mm), where water_added_mm is the
    water created by raising negative stores to zero (sum over members).
    """
    N = X.shape[1]
    p = _per_member(params, overrides, N)
    sm = smax(p["cmin"], p["cmax"], p["b"])
    X = X.copy()
    counts = {"S1_low": int(np.sum(X[I_S1] < 0)), "S1_high": int(np.sum(X[I_S1] > sm)),
              "S2_low": int(np.sum(X[[I_S2A, I_S2B]] < 0)), "S3_low": int(np.sum(X[I_S3] < 0))}
    added = float(np.sum(np.maximum(-X, 0.0)))
    X[I_S1] = np.clip(X[I_S1], 0.0, sm)
    X[1:] = np.maximum(X[1:], 0.0)
    return X, counts, added
