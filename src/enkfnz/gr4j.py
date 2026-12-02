"""
GR4J daily rainfall-runoff model (Perrin, Michel and Andreassian, 2003).

Written to match the reference Fortran implementation in the airGR R package
(version 1.7.9, file src/frun_GR4J.f90) step by step, including its small
numerical guards. tests/test_gr4j.py checks this against airGR output.

Model in one picture
--------------------

          P (rain)            E (potential evapotranspiration)
              \\              /
               net rainfall Pn / net evaporation En
                     |
        +------------v-------------+
        |   production store S     |  capacity X1 [mm]
        |   (soil moisture)        |  loses Es by evaporation
        +------------+-------------+
                     | percolation Perc
                     v
           Pr = Perc + (Pn - Ps)       effective rainfall
             /                \\
        90% /                  \\ 10%
           v                    v
    unit hydrograph UH1     unit hydrograph UH2
    (time base X4 days)     (time base 2*X4 days)
           |                    |
           v                    |
    +--------------+            |
    | routing      |<-- F       +--> + F --> Qd (direct flow)
    | store R      |  groundwater exchange F = X2 (R/X3)^3.5
    | capacity X3  |  (F > 0 imports water, F < 0 exports)
    +------+-------+
           |
           v Qr
                    Q = Qr + Qd   [mm/day]

Parameters (all constant in time)
    X1  production store capacity              [mm]      typical 100-1200
    X2  groundwater exchange coefficient       [mm/day]  typical -5 to 3
    X3  routing store capacity (1-day ahead)   [mm]      typical 20-300
    X4  unit hydrograph time base              [day]     typical 1.1-2.9 (can be <1 or larger)

State variables (change every day, these are what the EnKF updates)
    S         level of the production store    [mm], 0 <= S <= X1
    R         level of the routing store       [mm], 0 <= R  (practically < X3 most of the time)
    uh1[k]    water already routed through UH1 that will leave on day t+k  [mm]
    uh2[k]    same for UH2                                                [mm]

Important design choice: one function = one day
-----------------------------------------------
Data assimilation needs to stop the model every day, change the states, and
continue. So the core is a single-step function. Two versions:

    simulate(...)     scalar, pure-Python floats, fast enough for calibration
                      (about 15 000 days in a few tens of ms).
    step_ensemble(...) vectorised over N ensemble members, numpy arrays,
                      used inside the filter.

A test asserts that both give identical results.

State vector layout for the ensemble (column = member):

    row 0              S
    row 1              R
    rows 2 .. 2+n1-1   uh1 buffer (n1 = ceil(X4))
    rows 2+n1 .. end   uh2 buffer (n2 = ceil(2*X4))

`GR4JLayout` stores these indices so the rest of the code never hard-codes them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "GR4JParams",
    "GR4JLayout",
    "uh_ordinates",
    "uh_ordinates_ensemble",
    "simulate",
    "run_gr4j",
    "init_state",
    "step_ensemble",
    "clip_states",
]

# airGR: B = 0.9 is the split of effective rainfall between UH1 and UH2.
# Note: in airGR's Fortran the literal 0.9 is single precision (0.899999976),
# which is why our Q differs from airGR by ~1e-6 mm/day. Setting this to
# float(np.float32(0.9)) reproduces airGR to ~1e-13 (see tests/test_gr4j.py).
SPLIT_UH1 = 0.9
# Exponent of the S-curves of the unit hydrographs (fixed in GR4J).
UH_EXPONENT = 2.5
# Percolation constant (9/4)^4 = 25.62890625, used as in airGR.
PERC_CONST = (9.0 / 4.0) ** 4
# airGR caps Pn/X1 and En/X1 at 13 before tanh, avoiding overflow in exp(2*WS).
TANH_CAP = 13.0


# ---------------------------------------------------------------------------
# Parameters and state layout
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GR4JParams:
    """The four GR4J parameters. Frozen so they cannot be changed by accident."""

    x1: float
    x2: float
    x3: float
    x4: float

    def as_array(self) -> np.ndarray:
        return np.array([self.x1, self.x2, self.x3, self.x4], dtype=float)

    @classmethod
    def from_array(cls, a) -> "GR4JParams":
        return cls(*[float(v) for v in a])


@dataclass(frozen=True)
class GR4JLayout:
    """Where each state variable sits in the state vector.

    n1, n2 are the lengths of the two unit-hydrograph buffers. They depend
    only on X4. When members have different X4 (a parameter ensemble, e.g.
    from PEST++ IES), the buffers are sized for the largest X4 and members
    with a shorter time base simply carry zero ordinates in the extra cells
    (see `uh_ordinates_ensemble`). X4 itself is never updated by the filter;
    it is a timing parameter, poorly suited to a Gaussian update.
    """

    n1: int
    n2: int

    @classmethod
    def from_x4(cls, x4) -> "GR4JLayout":
        """Layout for one X4, or for the largest of an array of X4 values."""
        x4 = float(np.max(x4))
        return cls(n1=max(1, math.ceil(x4)), n2=max(1, math.ceil(2.0 * x4)))

    @property
    def n_state(self) -> int:
        return 2 + self.n1 + self.n2

    @property
    def i_s(self) -> int:
        return 0

    @property
    def i_r(self) -> int:
        return 1

    @property
    def sl_uh1(self) -> slice:
        return slice(2, 2 + self.n1)

    @property
    def sl_uh2(self) -> slice:
        return slice(2 + self.n1, 2 + self.n1 + self.n2)


# ---------------------------------------------------------------------------
# Unit hydrographs
# ---------------------------------------------------------------------------
def _s_curve_1(t: float, x4: float) -> float:
    """Cumulative proportion of UH1 input that has left by time t (days).

    SH1(t) = 0 for t <= 0, (t/X4)^2.5 for 0 < t < X4, 1 for t >= X4.
    """
    if t <= 0:
        return 0.0
    if t < x4:
        return (t / x4) ** UH_EXPONENT
    return 1.0


def _s_curve_2(t: float, x4: float) -> float:
    """Same for UH2, which is symmetric and twice as long.

    SH2(t) = 0                          t <= 0
           = 0.5 (t/X4)^2.5             0 < t <= X4
           = 1 - 0.5 (2 - t/X4)^2.5     X4 < t < 2 X4
           = 1                          t >= 2 X4
    """
    if t <= 0:
        return 0.0
    if t <= x4:
        return 0.5 * (t / x4) ** UH_EXPONENT
    if t < 2.0 * x4:
        return 1.0 - 0.5 * (2.0 - t / x4) ** UH_EXPONENT
    return 1.0


def uh_ordinates(x4: float) -> tuple[np.ndarray, np.ndarray]:
    """Discrete unit-hydrograph ordinates for daily steps.

    ord1[k] = SH1(k+1) - SH1(k), k = 0 .. n1-1: the fraction of today's UH1
    input that leaves on day t + k. They sum to 1 (mass conservation).
    Same for ord2 with SH2.
    """
    lay = GR4JLayout.from_x4(x4)
    ord1 = np.array([_s_curve_1(k + 1, x4) - _s_curve_1(k, x4) for k in range(lay.n1)])
    ord2 = np.array([_s_curve_2(k + 1, x4) - _s_curve_2(k, x4) for k in range(lay.n2)])
    return ord1, ord2


def uh_ordinates_ensemble(x4: np.ndarray, lay: "GR4JLayout") -> tuple[np.ndarray, np.ndarray]:
    """UH1 and UH2 ordinates for N members with different X4, zero-padded.

    Returns arrays of shape (lay.n1, N) and (lay.n2, N). Column j equals
    `uh_ordinates(x4[j])` followed by zeros up to the common length. The
    padding is exact, not an approximation: past its own time base a
    member's S-curve is already 1, so the extra ordinates are 1 - 1 = 0.
    Vectorised so it costs nothing when called every day.
    """
    x4 = np.asarray(x4, dtype=float)[None, :]            # (1, N)

    def sh1(t):                                         # t: (k, 1)
        return np.where(t <= 0, 0.0, np.where(t < x4, (t / x4) ** UH_EXPONENT, 1.0))

    def sh2(t):
        r = t / x4
        inner = np.where(t <= x4, 0.5 * r ** UH_EXPONENT,
                         1.0 - 0.5 * np.clip(2.0 - r, 0.0, None) ** UH_EXPONENT)
        return np.where(t <= 0, 0.0, np.where(t < 2.0 * x4, inner, 1.0))

    k1 = np.arange(lay.n1 + 1, dtype=float)[:, None]
    k2 = np.arange(lay.n2 + 1, dtype=float)[:, None]
    s1, s2 = sh1(k1), sh2(k2)
    return s1[1:] - s1[:-1], s2[1:] - s2[:-1]


# ---------------------------------------------------------------------------
# Scalar simulation (for calibration and as a reference)
# ---------------------------------------------------------------------------
def simulate(
    P: np.ndarray,
    E: np.ndarray,
    params: GR4JParams,
    S0: float | None = None,
    R0: float | None = None,
    uh1_0: np.ndarray | None = None,
    uh2_0: np.ndarray | None = None,
    return_states: bool = False,
):
    """Run GR4J over a whole forcing series, one member, plain Python floats.

    Parameters
    ----------
    P, E : 1-D arrays of daily precipitation and PET [mm/day], same length.
    params : GR4JParams.
    S0, R0 : initial store levels [mm]. Defaults 0.3*X1 and 0.5*X3. The choice
        matters little if you discard a warm-up year.
    uh1_0, uh2_0 : initial UH buffers [mm]. Default zeros.
    return_states : if True, also return end-of-day S, R (for tests/plots).

    Returns
    -------
    Q : 1-D array of simulated streamflow [mm/day].
    (optionally) dict with arrays "S", "R" (end-of-day levels).

    The body is a direct transcription of the daily equations; read it next
    to the diagram in the module docstring.
    """
    x1, x2, x3, x4 = params.x1, params.x2, params.x3, params.x4
    ord1, ord2 = uh_ordinates(x4)
    ord1 = ord1.tolist()
    ord2 = ord2.tolist()
    n1, n2 = len(ord1), len(ord2)

    S = 0.3 * x1 if S0 is None else float(S0)
    R = 0.5 * x3 if R0 is None else float(R0)
    uh1 = [0.0] * n1 if uh1_0 is None else [float(v) for v in uh1_0]
    uh2 = [0.0] * n2 if uh2_0 is None else [float(v) for v in uh2_0]

    P = np.asarray(P, dtype=float)
    E = np.asarray(E, dtype=float)
    nt = P.size
    Q = np.empty(nt)
    if return_states:
        S_out = np.empty(nt)
        R_out = np.empty(nt)

    tanh = math.tanh
    for t in range(nt):
        p = P[t]
        e = E[t]

        # --- 1. Interception: net rainfall or net evaporation -------------
        # Rain and PET cancel first. Only the excess acts on the soil store.
        if p <= e:
            # Dry day: net evaporation En, evaporation from the store Es.
            en = e - p
            ws = min(en / x1, TANH_CAP)
            tws = tanh(ws)
            sr = S / x1
            es = S * (2.0 - sr) * tws / (1.0 + (1.0 - sr) * tws)
            S -= es
            pr = 0.0  # nothing reaches the routing part from rain today
        else:
            # Wet day: net rainfall Pn, part Ps fills the store, rest is runoff.
            pn = p - e
            ws = min(pn / x1, TANH_CAP)
            tws = tanh(ws)
            sr = S / x1
            ps = x1 * (1.0 - sr * sr) * tws / (1.0 + sr * tws)
            pr = pn - ps
            S += ps
        if S < 0.0:
            S = 0.0

        # --- 2. Percolation from the production store ---------------------
        # Perc = S * (1 - [1 + (S / (9/4 X1))^4]^(-1/4)). Small unless S ~ X1.
        sr4 = (S / x1) ** 4
        perc = S * (1.0 - 1.0 / math.sqrt(math.sqrt(1.0 + sr4 / PERC_CONST)))
        S -= perc
        pr += perc

        # --- 3. Split and convolve with the unit hydrographs --------------
        # Buffer update: shift by one day and add today's input times the
        # ordinates. After the update, buffer[0] is what leaves today.
        p1 = pr * SPLIT_UH1
        p2 = pr * (1.0 - SPLIT_UH1)
        for k in range(n1 - 1):
            uh1[k] = uh1[k + 1] + ord1[k] * p1
        uh1[n1 - 1] = ord1[n1 - 1] * p1
        for k in range(n2 - 1):
            uh2[k] = uh2[k + 1] + ord2[k] * p2
        uh2[n2 - 1] = ord2[n2 - 1] * p2
        q9 = uh1[0]
        q1 = uh2[0]

        # --- 4. Groundwater exchange --------------------------------------
        rr = R / x3
        f = x2 * rr**3.5

        # --- 5. Routing store ---------------------------------------------
        R = R + q9 + f
        if R < 0.0:
            R = 0.0
        rr4 = (R / x3) ** 4
        qr = R * (1.0 - 1.0 / math.sqrt(math.sqrt(1.0 + rr4)))
        R -= qr

        # --- 6. Direct branch and total flow ------------------------------
        qd = max(0.0, q1 + f)
        q = qr + qd
        Q[t] = q if q > 0.0 else 0.0

        if return_states:
            S_out[t] = S
            R_out[t] = R

    if return_states:
        return Q, {"S": S_out, "R": R_out}
    return Q


def run_gr4j(
    params,
    P: np.ndarray,
    E: np.ndarray,
    S0: float | None = None,
    R0: float | None = None,
) -> np.ndarray:
    """Batch front end to `simulate`: one parameter set or many.

    Used as the forward model for PEST++ IES runs (one call per parameter
    set) and for parameter-ensemble experiments.

    Parameters
    ----------
    params : GR4JParams, a length-4 array (X1, X2, X3, X4), or an (n, 4)
        array with one parameter set per row.
    P, E : 1-D daily forcing [mm/day], same length T.
    S0, R0 : initial store levels [mm]. Default (None) is the same as in
        `simulate` and in our calibration: 0.3*X1 and 0.5*X3, UH buffers empty.
        Always discard a warm-up year (PERIODS["warmup"]) before scoring.

    Returns
    -------
    (T,) array for a single parameter set, (n, T) array for n sets [mm/day].

    Each row is an independent scalar run, so parameter sets may differ in
    every parameter, X4 included. One run of 30 years takes a few tens of
    milliseconds; 100 sets take a few seconds.
    """
    if isinstance(params, GR4JParams):
        return simulate(P, E, params, S0=S0, R0=R0)
    theta = np.asarray(params, dtype=float)
    if theta.ndim == 1:
        if theta.size != 4:
            raise ValueError("params must have 4 values (X1, X2, X3, X4)")
        return simulate(P, E, GR4JParams.from_array(theta), S0=S0, R0=R0)
    if theta.ndim != 2 or theta.shape[1] != 4:
        raise ValueError("params must be (4,) or (n, 4)")
    P = np.asarray(P, dtype=float)
    out = np.empty((theta.shape[0], P.size))
    for i, row in enumerate(theta):
        out[i] = simulate(P, E, GR4JParams.from_array(row), S0=S0, R0=R0)
    return out


# ---------------------------------------------------------------------------
# Ensemble (vectorised) version for data assimilation
# ---------------------------------------------------------------------------
def init_state(
    params: GR4JParams, n_ens: int, S0: float | None = None, R0: float | None = None,
    x1: np.ndarray | None = None, x3: np.ndarray | None = None,
    x4: np.ndarray | None = None,
) -> np.ndarray:
    """Build an (n_state, N) ensemble with every member at the same state.

    Spread is added afterwards (by perturbing these, or simply by running
    the ensemble with perturbed forcing for a spin-up period).
    With per-member x1, x3 the default stores are 0.3*X1 and 0.5*X3 of each
    member (as in `simulate`); with per-member x4 the buffers are sized for
    the largest X4.
    """
    lay = GR4JLayout.from_x4(params.x4 if x4 is None else x4)
    X = np.zeros((lay.n_state, n_ens))
    X1 = params.x1 if x1 is None else np.asarray(x1, dtype=float)
    X3 = params.x3 if x3 is None else np.asarray(x3, dtype=float)
    X[lay.i_s] = 0.3 * X1 if S0 is None else S0
    X[lay.i_r] = 0.5 * X3 if R0 is None else R0
    return X


def step_ensemble(
    X: np.ndarray,
    P: np.ndarray | float,
    E: np.ndarray | float,
    params: GR4JParams,
    x1: np.ndarray | None = None,
    x3: np.ndarray | None = None,
    x2: np.ndarray | None = None,
    x4: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance every ensemble member by one day.

    Parameters
    ----------
    X : (n_state, N) state ensemble at the start of the day (see layout).
    P, E : today's precipitation and PET. Scalar (same for all members) or
        (N,) arrays (perturbed forcing, one value per member).
    params : GR4JParams, the default for every parameter.
    x1, x3, x2, x4 : optional (N,) arrays to override X1, X3, X2, X4 per member.
        With per-member x4, X must have the layout of the largest X4
        (build it with `init_state(..., x4=x4)`).
        Used for parameter ensembles (e.g. an IES posterior, one parameter
        set per member) and for joint state-parameter estimation. x2 is the
        last argument so that older calls step_ensemble(X, P, E, par, x1, x3)
        keep working.

    Returns
    -------
    X_new : (n_state, N) state at the end of the day.
    Q : (N,) simulated streamflow today [mm/day]. This is the "predicted
        observation" Y that goes into the EnKF update.

    Same equations as `simulate`, written with numpy so that the if/else
    branches become np.where over members.
    """
    N = X.shape[1]
    if x4 is None:
        lay = GR4JLayout.from_x4(params.x4)
        ord1, ord2 = uh_ordinates(params.x4)
        ord1, ord2 = ord1[:, None], ord2[:, None]       # same for all members
    else:
        lay = GR4JLayout.from_x4(x4)
        ord1, ord2 = uh_ordinates_ensemble(x4, lay)      # (n1, N), (n2, N)
    if X.shape[0] != lay.n_state:
        raise ValueError(f"state has {X.shape[0]} rows, layout needs {lay.n_state} "
                         "(with per-member x4, build X with init_state(..., x4=x4))")

    X1 = np.full(N, params.x1) if x1 is None else np.asarray(x1, dtype=float)
    X3 = np.full(N, params.x3) if x3 is None else np.asarray(x3, dtype=float)
    X2 = np.full(N, params.x2) if x2 is None else np.asarray(x2, dtype=float)

    P = np.broadcast_to(np.asarray(P, dtype=float), (N,))
    E = np.broadcast_to(np.asarray(E, dtype=float), (N,))

    S = X[lay.i_s].copy()
    R = X[lay.i_r].copy()
    uh1 = X[lay.sl_uh1].copy()
    uh2 = X[lay.sl_uh2].copy()

    # --- 1. Interception, both branches computed, then selected ----------
    dry = P <= E
    en = np.where(dry, E - P, 0.0)
    pn = np.where(dry, 0.0, P - E)
    sr = S / X1

    tws_e = np.tanh(np.minimum(en / X1, TANH_CAP))
    es = S * (2.0 - sr) * tws_e / (1.0 + (1.0 - sr) * tws_e)

    tws_p = np.tanh(np.minimum(pn / X1, TANH_CAP))
    ps = X1 * (1.0 - sr * sr) * tws_p / (1.0 + sr * tws_p)

    S = np.where(dry, S - es, S + ps)
    pr = np.where(dry, 0.0, pn - ps)
    S = np.maximum(S, 0.0)

    # --- 2. Percolation ----------------------------------------------------
    sr4 = (S / X1) ** 4
    perc = S * (1.0 - 1.0 / np.sqrt(np.sqrt(1.0 + sr4 / PERC_CONST)))
    S = S - perc
    pr = pr + perc

    # --- 3. Unit hydrographs ------------------------------------------------
    # Shift the buffer up by one row (row k gets row k+1, last row gets 0),
    # then add today's input times the ordinates. ord1 is (n1, 1) or (n1, N);
    # broadcasting with p1[None, :] gives (n1, N) either way.
    p1 = pr * SPLIT_UH1
    p2 = pr * (1.0 - SPLIT_UH1)
    uh1 = np.vstack([uh1[1:], np.zeros((1, N))]) + ord1 * p1[None, :]
    uh2 = np.vstack([uh2[1:], np.zeros((1, N))]) + ord2 * p2[None, :]
    q9 = uh1[0]
    q1 = uh2[0]

    # --- 4-5. Exchange and routing store ------------------------------------
    f = X2 * (R / X3) ** 3.5
    R = np.maximum(R + q9 + f, 0.0)
    rr4 = (R / X3) ** 4
    qr = R * (1.0 - 1.0 / np.sqrt(np.sqrt(1.0 + rr4)))
    R = R - qr

    # --- 6. Direct flow and total -------------------------------------------
    qd = np.maximum(q1 + f, 0.0)
    Q = np.maximum(qr + qd, 0.0)

    X_new = np.empty_like(X, dtype=float)
    X_new[lay.i_s] = S
    X_new[lay.i_r] = R
    X_new[lay.sl_uh1] = uh1
    X_new[lay.sl_uh2] = uh2
    return X_new, Q


def clip_states(
    X: np.ndarray, params: GR4JParams, x1: np.ndarray | None = None,
    x4: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Force physically valid states after an EnKF update.

    The Kalman update is linear and knows nothing about physics, so it can
    push S below 0 or above X1, R below 0, or UH buffers negative. We clip
    and *count* how often that happens: a high clipping rate is a sign that
    the Gaussian assumption is poor (e.g. store near empty in a drought) and
    should be reported, not hidden.

    Returns the clipped ensemble and a dict of counts (members clipped per
    variable group).
    """
    lay = GR4JLayout.from_x4(params.x4 if x4 is None else x4)
    X = X.copy()
    N = X.shape[1]
    X1 = np.full(N, params.x1) if x1 is None else np.asarray(x1, dtype=float)

    S = X[lay.i_s]
    counts = {
        "S_low": int(np.sum(S < 0.0)),
        "S_high": int(np.sum(S > X1)),
        "R_low": int(np.sum(X[lay.i_r] < 0.0)),
        "UH_low": int(np.sum(X[2:] < 0.0)),
    }
    X[lay.i_s] = np.clip(S, 0.0, X1)
    X[lay.i_r] = np.maximum(X[lay.i_r], 0.0)
    X[2:] = np.maximum(X[2:], 0.0)
    return X, counts
