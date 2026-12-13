"""
Make the reference output for tests/test_pdm.py::test_runoff_production_matches_hymod.

There is no official open-source PDM (the CEH software is commercial). HyMod
(Boyle 2001; Wagener et al. 2001) uses the same probability-distributed soil
store as the PDM with a Pareto distribution and cmin = 0, so its runoff
production can be checked against an independent, widely used implementation:
the HyMod example shipped with SPOTPY (Houska et al. 2015, PLoS ONE 10,
e0145180), function `excess` in spotpy/examples/hymod_python/hymod.py.

With zero evaporation the two must agree day by day: direct runoff
(HyMod ER1 + ER2 = PDM V) and soil storage (HyMod x_loss = PDM S).
The evaporation and routing parts of the two models differ and are not compared.

Run once (needs `pip install spotpy==1.6.7`):
    python tests/data/make_hymod_reference.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import spotpy
from spotpy.examples.hymod_python.hymod import excess

OUT = Path(__file__).resolve().parent / "hymod_excess_reference.csv"
CASES = [(150.0, 0.6), (400.0, 0.2), (60.0, 2.0)]   # (cmax, b)

rng = np.random.default_rng(2026)
T = 1000
P = np.round(rng.gamma(0.5, 12.0, T), 3)
rows = {"P": P}
for cmax, b in CASES:
    x = 0.0
    er, xs = [], []
    for t in range(T):
        e1, e2, x = excess(x, cmax, b, P[t], 0.0)
        er.append(e1 + e2)
        xs.append(x)
    rows[f"V_{cmax:g}_{b:g}"] = er
    rows[f"S_{cmax:g}_{b:g}"] = xs
pd.DataFrame(rows).to_csv(OUT, index=False, float_format="%.12g")
print(f"wrote {OUT} with SPOTPY {spotpy.__version__}")
