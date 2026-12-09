"""Writes examples/ceiling_example.tsv, a synthetic table for atlas.ceiling (README, "Estimating
the ceiling of your own score table"). No real measurement is in it.

400 variants: each has an effect with probability 1/4, drawn from a gamma distribution (108 of
the 400 have one; the other 292 have true value 0). Each has a standard error of its own
(log-normal) and a score, its true value plus a Gaussian error of that size; a synthetic
predictor follows the true values with noise of its own. Three rows have no usable standard
error (one missing, two of 0), so that the example also shows rows being dropped. The seed is
fixed: the script always writes the same bytes.

Usage:  python examples/make_ceiling_example.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261209
N = 400
SHARE_WITH_EFFECT = 0.25

rng = np.random.default_rng(SEED)
effect = rng.random(N) < SHARE_WITH_EFFECT
true = np.where(effect, rng.gamma(2.0, 0.5, N), 0.0)
se = np.exp(rng.normal(np.log(0.3), 0.35, N))
score = true + se * rng.standard_normal(N)
predictor = true + rng.normal(0.0, 0.6, N)
t = pd.DataFrame({"variant": [f"v{i:03d}" for i in range(1, N + 1)],
                  "score": np.round(score, 4), "se": np.round(se, 4),
                  "predictor": np.round(predictor, 4)})
t["se"] = t["se"].astype(object)
t.loc[[17, 210], "se"] = 0.0
t.loc[333, "se"] = ""
t.to_csv(Path(__file__).with_name("ceiling_example.tsv"), sep="\t", index=False,
         lineterminator="\n")
