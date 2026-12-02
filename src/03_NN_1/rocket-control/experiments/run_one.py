"""One run of the late-stage weighting comparison: train one setting with one seed, then test it.

Run from this folder, e.g.:  python run_one.py C_exp_k5_t2 42
The model is tested at every cutoff in CUTOFFS on 200 tuning flights (seed 11) and 200 test flights (seed 7);
the flights are written to results/<setting>__<seed>.json. One run takes about 15 minutes on one CPU core.
"""
import json
import sys
import time
from pathlib import Path

import harness as h

CONFIGS = {
    "A_step2s_x3": dict(kind="step", steps=20, k=3.0),   # current notebook
    "B_none": dict(kind="none"),                          # no late emphasis
    "C_exp_k5_t2": dict(kind="exp", k=5.0, tau=2.0),
    "D_exp_k10_t2": dict(kind="exp", k=10.0, tau=2.0),
    "E_exp_k5_t4": dict(kind="exp", k=5.0, tau=4.0),
    "F_height_k5_h30": dict(kind="height", k=5.0, h0=30.0),
    "G_exp_k10_t1": dict(kind="exp", k=10.0, tau=1.0),
}
CUTOFFS = [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5]

name, seed = sys.argv[1], int(sys.argv[2])
t = time.time()
model, info = h.train_model(seed, late=CONFIGS[name])
rows = []
for flight_seed, split in ((11, "tune"), (7, "test")):
    for r in h.sweep(model, flight_seed, CUTOFFS, 200):
        rows.append(dict(config=name, seed=seed, split=split, **r))
out = dict(config=name, seed=seed, info=info, seconds=time.time() - t, rows=rows)
Path("results").mkdir(exist_ok=True)
with open(f"results/{name}__{seed}.json", "w") as f:
    json.dump(out, f)
print(name, seed, info, round(time.time() - t))
