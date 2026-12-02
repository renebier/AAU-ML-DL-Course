"""One run of the air-push test: late-stage weighting x (with / without air_push_x) x training seed.

Run from this folder, e.g.:  python run_air.py C_exp_k5_t2 noair 42   (or "air" instead of "noair")
The flights are written to results_air/<setting>__<air>__<seed>.json.
"""
import json
import sys
import time
from pathlib import Path

import harness as h
import model as model_file

CONFIGS = {
    "A_step2s_x3": dict(kind="step", steps=20, k=3.0),  # old weighting: last 2 s count 3x
    "C_exp_k5_t2": dict(kind="exp", k=5.0, tau=2.0),  # new smooth late-stage weighting
}
CUTOFFS = [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5]

name, air, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
use = ["engine_off", "seconds_to_touchdown", "tilt_at_touchdown"] + (["air_push_x"] if air == "air" else [])
# create_model() and add_features() read these module globals, so patching them switches the input group.
model_file.USE_EXTRA = use
model_file.EXTRA_INPUTS = [n for g in use for n in model_file.EXTRA_GROUPS[g]]

t = time.time()
model, info = h.train_model(seed, late=CONFIGS[name])
assert model.layers[1].in_features == len(model_file.INPUTS) + len(model_file.EXTRA_INPUTS)
rows = []
for flight_seed, split in ((11, "tune"), (7, "test")):
    for r in h.sweep(model, flight_seed, CUTOFFS, 200):
        rows.append(dict(config=name, air=air, seed=seed, split=split, **r))
Path("results_air").mkdir(exist_ok=True)
with open(f"results_air/{name}__{air}__{seed}.json", "w") as f:
    json.dump(dict(config=name, air=air, seed=seed, info=info, inputs=model.layers[1].in_features, rows=rows), f)
print(name, air, seed, info, model.layers[1].in_features, round(time.time() - t), flush=True)
