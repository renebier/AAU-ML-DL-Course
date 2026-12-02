"""Shared code for the comparison runs in train.ipynb ("Emphasis on the later stages", "Sideways air push").

Same training as train.ipynb (split, loss, optimiser, best epoch), but on the CPU, with the late-stage row weights
as a parameter, plus closed-loop tests of one trained model at several engine cutoffs.
Used by run_one.py and run_air.py; the summary of all runs is in results_summary.csv.
"""
import copy
import sys
from pathlib import Path

# The rocket-control folder (one level up), so model.py, landings.csv and the simulator files are found.
ROCKET = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROCKET))

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import model as model_file
from model import INPUTS, TARGETS, add_lags, create_model

torch.set_num_threads(1)
device = torch.device("cpu")

_DATA = None


def data():
    global _DATA
    if _DATA is None:
        landings = pd.read_csv(ROCKET / "landings.csv")
        run_ids = np.random.default_rng(42).permutation(landings.run_id.unique())
        tr, va = int(0.8 * len(run_ids)), int(0.9 * len(run_ids))
        train = landings[landings.run_id.isin(run_ids[:tr]) & (landings.success == 1)].copy()
        val = landings[landings.run_id.isin(run_ids[tr:va]) & (landings.success == 1)].copy()
        _DATA = add_lags(train), add_lags(val)
    return _DATA


def tensors(frame):
    x = frame[INPUTS].to_numpy(dtype=np.float32, copy=True)
    y = frame[TARGETS].to_numpy(dtype=np.float32, copy=True)
    return torch.from_numpy(x), torch.from_numpy(y)


def row_weights(frame, switch_weight, late):
    """late = dict(kind=..., ...). Returns weights as float32 numpy."""
    flight = frame.run_id
    engine_on = (frame.thrust > 0).astype(float)
    previous = engine_on.groupby(flight).shift(1)
    switch = (previous.notna() & (previous != engine_on)).astype(float)
    near_switch = switch.groupby(flight).transform(lambda s: s.rolling(11, center=True, min_periods=1).max()) > 0
    steps_left = frame.groupby("run_id").cumcount(ascending=False)
    seconds_left = 0.1 * steps_left
    kind = late["kind"]
    if kind == "step":  # current notebook: last N steps x K
        late_w = np.where(steps_left < late["steps"], late["k"], 1.0)
    elif kind == "exp":  # 1 + (K-1) * exp(-seconds_left / tau)
        late_w = 1.0 + (late["k"] - 1.0) * np.exp(-seconds_left / late["tau"])
    elif kind == "height":  # by height above touchdown
        height = (frame.y - model_file.ROCKET_CENTER_Y).clip(lower=0)
        late_w = 1.0 + (late["k"] - 1.0) * np.exp(-height / late["h0"])
    elif kind == "none":
        late_w = np.ones(len(frame))
    else:
        raise ValueError(kind)
    w = late_w + (switch_weight - 1.0) * near_switch
    return np.asarray(w, dtype=np.float32), seconds_left.to_numpy()


def train_model(seed, switch_weight=3.0, late=None, epochs=150, lr=0.01, batch_size=256, wd=1e-4,
                engine_weight=0.1, normalise_weights=True):
    late = late or dict(kind="step", steps=20, k=3.0)
    train, val = data()
    np.random.seed(seed)
    torch.manual_seed(seed)
    tx, ty = tensors(train)
    vx, vy = tensors(val)
    tw, _ = row_weights(train, switch_weight, late)
    vw, _ = row_weights(val, switch_weight, late)
    tw, vw = torch.from_numpy(tw), torch.from_numpy(vw)
    loader = DataLoader(TensorDataset(tx, ty, tw), batch_size=batch_size, shuffle=True)
    model = create_model()
    model.set_normalisation(tx)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    huber = nn.HuberLoss(reduction="none", delta=0.1)
    scalar = torch.tensor([1.5, 1.0])
    bce = nn.BCEWithLogitsLoss(reduction="none")

    def loss_parts(pred, tgt, w):
        h = (huber(pred, tgt) * scalar).mean(dim=1)
        b = bce(model.engine_logit, (tgt[:, 0] > 0).float())
        return (h * w).sum() / w.sum(), (b * w).sum() / w.sum()

    best, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(epochs):
        model.train()
        for xb, yb, wb in loader:
            opt.zero_grad()
            p = model(xb)
            h, b = loss_parts(p, yb, wb)
            (h + engine_weight * b).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            p = model(vx)
            h, b = loss_parts(p, vy, vw)
            v = (h + engine_weight * b).item()
        if v < best:
            best, best_state, best_epoch = v, copy.deepcopy(model.state_dict()), epoch + 1
    model.load_state_dict(best_state)
    model.eval()
    return model, dict(best_epoch=best_epoch, best_val=best)


def fly(model, flight_seed, run_id, cutoff):
    from rocket_closed_loop import evaluate_closed_loop
    from rocket_physics import Command
    from rocket_sampling import sample_mixed_case

    model_file.ENGINE_ON_CUTOFF = cutoff
    parameters, case = sample_mixed_case(flight_seed, run_id)
    model.eval()
    model.reset()

    def policy(obs):
        with torch.inference_mode():
            t, g = model(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))[0].tolist()
        return Command(t, g)

    r = evaluate_closed_loop(policy, case.initial, parameters, case.scenario, control_mode="continuous",
                             constant_wind=case.constant_wind, wind_profile=case.gusts, record=False)
    return dict(profile=case.profile, score=r["scoring"]["score"], success=r["scoring"]["success"],
                reasons="; ".join(r["scoring"]["reasons"]))


def sweep(model, flight_seed, cutoffs, n):
    rows = []
    for c in cutoffs:
        for run_id in range(n):
            rows.append(dict(cutoff=c, run_id=run_id, **fly(model, flight_seed, run_id, c)))
    return rows
