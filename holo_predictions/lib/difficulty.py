"""Test-time matched-difficulty setting (PROMPT P8) and label features.

Only the inputs change: extra noise on the stimulus rings, or lower stimulus
contrast (trials.render_inputs), calibrated per network and task so the network's own-choice accuracy is near the
mouse level (visual 72.2 %, auditory 68.8 % correct). Weights, rule and fixation
inputs are untouched; nothing is trained. Feature extraction follows
``multitask_ti_td/q1.py:features`` (window-mean rates, choice = hemifield of the
network's own response, errors included) but returns arrays and writes nothing.
Calibration, validation and label trials come from disjoint seeds, and all of
them are separate from every later stimulation-test trial.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .readout import behavior, window_rates
from .stim import seeded_rng
from .trials import render_inputs, trials

TARGET = 0.71
BAND = (0.70, 0.72)
SEEDS = dict(calibration=201000, validation=202000, labels=203000)
MAX_NOISE = 64.0
MIN_SCALE = 2.0 ** -14


def _task_seed(base, bat, task):
    return int(base + 100 * bat.names.index(task))


def _chunk(P, s, stop):
    return {k: (v[s:stop] if k != "meta" else {m: a[s:stop] for m, a in v.items()}) for k, v in P.items()}


@torch.no_grad()
def simulate(net, bat, cfg, P, *, seed, extra_input_noise=0.0, stimulus_scale=1.0,
             windows=(), chunk=256):
    """Noisy runs of trial set ``P``; returns (behaviour dict, {window: K×B×N}).

    Input and private recurrent noise are replayed from ``seed`` chunk by chunk,
    so repeated calls with another noise level reuse the same random numbers.
    """
    B = len(P["T"])
    parts, rates = [], {w: [] for w in windows}
    for c, s in enumerate(range(0, B, chunk)):
        sub = _chunk(P, s, min(s + chunk, B))
        u = render_inputs(net, bat, cfg, sub, seed=seed * 1000 + 2 * c, noise=True,
                          stimulus_scale=stimulus_scale, extra_input_noise=extra_input_noise)
        with seeded_rng(seed * 1000 + 2 * c + 1, u.device):
            R, Z = net(u, noise=True, keep_rates=bool(windows))
        parts.append(behavior(Z, sub))
        for w in windows:
            rates[w].append(window_rates(R, sub, w))
        del R, Z, u
    trial_axis = {"truth": 0, "respond": 0}
    out = {key: np.concatenate([p[key] for p in parts], axis=trial_axis.get(key, 1)) for key in parts[0]}
    return out, {w: np.concatenate(v, axis=1) for w, v in rates.items()}


def choice_accuracy(result):
    """Per-network fraction of responding trials whose own choice is correct."""
    return np.nanmean(result["choice_correct"], axis=1)


MODES = {
    # mode: (render_inputs keyword, value at ceiling, first bracket, bracket step, search limit)
    "noise": ("extra_input_noise", 0.0, 0.5, 2.0, MAX_NOISE),
    "contrast": ("stimulus_scale", 1.0, 0.5, 0.5, MIN_SCALE),
}


def _knobs(mode, level):
    key = MODES[mode][0]
    return {"extra_input_noise": 0.0, "stimulus_scale": 1.0, key: level}


def calibrate(net, bat, cfg, task, n, *, mode="noise", target=TARGET, iterations=12):
    """Per-network difficulty level giving own-choice accuracy near ``target``.

    mode 'noise': extra noise SD on the stimulus rings (raised from 0).
    mode 'contrast': multiplicative stimulus amplitude (lowered from 1), with
    geometric bisection. Bracketing then bisection run on one fixed calibration
    set (common random numbers). The evaluated level closest to the target is
    kept. Networks already at or below the target at ceiling keep the ceiling
    level and are flagged, as are networks still above it at the search limit.
    Returns (level K, calibration accuracy K, flags K, rows).
    """
    key, ceiling, first, step, limit = MODES[mode]
    harder = (lambda a, b: a > b) if mode == "noise" else (lambda a, b: a < b)
    P = trials(bat, task, n, _task_seed(SEEDS["calibration"], bat, task))
    seed = _task_seed(SEEDS["calibration"], bat, task)
    K = net.K
    rows, levels, accs = [], [], []

    def evaluate(level, label):
        a = choice_accuracy(simulate(net, bat, cfg, P, seed=seed, **_knobs(mode, level))[0])
        levels.append(level.copy()); accs.append(a)
        rows.extend(dict(task=task, seed=s, mode=mode, step=label, **{key: float(level[k])},
                         choice_accuracy=float(a[k]), n=len(P["T"])) for k, s in enumerate(net.seeds))
        return a

    easy = np.full(K, ceiling)
    a0 = evaluate(easy, "ceiling")
    lo, hi = easy.copy(), np.full(K, first)          # lo: easier side, hi: harder side
    for _ in range(int(round(abs(np.log2(limit / first)))) + 1):
        a = evaluate(hi, "bracket")
        move = (a > target) & harder(limit, hi)       # still too easy and not yet at the limit
        if not move.any():
            break
        lo[move] = hi[move]
        hi[move] = np.where(harder(hi[move] * step, limit), limit, hi[move] * step)
    for _ in range(iterations):
        mid = (lo + hi) / 2 if mode == "noise" else np.sqrt(lo * hi)
        a = evaluate(mid, "bisect")
        above = a > target
        lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
    L, A = np.stack(levels), np.stack(accs)
    best = np.argmin(np.abs(A - target), axis=0)
    level, acc = L[best, np.arange(K)], A[best, np.arange(K)]
    flags = np.where(a0 <= target, "below_target_at_ceiling",
                     np.where(A.min(0) > target, "above_target_at_limit", "ok"))
    level = np.where(a0 <= target, ceiling, level)
    acc = np.where(a0 <= target, a0, acc)
    return level, acc, flags, rows


def calibrate_and_validate(net, bat, cfg, tasks, *, mode="noise", n_cal=512, n_valid=1024, target=TARGET):
    """Calibrate every task, then measure both settings on fresh validation trials.

    Returns (JSON-ready settings, calibration rows, validation rows).
    """
    key, ceiling = MODES[mode][:2]
    description = {"noise": "extra noise on stimulus input rings (test time only)",
                   "contrast": "stimulus input rings scaled down (test time only)"}[mode]
    settings = dict(mode=mode, description=description, target=target, band=list(BAND),
                    seeds=list(net.seeds), trial_seeds={k: v for k, v in SEEDS.items() if k != "labels"},
                    tasks={})
    calibration, validation = [], []
    for task in tasks:
        level, acc, flags, rows = calibrate(net, bat, cfg, task, n_cal, mode=mode, target=target)
        calibration.extend(rows)
        knobs = _knobs(mode, level)
        settings["tasks"][task] = dict(extra_input_noise=np.broadcast_to(knobs["extra_input_noise"], net.K).astype(float).tolist(),
                                       stimulus_scale=np.broadcast_to(knobs["stimulus_scale"], net.K).astype(float).tolist(),
                                       calibration_accuracy=[float(x) for x in acc],
                                       flag=[str(f) for f in flags], n_calibration=int(n_cal))
        P = trials(bat, task, n_valid, _task_seed(SEEDS["validation"], bat, task))
        for setting, value in (("ceiling", np.full(net.K, ceiling)), ("matched", level)):
            b, _ = simulate(net, bat, cfg, P, seed=_task_seed(SEEDS["validation"], bat, task),
                            **_knobs(mode, value))
            a = choice_accuracy(b)
            n = np.isfinite(b["choice_correct"]).sum(1)
            for k, s in enumerate(net.seeds):
                validation.append(dict(task=task, seed=s, difficulty=setting, mode=mode, **{key: float(value[k])},
                                       choice_accuracy=float(a[k]), n=int(n[k]),
                                       se=float(np.sqrt(a[k] * (1 - a[k]) / n[k])),
                                       yang_accuracy=float(b["yang_correct"][k].mean()),
                                       in_band=bool(BAND[0] <= a[k] <= BAND[1]), flag=str(flags[k])))
    return settings, pd.DataFrame(calibration), pd.DataFrame(validation)


def label_features(net, bat, cfg, tasks, settings=None, *, n=480, seed_base=SEEDS["labels"]):
    """Window-mean rates and own-response choices on independent label trials.

    ``settings`` None is the ceiling setting; otherwise the calibrated per-network
    noise and/or stimulus scale of each task is used. Both settings share trial
    parameters and noise seeds, so they differ only by the difficulty knob. Returns
    {task: {'pre': K×B×N, 'resp': K×B×N, 'choice': K×B int}}.
    """
    out = {}
    for task in tasks:
        seed = _task_seed(seed_base, bat, task)
        P = trials(bat, task, n, seed)
        knobs = ({} if settings is None else
                 {name: np.asarray(settings["tasks"][task].get(name, default), dtype=float)
                  for name, default in (("extra_input_noise", 0.0), ("stimulus_scale", 1.0))})
        b, W = simulate(net, bat, cfg, P, seed=seed, windows=("pre", "resp"), **knobs)
        if not np.isfinite(b["choice"]).all():
            raise ValueError(f"{task}: label trials must all be respond trials")
        out[task] = dict(pre=W["pre"], resp=W["resp"], choice=b["choice"].astype(int))
    return out
