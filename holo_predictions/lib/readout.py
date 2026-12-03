"""Response and activity readouts, without the original analyses' writers.

Adapted from ``multitask_ti_td/q1.py:features`` and ``tasks.py`` readouts.
The network's response defines choice; the instructed response defines truth.
"""
from __future__ import annotations

import numpy as np
import torch

from multitask_ti_td.tasks import GRACE, PREF, hemifield, performance, popvec, resp_ring_rates

WINDOWS = {"pre": (-15, 0), "resp": (GRACE, GRACE + 15)}


def _array(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def behavior(outputs, params):
    """Return choices and continuous evidence from each network's own response.

    Response-ring activity is averaged from 100 ms after go to the last valid
    trial step, exactly as in q1. The decision variable is the unnormalized
    horizontal population-vector component, sum(ring * cos(PREF)); positive
    values mean rightward evidence. No-go choice/choice_correct/DV entries are
    NaN; ``yang_correct`` still evaluates those trials using fixation output.
    """
    Z = _array(outputs)
    B = len(params["T"])
    if Z.ndim != 4 or Z.shape[1] != B:
        raise ValueError("Outputs must be K×B×T×O matching trial parameters")
    K = Z.shape[0]
    choice = np.full((K, B), np.nan)
    dv = np.full((K, B), np.nan)
    respond = np.asarray(params["respond"], dtype=bool)
    truth = hemifield(np.asarray(params["resp_dir"]))
    shares = params.get("resp_share", np.zeros(B))
    for i in np.flatnonzero(respond):
        start, stop = int(params["resp_on"][i]) + GRACE, int(params["T"][i])
        if not 0 <= start < stop <= Z.shape[2]:
            raise ValueError("Trial has no valid post-grace response window")
        ring = resp_ring_rates(Z[:, i, start:stop], params["resp_ring"][i], shares[i]).mean(1)
        choice[:, i] = hemifield(popvec(ring))
        dv[:, i] = (ring * np.cos(PREF)).sum(-1)
    correct = np.where(respond[None], choice == truth[None], np.nan)
    last = np.asarray(params["T"], dtype=int) - 1
    if (last < 0).any() or (last >= Z.shape[2]).any():
        raise ValueError("Invalid final trial step")
    yang = np.stack([
        performance(Z[k, np.arange(B), last], respond, params["resp_dir"],
                    params["resp_ring"], shares)
        for k in range(K)
    ])
    return dict(choice=choice, decision_variable=dv, truth=truth,
                choice_correct=correct, yang_correct=yang, respond=respond)


def window_rates(rates, params, window="pre"):
    """Trial-wise mean rates in q1's pre or response window, shape K×B×N."""
    if window not in WINDOWS:
        raise ValueError(f"Unknown rate window: {window}")
    R = _array(rates)
    if R.ndim != 4 or R.shape[1] != len(params["T"]):
        raise ValueError("Rates must be K×B×T×N matching trial parameters")
    before, after = WINDOWS[window]
    result = []
    for i, go in enumerate(params["resp_on"]):
        start, stop = int(go) + before, int(go) + after
        if not 0 <= start < stop <= min(int(params["T"][i]), R.shape[2]):
            raise ValueError("Activity window lies outside the valid trial")
        result.append(R[:, i, start:stop].mean(1))
    return np.stack(result, axis=1)
