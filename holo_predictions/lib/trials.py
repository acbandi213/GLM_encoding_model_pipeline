"""Fresh trial generation and test-only input degradation.

Trial filtering and ring-channel identification are copied from
``multitask_ti_td/dynamics.py:trials, ring_channels``. Rendering calls only
the audited read-only ``tasks.render``; none of the dynamics stages is used.
"""
from __future__ import annotations

import numpy as np
import torch

from multitask_ti_td.tasks import N_RING, render
from .stim import seeded_rng

CUE_STEPS = 15                      # 300 ms at dt = 20 ms


def trials(bat, task, n, seed, *, respond_only=True, test=True):
    """Generate an independent task set; optionally retain respond trials only.

    ``n`` is the number sampled before filtering, matching dynamics.trials.
    Use distinct seeds for labels, calibration, validation, and predictions.
    """
    index = bat.names.index(task) if isinstance(task, str) else int(task)
    rng = np.random.default_rng([int(seed), 31, index])
    P = bat.sample(rng, int(n), task=index, test=test)
    keep = np.flatnonzero(P["respond"]) if respond_only else np.arange(len(P["T"]))
    return {k: (v[keep] if k != "meta" else {m: a[keep] for m, a in v.items()})
            for k, v in P.items()}


def ring_channels(bat):
    return slice(1, 1 + getattr(bat, "n_in_rings", 3) * N_RING)


def _per_network(value, K, dtype, device, name):
    value = torch.as_tensor(value, dtype=dtype, device=device)
    if value.ndim == 0:
        value = value.expand(K)
    if value.shape != (K,) or not bool(torch.isfinite(value).all()) or bool((value < 0).any()):
        raise ValueError(f"{name} must be a finite nonnegative scalar or length-K vector")
    return value[:, None, None, None]


@torch.no_grad()
def render_inputs(net, bat, cfg, P, *, seed, noise=True, stimulus_scale=1.0,
                  extra_input_noise=0.0, device=None):
    """Render K independent input-noise streams, preserving rule/fixation signals.

    ``stimulus_scale`` and ``extra_input_noise`` can be scalars or length-K
    vectors. Scale affects stimulus signal only. Standard Yang input noise
    (sqrt(2/alpha) * cfg['sigma_in']) remains on every channel when enabled;
    additional noise of absolute SD ``extra_input_noise`` is restricted to
    stimulus channels and valid trial steps. No labels or parameters change.
    The additional SD is specified directly per timestep, without Yang's
    sqrt(2/alpha) factor. Set both degradation values to 1 and 0 for baseline.
    """
    if len(P["T"]) == 0:
        raise ValueError("Cannot render an empty trial set")
    device = net.b.device if device is None else torch.device(device)
    d = render(P, bat.n_rules, device, sigma_in=0.0, alpha=net.alpha,
               noise=False, **getattr(bat, "render_kw", {}))
    u = d["inputs"][None].expand(net.K, *d["inputs"].shape).clone()
    scale = _per_network(stimulus_scale, net.K, u.dtype, device, "stimulus_scale")
    extra = _per_network(extra_input_noise, net.K, u.dtype, device, "extra_input_noise")
    channels = ring_channels(bat)
    u[..., channels] *= scale
    with seeded_rng(seed, device):
        if noise and cfg.get("sigma_in", 0.01) > 0:
            u += np.sqrt(2.0 / net.alpha) * cfg.get("sigma_in", 0.01) * torch.randn_like(u)
        if bool((extra > 0).any()):
            u[..., channels] += (extra * torch.randn_like(u[..., channels])
                                  * d["valid"][None, ..., None])
    return u


def epoch_bounds(P, epoch):
    """Get fixed task-level bounds for pre, cue, or whole stimulation.

    ``pre`` is the last 300 ms before go. ``cue`` is the first 300 ms of the
    first physical stimulus event (shorter if the event is shorter); the full
    event can run to trial end and would cover the response read-out (Akhil,
    2026-10-29). ``whole`` is first cue onset to go. Their overlap is not
    artificially removed. Empty whole windows (e.g. Pursuit/RT tasks) raise ValueError;
    the caller must report the unavailable condition rather than shift it.
    Mixed timing or first-event durations also raise instead of silently
    applying one trial's bounds to every trial.
    """
    if len(P["T"]) == 0:
        raise ValueError("Cannot choose an epoch for empty trials")
    go = np.asarray(P["resp_on"], dtype=int)
    if epoch == "pre":
        starts, stops = go - 15, go
    elif epoch in ("cue", "whole"):
        if (np.asarray(P["n_ev"]) < 1).any():
            raise ValueError("Cue epoch requires a stimulus event on every trial")
        starts = np.asarray(P["ev_on"][:, 0], dtype=int)
        stops = (np.minimum(starts + CUE_STEPS, np.asarray(P["ev_off"][:, 0], dtype=int))
                 if epoch == "cue" else go)
    else:
        raise ValueError(f"Unknown stimulation epoch: {epoch}")
    if len(np.unique(starts)) != 1 or len(np.unique(stops)) != 1:
        raise ValueError(f"{epoch} epoch has variable timing; split trials into fixed epochs")
    start, stop = int(starts[0]), int(stops[0])
    if not 0 <= start < stop <= int(np.min(P["T"])):
        raise ValueError(f"Empty or invalid {epoch} epoch [{start}, {stop})")
    return start, stop
