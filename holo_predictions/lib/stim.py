"""Read-only, in-memory stimulation of stored Yang networks.

The segmentation follows ``multitask_ti_td/model.py:BatchedYangRNN.forward``.
No original parameter is changed and this module never writes an output file.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib

import numpy as np
import torch


@contextmanager
def seeded_rng(seed, device):
    """Replay CPU/MPS noise without consuming the caller's random stream."""
    if seed is None:
        yield
        return
    device = torch.device(device)
    if device.type not in ("cpu", "mps"):
        raise ValueError("Explicit replay currently supports CPU and MPS only")
    cpu_state = torch.random.get_rng_state()
    mps_state = torch.mps.get_rng_state() if device.type == "mps" else None
    try:
        torch.random.default_generator.manual_seed(int(seed))
        if device.type == "mps":
            torch.mps.manual_seed(int(seed))
        yield
    finally:
        torch.random.set_rng_state(cpu_state)
        if mps_state is not None:
            torch.mps.set_rng_state(mps_state)


def _unit_values(value, net, u, name):
    value = torch.as_tensor(value, dtype=u.dtype, device=u.device)
    if value.ndim > 2:
        raise ValueError(f"{name} must be scalar, (N,), or (K,N)")
    try:
        value = torch.broadcast_to(value, (net.K, net.N))
    except RuntimeError as exc:
        raise ValueError(f"{name} must broadcast to ({net.K}, {net.N})") from exc
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} contains nonfinite values")
    return value


@torch.no_grad()
def chained_forward(net, u, start, stop, *, current=0.0, mask=None,
                    silence=False, noise=False, seed=None, r0=None):
    """Return full ``(rates, outputs)`` with a pulse on ``[start, stop)``.

    ``current`` is an absolute bias current (scalar, N, or K×N); ``mask`` is
    a binary targeting mask with the same broadcasting rules. With
    ``silence=True``, targeted rates are zeroed only during the pulse. A copy
    of the module receives the bias change; the original supplies both other
    segments. Render inputs once and pass the same ``seed`` for paired runs.
    Empty leading/trailing segments and a zero-duration pulse are supported.
    """
    if u.ndim != 4 or u.shape[0] != net.K or u.shape[-1] != net.n_inputs:
        raise ValueError("Inputs must have shape (K, trials, time, n_inputs)")
    T = u.shape[2]
    if isinstance(start, bool) or isinstance(stop, bool) or int(start) != start or int(stop) != stop:
        raise ValueError("Pulse boundaries must be integer timesteps")
    start, stop = int(start), int(stop)
    if T == 0 or not 0 <= start <= stop <= T:
        raise ValueError("Require nonempty trial and 0 <= start <= stop <= T")
    target = _unit_values(1.0 if mask is None else mask, net, u, "mask")
    if not bool(((target == 0) | (target == 1)).all()):
        raise ValueError("Target mask must contain only zeros and ones")
    delta = _unit_values(current, net, u, "current") * target
    stimulated = copy.deepcopy(net)
    stimulated.b.add_(delta)
    rate_mask = 1.0 - target if silence else None
    state = r0
    rates, outputs = [], []
    with seeded_rng(seed, u.device):
        for module, left, right, sil in (
            (net, 0, start, None),
            (stimulated, start, stop, rate_mask),
            (net, stop, T, None),
        ):
            if left == right:
                continue
            R, Z = module(u[:, :, left:right], noise=noise, silence=sil,
                          keep_rates=True, r0=state)
            state = R[:, :, -1]
            rates.append(R)
            outputs.append(Z)
    return torch.cat(rates, dim=2), torch.cat(outputs, dim=2)


@torch.no_grad()
def stimulate_from(net, u, baseline_rates, start, stop, *, current=0.0, mask=None,
                   silence=False, noise=False, seed=None):
    """``chained_forward`` from the pulse onset on, reusing a baseline run.

    ``baseline_rates`` must be the unperturbed full run of ``net`` on ``u`` with
    the same ``noise`` and ``seed``. Steps before ``start`` are identical in the
    baseline and the stimulated run, so they are not recomputed: the state at
    ``start - 1`` is taken from the baseline and the private-noise stream is
    advanced by the ``start`` draws the baseline consumed. Returns rates and
    outputs for steps ``start .. T-1`` only.
    """
    K, B, T, _ = u.shape
    start, stop = int(start), int(stop)
    if not 0 <= start <= stop <= T or start == T:
        raise ValueError("Require 0 <= start <= stop <= T and start < T")
    if baseline_rates.shape != (K, B, T, net.N):
        raise ValueError("baseline_rates must be the full K×B×T×N baseline run")
    if noise and net.sigma_rec > 0 and seed is None:
        raise ValueError("Noisy replay needs the baseline's recurrent seed")
    target = _unit_values(1.0 if mask is None else mask, net, u, "mask")
    if not bool(((target == 0) | (target == 1)).all()):
        raise ValueError("Target mask must contain only zeros and ones")
    stimulated = copy.deepcopy(net)
    stimulated.b.add_(_unit_values(current, net, u, "current") * target)
    rate_mask = 1.0 - target if silence else None
    state = None if start == 0 else baseline_rates[:, :, start - 1]
    rates, outputs = [], []
    with seeded_rng(seed, u.device):
        if noise and net.sigma_rec > 0:
            for _ in range(start):                     # the baseline's draws before onset
                torch.randn((K, B, net.N), dtype=u.dtype, device=u.device)
        for module, left, right, sil in ((stimulated, start, stop, rate_mask), (net, stop, T, None)):
            if left == right:
                continue
            R, Z = module(u[:, :, left:right], noise=noise, silence=sil, keep_rates=True, r0=state)
            state = R[:, :, -1]
            rates.append(R)
            outputs.append(Z)
    return torch.cat(rates, dim=2), torch.cat(outputs, dim=2)


def state_dict_hash(net):
    """Hash names, dtypes, dimensions and exact parameter/buffer bytes."""
    digest = hashlib.sha256()
    for name, value in sorted(net.state_dict().items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode() + b"\0")
        digest.update(str(array.dtype).encode() + b"\0")
        digest.update(str(array.shape).encode() + b"\0")
        digest.update(array.tobytes())
    return digest.hexdigest()


@torch.no_grad()
def total_input_sd(net, u, rates, start, stop, *, r0=None, noise_seed=None):
    """SD across trials of each unit's window-mean total input, shape K×N.

    The window mean is taken *before* the across-trial sample SD (ddof=1).
    Input at t uses the previous state r[t-1], not r[t]. When ``noise_seed``
    is supplied it must be the recurrent seed used for the baseline run;
    replay adds the exact private-current innovations to the window mean.
    Without it the quantity excludes private innovations themselves (their
    effects on the supplied states and input noise remain included).
    """
    start, stop = int(start), int(stop)
    if not 0 <= start < stop <= u.shape[2]:
        raise ValueError("Input SD requires a nonempty valid window")
    if rates.shape != (*u.shape[:3], net.N) or u.shape[1] < 2:
        raise ValueError("Matching full-trial rates and at least two trials are required")
    initial = torch.zeros_like(rates[:, :, 0]) if r0 is None else r0
    if start == 0:
        previous_sum = initial + rates[:, :, :stop - 1].sum(2)
    else:
        previous_sum = rates[:, :, start - 1:stop - 1].sum(2)
    mean_previous = previous_sum / (stop - start)
    mean_u = u[:, :, start:stop].mean(2)
    mean_input = (torch.einsum("kbi,kni->kbn", mean_u, net.W_in)
                  + torch.einsum("kbj,knj->kbn", mean_previous, net.W_rec)
                  + net.b[:, None])
    if noise_seed is not None and net.sigma_rec > 0:
        innovation_sum = torch.zeros_like(mean_input)
        with seeded_rng(noise_seed, u.device):
            for t in range(stop):
                innovation = torch.randn_like(mean_input)
                if t >= start:
                    innovation_sum.add_(innovation)
        mean_input += np.sqrt(2.0 / net.alpha) * net.sigma_rec * innovation_sum / (stop - start)
    return mean_input.std(dim=1, correction=1)


@torch.no_grad()
def within_condition_input_sd(net, u, rates, start, stop, conditions, *, r0=None, noise_seed=None):
    """Per-step SD of each unit's total input around its condition mean, K×N.

    Total input at step t is W_in u[t] + W_rec r[t-1] + b (+ the replayed private
    innovation when ``noise_seed`` is the baseline recurrent seed). For every
    network, step and condition (``conditions``: K×B integer codes, e.g. stimulus
    × own choice) the condition mean is subtracted, which removes the time course
    and all tuning to the condition. Residual variance is pooled over trials and
    steps with ddof = number of condition cells per step, then square-rooted. A
    per-step SD does not shrink with epoch length, unlike a window-mean SD.
    """
    start, stop = int(start), int(stop)
    if not 0 <= start < stop <= u.shape[2]:
        raise ValueError("Input SD requires a nonempty valid window")
    if rates.shape != (*u.shape[:3], net.N):
        raise ValueError("Matching full-trial rates are required")
    codes = np.asarray(conditions)
    if codes.shape != tuple(u.shape[:2]):
        raise ValueError("conditions must be K×B")
    initial = torch.zeros_like(rates[:, :, 0]) if r0 is None else r0
    previous = torch.cat([initial[:, :, None], rates[:, :, :-1]], 2)[:, :, start:stop]
    x = (torch.einsum("kbti,kni->kbtn", u[:, :, start:stop], net.W_in)
         + torch.einsum("kbtj,knj->kbtn", previous, net.W_rec) + net.b[:, None, None])
    if noise_seed is not None and net.sigma_rec > 0:
        with seeded_rng(noise_seed, u.device):
            for t in range(stop):
                innovation = torch.randn_like(rates[:, :, 0])
                if t >= start:
                    x[:, :, t - start] += np.sqrt(2.0 / net.alpha) * net.sigma_rec * innovation
    sd = torch.full((net.K, net.N), float("nan"), dtype=x.dtype, device=x.device)
    for k in range(net.K):
        residual = torch.zeros_like(x[k])
        cells = np.unique(codes[k])
        for c in cells:
            m = torch.as_tensor(codes[k] == c, device=x.device)
            residual[m] = x[k, m] - x[k, m].mean(0, keepdim=True)
        dof = (len(codes[k]) - len(cells)) * (stop - start)
        if dof > 0:
            sd[k] = torch.sqrt((residual ** 2).sum((0, 1)) / dof)
    return sd


def rate_change_fraction(baseline_rates, stimulated_rates, choices, start, stop,
                         *, min_selectivity=1e-8):
    """Signed pulse response divided by within-task right-minus-left rate.

    Outputs are NumPy K×N arrays. Selectivity uses baseline *network choices*
    on the supplied trials; absent choices or near-zero selectivity give NaN,
    never a fabricated zero or an unbounded ratio. Nonrespond trials may be
    excluded by supplying NaN choices.
    """
    def array(value):
        return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
    base, stim, choices = array(baseline_rates), array(stimulated_rates), array(choices)
    if base.shape != stim.shape or base.ndim != 4 or choices.shape != base.shape[:2]:
        raise ValueError("Rates must match as K×B×T×N; choices must be K×B")
    if not 0 <= start < stop <= base.shape[2]:
        raise ValueError("Selectivity requires a nonempty valid window")
    x0, x1 = base[:, :, start:stop].mean(2), stim[:, :, start:stop].mean(2)
    change = (x1 - x0).mean(1)
    selectivity = np.full_like(change, np.nan)
    for k in range(len(base)):
        right, left = choices[k] == 1, choices[k] == 0
        if right.any() and left.any():
            selectivity[k] = x0[k, right].mean(0) - x0[k, left].mean(0)
    fraction = np.full_like(change, np.nan)
    valid = np.isfinite(selectivity) & (np.abs(selectivity) > min_selectivity)
    np.divide(change, selectivity, out=fraction, where=valid)
    return dict(rate_change=change, selectivity=selectivity, fraction=fraction)
