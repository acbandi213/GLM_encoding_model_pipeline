"""
model_ppc.py
============
PPCRecurrentNetwork — a PPC-native rate RNN (Phase 4). Same continuous-time ReLU
dynamics as `model.RecurrentNetwork`, but with ONE structural prior added:
**per-unit population-coupling heterogeneity** (Okun et al. 2015 — a cell's
coupling to the surrounding population is a stable, intrinsic, cell-to-cell varying
attribute). Each unit i gets a fixed coupling scale h_i drawn from a heavy-tailed
(lognormal) distribution; h_i scales unit i's recurrent IN and OUT connectivity, so

    W_eff[i, j] = h_i * W_rec[i, j] * h_j            (W_eff = diag(h) @ W_rec @ diag(h))

  * high h_i  -> strong in AND out coupling      = a densely-embedded HUB
  * low  h_i  -> weak in/out coupling            = a sparse, self-clustered PERIPHERAL unit

`W_rec` remains fully learnable; we build in the *distribution* of coupling (the
prior), NOT the CI/CD assignment or any functional role. Whether the dense hubs
turn out to be the context-INVARIANT units (so coupling aligns with the CI/CD axis,
giving the negative coupling-gain-vs-|CPI| slope) is the thing M4.1 tests — it is
not guaranteed by the prior.

Why this and not the Phase-3 emergence bet: Phase 3 tried to make the coupling
architecture *emerge* from task training + recurrence tuning; the resulting LOO
coupling slope was noise-dominated (≈0 mean over 6 seeds). Phase 4 instead builds a
network that HAS the coupling structure, reproduces the findings, and can then be
perturbed cell-by-cell (the in-silico photostim twin, Part B).

Drop-in compatibility
---------------------
Exposes the same interface as `RecurrentNetwork` (forward / init_hidden /
position_readout / l1_recurrent / W_in / W_rec / W_out / .cfg with n_units &
aux_position), so `EnrichedTrainer`, `EnrichedRNNSessionExporter`, and the GLM
readout all work unchanged.

Controls & ladder hooks
-----------------------
  * coupling_mode='homogeneous'  -> all h_i = 1 (the coupling-HOMOGENEOUS control
    net, Part D: should show flat influence-vs-|CPI| and no CI/CD asymmetry).
  * route_context_to_periphery   -> (ladder rung 2) scale the context/belief input
    channels toward LOW-h units, so context-dependence lives in the sparse
    periphery and the hubs carry the invariant decision. OFF by default (rung 1 is
    the honest, least-built-in test: prior + task only).
  * recurrent=False              -> feedforward negative control (W_rec frozen at 0).
"""

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from .task import N_INPUTS


@dataclass
class PPCModelConfig:
    n_units: int = 256
    n_inputs: int = N_INPUTS
    n_outputs: int = 2
    dt: float = 0.1
    tau: float = 1.0                 # -> alpha = dt/tau = 0.1
    recurrent_noise: float = 0.10
    g: float = 1.2                   # target spectral radius of the EFFECTIVE W_eff
    input_scale: float = 1.0
    recurrent: bool = True           # False -> feedforward negative control
    aux_position: bool = False
    # --- motor head (Phase 4 behavioral model): hidden -> self-generated movement ---
    # n_motor>0 adds a linear readout producing the motor command (e.g. [forward speed,
    # steering]) that the closed-loop behavioral task integrates into the trajectory.
    # 0 = no motor head (backward compatible with the h_i pilot code).
    n_motor: int = 0

    # --- the one structural prior: per-unit coupling heterogeneity (Okun) --------
    coupling_mode: str = 'inout'     # 'inout' (h scales W_rec in & out) | 'homogeneous' (all h=1, control)
    coupling_sigma: float = 0.60     # sigma of the lognormal on h_i (heavy tail; 0 -> homogeneous)
    normalize_spectral: bool = True  # rescale W_rec at init so radius(W_eff) == g regardless of the h draw

    # --- ladder rung 2 (off by default; rung 1 = prior + task only) --------------
    route_context_to_periphery: bool = False
    # input channels whose weights get scaled toward low-h units (context/belief).
    # Defaults set by the driver from the enriched task's channel indices.
    context_input_channels: tuple = ()
    context_route_strength: float = 1.0   # how hard to bias context inputs to low-h units

    seed: int = 0


class PPCRecurrentNetwork(nn.Module):
    def __init__(self, config: Optional[PPCModelConfig] = None):
        super().__init__()
        self.cfg = config if config is not None else PPCModelConfig()
        c = self.cfg
        self.alpha = c.dt / c.tau
        N = c.n_units

        g_cpu = torch.Generator().manual_seed(c.seed)

        # --- per-unit coupling scale h_i (the structural prior) ------------------
        if c.coupling_mode == 'homogeneous' or c.coupling_sigma <= 0:
            h = torch.ones(N)
        elif c.coupling_mode == 'inout':
            # lognormal: h = exp(sigma * z), z ~ N(0,1). Normalizing to mean(h^2)=1
            # only pins a canonical scale for the cell-to-cell SPREAD of coupling; the
            # *overall* recurrent gain is set by the spectral renorm below (radius(W_eff)
            # forced to g), which fully absorbs any uniform rescale of h. sigma=0.6 gives
            # ~30-60x hub/periphery dynamic range in h^2 (heavier than Okun's ~order of
            # magnitude — lower sigma toward ~0.4 for a more literature-matched tail).
            z = torch.randn(N, generator=g_cpu)
            h = torch.exp(c.coupling_sigma * z)
            h = h / torch.sqrt((h ** 2).mean())
        else:
            raise ValueError(f"unknown coupling_mode {c.coupling_mode!r}")
        self.register_buffer('h', h)                     # fixed prior, saved in state_dict
        # No self-coupling (no autapse): keep the effective recurrent matrix HOLLOW. This
        # removes the h_i^2 self-weight on the diagonal — which, being heavy-tailed, would
        # otherwise dominate the spectral radius for the largest-h unit and make the
        # renorm detune the genuine off-diagonal (population) recurrence differently every
        # seed (a seed-noise + inout-vs-homogeneous-control confound, since the leak term
        # (1-alpha) already provides self-dynamics).
        self.register_buffer('offdiag_mask', 1.0 - torch.eye(N))

        # --- weights ------------------------------------------------------------
        self.W_in = nn.Parameter(
            (c.input_scale / np.sqrt(c.n_inputs)) * torch.randn(N, c.n_inputs, generator=g_cpu))
        W_rec0 = (c.g / np.sqrt(N)) * torch.randn(N, N, generator=g_cpu)
        self.W_rec = nn.Parameter(W_rec0)
        self.b = nn.Parameter(torch.zeros(N))
        self.W_out = nn.Parameter((1.0 / np.sqrt(N)) * torch.randn(c.n_outputs, N, generator=g_cpu))
        self.b_out = nn.Parameter(torch.zeros(c.n_outputs))
        if c.aux_position:
            self.W_pos = nn.Parameter((1.0 / np.sqrt(N)) * torch.randn(1, N, generator=g_cpu))
            self.b_pos = nn.Parameter(torch.zeros(1))
        if c.n_motor > 0:
            self.W_motor = nn.Parameter((1.0 / np.sqrt(N)) * torch.randn(c.n_motor, N, generator=g_cpu))
            self.b_motor = nn.Parameter(torch.zeros(c.n_motor))

        # --- ladder rung 2: bias context inputs toward low-h (peripheral) units --
        if c.route_context_to_periphery and c.context_input_channels:
            # scale each context channel's input column by a per-unit factor that is
            # LARGE for low-h units and SMALL for high-h hubs -> context/belief drive
            # lands in the periphery. Multiplicative, applied once at init (W_in stays
            # learnable, this just sets the initial routing bias).
            inv = (1.0 / self.h)                          # high for low-h units
            inv = inv / inv.mean()
            route = inv ** c.context_route_strength
            with torch.no_grad():
                for ch in c.context_input_channels:
                    self.W_in[:, int(ch)] *= route

        if not c.recurrent:
            with torch.no_grad():
                self.W_rec.zero_()
            self.W_rec.requires_grad_(False)

        # rescale W_rec so the EFFECTIVE recurrent operator has spectral radius ~ g,
        # independent of the particular h draw (keeps g comparable across seeds/modes).
        if c.recurrent and c.normalize_spectral:
            with torch.no_grad():
                r = self._effective_spectral_radius()
                if r > 1e-6:
                    self.W_rec.mul_(c.g / r)

        self.f = nn.ReLU()

    # ------------------------------------------------------------------
    def effective_W_rec(self) -> torch.Tensor:
        """W_eff = (diag(h) @ W_rec @ diag(h)) with a HOLLOW (zero) diagonal — the
        coupling-scaled recurrent operator with no self-coupling. Zeroing the diagonal
        removes the h_i^2 self-weight that would otherwise dominate the spectral radius
        for the heaviest-tailed unit and detune the population recurrence per seed."""
        h = self.h
        return (h[:, None] * self.W_rec * h[None, :]) * self.offdiag_mask

    def effective_inout_strength(self) -> np.ndarray:
        """Per-unit total effective in+out coupling strength |W_eff|.sum(rows)+.sum(cols).
        corr(h, this) over responsive units is the readout-independent guard that training
        did NOT erode the hub structure the prior built in (want strongly positive)."""
        with torch.no_grad():
            W = self.effective_W_rec().abs()
            return (W.sum(dim=1) + W.sum(dim=0)).cpu().numpy()

    def _effective_spectral_radius(self) -> float:
        with torch.no_grad():
            eig = torch.linalg.eigvals(self.effective_W_rec())
            return float(eig.abs().max())

    def init_hidden(self, batch_size: int, device=None) -> torch.Tensor:
        device = device if device is not None else self.W_rec.device
        return torch.zeros(batch_size, self.cfg.n_units, device=device)

    def step(self, x_t: torch.Tensor, state: torch.Tensor, noise: bool = True,
             W_eff_T: Optional[torch.Tensor] = None) -> torch.Tensor:
        """One continuous-time update: (batch,n_inputs) x (batch,N) -> (batch,N).
        The closed-loop behavioral task calls this per timestep so it can read the
        motor command from `state` and generate the next input. Pass a precomputed
        W_eff_T (effective_W_rec().T) to avoid recomputing it every step."""
        if W_eff_T is None:
            W_eff_T = self.effective_W_rec().T
        pre = (state @ W_eff_T) + (x_t @ self.W_in.T) + self.b
        sigma = self.cfg.recurrent_noise if noise else 0.0
        if sigma > 0:
            pre = pre + sigma * torch.randn_like(pre)
        r = self.f(pre)
        return (1.0 - self.alpha) * state + self.alpha * r

    def forward(self, x: torch.Tensor, h0: Optional[torch.Tensor] = None, noise: bool = True):
        """
        x     : (batch, T, n_inputs); h0 : (batch, n_units) or None; noise : add xi.
        Returns hidden (batch,T,N), logits (batch,T,n_out), h_last (batch,N).
        """
        batch, T, _ = x.shape
        state = self.init_hidden(batch, x.device) if h0 is None else h0
        alpha = self.alpha
        sigma = self.cfg.recurrent_noise if noise else 0.0
        W_eff_T = self.effective_W_rec().T              # (N,N); recompute each call (h fixed, W_rec learns)

        hidden_steps = []
        for t in range(T):
            pre = (state @ W_eff_T) + (x[:, t, :] @ self.W_in.T) + self.b
            if sigma > 0:
                pre = pre + sigma * torch.randn_like(pre)
            r = self.f(pre)
            state = (1.0 - alpha) * state + alpha * r
            hidden_steps.append(state)

        hidden = torch.stack(hidden_steps, dim=1)
        logits = hidden @ self.W_out.T + self.b_out
        return hidden, logits, state

    # ------------------------------------------------------------------
    def position_readout(self, hidden: torch.Tensor) -> torch.Tensor:
        return (hidden @ self.W_pos.T + self.b_pos).squeeze(-1)

    def motor_readout(self, h_state: torch.Tensor) -> torch.Tensor:
        """Linear motor command from the current hidden state: (batch, N) -> (batch, n_motor).
        The behavioral task integrates this into the self-generated trajectory."""
        return h_state @ self.W_motor.T + self.b_motor

    def l1_recurrent(self) -> torch.Tensor:
        """L1 of the RAW learnable W_rec (matches the parent RecurrentNetwork).
        NOTE: penalize the raw weights, NOT the effective matrix — an L1 on
        effective_W_rec() would carry an h_i*h_j factor that shrinks hub in/out
        connections hardest, actively eroding the built-in coupling prior. Keep
        lambda_l1 = lambda_act = 0 for all M4.1 gate seeds regardless."""
        return self.W_rec.abs().sum()

    def recurrent_density(self, thresh: float = 1e-3) -> float:
        with torch.no_grad():
            return float((self.effective_W_rec().abs() > thresh).float().mean())

    def spectral_radius(self) -> float:
        return self._effective_spectral_radius()

    # ------------------------------------------------------------------
    def coupling_scale(self) -> np.ndarray:
        """The per-unit prior h_i (numpy), for the h -> coupling -> |CPI| diagnostic."""
        return self.h.detach().cpu().numpy()
