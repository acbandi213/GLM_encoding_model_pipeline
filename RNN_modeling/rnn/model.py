"""
model.py
========
RecurrentNetwork — continuous-time rate RNN (PyTorch) for the cross-modal
context-switching task, with an L1-on-W_rec recurrence knob (Kong's method).

Dynamics
--------
    h_{t+1} = (1 - alpha) * h_t + alpha * f(W_rec h_t + W_in x_t + b + xi_t)
    alpha   = dt / tau
    xi_t    ~ N(0, recurrent_noise^2)   (injected pre-activation during training)
    f       = ReLU  ->  activity >= 0   (clean non-negative Poisson readout)

Readout
-------
    logits_t = W_out h_t + b_out        (2 units: L / R choice)

Recurrence knob
---------------
    l1_recurrent() returns ||W_rec||_1 ; the Trainer adds lambda * this to the
    loss. Sweeping lambda from large (sparse W_rec) to small (dense) is the
    control variable (M3, later).

Negative control
----------------
    recurrent=False zeroes W_rec and freezes it (requires_grad=False): the unit
    activity is then a leaky per-timestep nonlinear transform of the inputs with
    NO temporal/recurrent mixing across units -> the coupling readout should find
    ~no structure and few CD units. This is the feedforward control.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from .task import N_INPUTS


@dataclass
class ModelConfig:
    n_units: int = 128
    n_inputs: int = N_INPUTS
    n_outputs: int = 2
    dt: float = 0.1
    tau: float = 1.0            # -> alpha = dt/tau = 0.1
    recurrent_noise: float = 0.05
    g: float = 1.2             # initial spectral gain of W_rec
    input_scale: float = 1.0
    recurrent: bool = True     # False -> feedforward negative control
    aux_position: bool = False # add a position readout head so an auxiliary
                               # position-decoding loss can force the hidden state
                               # to represent corridor position (like real PPC),
                               # giving units strong GLM-readable place-field structure
    seed: int = 0


class RecurrentNetwork(nn.Module):
    def __init__(self, config: Optional[ModelConfig] = None):
        super().__init__()
        self.cfg = config if config is not None else ModelConfig()
        c = self.cfg
        self.alpha = c.dt / c.tau

        g_cpu = torch.Generator().manual_seed(c.seed)

        N = c.n_units
        # Input weights
        self.W_in = nn.Parameter(
            (c.input_scale / np.sqrt(c.n_inputs))
            * torch.randn(N, c.n_inputs, generator=g_cpu)
        )
        # Recurrent weights: random Gaussian with spectral gain g/sqrt(N)
        W_rec0 = (c.g / np.sqrt(N)) * torch.randn(N, N, generator=g_cpu)
        self.W_rec = nn.Parameter(W_rec0)
        # Bias and readout
        self.b = nn.Parameter(torch.zeros(N))
        self.W_out = nn.Parameter(
            (1.0 / np.sqrt(N)) * torch.randn(c.n_outputs, N, generator=g_cpu)
        )
        self.b_out = nn.Parameter(torch.zeros(c.n_outputs))

        # Optional auxiliary position readout head (linear, hidden -> scalar position)
        if c.aux_position:
            self.W_pos = nn.Parameter((1.0 / np.sqrt(N)) * torch.randn(1, N, generator=g_cpu))
            self.b_pos = nn.Parameter(torch.zeros(1))

        if not c.recurrent:
            # Feedforward negative control: no recurrent mixing.
            with torch.no_grad():
                self.W_rec.zero_()
            self.W_rec.requires_grad_(False)

        self.f = nn.ReLU()

    # ------------------------------------------------------------------
    def init_hidden(self, batch_size: int, device=None) -> torch.Tensor:
        device = device if device is not None else self.W_rec.device
        return torch.zeros(batch_size, self.cfg.n_units, device=device)

    def forward(self, x: torch.Tensor, h0: Optional[torch.Tensor] = None,
                noise: bool = True):
        """
        Roll the network over a sequence.

        Parameters
        ----------
        x     : (batch, T, n_inputs) float tensor
        h0    : (batch, n_units) or None -> zeros
        noise : add recurrent Gaussian noise (True during training)

        Returns
        -------
        hidden : (batch, T, n_units)  — non-negative unit activity (ReLU)
        logits : (batch, T, n_outputs)
        h_last : (batch, n_units)
        """
        batch, T, _ = x.shape
        h = self.init_hidden(batch, x.device) if h0 is None else h0
        alpha = self.alpha
        sigma = self.cfg.recurrent_noise if noise else 0.0

        hidden_steps = []
        for t in range(T):
            pre = (h @ self.W_rec.T) + (x[:, t, :] @ self.W_in.T) + self.b
            if sigma > 0:
                pre = pre + sigma * torch.randn_like(pre)
            r = self.f(pre)
            h = (1.0 - alpha) * h + alpha * r
            hidden_steps.append(h)

        hidden = torch.stack(hidden_steps, dim=1)             # (batch, T, N)
        logits = hidden @ self.W_out.T + self.b_out           # (batch, T, n_out)
        return hidden, logits, h

    # ------------------------------------------------------------------
    def position_readout(self, hidden: torch.Tensor) -> torch.Tensor:
        """Linear position estimate from hidden activity: (batch, T, n_units) -> (batch, T)."""
        return (hidden @ self.W_pos.T + self.b_pos).squeeze(-1)

    def l1_recurrent(self) -> torch.Tensor:
        """L1 norm of the recurrent weight matrix (the recurrence penalty)."""
        return self.W_rec.abs().sum()

    def recurrent_density(self, thresh: float = 1e-3) -> float:
        """Fraction of |W_rec| entries above `thresh` (effective connectivity)."""
        with torch.no_grad():
            return float((self.W_rec.abs() > thresh).float().mean())

    def spectral_radius(self) -> float:
        with torch.no_grad():
            eig = torch.linalg.eigvals(self.W_rec)
            return float(eig.abs().max())
