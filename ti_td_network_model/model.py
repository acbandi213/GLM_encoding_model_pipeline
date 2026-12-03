"""A plain rate RNN with unit pools.

    x_{t+1} = (1 - alpha) x_t + alpha (W_rec r_t + W_in u_t + b + sigma xi_t),   r = f(x),   alpha = dt / tau
    y_t     = W_out r_t + b_out

f = ReLU (default) or softplus. xi is private Gaussian noise on every unit's input current. `pool` (N,) is fixed at
initialisation: 1 = TI, 0 = TD, -1 = unconstrained; it is stored in the module and in every checkpoint.
`forward(..., silence=mask)` multiplies the rates by a (N,) or (B, N) 0/1 mask (silenced units are zero for the
recurrence and the readout alike).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RateRNN(nn.Module):
    def __init__(self, n_inputs, n_outputs, n_units=200, tau_ms=100.0, dt_ms=20.0, nonlin='relu', noise_sd=0.1,
                 rec_gain=1.0, seed=0, f_ti=None, graded=None, modal_bias=0.0, modal_channels=None):
        super().__init__()
        self.n_inputs, self.n_outputs, self.N = int(n_inputs), int(n_outputs), int(n_units)
        self.alpha = float(dt_ms) / float(tau_ms)
        self.nonlin = nonlin
        self.noise_sd = float(noise_sd)
        g = torch.Generator().manual_seed(int(seed))
        N = self.N
        self.W_in = nn.Parameter(torch.randn(N, self.n_inputs, generator=g) / np.sqrt(self.n_inputs))
        self.W_rec = nn.Parameter(torch.randn(N, N, generator=g) * (rec_gain / np.sqrt(N)))
        self.b = nn.Parameter(torch.zeros(N))
        self.W_out = nn.Parameter(torch.randn(self.n_outputs, N, generator=g) / np.sqrt(N))
        self.b_out = nn.Parameter(torch.zeros(self.n_outputs))
        # unit pools: a fixed random assignment, f_ti of the units TI (1), the rest TD (0); None -> all -1.
        # gmul: per-unit multiplier of the task-2 tuning target (TI +1, TD -1). graded='beta21' (v3): gmul = 2 Beta(2, 1) - 1 per unit
        # (a continuum, 25 % negative), pool = sign of gmul.
        gmul = np.ones(N, np.float32)
        if graded:
            tg = torch.Generator().manual_seed(int(seed) + 7919)
            if graded == 'beta21':
                u = torch.distributions.Beta(torch.tensor(2.0), torch.tensor(1.0)).sample((N,)) if False else None
                a = torch.rand(N, generator=tg); b = torch.rand(N, generator=tg)        # Beta(2,1) = max of two uniforms
                gmul = (2 * torch.maximum(a, b) - 1).numpy().astype(np.float32)
            elif graded == 'uniform':
                gmul = (2 * torch.rand(N, generator=tg) - 1).numpy().astype(np.float32)
            else:
                raise ValueError(graded)
            pool = (gmul >= 0).astype(int)
        elif f_ti is None:
            pool = -np.ones(N, int)
        else:
            n_ti = int(round(float(f_ti) * N))
            pool = np.zeros(N, int)
            perm = torch.randperm(N, generator=g).numpy()
            pool[perm[:n_ti]] = 1
            gmul[pool == 0] = -1.0
        self.register_buffer('pool', torch.as_tensor(pool, dtype=torch.long))
        self.register_buffer('gmul', torch.as_tensor(gmul, dtype=torch.float32))
        # preferred side per unit (+1 right, -1 left), balanced within each pool; used by the pinned constraint (v2)
        pref = np.ones(N, int)
        for p in np.unique(pool):
            idx = np.flatnonzero(pool == p); perm = torch.randperm(len(idx), generator=g).numpy()
            pref[idx[perm[: len(idx) // 2]]] = -1
        self.register_buffer('pref', torch.as_tensor(pref, dtype=torch.long))
        # modality-biased input (2026-10-19): every unit is assigned one modality (balanced, its own generator so the rest of the
        # initialisation is unchanged); its weights from the OTHER modality's cue channels are scaled by (1 - modal_bias).
        # modal_bias 0 = the original network; 1 = each unit receives only its own modality's cue directly.
        in_mask = np.ones((N, self.n_inputs), np.float32); modality = -np.ones(N, int)
        if modal_bias and modal_channels:
            mg = torch.Generator().manual_seed(int(seed) + 31337)
            modality = np.zeros(N, int); modality[torch.randperm(N, generator=mg).numpy()[: N // 2]] = 1
            for m, chans in enumerate(modal_channels):
                other = [c for k, ch in enumerate(modal_channels) if k != m for c in ch]
                in_mask[np.ix_(modality == m, other)] = 1.0 - float(modal_bias)
        self.register_buffer('in_mask', torch.as_tensor(in_mask))
        self.register_buffer('modality', torch.as_tensor(modality, dtype=torch.long))

    def f(self, x):
        return F.relu(x) if self.nonlin == 'relu' else F.softplus(x)

    def forward(self, u, noise=True, silence=None, x0=None):
        """u (B, T, I) -> rates (B, T, N), outputs (B, T, O)."""
        B, T, _ = u.shape
        x = torch.zeros(B, self.N, device=u.device) if x0 is None else x0
        if silence is not None:
            silence = torch.as_tensor(silence, dtype=u.dtype, device=u.device)
            if silence.ndim == 1:
                silence = silence[None, :]
        a = self.alpha
        inp = u @ (self.W_in * self.in_mask).T + self.b                       # (B, T, N)
        rates = []
        r = self.f(x)
        if silence is not None:
            r = r * silence
        for t in range(T):
            pre = r @ self.W_rec.T + inp[:, t]
            if noise and self.noise_sd > 0:
                pre = pre + self.noise_sd * torch.randn_like(pre)
            x = (1 - a) * x + a * pre
            r = self.f(x)
            if silence is not None:
                r = r * silence
            rates.append(r)
        R = torch.stack(rates, 1)
        Y = R @ self.W_out.T + self.b_out
        return R, Y

    def weight_l2(self):
        return (self.W_rec ** 2).sum() + (self.W_in ** 2).sum() + (self.W_out ** 2).sum()


def build_model(cfg, n_inputs, n_outputs):
    """From a config dict (keys: n_units, tau_ms, dt_ms, nonlin, noise_sd, rec_gain, seed, f_ti or None)."""
    return RateRNN(n_inputs, n_outputs, n_units=cfg['n_units'], tau_ms=cfg.get('tau_ms', 100.0),
                   dt_ms=cfg.get('dt_ms', 20.0), nonlin=cfg.get('nonlin', 'relu'), noise_sd=cfg.get('noise_sd', 0.1),
                   rec_gain=cfg.get('rec_gain', 1.0), seed=cfg['seed'],
                   f_ti=None if cfg.get('composition') == 'unconstrained' else cfg['f_ti'], graded=cfg.get('graded'),
                   modal_bias=cfg.get('modal_bias', 0.0), modal_channels=cfg.get('modal_channels'))


class BatchedRateRNN(nn.Module):
    """K independent RateRNNs stacked along a leading axis (one bmm per step instead of K matmuls). Network k is
    initialised exactly as RateRNN(seed=seeds[k], ...) and `extract(k)` returns that single network with its trained
    weights and pool. Networks never interact: the loss is a sum over k and Adam is element-wise."""

    def __init__(self, n_inputs, n_outputs, seeds, n_units=200, tau_ms=100.0, dt_ms=20.0, nonlin='relu', noise_sd=0.1,
                 rec_gain=1.0, f_ti=None, graded=None, modal_bias=0.0, modal_channels=None):
        super().__init__()
        nets = [RateRNN(n_inputs, n_outputs, n_units, tau_ms, dt_ms, nonlin, noise_sd, rec_gain, s, f_ti, graded, modal_bias, modal_channels) for s in seeds]
        self.K, self.N = len(nets), int(n_units)
        self.n_inputs, self.n_outputs = int(n_inputs), int(n_outputs)
        self.alpha, self.nonlin, self.noise_sd = nets[0].alpha, nonlin, float(noise_sd)
        self.kw = dict(n_units=n_units, tau_ms=tau_ms, dt_ms=dt_ms, nonlin=nonlin, noise_sd=noise_sd, rec_gain=rec_gain, f_ti=f_ti, graded=graded,
                       modal_bias=modal_bias, modal_channels=modal_channels)
        self.seeds = list(seeds)
        for name in ('W_in', 'W_rec', 'b', 'W_out', 'b_out'):
            setattr(self, name, nn.Parameter(torch.stack([getattr(n, name).detach() for n in nets])))
        self.register_buffer('pool', torch.stack([n.pool for n in nets]))                    # (K, N)
        self.register_buffer('pref', torch.stack([n.pref for n in nets]))                    # (K, N)
        self.register_buffer('gmul', torch.stack([n.gmul for n in nets]))                    # (K, N)
        self.register_buffer('in_mask', torch.stack([n.in_mask for n in nets]))              # (K, N, I)
        self.register_buffer('modality', torch.stack([n.modality for n in nets]))            # (K, N)

    f = RateRNN.f

    def forward(self, u, noise=True, silence=None, x0=None, return_state=False):
        """u (K, B, T, I) -> rates (K, B, T, N), outputs (K, B, T, O) [, final current x (K, B, N) if return_state]."""
        K, B, T, _ = u.shape
        x = torch.zeros(K, B, self.N, device=u.device) if x0 is None else x0
        if silence is not None:
            silence = torch.as_tensor(silence, dtype=u.dtype, device=u.device).reshape(K, 1, self.N)
        a = self.alpha
        inp = torch.einsum('kbti,kni->kbtn', u, self.W_in * self.in_mask) + self.b[:, None, None, :]
        WrT = self.W_rec.transpose(1, 2)
        r = self.f(x)
        if silence is not None:
            r = r * silence
        rates = []
        for t in range(T):
            pre = torch.bmm(r, WrT) + inp[:, :, t]
            if noise and self.noise_sd > 0:
                pre = pre + self.noise_sd * torch.randn_like(pre)
            x = (1 - a) * x + a * pre
            r = self.f(x)
            if silence is not None:
                r = r * silence
            rates.append(r)
        R = torch.stack(rates, 2)
        Y = torch.einsum('kbtn,kon->kbto', R, self.W_out) + self.b_out[:, None, None, :]
        return (R, Y, x) if return_state else (R, Y)

    def weight_l2(self):
        """(K,) per network."""
        return (self.W_rec ** 2).sum((1, 2)) + (self.W_in ** 2).sum((1, 2)) + (self.W_out ** 2).sum((1, 2))

    def clip_per_network(self, clip):
        """Scale every network's gradient to norm <= clip (independently, as clip_grad_norm_ would do per network)."""
        ps = [p for p in self.parameters() if p.grad is not None]
        norms = torch.sqrt(sum((p.grad.flatten(1) ** 2).sum(1) for p in ps))
        coef = torch.clamp(clip / (norms + 1e-6), max=1.0)
        for p in ps:
            p.grad.mul_(coef.view(-1, *([1] * (p.grad.ndim - 1))))
        return norms

    def extract(self, k):
        net = RateRNN(self.n_inputs, self.n_outputs, seed=self.seeds[k], **self.kw)
        with torch.no_grad():
            for name in ('W_in', 'W_rec', 'b', 'W_out', 'b_out'):
                getattr(net, name).copy_(getattr(self, name)[k])
            net.pool.copy_(self.pool[k]); net.pref.copy_(self.pref[k]); net.gmul.copy_(self.gmul[k])
            net.in_mask.copy_(self.in_mask[k]); net.modality.copy_(self.modality[k])
        return net
