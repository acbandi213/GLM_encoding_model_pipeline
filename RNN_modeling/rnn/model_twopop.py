"""
model_twopop.py
===============
TwoPopRecurrentNetwork — the Phase-5 network that HAS the biological two-population
PPC architecture by CONSTRUCTION (assigned, not earned; documented as built-in).

Background (see prompts/CLAUDE_CODE_PHASE5_PROMPT.md and the rnn-phase4-ppc-model
memory): every EMERGENT route to the paper's CI>CD coupling finding failed — with a
homogeneous network the shared trial-to-trial fluctuation the coupling readout detects
lands on the context-gated CD units (they co-vary as a block) instead of the
context-invariant decision/movement backbone, so CD couples MORE (wrong sign, +0.3..+0.6
vs the data's −0.27). Phase 5 stops chasing emergence and BUILDS the architecture, so the
coupling structure is present, then perturbs it (the in-silico opto twin, Part B).

The architecture (all fixed, enforced every forward — this is the built-in prior):

  * Two populations, split by index: a CI BACKBONE (first `ci_frac` of the units) and a
    CD PERIPHERY (the rest).
  * Structured recurrence `W_eff = W_rec ⊙ struct`, where `struct` is a FIXED envelope
    (per-block amplitude × a per-block Bernoulli connectivity mask × hollow diagonal):
        - dense, strong   CI↔CI   (the tightly interconnected backbone)
        - moderate        CD↔CD
        - weak / sparse    CI↔CD and CD↔CI (functional but attenuated — enough to relay
          evidence from the sensory periphery to the decision backbone)
    `W_rec` is learnable WITHIN this envelope; `struct` permanently enforces the block
    structure (so training cannot erode the backbone into the periphery — the Phase-4
    failure mode where the built-in hubs became context-dependent). Because the dense
    strong CI↔CI block amplifies injected recurrent noise WITHIN the backbone, the
    dominant shared residual fluctuation concentrates on the CI units → CI couples more
    → corr(coupling_gain, |CPI|) < 0 BY CONSTRUCTION.
  * Routing (fixed multiplicative masks on W_in / W_motor):
        - sensory evidence + belief/reward-history inputs -> CD periphery (CI rows leaked
          at `input_cross_leak`), so CD units carry the context-gated sensory drive and
          become the context-DEPENDENT population (high |CPI|).
        - outcome + place-field (navigation) inputs -> CI backbone.
        - the motor/decision readout reads primarily from CI (`W_motor`, CD columns
          leaked at `motor_cross_leak`), so the context-INVARIANT decision/movement is a
          backbone computation (low |CPI| on CI).
        - efference (the network's own movement, fed back) is BROADCAST to both, plus a
          tonic `cd_baseline` on CD units, so CD stays active in BOTH contexts (only its
          SENSORY tuning is context-gated — it never goes silent, avoiding the co-active
          on/off block that inverts the coupling sign).

Drop-in compatibility
---------------------
Exposes the same interface as `RecurrentNetwork` / `PPCRecurrentNetwork` (forward /
step / init_hidden / motor_readout / effective_W_rec / l1_recurrent / W_in / W_rec /
W_out / .cfg with n_units, n_inputs, aux_position, n_motor, recurrent_noise), so
`BehavTrainer`, `BehavRNNSessionExporter`, and the GLM readout all work unchanged.

Controls
--------
  * homogeneous=True     -> flat `struct` (uniform connectivity, no CI/CD block) = the
    coupling-HOMOGENEOUS control (Part C): should give a flat coupling-vs-|CPI| slope and
    no CI/CD influence asymmetry in the perturbation experiment.
  * recurrent=False      -> feedforward negative control (W_rec frozen at 0).
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


@dataclass
class TwoPopModelConfig:
    n_units: int = 256
    n_inputs: int = 34               # set by the driver from the behavioral task
    n_outputs: int = 2
    dt: float = 0.1
    tau: float = 1.0                 # -> alpha = dt/tau = 0.1
    recurrent_noise: float = 0.10
    g: float = 1.2                   # target spectral radius of the EFFECTIVE W_eff
    # If >0, renormalize the CI<->CI SUB-BLOCK to this spectral radius (near-critical backbone)
    # instead of the whole matrix to g. A whole-matrix renorm to g leaves the CI block SUB-critical
    # (the top eigenvalue is shared across blocks), so injected recurrent noise is only weakly
    # correlated within the backbone -> weak CI coupling (the N=96 sweep: CIgain ~0.09 << CDgain
    # ~0.27, positive slope). Renorming the CI block near-critical makes it strongly amplify and
    # CORRELATE the injected noise into a dominant low-rank shared mode ON the CI units (the
    # unmodeled residual the coupling PCs capture) -> CI couples more. This directly implements the
    # design's core mechanism ("dense strong CI<->CI backbone concentrates shared noise on CI").
    # The homogeneous control (flat struct) has no such block, so it flattens the slope.
    g_ci: float = 0.0
    input_scale: float = 1.0
    recurrent: bool = True           # False -> feedforward negative control
    aux_position: bool = False
    n_motor: int = 4                 # motor head DOFs (speed, steer, nuisance x2)

    # --- the two-population structure (the built-in prior) --------------------
    ci_frac: float = 0.60            # fraction of units in the CI backbone (first ci_frac)
    # per-block EFFECTIVE amplitude (relative; overall gain set by the spectral renorm)
    amp_ci_ci: float = 1.00          # dense strong backbone
    amp_cd_cd: float = 0.50          # moderate CD self-coupling
    amp_ci_cd: float = 0.25          # weak CI<-CD (evidence relay in), functional
    amp_cd_ci: float = 0.25          # weak CD<-CI cross
    # per-block connectivity probability (sparsity of the fixed structural mask)
    p_ci_ci: float = 0.80            # dense backbone
    p_cd_cd: float = 0.40
    p_cross: float = 0.20            # sparse cross-block
    homogeneous: bool = False        # True -> uniform struct (coupling-homogeneous control)

    # --- low-rank shared "state" fluctuation on the CI backbone --------------
    # The design's mechanism requires the CI backbone to share a fluctuation the base GLM cannot
    # model, so it shows up as coupling gain on CI. Per-unit recurrent noise propagating through a
    # dense random backbone gives a HIGH-rank fluctuation the top-5 coupling PCs miss (the N=96
    # sweep: CIgain ~0.09 regardless of backbone criticality). Real PPC CI neurons instead share a
    # LOW-dimensional state/movement fluctuation (a few modes). n_ci_shared>0 injects that directly:
    # k latent noise sources per step, projected onto the CI units via a fixed random loading, so a
    # low-rank shared mode lives ON the backbone -> the coupling PCs capture it -> CI couples more.
    # This is a built-in (assigned) coupling source, exactly as the phase spec frames it; the
    # homogeneous control loads it on ALL units (no CI concentration) so it isolates the effect.
    n_ci_shared: int = 0             # 0 = off (rely on recurrent noise only)
    ci_shared_noise: float = 0.0     # std of the low-rank shared drive on CI
    ci_shared_cd_leak: float = 0.0   # fraction of the shared drive that also loads on CD units
    # CD-side gain noise (multiplicative, per-unit per-trial). NOTE: multiplicative gain does NOT
    # decorrelate co-active CD units (correlation is scale-invariant) — it barely moved CD←CD in the
    # LOO. Kept for completeness; use cd_dynamics_noise to actually decorrelate.
    cd_private_noise: float = 0.0
    # CD TASK SURGERY: extra PRIVATE (per-unit, per-timestep) recurrent noise injected on CD units
    # during the EXPORT rollout. Because each CD unit INTEGRATES a different noise realization through
    # the dynamics, their context-gated sensory responses DIVERGE -> the shared context-gating mode is
    # broken -> CD←CD self-coupling drops toward the data (real sensory neurons have private trial-to-
    # trial variability). This is the ADDITIVE (decorrelating) analogue of the CI shared mode, and the
    # direct lever for the negative global slope. Export-only (preserves training + the CD population).
    cd_dynamics_noise: float = 0.0

    # --- routing (fixed masks; enforced every forward) -----------------------
    # input channels routed to the CD periphery (CI rows leaked): sensory + belief.
    cd_input_channels: tuple = ()
    # input channels routed to the CI backbone (CD rows leaked): outcome + navigation.
    ci_input_channels: tuple = ()
    input_cross_leak: float = 0.15   # off-target input weight for a routed channel
    motor_cross_leak: float = 0.15   # CD contribution to the (CI) motor readout
    cd_baseline: float = 0.20        # tonic init bias on CD units (keep them active)

    seed: int = 0


class TwoPopRecurrentNetwork(nn.Module):
    def __init__(self, config: Optional[TwoPopModelConfig] = None):
        super().__init__()
        self.cfg = config if config is not None else TwoPopModelConfig()
        c = self.cfg
        self.alpha = c.dt / c.tau
        N = c.n_units
        n_ci = int(round(c.ci_frac * N))
        self.n_ci = n_ci
        gen = torch.Generator().manual_seed(c.seed)

        # --- structural class masks (index-based split) --------------------------
        is_ci = torch.zeros(N, dtype=torch.bool)
        is_ci[:n_ci] = True
        self.register_buffer('is_ci', is_ci)                 # True = CI backbone unit
        self.register_buffer('cd_mask_f', (~is_ci).float())  # 1.0 on CD units (for CD-private noise)
        self._cd_dyn_on = False                              # CD private dynamics noise (export-only)

        # --- the fixed recurrent structure envelope `struct` ---------------------
        # struct[i, j] = amp(class_i, class_j) * Bernoulli(p(class_i, class_j)) * (i != j)
        # W_eff = W_rec ⊙ struct : W_rec learns within the block support, struct pins the
        # relative block strengths permanently.
        if c.homogeneous:
            amp = torch.ones(N, N)
            prob = torch.full((N, N), float(np.mean([c.p_ci_ci, c.p_cd_cd, c.p_cross])))
        else:
            amp = torch.empty(N, N)
            prob = torch.empty(N, N)
            ci, cd = is_ci, ~is_ci
            for (rows, cols, a, p) in [
                (ci, ci, c.amp_ci_ci, c.p_ci_ci),
                (cd, cd, c.amp_cd_cd, c.p_cd_cd),
                (ci, cd, c.amp_ci_cd, c.p_cross),
                (cd, ci, c.amp_cd_ci, c.p_cross),
            ]:
                block = torch.outer(rows, cols)
                amp[block] = a
                prob[block] = p
        conn = (torch.rand(N, N, generator=gen) < prob).float()
        offdiag = 1.0 - torch.eye(N)
        struct = amp * conn * offdiag
        self.register_buffer('struct', struct)

        # --- weights -------------------------------------------------------------
        self.W_in = nn.Parameter(
            (c.input_scale / np.sqrt(c.n_inputs)) * torch.randn(N, c.n_inputs, generator=gen))
        W_rec0 = (c.g / np.sqrt(N)) * torch.randn(N, N, generator=gen)
        self.W_rec = nn.Parameter(W_rec0)
        b0 = torch.zeros(N)
        if c.cd_baseline != 0.0:
            b0[~is_ci] = c.cd_baseline                        # tonic drive keeps CD active
        self.b = nn.Parameter(b0)
        self.W_out = nn.Parameter((1.0 / np.sqrt(N)) * torch.randn(c.n_outputs, N, generator=gen))
        self.b_out = nn.Parameter(torch.zeros(c.n_outputs))
        if c.aux_position:
            self.W_pos = nn.Parameter((1.0 / np.sqrt(N)) * torch.randn(1, N, generator=gen))
            self.b_pos = nn.Parameter(torch.zeros(1))
        if c.n_motor > 0:
            self.W_motor = nn.Parameter((1.0 / np.sqrt(N)) * torch.randn(c.n_motor, N, generator=gen))
            self.b_motor = nn.Parameter(torch.zeros(c.n_motor))

        # --- routing masks (fixed multiplicative envelopes) ----------------------
        in_route = torch.ones(N, c.n_inputs)
        leak = c.input_cross_leak
        for ch in c.cd_input_channels:                        # channel -> CD periphery
            in_route[is_ci, int(ch)] = leak                   # leak onto the CI backbone
        for ch in c.ci_input_channels:                        # channel -> CI backbone
            in_route[~is_ci, int(ch)] = leak                  # leak onto the CD periphery
        self.register_buffer('in_route', in_route)
        if c.n_motor > 0:
            motor_route = torch.ones(c.n_motor, N)
            motor_route[:, ~is_ci] = c.motor_cross_leak       # motor readout reads from CI
            self.register_buffer('motor_route', motor_route)

        # --- fixed low-rank loading for the shared CI "state" fluctuation --------
        # Injected ONLY at export (self._ci_shared_on, set by the driver via enable_ci_shared)
        # so it never interferes with training or collapses the CD population, and it can be
        # scaled up freely. Before export the driver calls orthogonalize_ci_shared_against_motor()
        # so the shared mode perturbs CI activity WITHOUT moving the motor output -> the injected
        # velocity/position predictors cannot capture it -> it survives as CI residual -> CI couples.
        self._ci_shared_on = False
        if c.n_ci_shared > 0:
            k = c.n_ci_shared
            P = torch.randn(N, k, generator=gen)
            if not c.homogeneous:
                P[~is_ci] *= c.ci_shared_cd_leak              # concentrate the shared mode on CI
            # else (homogeneous control): load on ALL units equally -> no CI/CD concentration
            self.register_buffer('ci_shared_P', P / np.sqrt(k))

        if not c.recurrent:
            with torch.no_grad():
                self.W_rec.zero_()
            self.W_rec.requires_grad_(False)

        # rescale W_rec so the recurrent operator has a comparable gain across seeds/modes.
        # g_ci>0 (and structured): pin the CI<->CI SUB-BLOCK radius to g_ci (near-critical
        # backbone that concentrates the injected noise on CI). Otherwise pin the whole W_eff to g.
        if c.recurrent:
            with torch.no_grad():
                if c.g_ci > 0 and not c.homogeneous and n_ci > 1:
                    r = self._ci_block_spectral_radius()
                    if r > 1e-6:
                        self.W_rec.mul_(c.g_ci / r)
                else:
                    r = self._effective_spectral_radius()
                    if r > 1e-6:
                        self.W_rec.mul_(c.g / r)

        self.f = nn.ReLU()

    # ------------------------------------------------------------------
    def effective_W_rec(self) -> torch.Tensor:
        """W_eff = W_rec ⊙ struct — the learnable recurrent weights gated by the fixed
        block-structure envelope (hollow diagonal, sparse cross-block, dense strong
        backbone). This is the operator noise propagates through, so the shared residual
        fluctuation concentrates in the dense CI↔CI block."""
        return self.W_rec * self.struct

    def _effective_W_in(self) -> torch.Tensor:
        return self.W_in * self.in_route

    def effective_inout_strength(self) -> np.ndarray:
        """Per-unit total effective in+out recurrent coupling |W_eff| (row+col sums) —
        the structural coupling proxy; corr(this, |CPI|) should be NEGATIVE (backbone
        units couple more AND are context-invariant)."""
        with torch.no_grad():
            W = self.effective_W_rec().abs()
            return (W.sum(dim=1) + W.sum(dim=0)).cpu().numpy()

    def _effective_spectral_radius(self) -> float:
        with torch.no_grad():
            eig = torch.linalg.eigvals(self.effective_W_rec())
            return float(eig.abs().max())

    def _ci_block_spectral_radius(self) -> float:
        """Spectral radius of the CI<->CI sub-block of W_eff — the backbone's own recurrent
        gain (controls how strongly the dense CI block correlates the injected noise)."""
        with torch.no_grad():
            W = self.effective_W_rec()
            ci = self.is_ci
            sub = W[ci][:, ci]
            eig = torch.linalg.eigvals(sub)
            return float(eig.abs().max())

    def init_hidden(self, batch_size: int, device=None) -> torch.Tensor:
        device = device if device is not None else self.W_rec.device
        return torch.zeros(batch_size, self.cfg.n_units, device=device)

    def step(self, x_t: torch.Tensor, state: torch.Tensor, noise: bool = True,
             W_eff_T: Optional[torch.Tensor] = None) -> torch.Tensor:
        """One continuous-time update: (batch,n_inputs) x (batch,N) -> (batch,N).
        Pass a precomputed W_eff_T (effective_W_rec().T) to avoid recomputing it."""
        if W_eff_T is None:
            W_eff_T = self.effective_W_rec().T
        pre = (state @ W_eff_T) + (x_t @ self._effective_W_in().T) + self.b
        sigma = self.cfg.recurrent_noise if noise else 0.0
        if sigma > 0:
            pre = pre + sigma * torch.randn_like(pre)
        if noise:
            pre = self._add_ci_shared(pre)
            pre = self._add_cd_dyn_noise(pre)
        r = self.f(pre)
        return (1.0 - self.alpha) * state + self.alpha * r

    def _add_cd_dyn_noise(self, pre: torch.Tensor) -> torch.Tensor:
        """Extra private per-unit noise on CD units (decorrelates them). Export-only."""
        if self._cd_dyn_on and self.cfg.cd_dynamics_noise > 0:
            pre = pre + self.cfg.cd_dynamics_noise * self.cd_mask_f[None, :] * torch.randn_like(pre)
        return pre

    def enable_cd_dyn_noise(self, on: bool = True):
        """Turn on the CD private dynamics noise (for export) — decorrelates CD units."""
        self._cd_dyn_on = bool(on)

    def _add_ci_shared(self, pre: torch.Tensor) -> torch.Tensor:
        """Add the low-rank shared 'state' fluctuation concentrated on the CI backbone.
        Only fires when enabled (export time), so it does not perturb training."""
        c = self.cfg
        if self._ci_shared_on and c.n_ci_shared > 0 and c.ci_shared_noise > 0:
            z = torch.randn(pre.shape[0], c.n_ci_shared, device=pre.device, dtype=pre.dtype)
            pre = pre + c.ci_shared_noise * (z @ self.ci_shared_P.T)
        return pre

    def enable_ci_shared(self, on: bool = True):
        """Turn the RECURRENT shared-mode injection on/off (legacy path; disrupts closed-loop
        behavior at the amplitude needed for coupling — prefer ci_shared_additive)."""
        self._ci_shared_on = bool(on)

    def ci_shared_modulation(self, n_trials: int, seed: int = 0):
        """Per-trial MULTIPLICATIVE gain modulation shared across the CI backbone — a shared
        state/arousal fluctuation (Stringer 2019 / Musall 2019), the ingredient real PPC CI
        (decision/movement) neurons have that makes them couple. Applied to the OBSERVED activity at
        export (NOT the recurrent dynamics), so it gives CI units a shared trial-to-trial fluctuation
        the base GLM can't model (→ CI couples in the ΔFDE readout) WITHOUT perturbing the closed-loop
        behavior, without entering the modeled movement (movement comes from the clean rollout), and —
        being multiplicative — WITHOUT zeroing units / suppressing responsiveness (the failure mode of
        an additive offset, which clips to 0). `ci_shared_noise` = the log-gain std (0.4 → gain ≈
        exp(±0.4) ≈ 0.67–1.5×). Loads only on CI (P is ~0 on CD). Returns (n_trials, N) gain, or None."""
        c = self.cfg
        shared_on = c.n_ci_shared > 0 and c.ci_shared_noise > 0
        private_on = c.cd_private_noise > 0
        if not (shared_on or private_on):
            return None
        g = torch.Generator().manual_seed(int(seed))
        log_gain = torch.zeros(n_trials, c.n_units)
        if shared_on:                                                # SHARED low-rank gain on CI
            z = torch.randn(n_trials, c.n_ci_shared, generator=g)
            log_gain = log_gain + c.ci_shared_noise * (z @ self.ci_shared_P.T)
        if private_on:                                               # PRIVATE per-unit gain on CD
            cd = ~self.is_ci
            priv = torch.randn(n_trials, c.n_units, generator=g)
            log_gain = log_gain + c.cd_private_noise * priv * cd.float()[None, :]
        return torch.exp(log_gain).numpy()                           # (n_trials, N) multiplicative gain

    def orthogonalize_ci_shared_against_motor(self):
        """Project the CI rows of the shared-mode loading ORTHOGONAL to the motor readout, so the
        shared fluctuation moves CI activity but NOT the motor output. Then the exported movement
        (which the base GLM models) does not contain the shared mode -> it stays as CI residual and
        shows up as coupling gain (rather than being regressed out as movement). Call after training,
        before export. Recurrent re-entry can leak a little back into movement (2nd order); the
        readout measures the net effect."""
        c = self.cfg
        if c.n_ci_shared <= 0 or not hasattr(self, 'W_motor'):
            return
        with torch.no_grad():
            ci = self.is_ci
            Wm = (self.W_motor * self.motor_route)           # (n_motor, N)
            M = Wm[:, ci].T                                  # (n_ci, n_motor): motor directions in CI space
            Q, _ = torch.linalg.qr(M)                        # orthonormal basis of the motor subspace
            P = self.ci_shared_P.clone()
            Pci = P[ci]
            P[ci] = Pci - Q @ (Q.T @ Pci)                    # remove the motor-aligned component
            self.ci_shared_P.copy_(P)

    def forward(self, x: torch.Tensor, h0: Optional[torch.Tensor] = None, noise: bool = True):
        """x: (batch,T,n_inputs); returns hidden (batch,T,N), logits (batch,T,n_out), h_last."""
        batch, T, _ = x.shape
        state = self.init_hidden(batch, x.device) if h0 is None else h0
        alpha = self.alpha
        sigma = self.cfg.recurrent_noise if noise else 0.0
        W_eff_T = self.effective_W_rec().T
        W_in_eff_T = self._effective_W_in().T

        hidden_steps = []
        for t in range(T):
            pre = (state @ W_eff_T) + (x[:, t, :] @ W_in_eff_T) + self.b
            if sigma > 0:
                pre = pre + sigma * torch.randn_like(pre)
            if noise:
                pre = self._add_ci_shared(pre)
                pre = self._add_cd_dyn_noise(pre)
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
        """Motor command from the current hidden state, read PRIMARILY from the CI
        backbone (CD columns leaked at motor_cross_leak): (batch,N) -> (batch,n_motor)."""
        W = self.W_motor * self.motor_route
        return h_state @ W.T + self.b_motor

    def l1_recurrent(self) -> torch.Tensor:
        """L1 of the RAW learnable W_rec (matches the parent). Keep lambda_l1=0 for gate
        seeds (an L1 on the effective matrix would fight the structural envelope)."""
        return self.W_rec.abs().sum()

    def recurrent_density(self, thresh: float = 1e-3) -> float:
        with torch.no_grad():
            return float((self.effective_W_rec().abs() > thresh).float().mean())

    def spectral_radius(self) -> float:
        return self._effective_spectral_radius()

    # ------------------------------------------------------------------
    def coupling_scale(self) -> np.ndarray:
        """Per-unit structural coupling proxy (effective in+out strength), for the
        structural-coupling vs |CPI| diagnostic."""
        return self.effective_inout_strength()

    def ci_mask_structural(self) -> np.ndarray:
        """Boolean (N,) — the BUILT-IN CI backbone membership (structural ground truth),
        to check alignment with the FUNCTIONAL |CPI|-based CI/CD labels from the readout."""
        return self.is_ci.detach().cpu().numpy()
