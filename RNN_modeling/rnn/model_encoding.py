"""
model_encoding.py
=================
EncodingTwoAxisNetwork — the Phase-5 "two-axis" redesign.

Motivation (see rnn-phase5-twopop memory + the N=256 failure): the first two-population net
made CD ≡ context-gated SENSORY units, a single co-active block whose self-coupling (CD←CD)
SCALES with the CD population size — at N=256 the block dominates the population coupling PCs
and flips the global slope POSITIVE (+0.75), the opposite of the data. The real PPC data (paper
Fig h–j) shows context-dependence (CPI) is ~ORTHOGONAL to encoding type: the sensory groups are
almost all CD, but Kinematics / Choice / Outcome / Mixed are mostly CI with a CD minority. So CD
neurons are spread ACROSS encoding groups, tracking DIFFERENT signals — they do NOT co-vary as one
block, which is what keeps CD self-coupling bounded and the global coupling slope negative.

This model builds that TWO-AXIS structure by construction:
  * AXIS 1 — encoding type (kinematics / choice / outcome / sensory / mixed): assigned per unit and
    realized by per-type INPUT ROUTING (a kinematics unit is driven by place/speed, a choice unit by
    the steer command, an outcome unit by the outcome input, a sensory unit by the evidence, …). The
    base GLM then classifies each unit by which predictor group explains it — matching the paper's
    lesion encoding profile.
  * AXIS 2 — context-dependence (CI vs CD): a fraction of units WITHIN EACH type are CD. CD is realized
    by a context-gate on the unit's drive (its typed input is attenuated by `cd_gate_off` in its
    NON-preferred context), so its encoding — of whatever variable — is context-dependent (high |CPI|).
    CI units get the same typed drive UNGATED (context-invariant). The gate is applied at EXPORT only
    (like the shared-CI gain), so training is unperturbed and the CD population never collapses.

Coupling structure carries over from the two-population net but keyed on the CI/CD (context) axis:
  * block connectivity — the CI units (context-invariant, across ALL encoding types) form the dense,
    strongly-recurrent BACKBONE; CD units (context-dependent, across types) are the weakly-coupled
    periphery. `struct = W_rec ⊙ (amp × Bernoulli-mask × hollow)`, CI-block near-critical.
  * a shared low-rank state gain on the CI backbone (Stringer/Musall) gives the backbone its coupling.
Because CD units now span encoding types and track different signals, the CD block is FRAGMENTED —
no single CD mode dominates the population PCs — so CD←CD stays bounded and the global slope should
stay negative as N grows.

Drop-in with the same interface as PPCRecurrentNetwork / TwoPopRecurrentNetwork (forward / step /
init_hidden / motor_readout / effective_W_rec / l1_recurrent / ci_shared_modulation / .cfg), plus
`set_context()` / `enable_cd_gate()` for the export-time context gate and `encoding_labels()` for the
built-in encoding-type ground truth.
"""
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict

import numpy as np
import torch
import torch.nn as nn


# default encoding-type mix (name, fraction of units, fraction of that type that is CD).
# Rough nod to the paper's composition (Choice 33%, Kinematics 28%, Outcome 21%, sensory ~10%, Mixed 8%)
# and per-group CPI (sensory almost all CD; decision/movement mostly CI with a CD tail).
# CORRECTED 2026-07-14 to the paper's ACTUAL numbers (Fig 3i composition + Fig 3d CD count).
# The old values contradicted this very comment (it said "sensory ~10%" while the code set 0.16) and
# implemented the "CD tail" as 15-35% when the paper implies ~5.7%. Consequence, measured: the model's
# CD block was 30% of the WHOLE population vs the real 5.7% (3,456/60,495) -- and the coupling PCs are
# computed over the whole population (Methods: "all other neurons ... top 5 principal components",
# ~1,500 neurons/FOV). A 30% synchronously context-gated block therefore OWNED the top-5 PCs, so CD
# always out-coupled CI. In real PPC a 5.7% CD population cannot dominate them.
# Paper (% of responsive, Fig 3i): choice .326 | kinematics .278 | outcome .211 | visual .065 +
# audio .037 (= sensory .102) | mixed .083.  CD = .138 of responsive (n=3,456/25,114); CI = .264.
# Fig 3j: visual/audio pushed to |CPI|~1 (~85-90% CD); choice/outcome/kinematics centred at CPI~0
# with a CD TAIL -> .138 - .102*.875 = .051 spread over the remaining .898 => ~5.7% CD within them.
# => overall CD = .278*.057 + .326*.057 + .211*.057 + .102*.875 + .083*.057 = 0.140  (paper 0.138).
_DEFAULT_TYPES = (
    ("kinematics", 0.278, 0.057),
    ("choice",     0.326, 0.057),
    ("outcome",    0.211, 0.057),
    ("sensory",    0.102, 0.875),
    ("mixed",      0.083, 0.057),
)


@dataclass
class EncodingModelConfig:
    n_units: int = 256
    n_inputs: int = 34
    n_outputs: int = 2
    dt: float = 0.1
    tau: float = 1.0
    recurrent_noise: float = 0.10
    g: float = 1.2
    g_ci: float = 0.0                # >0 -> renorm the CI<->CI sub-block to this radius (near-critical backbone)
    input_scale: float = 1.0
    recurrent: bool = True
    aux_position: bool = False
    n_motor: int = 4

    # --- AXIS 1: encoding types (name, unit-fraction, CD-fraction-within-type) ---
    type_specs: tuple = _DEFAULT_TYPES
    # per-type driving input channels (dict type_name -> tuple of channel indices); set by the driver.
    type_channels: dict = field(default_factory=dict)
    broadcast_channels: tuple = ()   # channels every unit receives (go pulse, efference, context)
    input_off_leak: float = 0.10     # weight of a non-driving channel onto a unit (off-type leak)

    # --- AXIS 2: context-dependence (export-time gate on CD units' drive) ---
    cd_gate_off: float = 0.15        # drive multiplier for a CD unit in its NON-preferred context
    # Spread of the per-unit gate. 0.0 = every CD unit gets exactly cd_gate_off (a BINARY context
    # axis -> a |CPI| distribution piled at the extremes: the N=256 run had 75% of responsive units
    # at |CPI|<0.1 or >=0.8 vs the real data's 40%, and 3x too many CD units, 0.421 vs 0.138).
    # >0 draws each CD unit's gate from Beta(mean=cd_gate_off, spread) on (0,1), so context-
    # dependence is GRADED: some CD units are nearly invariant, a few strongly gated -- the paper's
    # Fig-j shape (peaked at CPI 0 with tails at +/-1). Export-time only, like cd_gate_off.
    cd_gate_spread: float = 0.0
    # --- CD REMAPPING (2026-07-14): the paper's actual definition of context-dependence. ---
    # The gate above SILENCES a CD unit in its non-preferred context. The paper does NOT say CD neurons
    # go quiet — it says they are "captured in only one" context (FDE = 0 there = UNPREDICTABLE, not
    # silent), and Fig 2d shows real CD neurons ACTIVE IN BOTH with REVERSED tuning (SI +0.834 visual,
    # -0.752 audio) — i.e. REMAPPING.
    # The distinction is the whole ballgame:
    #   SILENCED  -> every CD unit of a ctx_pref goes quiet TOGETHER -> ONE huge coherent context-locked
    #                mode -> it owns the top-5 coupling PCs -> CD<-CD 0.12-0.29 (real 0.063) -> CD
    #                out-couples CI in every config ever run.
    #   REMAPPED  -> each CD unit is driven by its OWN private, unmodelled signal in the other context
    #                -> |CPI|~1 all the same, but NO shared mode -> CD<-CD collapses -> CI wins.
    # cd_remap>0 replaces (rather than attenuates) a fraction of the CD unit's non-preferred-context
    # drive with a PRIVATE per-unit random projection of the inputs. 1.0 = full remap (paper-like),
    # 0.0 = pure silencing (the old behaviour, bit-identical). Export-time.
    cd_remap: float = 0.0

    # --- coupling structure (keyed on CI/CD = context axis), same as the two-pop net ---
    amp_ci_ci: float = 1.00
    amp_cd_cd: float = 0.50
    amp_cross: float = 0.25
    p_ci_ci: float = 0.80
    p_cd_cd: float = 0.40
    p_cross: float = 0.20
    homogeneous: bool = False        # flat struct (coupling-homogeneous control)
    # --- shared low-rank CI state fluctuation: TWO DISTINCT MECHANISMS, deliberately named apart ---
    # (In model_twopop BOTH were called `ci_shared_noise`, which is how the additive path got lost:
    #  every sweep silently drove the multiplicative one. Do not re-merge these names.)
    n_ci_shared: int = 3
    # (1) MULTIPLICATIVE log-gain on the OBSERVED activity, applied in export_behav via
    #     ci_shared_modulation(). Proven BOUNDED AT BOTH ENDS at N=256 (2026-07-14): too small and CI
    #     FDE stays ~0.5 (real 0.265); too large and the coupling COLLAPSES to negative gains. Cannot pass.
    ci_shared_gain: float = 0.0      # log-gain std; export-time.  (was `ci_shared_noise`)
    # (2) ADDITIVE low-rank DRIVE injected into the pre-activation each step (export-only, gated by
    #     enable_ci_shared). This is the mechanism that produced the target SIGN (-0.39) in the two-pop
    #     round -- there it wrecked closed-loop behaviour, because it was run WITHOUT the motor
    #     orthogonalization below (which was written as the fix and then never called by any driver).
    #     Rationale: gain ~ shared/total. The backbone GENERATES behaviour, so its shared fluctuations
    #     correlate with the GLM's own movement/choice predictors and get attributed to THOSE instead of
    #     to coupling. orthogonalize_ci_shared_against_motor() makes the drive orthogonal to the motor
    #     readout -> behaviour cannot carry it -> it survives as CI residual -> CI couples.
    ci_shared_drive: float = 0.0     # std of the ADDITIVE low-rank drive on CI; export-time
    ci_shared_cd_leak: float = 0.0   # fraction of the shared drive that also loads on CD units

    # --- THE V_beh LEVER (2026-07-14). Fraction of CI units that project to the motor readout. ---
    # 1.0 = every CI unit drives the motor output (the old behaviour) -> the exported "behaviour"
    # (export_behav y_velocity/x_velocity = motor_readout(h)) is a NOISELESS LINEAR PROJECTION OF THE
    # WHOLE BACKBONE. The base GLM is then handed a clean copy of the backbone's own output and told
    # it is movement, so the backbone is trivially predictable from behaviour:
    #     51% of model CI's deviance is GLM-legible behaviour vs 26% in real CI.
    # Since gain = A/D_null and D_null = V_beh + pool, an inflated V_beh SUPPRESSES CI's coupling gain.
    # Real PPC neurons influence movement only through a long indirect chain (M1, spinal cord, muscles,
    # ball physics), and only a SUBSET of PPC projects motor-ward -- so the measured velocity is NOT a
    # clean linear readout of the parietal backbone.
    # <1.0 restricts the motor readout to a dedicated subset; the remaining backbone units are no longer
    # a linear function of the exported movement, so their V_beh falls WITHOUT adding any variance.
    # This is the ONLY operation that lowers FDE and RAISES gain (every other lever ADDS variance, which
    # raises A and D_null together = a wash). Predicted: V_beh 1.145 -> 0.390 => CI FDE 0.514 -> 0.265
    # AND CI gain 0.049 -> 0.073 > CD 0.061 => THE SIGN FLIPS. Training knob (retrain).
    motor_readout_frac: float = 1.0
    # Tonic bias keeping CD units active in both contexts. NOTE (2026-07-14): this had an unintended
    # SIDE EFFECT of the wrong sign. It is applied ONLY to CD units (b0[is_cd] = cd_baseline), which
    # made CD the BRIGHTEST population in the model (mean activity CI/CD = 0.68) whereas in real PPC
    # CD is the DIMMEST (real CI/CD = 1.67). Since population coupling scales with rate
    # (measured in-model: gain ~ meanY^0.233), this inflated CD's coupling. Keep it small, or give CI
    # an equal/larger tonic drive, so the CI/CD rate ORDERING matches the data.
    cd_baseline: float = 0.20        # tonic bias keeping CD units active in both contexts
    ci_baseline: float = 0.0         # tonic bias on CI units — raise to restore the real CI>CD rate ordering

    seed: int = 0


class EncodingTwoAxisNetwork(nn.Module):
    def __init__(self, config: Optional[EncodingModelConfig] = None):
        super().__init__()
        self.cfg = config if config is not None else EncodingModelConfig()
        c = self.cfg
        self.alpha = c.dt / c.tau
        N = c.n_units
        gen = torch.Generator().manual_seed(c.seed)

        # --- assign per-unit encoding type + CD flag + context preference ----------
        types = list(c.type_specs)
        counts = [int(round(f * N)) for (_, f, _) in types]
        counts[-1] += N - sum(counts)                        # absorb rounding into the last type
        type_id = np.zeros(N, dtype=int)
        is_cd = np.zeros(N, dtype=bool)
        ctx_pref = np.zeros(N, dtype=np.float32)
        perm = torch.randperm(N, generator=gen).numpy()       # shuffle so types/CD interleave by index
        cursor = 0
        gen_np = np.random.default_rng(c.seed + 7)
        self.type_names = [t[0] for t in types]
        for tidx, (_, _frac, cd_frac) in enumerate(types):
            idx = perm[cursor:cursor + counts[tidx]]; cursor += counts[tidx]
            type_id[idx] = tidx
            n_cd = int(round(cd_frac * len(idx)))
            cd_sel = gen_np.permutation(idx)[:n_cd]
            is_cd[cd_sel] = True
            # balanced ±1 context preference among this type's CD units
            prefs = np.where(np.arange(len(cd_sel)) < len(cd_sel) / 2, 1.0, -1.0)
            ctx_pref[cd_sel] = gen_np.permutation(prefs)
        # per-unit off-context gate. spread=0 -> everyone gets exactly cd_gate_off (old behaviour,
        # bit-identical). spread>0 -> Beta with mean cd_gate_off, so gating is GRADED across CD units.
        gate = np.ones(N, dtype=np.float32)
        if c.cd_gate_spread > 0 and is_cd.any():
            m = float(np.clip(c.cd_gate_off, 1e-3, 1 - 1e-3))
            # concentration: larger -> tighter around the mean. spread in (0,1] -> conc in [~1, large)
            conc = max(2.0, (1.0 - c.cd_gate_spread) / max(c.cd_gate_spread, 1e-6))
            gate[is_cd] = gen_np.beta(m * conc, (1 - m) * conc, size=int(is_cd.sum())).astype(np.float32)
        else:
            gate[is_cd] = c.cd_gate_off
        self.register_buffer('type_id', torch.tensor(type_id))
        self.register_buffer('is_cd', torch.tensor(is_cd))
        self.register_buffer('is_ci', torch.tensor(~is_cd))            # CI backbone = context-invariant units
        self.register_buffer('ctx_pref', torch.tensor(ctx_pref))
        # persistent=False is REQUIRED: cd_gate is derived from the EXPORT-ONLY knobs
        # (cd_gate_off / cd_gate_spread), so it must NOT ride in the checkpoint's state_dict.
        # If it did, load_state_dict() would overwrite the freshly-drawn gate with the training-time
        # values and every gate sweep would SILENTLY be a no-op (observed: a graded-gate run
        # reproduced the cd_gate_off=0.15 config digit-for-digit).
        self.register_buffer('cd_gate', torch.tensor(gate), persistent=False)   # per-unit off-context mult
        self.register_buffer('cd_mask_f', torch.tensor(is_cd.astype(np.float32)))
        is_ci_t = torch.tensor(~is_cd)

        # --- block connectivity envelope on the CI/CD axis (same as two-pop) -------
        if c.homogeneous:
            amp = torch.ones(N, N)
            prob = torch.full((N, N), float(np.mean([c.p_ci_ci, c.p_cd_cd, c.p_cross])))
        else:
            amp = torch.empty(N, N); prob = torch.empty(N, N)
            ci, cd = is_ci_t, ~is_ci_t
            for rows, cols, a, p in [(ci, ci, c.amp_ci_ci, c.p_ci_ci), (cd, cd, c.amp_cd_cd, c.p_cd_cd),
                                     (ci, cd, c.amp_cross, c.p_cross), (cd, ci, c.amp_cross, c.p_cross)]:
                block = torch.outer(rows, cols); amp[block] = a; prob[block] = p
        conn = (torch.rand(N, N, generator=gen) < prob).float()
        self.register_buffer('struct', amp * conn * (1.0 - torch.eye(N)))

        # --- weights ---------------------------------------------------------------
        self.W_in = nn.Parameter((c.input_scale / np.sqrt(c.n_inputs)) * torch.randn(N, c.n_inputs, generator=gen))
        self.W_rec = nn.Parameter((c.g / np.sqrt(N)) * torch.randn(N, N, generator=gen))
        # ci_baseline defaults to 0.0 -> bit-identical to the old behaviour. Raise it to restore the
        # data's CI>CD rate ordering (real meanY CI/CD = 1.67; model with cd_baseline alone = 0.68).
        b0 = torch.zeros(N); b0[is_cd] = c.cd_baseline; b0[~is_cd] = c.ci_baseline
        self.b = nn.Parameter(b0)
        self.W_out = nn.Parameter((1.0 / np.sqrt(N)) * torch.randn(c.n_outputs, N, generator=gen))
        self.b_out = nn.Parameter(torch.zeros(c.n_outputs))
        if c.n_motor > 0:
            self.W_motor = nn.Parameter((1.0 / np.sqrt(N)) * torch.randn(c.n_motor, N, generator=gen))
            self.b_motor = nn.Parameter(torch.zeros(c.n_motor))
        if c.aux_position:
            self.W_pos = nn.Parameter((1.0 / np.sqrt(N)) * torch.randn(1, N, generator=gen))
            self.b_pos = nn.Parameter(torch.zeros(1))

        # --- per-type input routing: each unit is driven by its type's channels ----
        in_route = torch.full((N, c.n_inputs), c.input_off_leak)
        bcast = set(int(x) for x in c.broadcast_channels)
        for j in range(c.n_inputs):
            if j in bcast:
                in_route[:, j] = 1.0                          # everyone gets broadcast channels
        for tidx, tname in enumerate(self.type_names):
            chans = c.type_channels.get(tname, ())
            rows = (type_id == tidx)
            for ch in chans:
                in_route[torch.tensor(rows), int(ch)] = 1.0   # this type's units get its driving channels
        self.register_buffer('in_route', in_route)

        # --- CD remap: a PRIVATE alternate input mapping used in the NON-preferred context ---
        # Each CD unit gets its OWN random projection of the inputs, so in its non-preferred context it
        # is ACTIVE but driven by a DIFFERENT, per-unit signal -> the GLM cannot fit it there (|CPI|~1)
        # yet the CD units share NO common mode (unlike silencing, which synchronises them all).
        # persistent=False: derived from an EXPORT-ONLY knob (see the cd_gate lesson).
        W_remap = torch.randn(N, c.n_inputs, generator=gen) * (c.input_scale / np.sqrt(c.n_inputs))
        self.register_buffer('W_in_remap', W_remap, persistent=False)

        # motor readout reads from CI backbone (choice/movement is the context-invariant decision)
        if c.n_motor > 0:
            motor_route = torch.ones(c.n_motor, N); motor_route[:, is_cd] = c.input_off_leak
            if c.motor_readout_frac < 1.0:
                # restrict the motor readout to a DEDICATED subset of the CI backbone, so the exported
                # movement stops being a linear readout of the whole backbone (see motor_readout_frac).
                ci_idx = np.where(~is_cd)[0]
                n_keep = max(int(round(c.motor_readout_frac * len(ci_idx))), c.n_motor)
                keep = set(gen_np.permutation(ci_idx)[:n_keep].tolist())
                off = np.array([i for i in ci_idx if i not in keep], dtype=int)
                if len(off):
                    # HARD ZERO, not input_off_leak: W_motor is LEARNABLE, so a 0.1 mask would just be
                    # undone by the trainer scaling those weights up ~10x, and the restriction would be
                    # a silent no-op. Zero makes the exclusion real.
                    motor_route[:, torch.tensor(off)] = 0.0
                self.register_buffer('motor_proj', torch.tensor(
                    np.isin(np.arange(N), np.array(sorted(keep), dtype=int))), persistent=False)
            self.register_buffer('motor_route', motor_route)

        # --- shared low-rank CI state gain (backbone coupling source) --------------
        self._ci_shared_on = False        # export-time toggle for the ADDITIVE drive
        if c.n_ci_shared > 0:
            P = torch.randn(N, c.n_ci_shared, generator=gen)
            if not c.homogeneous:
                # concentrate on the CI backbone; ci_shared_cd_leak=0 -> CI-only (the old behaviour)
                P[torch.tensor(is_cd)] *= c.ci_shared_cd_leak
            # else (homogeneous control): load on ALL units equally -> no CI/CD concentration
            # persistent=False: derived from EXPORT-ONLY config, so it must not ride in the
            # checkpoint (see the cd_gate lesson — a persisted buffer silently overrides sweeps).
            self.register_buffer('ci_shared_P', P / np.sqrt(c.n_ci_shared), persistent=False)

        if not c.recurrent:
            with torch.no_grad():
                self.W_rec.zero_()
            self.W_rec.requires_grad_(False)
        if c.recurrent:
            with torch.no_grad():
                # NB `is_ci` never existed as a local (only `is_cd` / `is_ci_t`), so this branch
                # raised NameError for any g_ci>0 — dead code that had never run, since g_ci
                # defaults to 0.0. The CI backbone was therefore never renormalized.
                if c.g_ci > 0 and not c.homogeneous and int(is_ci_t.sum()) > 1:
                    r = self._ci_block_spectral_radius()
                    if r > 1e-6:
                        self.W_rec.mul_(c.g_ci / r)
                else:
                    r = self._effective_spectral_radius()
                    if r > 1e-6:
                        self.W_rec.mul_(c.g / r)

        self.f = nn.ReLU()
        self._cd_gate_on = False          # export-time context gate on CD units' drive
        self._ctx = None                  # (batch,) ±1 current-trial context, set by the exporter

    # ------------------------------------------------------------------
    def effective_W_rec(self) -> torch.Tensor:
        return self.W_rec * self.struct

    def _effective_W_in(self) -> torch.Tensor:
        return self.W_in * self.in_route

    def _effective_spectral_radius(self) -> float:
        with torch.no_grad():
            return float(torch.linalg.eigvals(self.effective_W_rec()).abs().max())

    def _ci_block_spectral_radius(self) -> float:
        with torch.no_grad():
            ci = self.is_ci
            return float(torch.linalg.eigvals(self.effective_W_rec()[ci][:, ci]).abs().max())

    def init_hidden(self, batch_size: int, device=None) -> torch.Tensor:
        device = device if device is not None else self.W_rec.device
        return torch.zeros(batch_size, self.cfg.n_units, device=device)

    # --- context gate (AXIS 2), applied to the input drive at EXPORT ------------
    def enable_cd_gate(self, on: bool = True):
        self._cd_gate_on = bool(on)

    def set_context(self, ctx):
        """ctx: array-like (batch,) of task context (1=visual, 2=audio) -> stored as ±1."""
        if ctx is None:
            self._ctx = None; return
        c = torch.as_tensor(np.where(np.asarray(ctx) == 1, 1.0, -1.0), dtype=torch.float32,
                            device=self.W_rec.device)
        self._ctx = c

    def _gate_input(self, inp: torch.Tensor, x_t: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Context-dependence applied to a CD unit's drive in its NON-preferred context; CI untouched.

        Two regimes (see cd_remap):
          cd_remap = 0 : ATTENUATE by the per-unit gate -> the unit goes SILENT. All CD units of a given
                         ctx_pref go quiet together => one huge coherent context-locked mode that owns
                         the coupling PCs. This is the original behaviour and the cause of CD<-CD
                         0.12-0.29 vs the real 0.063.
          cd_remap > 0 : REPLACE the drive with the unit's OWN private random projection of the inputs
                         -> the unit stays ACTIVE but is driven by a different, per-unit, GLM-unmodelled
                         signal => FDE~0 in that context (|CPI|~1, as the paper defines CD: "captured in
                         only one" context) with NO shared mode across CD units. This is the paper's
                         REMAPPING (Fig 2d: real CD reverse their tuning, they do not fall silent).
        """
        if not (self._cd_gate_on and self._ctx is not None):
            return inp
        c = self.cfg
        if c.cd_gate_spread <= 0 and c.cd_gate_off == 1.0 and c.cd_remap <= 0:
            return inp                                                        # no-op
        match = (self._ctx[:, None] * self.ctx_pref[None, :]) > 0            # (batch,N) CD pref matches ctx
        cd = self.is_cd[None, :]
        per_unit = self.cd_gate[None, :].to(inp.device)                      # (1,N)
        ones = torch.ones((), device=inp.device)
        gate = torch.where(cd & match, ones, torch.where(cd, per_unit, ones))
        out = inp * gate
        if c.cd_remap > 0 and x_t is not None:
            # SCALE-MATCH the private drive to the unit's OWN normal drive. W_in_remap is a FULL random
            # projection whereas the real drive is ROUTED (non-typed channels attenuated to
            # input_off_leak), so an unscaled remap drives CD ~10x HARDER in its non-preferred context
            # than in its preferred one — inflating CD variance/coupling, the opposite of the intent.
            # Per-unit row-norm matching keeps "remapped" meaning DIFFERENT, not LOUDER.
            Wr = self.W_in_remap.to(inp.device)
            Weff = self._effective_W_in()
            scale = (Weff.norm(dim=1) / Wr.norm(dim=1).clamp_min(1e-8)).detach()   # (N,)
            alt = (x_t @ Wr.T) * scale[None, :]                              # (batch,N) PRIVATE drive
            off = cd & ~match                                                # CD in its NON-preferred ctx
            out = torch.where(off, c.cd_remap * alt + (1.0 - c.cd_remap) * out, out)
        return out

    # ------------------------------------------------------------------
    def _add_ci_shared(self, pre: torch.Tensor) -> torch.Tensor:
        """Add the ADDITIVE low-rank shared 'state' drive concentrated on the CI backbone.
        Fires only when enabled (export time), so training is never perturbed."""
        c = self.cfg
        if self._ci_shared_on and c.n_ci_shared > 0 and c.ci_shared_drive > 0:
            z = torch.randn(pre.shape[0], c.n_ci_shared, device=pre.device, dtype=pre.dtype)
            pre = pre + c.ci_shared_drive * (z @ self.ci_shared_P.T)
        return pre

    def enable_ci_shared(self, on: bool = True):
        """Turn the ADDITIVE recurrent shared-drive injection on/off. Export-time only.
        Call orthogonalize_ci_shared_against_motor() FIRST, or the drive moves the motor output and
        the exported movement carries it -> the base GLM regresses it out -> no coupling gain (and
        closed-loop behaviour degrades, which is what sank this path in the two-pop round)."""
        self._ci_shared_on = bool(on)

    def orthogonalize_ci_shared_against_motor(self):
        """Project the CI rows of the shared-mode loading ORTHOGONAL to the motor readout, so the
        shared fluctuation moves CI activity but NOT the motor output. The exported movement (which
        the base GLM models) then cannot contain the shared mode -> it survives as CI residual and
        shows up as coupling gain instead of being regressed out as movement. Call after training,
        before export. Recurrent re-entry can leak a little back into movement (2nd order); the
        readout measures the net effect.
        Ported from model_twopop, where it was written as the fix for the injection wrecking behaviour
        and then NEVER CALLED by any driver — so injection+orthogonalization has never actually run."""
        c = self.cfg
        if c.n_ci_shared <= 0 or not hasattr(self, 'W_motor'):
            return
        with torch.no_grad():
            ci = self.is_ci
            Wm = (self.W_motor * self.motor_route)            # (n_motor, N)
            M = Wm[:, ci].T                                   # (n_ci, n_motor): motor dirs in CI space
            Q, _ = torch.linalg.qr(M)                         # orthonormal basis of the motor subspace
            P = self.ci_shared_P.clone()
            Pci = P[ci]
            P[ci] = Pci - Q @ (Q.T @ Pci)                     # remove the motor-aligned component
            self.ci_shared_P.copy_(P)

    def step(self, x_t: torch.Tensor, state: torch.Tensor, noise: bool = True,
             W_eff_T: Optional[torch.Tensor] = None) -> torch.Tensor:
        if W_eff_T is None:
            W_eff_T = self.effective_W_rec().T
        inp = self._gate_input(x_t @ self._effective_W_in().T, x_t)
        pre = (state @ W_eff_T) + inp + self.b
        sigma = self.cfg.recurrent_noise if noise else 0.0
        if sigma > 0:
            pre = pre + sigma * torch.randn_like(pre)
        if noise:
            pre = self._add_ci_shared(pre)
        r = self.f(pre)
        return (1.0 - self.alpha) * state + self.alpha * r

    def forward(self, x: torch.Tensor, h0: Optional[torch.Tensor] = None, noise: bool = True):
        batch, T, _ = x.shape
        state = self.init_hidden(batch, x.device) if h0 is None else h0
        alpha = self.alpha
        sigma = self.cfg.recurrent_noise if noise else 0.0
        W_eff_T = self.effective_W_rec().T
        W_in_eff_T = self._effective_W_in().T
        hidden_steps = []
        for t in range(T):
            inp = self._gate_input(x[:, t, :] @ W_in_eff_T, x[:, t, :])
            pre = (state @ W_eff_T) + inp + self.b
            if sigma > 0:
                pre = pre + sigma * torch.randn_like(pre)
            if noise:
                pre = self._add_ci_shared(pre)     # export-only (no-op unless enable_ci_shared)
            r = self.f(pre)
            state = (1.0 - alpha) * state + alpha * r
            hidden_steps.append(state)
        hidden = torch.stack(hidden_steps, dim=1)
        logits = hidden @ self.W_out.T + self.b_out
        return hidden, logits, state

    # ------------------------------------------------------------------
    def motor_readout(self, h_state: torch.Tensor) -> torch.Tensor:
        W = self.W_motor * self.motor_route
        return h_state @ W.T + self.b_motor

    def position_readout(self, hidden: torch.Tensor) -> torch.Tensor:
        return (hidden @ self.W_pos.T + self.b_pos).squeeze(-1)

    def l1_recurrent(self) -> torch.Tensor:
        return self.W_rec.abs().sum()

    def spectral_radius(self) -> float:
        return self._effective_spectral_radius()

    def ci_shared_modulation(self, n_trials: int, seed: int = 0):
        """Per-trial multiplicative shared gain on the CI backbone (see model_twopop) — the backbone
        coupling source, added to observed activity at export. Returns (n_trials, N) gain or None."""
        c = self.cfg
        if c.n_ci_shared <= 0 or c.ci_shared_gain <= 0:
            return None
        g = torch.Generator().manual_seed(int(seed))
        z = torch.randn(n_trials, c.n_ci_shared, generator=g)
        return torch.exp(c.ci_shared_gain * (z @ self.ci_shared_P.T)).numpy()

    # ------------------------------------------------------------------
    def encoding_labels(self) -> np.ndarray:
        """Per-unit built-in encoding type name (ground truth for the readout classifier check)."""
        tid = self.type_id.cpu().numpy()
        return np.array([self.type_names[t] for t in tid])

    def cd_mask_structural(self) -> np.ndarray:
        return self.is_cd.detach().cpu().numpy()
