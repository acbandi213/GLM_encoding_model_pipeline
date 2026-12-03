"""
task_behav.py
=============
BehavCrossModalTask — the Phase-4 behavioral-variance-dominance task (the pivot).

The mechanistic hypothesis: population coupling measures how strongly a unit rides the
DOMINANT shared modes of the population, so the coupling ordering is set by *what those
modes encode*. In behaving cortex the dominant single-trial variance is context-INVARIANT
BEHAVIOR — movement, choice, outcome — not the task/context variables (Stringer 2019;
Musall 2019). Make that true in the network and CI>CD coupling should fall out on its own,
with HOMOGENEOUS connectivity (no h_i prior needed).

The change vs the enriched task: the network now GENERATES its own rich, trial-variable
movement and drives its own trajectory, rather than receiving position as a scripted input.

Closed loop (one continuous fixed-T trial; the trainer steps the model and calls advance()):
  * The model's motor head outputs a command each step: [speed, steer, m2, m3].
      - speed  (>=0)  integrates to corridor POSITION -> self-paced navigation.
      - steer  (signed) integrates to LATERAL offset; its sign in the turn window = CHOICE
                (choice is a motor event, not a bit).
      - m2, m3        nuisance "spontaneous" movements (postural/orofacial analogues) that
                carry variance only — context-invariant, self-generated, trial-variable.
  * Each unit's activity is dominated by the movement it produces (efference feedback +
    the motor-target training pressure), and movement varies trial-to-trial (variable
    target profiles + motor noise) -> movement explains a large MULTIDIMENSIONAL share of
    single-trial variance (the Stringer/Musall regime). `behav_gain` scales movement
    amplitude/variance vs the context signal — the A3 dominance-sweep knob.
  * Context stays required but LOW-GAIN and not broadcast: reward-history input at small
    amplitude, evidence context-gated by the (latent, reward-inferred) context.

Input channels (n_inputs = N_CORE + n_motor efference + n_place):
   0 visual_evidence   signed side*coh, relevant in visual context (approach only)
   1 audio_evidence    signed side*coh, relevant in audio context (approach only)
   2 prev_choice       previous choice (+/-1), LOW gain (context_gain)
   3 prev_reward       previous outcome (+/-1), LOW gain
   4 cue_visual        symmetric context cue (curriculum -> 0)
   5 cue_audio
   6 go_pulse          1.0 in the turn/post-turn window
   7 outcome           0 during approach; +/-1 post-turn
   8 .. efference:     the network's own motor command fed back (n_motor channels)
   .. place block:     Gaussian place fields at the current (self-paced) position
"""
from dataclasses import dataclass
from typing import Optional, Dict, Tuple

import numpy as np
import torch

IDX_VIS_EV, IDX_AUD_EV = 0, 1
IDX_PREVCH, IDX_PREVRW = 2, 3
IDX_CUE_VIS, IDX_CUE_AUD = 4, 5
IDX_GO, IDX_OUTCOME = 6, 7
N_CORE = 8

CTX_VISUAL, CTX_AUDIO = 1, 2

# motor command layout (model.n_motor must match N_MOTOR)
M_SPEED, M_STEER, M_NUIS0, M_NUIS1 = 0, 1, 2, 3
N_MOTOR = 4


@dataclass
class BehavTaskConfig:
    n_timesteps: int = 32
    turn_step: int = 22            # decision/turn window opens here (approach = [0,turn))
    coherences: tuple = (0.06, 0.12, 0.25, 0.50)
    coh_scale: float = 0.35
    input_noise: float = 0.30
    context_noise: float = 0.30
    # Amplitude of the IRRELEVANT modality (distractor). 1.0 = symmetric (both modalities
    # always present -> evidence encoders are context-INVARIANT -> no CD population). Lower
    # gates the evidence by context: a modality is strongly present only when relevant, so
    # modality-specialist units become context-DEPENDENT (the CD periphery). This is the
    # knob that creates a |CPI| range while navigation/movement stays the CI backbone.
    distractor_gain: float = 1.0
    # --- the behavioral-dominance knob (A3 sweep axis) ---
    behav_gain: float = 1.0        # scales movement amplitude/variance (efference + targets)
    context_gain: float = 0.30     # amplitude of the reward-history / belief inputs (kept LOW)
    # movement generation
    motor_noise: float = 0.15      # per-step motor noise -> trial-to-trial movement variability
    target_speed_range: tuple = (0.8, 1.4)   # per-trial mean forward speed (self-paced, variable)
    nuisance_freq_range: tuple = (0.5, 2.5)  # per-trial frequency of the nuisance movement targets
    # Amplitude of the two "spontaneous" nuisance movements. 1.0 = the Phase-4 behavioral
    # regime (movement dominates variance). 0.0 removes them: the nuisance DOFs are exported
    # (movement.nuisance_*) but NOT modeled by the base GLM's velocity predictors, so at gain
    # 1.0 they form an UNMODELED, context-invariant, low-rank shared population signal the
    # coupling PCs would capture — an alternative route to a coupling gradient that has nothing
    # to do with the recurrent backbone (design-review confound). The two-population build sets
    # this to 0 so the ONLY shared residual is the recurrent noise (the mechanism under test).
    nuisance_gain: float = 1.0
    dt_move: float = 1.0 / 22.0    # position increment per unit speed (so mean speed ~ reaches turn)
    # HIGHER-DIMENSIONAL sensory evidence: task-IRRELEVANT stimulus features that vary
    # per trial and are context-gated (like a real grating where orientation drives choice
    # but phase/contrast/etc. vary and are still encoded). Units tune to DIFFERENT features
    # -> the context-specialist (CD) units become DIVERSE and decorrelated instead of a
    # co-active on/off block, so they no longer form a shared coupling mode. n_stim_features
    # channels per modality; 0 recovers the 1-D-evidence model.
    n_stim_features: int = 8
    stim_feature_gain: float = 1.0
    # navigation place fields (context-INVARIANT corridor code)
    n_place_fields: int = 10
    place_field_width: float = 0.12
    place_field_gain: float = 1.0
    position_noise: float = 0.05
    go_amp: float = 1.0
    cue_gain: float = 0.0
    block_len_range: tuple = (60, 75)

    @property
    def n_inputs(self):
        return N_CORE + N_MOTOR + self.n_place_fields + 2 * self.n_stim_features

    @property
    def go_start(self):
        return self.turn_step        # the exporter's time-warp aligns this with turn_onset


def _place(pos, centers, width, gain):
    """Gaussian place-field activations for scalar position(s). pos: (B,) -> (B, K)."""
    return gain * np.exp(-((pos[:, None] - centers[None, :]) ** 2) / (2 * width ** 2))


class BehavCrossModalTask:
    """Closed-loop behavioral T-maze. The trainer/exporter owns the model and steps it;
    this class owns the trial physics: trial setup, per-step input assembly given the
    model's motor command (advance), the trial-varying movement TARGETS the trainer
    supervises, and the choice/reward readout."""

    def __init__(self, config: Optional[BehavTaskConfig] = None, seed: int = 0):
        self.cfg = config if config is not None else BehavTaskConfig()
        self.rng = np.random.default_rng(seed)
        self._B = None
        c = self.cfg
        self._centers = np.linspace(0.0, 1.0, c.n_place_fields, dtype=np.float32)

    # ------------------------------------------------------------------
    def reset(self, batch_size: int, start_context: Optional[np.ndarray] = None):
        cfg = self.cfg; B = batch_size; self._B = B; rng = self.rng
        if start_context is None:
            self.context = rng.choice([CTX_VISUAL, CTX_AUDIO], size=B)
        else:
            self.context = np.asarray(start_context).copy()
        self.trials_left = rng.integers(cfg.block_len_range[0], cfg.block_len_range[1] + 1, size=B)
        self.trial_in_block = np.zeros(B, dtype=int)
        self.block_id = np.zeros(B, dtype=int)

    # ------------------------------------------------------------------
    def new_trial(self, prev_choice, prev_reward):
        """Set up one trial: handle block switches, draw side/coherence/evidence, and the
        per-trial movement TARGETS (variable speed + nuisance profiles). Returns meta."""
        cfg = self.cfg; rng = self.rng; B = self._B
        T = cfg.n_timesteps

        switch = self.trials_left <= 0
        if switch.any():
            self.context = np.where(switch, 3 - self.context, self.context)
            self.trials_left = np.where(switch, rng.integers(cfg.block_len_range[0],
                                        cfg.block_len_range[1] + 1, size=B), self.trials_left)
            self.block_id = np.where(switch, self.block_id + 1, self.block_id)
            self.trial_in_block = np.where(switch, 0, self.trial_in_block)
        is_switch = (self.trial_in_block == 0) & (self.block_id > 0)

        cohs = np.array([c * cfg.coh_scale for c in cfg.coherences])
        side = rng.choice([-1, 1], size=B)                 # -1 = L, +1 = R
        coh = rng.choice(cohs, size=B)
        dist_side = rng.choice([-1, 1], size=B); dist_coh = rng.choice(cohs, size=B)
        signal = side * coh; dist = cfg.distractor_gain * dist_side * dist_coh
        is_vis = (self.context == CTX_VISUAL)
        self._vis_ev = np.where(is_vis, signal, dist).astype(np.float32)
        self._aud_ev = np.where(is_vis, dist, signal).astype(np.float32)
        self._prev_choice = prev_choice.astype(np.float32)
        self._prev_reward = prev_reward.astype(np.float32)
        self._correct_side = (side > 0).astype(int)        # 0=L, 1=R

        # per-trial MOVEMENT TARGETS (the source of movement-dominated, variable variance)
        t = np.arange(T, dtype=np.float32)
        # forward speed: a per-trial mean with a smooth ramp (accelerate then hold)
        vmean = rng.uniform(*cfg.target_speed_range, size=B).astype(np.float32)
        ramp = np.clip(t / 5.0, 0, 1)[None, :]
        self._tgt_speed = (vmean[:, None] * ramp).astype(np.float32)               # (B,T)
        # steer target: ~0 during the stem, then toward the correct side in the turn window
        steer = np.zeros((B, T), dtype=np.float32)
        turn = slice(cfg.turn_step, T)
        steer[:, turn] = side[:, None].astype(np.float32)                          # +1 R / -1 L
        self._tgt_steer = steer
        # nuisance "spontaneous" movements: per-trial sinusoids of varying freq/phase (context-invariant)
        self._tgt_nuis = np.zeros((B, 2, T), dtype=np.float32)
        for k in range(2):
            freq = rng.uniform(*cfg.nuisance_freq_range, size=B)[:, None]
            phase = rng.uniform(0, 2 * np.pi, size=B)[:, None]
            self._tgt_nuis[:, k, :] = cfg.nuisance_gain * np.sin(2 * np.pi * freq * (t[None, :] / T) + phase)

        # per-trial task-irrelevant sensory features (context-gated in input_at) — index
        # 0 = visual modality, 1 = audio. Constant over the approach (a trial's stimulus
        # identity); different trials -> different features -> diverse CD tuning.
        K = cfg.n_stim_features
        self._stim_feat = (rng.standard_normal((B, 2, K)).astype(np.float32)
                           if K > 0 else np.zeros((B, 2, 0), np.float32))

        # closed-loop state (numpy; position is detached from the graph for input-gen)
        self._pos = np.zeros(B, dtype=np.float32)          # self-paced corridor position
        self._lat = np.zeros(B, dtype=np.float32)          # accumulated steer (choice signal)
        self._t = 0
        self.trials_left = self.trials_left - 1
        self.trial_in_block = self.trial_in_block + 1
        meta = {'context': self.context.copy(), 'side': side, 'coherence': coh,
                'distractor_side': dist_side, 'is_switch': is_switch,
                'trial_in_block': self.trial_in_block.copy(), 'block_id': self.block_id.copy(),
                'correct_side': self._correct_side.copy()}
        return meta

    # ------------------------------------------------------------------
    def input_at(self, motor_prev: Optional[np.ndarray], cue_gain: float = 0.0) -> np.ndarray:
        """Assemble the input x_t (B, n_inputs) for the current step, advancing the
        self-paced position from the network's previous motor command. motor_prev:
        (B, n_motor) numpy (the model's motor readout at t-1), or None at t=0."""
        cfg = self.cfg; rng = self.rng; B = self._B; t = self._t
        if motor_prev is not None:
            # BEHAVIORAL trial-to-trial variability: perturb the motor command with motor
            # noise, so the shared fluctuation the coupling readout detects is MOVEMENT
            # (fed back via the efference below), not uniform injected recurrent noise.
            # Movement-encoding (CI) units share this; sensory (CD) units that don't track
            # movement don't -> the mechanism for CI>CD coupling.
            motor_prev = motor_prev + cfg.motor_noise * rng.standard_normal(motor_prev.shape).astype(np.float32)
            speed = np.clip(motor_prev[:, M_SPEED], 0, None)     # >=0 forward
            self._pos = self._pos + speed * cfg.dt_move          # self-paced (NOT scaled by behav_gain)
            self._lat = self._lat + motor_prev[:, M_STEER] * cfg.dt_move
        approach = t < cfg.turn_step
        x = np.zeros((B, cfg.n_inputs), dtype=np.float32)
        # evidence (approach only), context-gated relevance already baked into vis/aud_ev
        if approach:
            x[:, IDX_VIS_EV] = self._vis_ev
            x[:, IDX_AUD_EV] = self._aud_ev
        # reward-history / belief inputs — LOW gain (context is a minority signal)
        x[:, IDX_PREVCH] = cfg.context_gain * self._prev_choice
        x[:, IDX_PREVRW] = cfg.context_gain * self._prev_reward
        if cue_gain != 0.0:
            is_vis = (self.context == CTX_VISUAL)
            x[:, IDX_CUE_VIS] = np.where(is_vis, cue_gain, 0.0)
            x[:, IDX_CUE_AUD] = np.where(is_vis, 0.0, cue_gain)
        x[:, IDX_GO] = cfg.go_amp if not approach else 0.0
        # efference copy of the network's own movement (scaled by the dominance knob)
        if motor_prev is not None:
            x[:, N_CORE:N_CORE + N_MOTOR] = cfg.behav_gain * motor_prev
        # place fields at the self-paced position (context-invariant navigation code)
        npf = cfg.n_place_fields; pbase = N_CORE + N_MOTOR
        pf = _place(np.clip(self._pos, 0, 1.3), self._centers, cfg.place_field_width, cfg.place_field_gain)
        x[:, pbase:pbase + npf] = pf
        # higher-D sensory features (approach only; context-gated: relevant modality full,
        # irrelevant modality scaled by distractor_gain). Task-irrelevant per-trial features
        # -> diverse, decorrelated sensory (CD) tuning instead of a co-active on/off block.
        K = cfg.n_stim_features
        sbase = pbase + npf
        if K > 0 and approach:
            is_vis = (self.context == CTX_VISUAL)
            vis_f = np.where(is_vis[:, None], self._stim_feat[:, 0, :], cfg.distractor_gain * self._stim_feat[:, 0, :])
            aud_f = np.where(is_vis[:, None], cfg.distractor_gain * self._stim_feat[:, 1, :], self._stim_feat[:, 1, :])
            x[:, sbase:sbase + K] = cfg.stim_feature_gain * vis_f
            x[:, sbase + K:sbase + 2 * K] = cfg.stim_feature_gain * aud_f
        # noise
        x[:, IDX_VIS_EV] += cfg.input_noise * rng.standard_normal(B)
        x[:, IDX_AUD_EV] += cfg.input_noise * rng.standard_normal(B)
        x[:, IDX_CUE_VIS] += cfg.context_noise * rng.standard_normal(B)
        x[:, IDX_CUE_AUD] += cfg.context_noise * rng.standard_normal(B)
        x[:, pbase:pbase + npf] += cfg.position_noise * rng.standard_normal((B, npf))
        if K > 0 and approach:
            x[:, sbase:sbase + 2 * K] += cfg.input_noise * rng.standard_normal((B, 2 * K))
        self._t = t + 1
        return x

    # ------------------------------------------------------------------
    def targets(self) -> np.ndarray:
        """Full motor target tensor (B, n_motor, T) for the trainer's movement loss."""
        return np.stack([self._tgt_speed, self._tgt_steer,
                         self._tgt_nuis[:, 0, :], self._tgt_nuis[:, 1, :]], axis=1)

    def choice_and_reward(self) -> Tuple[np.ndarray, np.ndarray]:
        """Choice = sign of accumulated steer at the end (the committed turn); reward = match."""
        choice = (self._lat > 0).astype(int)               # 0=L, 1=R
        reward = (choice == self._correct_side).astype(np.float32)
        return choice, reward
