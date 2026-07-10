"""
task_enriched.py
================
EnrichedCrossModalTask — the §2.2 within-trial-rollout version of the latent
cross-modal task. Fixes the coupling mismatch (model CD units read as OVER-coupled
because they only encode a per-trial context/belief DC offset the GLM can't capture,
so that shared signal leaks into the coupling term). Here every unit acquires a
rich, GLM-readable BEHAVIORAL repertoire — position, velocity, choice x position,
outcome, within-trial evidence — so the base GLM regresses that out and the
coupling term reflects genuine recurrent structure (the CI backbone), as in data.

Two-segment closed-loop trial (the trainer/exporter drive both segments):
  APPROACH  [0, n_approach):  evidence streams in and is accumulated; the animal
        runs the corridor (position ramp + bell velocity); context gates which
        modality is relevant. Choice is read at the turn.
  POST-TURN [n_approach, T):  the network commits L/R at the turn and then runs the
        CHOSEN arm (choice-conditioned place fields) to the reward zone, where the
        OUTCOME (correct/incorrect) is delivered. This is what gives choice x
        position and outcome coding.

Context is still latent (inferred from reward history; cue faded by curriculum),
and the irrelevant modality is a random-side distractor — so recurrence is still
required. What changed is that the behavioral variables are now WITHIN-trial and
explicit, not abstracted away.

Input channels (n_inputs = N_CORE + 2*n_arm_fields + n_place_fields):
   0 visual_evidence     signed side*coh, relevant in visual context
   1 audio_evidence      signed side*coh, relevant in audio context
   2 prev_choice         network's previous choice (+/-1)
   3 prev_reward         previous outcome (+/-1)
   4 cue_visual          symmetric one-hot context cue (curriculum -> 0)
   5 cue_audio
   6 velocity            corridor speed (bell over approach, decel post-turn)
   7 go_pulse            1.0 in the decision/post-turn window
   8 outcome             0 during approach; +1 rewarded / -1 not, post-turn
   9 .. place block:     approach place fields (corridor position 0->turn)
   .. left-arm fields:   active only post-turn if choice == L  (choice x position)
   .. right-arm fields:  active only post-turn if choice == R
"""
from dataclasses import dataclass, field
from typing import Optional, Dict, Tuple

import numpy as np

IDX_VISUAL, IDX_AUDIO = 0, 1
IDX_PREVCH, IDX_PREVRW = 2, 3
IDX_CUE_VIS, IDX_CUE_AUD = 4, 5
IDX_VEL, IDX_GO, IDX_OUTCOME = 6, 7, 8
N_CORE = 9

CTX_VISUAL, CTX_AUDIO = 1, 2


@dataclass
class EnrichedTaskConfig:
    n_approach: int = 20
    n_post: int = 12
    coherences: tuple = (0.06, 0.12, 0.25, 0.50)
    coh_scale: float = 0.35
    input_noise: float = 0.30
    context_noise: float = 0.30
    feedback_amp: float = 1.0
    cue_gain: float = 0.0
    go_amp: float = 1.0
    vel_noise: float = 0.05
    # navigation: approach place fields + separate left/right ARM fields post-turn
    n_place_fields: int = 8      # approach corridor (per context bank if gated)
    n_arm_fields: int = 6        # per arm (left, right) post-turn
    place_field_gain: float = 2.0
    place_field_width: float = 0.12
    position_noise: float = 0.05
    block_len_range: tuple = (60, 75)
    # CONTEXT-GATED place fields: two approach corridor banks, only the current
    # context's bank is active. Units tuned to a bank are place cells in ONE context
    # only (remapping) -> genuinely silent in the other context, so the GLM predicts
    # ~0 there (no residual) and they carry LOW coupling; a context signal that IS
    # captured by the position predictors instead of leaking into the coupling term.
    context_gated_place: bool = True

    @property
    def n_timesteps(self):
        return self.n_approach + self.n_post

    @property
    def go_start(self):
        return self.n_approach

    @property
    def scaled_coherences(self):
        return tuple(c * self.coh_scale for c in self.coherences)

    @property
    def n_appr_banks(self):
        return 2 if self.context_gated_place else 1

    @property
    def n_inputs(self):
        return N_CORE + self.n_appr_banks * self.n_place_fields + 2 * self.n_arm_fields


def _place(pos, centers, width, gain):
    """Gaussian place-field activations for normalized position(s) pos over centers."""
    return gain * np.exp(-((pos[..., None] - centers) ** 2) / (2 * width ** 2))


class EnrichedCrossModalTask:
    """Closed-loop, two-segment generator. Segment 1 (approach) is built up front;
    segment 2 (post-turn) is built once the network's choice is known."""

    def __init__(self, config: Optional[EnrichedTaskConfig] = None, seed: int = 0):
        self.cfg = config if config is not None else EnrichedTaskConfig()
        self.rng = np.random.default_rng(seed)
        self._B = None
        c = self.cfg
        self._appr_centers = np.linspace(0.0, 1.0, c.n_place_fields, dtype=np.float32)
        self._arm_centers = np.linspace(0.0, 1.0, c.n_arm_fields, dtype=np.float32)
        # approach velocity: bell shape (accelerate then decelerate into the turn)
        t = np.linspace(0, 1, c.n_approach, dtype=np.float32)
        self._appr_vel = np.exp(-((t - 0.5) ** 2) / (2 * 0.22 ** 2)).astype(np.float32)
        # post-turn velocity: decelerate to a stop at the reward zone
        self._post_vel = np.linspace(0.8, 0.1, c.n_post, dtype=np.float32)

    # ------------------------------------------------------------------
    def reset(self, batch_size: int, start_context: Optional[np.ndarray] = None):
        cfg = self.cfg; B = batch_size; self._B = B
        if start_context is None:
            self.context = self.rng.choice([CTX_VISUAL, CTX_AUDIO], size=B)
        else:
            self.context = np.asarray(start_context).copy()
        self.trials_left = self.rng.integers(cfg.block_len_range[0], cfg.block_len_range[1] + 1, size=B)
        self.trial_in_block = np.zeros(B, dtype=int)
        self.block_id = np.zeros(B, dtype=int)

    # ------------------------------------------------------------------
    def approach(self, prev_choice, prev_reward, cue_gain=None):
        """Build the APPROACH segment inputs (B, n_approach, n_inputs) + meta."""
        cfg = self.cfg; rng = self.rng; B = self._B
        cue_gain = cfg.cue_gain if cue_gain is None else cue_gain
        Ta = cfg.n_approach

        switch = self.trials_left <= 0
        if switch.any():
            self.context = np.where(switch, 3 - self.context, self.context)
            self.trials_left = np.where(switch, rng.integers(cfg.block_len_range[0],
                                        cfg.block_len_range[1] + 1, size=B), self.trials_left)
            self.block_id = np.where(switch, self.block_id + 1, self.block_id)
            self.trial_in_block = np.where(switch, 0, self.trial_in_block)
        is_switch = (self.trial_in_block == 0) & (self.block_id > 0)

        cohs = np.array(cfg.scaled_coherences)
        side = rng.choice([-1, 1], size=B)
        coh = rng.choice(cohs, size=B)
        dist_side = rng.choice([-1, 1], size=B)
        dist_coh = rng.choice(cohs, size=B)
        signal = side * coh; dist = dist_side * dist_coh
        is_vis = (self.context == CTX_VISUAL)
        vis_sig = np.where(is_vis, signal, dist).astype(np.float32)
        aud_sig = np.where(is_vis, dist, signal).astype(np.float32)

        x = np.zeros((B, Ta, cfg.n_inputs), dtype=np.float32)
        x[:, :, IDX_VISUAL] = vis_sig[:, None]
        x[:, :, IDX_AUDIO] = aud_sig[:, None]
        x[:, :, IDX_PREVCH] = (cfg.feedback_amp * prev_choice)[:, None]
        x[:, :, IDX_PREVRW] = (cfg.feedback_amp * prev_reward)[:, None]
        if cue_gain != 0.0:
            x[:, :, IDX_CUE_VIS] = np.where(is_vis, cue_gain, 0.0)[:, None]
            x[:, :, IDX_CUE_AUD] = np.where(is_vis, 0.0, cue_gain)[:, None]
        x[:, :, IDX_VEL] = self._appr_vel[None, :]
        # approach place fields: position ramps 0 -> 1 across the approach. If context-
        # gated, only the current context's bank is active (context-A vs context-B
        # corridor) so units become place cells in ONE context only (remapping).
        K = cfg.n_place_fields
        pos = np.linspace(0.0, 1.0, Ta, dtype=np.float32)
        pf = _place(pos, self._appr_centers, cfg.place_field_width, cfg.place_field_gain)  # (Ta, K)
        if cfg.context_gated_place:
            is_vis_b = (self.context == CTX_VISUAL)
            x[is_vis_b, :, N_CORE:N_CORE + K] = pf[None]
            x[~is_vis_b, :, N_CORE + K:N_CORE + 2 * K] = pf[None]
        else:
            x[:, :, N_CORE:N_CORE + K] = pf[None]
        # noise
        nbK = cfg.n_appr_banks * K
        x[:, :, IDX_VISUAL] += cfg.input_noise * rng.standard_normal((B, Ta))
        x[:, :, IDX_AUDIO] += cfg.input_noise * rng.standard_normal((B, Ta))
        x[:, :, IDX_CUE_VIS] += cfg.context_noise * rng.standard_normal((B, Ta))
        x[:, :, IDX_CUE_AUD] += cfg.context_noise * rng.standard_normal((B, Ta))
        x[:, :, IDX_VEL] += cfg.vel_noise * rng.standard_normal((B, Ta))
        x[:, :, N_CORE:N_CORE + nbK] += cfg.position_noise * rng.standard_normal((B, Ta, nbK))

        correct_side = (side > 0).astype(int)  # 0=L, 1=R
        meta = {'context': self.context.copy(), 'side': side, 'coherence': coh,
                'distractor_side': dist_side, 'is_switch': is_switch,
                'trial_in_block': self.trial_in_block.copy(), 'block_id': self.block_id.copy(),
                'correct_side': correct_side}
        self.trials_left = self.trials_left - 1
        self.trial_in_block = self.trial_in_block + 1
        return x, correct_side, meta

    # ------------------------------------------------------------------
    def postturn(self, choice, correct_side, cue_gain=None):
        """Build the POST-TURN segment (B, n_post, n_inputs) given the network's
        choice (0=L,1=R). Choice-conditioned arm navigation + outcome."""
        cfg = self.cfg; rng = self.rng; B = self._B
        cue_gain = cfg.cue_gain if cue_gain is None else cue_gain
        Tp = cfg.n_post
        choice = np.asarray(choice).astype(int)
        reward = (choice == correct_side).astype(np.float32)
        outcome = (2 * reward - 1)  # +1 / -1

        x = np.zeros((B, Tp, cfg.n_inputs), dtype=np.float32)
        x[:, :, IDX_GO] = cfg.go_amp
        x[:, :, IDX_VEL] = self._post_vel[None, :]
        x[:, :, IDX_OUTCOME] = outcome[:, None]
        # keep the (noisy) context cue on so context is held across the turn
        if cue_gain != 0.0:
            is_vis = (self.context == CTX_VISUAL)
            x[:, :, IDX_CUE_VIS] = np.where(is_vis, cue_gain, 0.0)[:, None]
            x[:, :, IDX_CUE_AUD] = np.where(is_vis, 0.0, cue_gain)[:, None]
        # choice-conditioned arm place fields: position advances along the CHOSEN arm
        pos = np.linspace(0.0, 1.0, Tp, dtype=np.float32)
        arm = _place(pos, self._arm_centers, cfg.place_field_width, cfg.place_field_gain)  # (Tp, A)
        left = N_CORE + cfg.n_appr_banks * cfg.n_place_fields
        right = left + cfg.n_arm_fields
        is_L = (choice == 0)
        x[is_L, :, left:right] = arm[None]                              # left-arm fields
        x[~is_L, :, right:right + cfg.n_arm_fields] = arm[None]         # right-arm fields
        # noise
        x[:, :, IDX_VEL] += cfg.vel_noise * rng.standard_normal((B, Tp))
        x[:, :, IDX_OUTCOME] += cfg.context_noise * rng.standard_normal((B, Tp))
        x[:, :, left:left + 2 * cfg.n_arm_fields] += cfg.position_noise * rng.standard_normal((B, Tp, 2 * cfg.n_arm_fields))
        return x, reward
