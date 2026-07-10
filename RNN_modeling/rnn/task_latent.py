"""
task_latent.py
==============
LatentCrossModalTask — the reward-inference (regime ii) version of the cross-modal
context-switching task, faithful to the real PPC task where the active context is
NOT cued: the animal must infer the current rule from its own reward-feedback
history and update after an uncued switch.

Differences from the explicit-cue CrossModalTask (rnn/task.py):
  * NO informative context cue. A cue channel is kept only so a curriculum can
    fade it out (cue_gain -> 0); at cue_gain=0 the task is purely latent.
  * The network's OWN previous choice and previous reward are fed back as inputs.
  * Generation is CLOSED-LOOP: prev_reward = (prev_choice == correct_side), so the
    input on trial t depends on the network's output on trial t-1. The task cannot
    be precomputed; it is driven by an environment-style reset()/next_trial() API.
  * The irrelevant modality is ALWAYS a random-side distractor, so the correct side
    is un-inferable from a single trial's stimulus — the rule lives only in the
    temporal history, which forces recurrent inference.

Input channels (n_inputs = N_CORE + position block)
---------------------------------------------------
    0  visual_evidence   signed side*coh in visual context, distractor otherwise
    1  audio_evidence     signed side*coh in audio context, distractor otherwise
    2  prev_choice        network's previous choice, +1 (R) / -1 (L), 0 on trial 0
    3  prev_reward        previous outcome, +1 rewarded / -1 not, 0 on trial 0
    4  cue_visual         one-hot context cue: cue_gain in visual blocks, 0 in audio
    5  cue_audio          one-hot context cue: cue_gain in audio blocks, 0 in visual
                          (SYMMETRIC two-channel cue — replaces the old signed cue so
                           neither context is the "+" default; curriculum fades both to 0
                           for pure latent inference. Fixes the visual-preference bias
                           that a signed cue imprinted, so audio- and visual-preferring
                           CD units can both appear in the GLM readout.)
    6  go_pulse           1.0 during the decision window
   7..  position block (NAVIGATION axis) per position_mode: 'none' -> 0 channels;
         'ramp' -> 1 corridor-progress ramp (weak monotonic tuning only);
         'placefields' -> n_place_fields Gaussian channels tiling the corridor, so
         units inherit LOCALIZED position-locked temporal responses (place fields) —
         the strong within-trial temporal structure real PPC units have and that the
         GLM's position / choice-spatial predictors read out. Without it the latent
         units encode info as flat per-trial rate offsets (~96% of variance) that the
         GLM's localized temporal bases cannot express -> ~no responsive units.

Correct side = the ACTIVE modality's side (active modality = current block context).
"""

from dataclasses import dataclass
from typing import Optional, Dict, Tuple

import numpy as np

IDX_VISUAL   = 0
IDX_AUDIO    = 1
IDX_PREVCH   = 2
IDX_PREVRW   = 3
IDX_CUE_VIS  = 4          # symmetric two-channel context cue (one-hot per context)
IDX_CUE_AUD  = 5
IDX_GO       = 6
N_CORE       = 7          # core channels; the position block starts at index N_CORE

CTX_VISUAL = 1
CTX_AUDIO  = 2


@dataclass
class LatentTaskConfig:
    n_timesteps: int = 22
    go_start: int = 15
    coherences: tuple = (0.06, 0.12, 0.25, 0.50)
    coh_scale: float = 0.26        # near-threshold (~76% matched, real task)
    input_noise: float = 0.30
    context_noise: float = 0.30
    feedback_amp: float = 1.0      # amplitude of prev_choice / prev_reward channels
    cue_gain: float = 0.0          # curriculum control; 0 = pure latent
    go_amp: float = 1.0
    # Navigation axis. 'none' -> no position input; 'ramp' -> single corridor-progress
    # ramp (drives only weak monotonic tuning); 'placefields' -> a bank of Gaussian
    # position-tuned inputs that tile the corridor, so units inherit LOCALIZED,
    # position-locked temporal responses (place fields) — the strong within-trial
    # temporal structure real PPC units have and that the GLM's position predictors read.
    position_mode: str = 'placefields'
    n_place_fields: int = 8        # number of place-field input channels
    place_field_gain: float = 1.5  # amplitude (strong -> navigation dominates like real PPC)
    place_field_width: float = 0.12  # Gaussian width in normalized position units
    position_noise: float = 0.05
    block_len_range: tuple = (60, 75)   # long, ~50-correct blocks (real task)

    @property
    def scaled_coherences(self):
        return tuple(c * self.coh_scale for c in self.coherences)

    @property
    def n_pos_channels(self):
        if self.position_mode == 'placefields':
            return self.n_place_fields
        if self.position_mode == 'ramp':
            return 1
        return 0

    @property
    def n_inputs(self):
        return N_CORE + self.n_pos_channels


class LatentCrossModalTask:
    """
    Environment-style, BATCHED generator for closed-loop rollouts.

    Usage (in the trainer / exporter):
        task.reset(batch_size)
        prev_choice = np.zeros(B); prev_reward = np.zeros(B)   # trial 0
        for t in range(n_trials):
            x, correct, meta = task.next_trial(prev_choice, prev_reward, cue_gain)
            # ... roll the network on x, read its choice ...
            prev_choice = (2*choice - 1)          # +/-1
            prev_reward = (2*(choice==correct)-1) # +/-1

    `x` is a numpy array (B, T, N_INPUTS_LATENT); the trainer converts to torch.
    Block state (context, trial-in-block) is held per batch element.
    """

    def __init__(self, config: Optional[LatentTaskConfig] = None, seed: int = 0):
        self.cfg = config if config is not None else LatentTaskConfig()
        self.rng = np.random.default_rng(seed)
        self._B = None

    # ------------------------------------------------------------------
    def reset(self, batch_size: int, start_context: Optional[np.ndarray] = None):
        """Initialise per-element block state for a fresh rollout."""
        cfg = self.cfg
        B = batch_size
        self._B = B
        if start_context is None:
            self.context = self.rng.choice([CTX_VISUAL, CTX_AUDIO], size=B)
        else:
            self.context = np.asarray(start_context).copy()
        self.trials_left = self.rng.integers(cfg.block_len_range[0],
                                             cfg.block_len_range[1] + 1, size=B)
        self.trial_in_block = np.zeros(B, dtype=int)
        self.block_id = np.zeros(B, dtype=int)

    # ------------------------------------------------------------------
    def next_trial(self, prev_choice: np.ndarray, prev_reward: np.ndarray,
                   cue_gain: Optional[float] = None
                   ) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Advance block state, sample this trial's stimuli, and build the batched
        input. `prev_choice`/`prev_reward` are the network's feedback tokens in
        {-1, 0, +1}. Returns (x, correct_side, meta).
        """
        cfg = self.cfg
        rng = self.rng
        B = self._B
        cue_gain = cfg.cue_gain if cue_gain is None else cue_gain
        T = cfg.n_timesteps

        # 1) block transitions where the countdown hit zero
        switch = self.trials_left <= 0
        if switch.any():
            self.context = np.where(switch, 3 - self.context, self.context)  # 1<->2
            n_sw = int(switch.sum())
            self.trials_left = np.where(
                switch, rng.integers(cfg.block_len_range[0], cfg.block_len_range[1] + 1, size=B),
                self.trials_left)
            self.block_id = np.where(switch, self.block_id + 1, self.block_id)
            self.trial_in_block = np.where(switch, 0, self.trial_in_block)
        is_switch = (self.trial_in_block == 0) & (self.block_id > 0)

        # 2) sample stimuli per element
        cohs = np.array(cfg.scaled_coherences)
        side      = rng.choice([-1, 1], size=B)
        coh       = rng.choice(cohs, size=B)
        dist_side = rng.choice([-1, 1], size=B)
        dist_coh  = rng.choice(cohs, size=B)

        signal = side * coh
        dist   = dist_side * dist_coh
        is_vis = (self.context == CTX_VISUAL)
        vis_sig = np.where(is_vis, signal, dist)
        aud_sig = np.where(is_vis, dist, signal)

        # 3) build (B, T, n_inputs) input
        x = np.zeros((B, T, cfg.n_inputs), dtype=np.float32)
        stim = slice(0, cfg.go_start)
        x[:, stim, IDX_VISUAL] = vis_sig[:, None]
        x[:, stim, IDX_AUDIO]  = aud_sig[:, None]
        # feedback channels: constant across the trial
        x[:, :, IDX_PREVCH] = (cfg.feedback_amp * prev_choice)[:, None]
        x[:, :, IDX_PREVRW] = (cfg.feedback_amp * prev_reward)[:, None]
        # curriculum cue (0 at pure latent) — SYMMETRIC one-hot: each context drives
        # its OWN channel positively, so neither context is the signed "+" default.
        if cue_gain != 0.0:
            x[:, :, IDX_CUE_VIS] = np.where(is_vis, cue_gain, 0.0)[:, None]
            x[:, :, IDX_CUE_AUD] = np.where(is_vis, 0.0, cue_gain)[:, None]
        # go pulse
        x[:, cfg.go_start:, IDX_GO] = cfg.go_amp
        # navigation: corridor progress -> position block starting at N_CORE
        pos = np.ones(T, dtype=np.float32)                 # normalized position 0->1
        pos[:cfg.go_start] = np.linspace(0.0, 1.0, cfg.go_start, dtype=np.float32)
        if cfg.position_mode == 'ramp':
            x[:, :, N_CORE] = pos[None, :]
            x[:, :, N_CORE] += cfg.position_noise * rng.standard_normal((B, T))
        elif cfg.position_mode == 'placefields':
            centers = np.linspace(0.0, 1.0, cfg.n_place_fields, dtype=np.float32)
            fields = np.exp(-((pos[:, None] - centers[None, :]) ** 2)
                            / (2 * cfg.place_field_width ** 2))     # (T, K)
            x[:, :, N_CORE:N_CORE + cfg.n_place_fields] = cfg.place_field_gain * fields[None]
            x[:, :, N_CORE:N_CORE + cfg.n_place_fields] += \
                cfg.position_noise * rng.standard_normal((B, T, cfg.n_place_fields))
        # noise on evidence + cue channels
        x[:, :, IDX_VISUAL] += cfg.input_noise * rng.standard_normal((B, T))
        x[:, :, IDX_AUDIO]  += cfg.input_noise * rng.standard_normal((B, T))
        x[:, :, IDX_CUE_VIS] += cfg.context_noise * rng.standard_normal((B, T))
        x[:, :, IDX_CUE_AUD] += cfg.context_noise * rng.standard_normal((B, T))

        correct_side = (side > 0).astype(int)   # 0 = L, 1 = R
        meta = {
            'context':       self.context.copy(),
            'side':          side,
            'coherence':     coh,
            'distractor_side': dist_side,
            'trial_in_block': self.trial_in_block.copy(),
            'is_switch':     is_switch,
            'block_id':      self.block_id.copy(),
        }

        # 4) advance counters
        self.trials_left = self.trials_left - 1
        self.trial_in_block = self.trial_in_block + 1
        return x, correct_side, meta
