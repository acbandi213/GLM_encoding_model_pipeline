"""
task.py
=======
CrossModalTask — trial / sequence generator for the unisensory visual<->audio
context-switching decision task (Kong-style recurrence model, PPC adaptation).

Design (locked, per PPC_RNN_recurrence_model_PLAN.md §1)
-------------------------------------------------------
- Two contexts presented in ALTERNATING BLOCKS (~15-30 trials/block):
      context 1 = visual   (visual channel instructs, audio is noise)
      context 2 = audio    (audio  channel instructs, visual is noise)
- Explicit *noisy* context cue input (regime (i) — start here).
- Per-timestep Gaussian input noise (sigma ~ 0.3, Kong).
- Binary L/R choice reported in a decision (go) window.
- Evidence strength (coherence) is graded so a psychometric curve can be read.

A "session" is a continuous rollout of many trials whose hidden state is
carried across trial boundaries by the network — this is what produces a
behavioural *switch cost* right after each block transition. Each trial is a
fixed-length window of `n_timesteps`, optionally separated by a short ITI gap
of near-zero input.

Input channels (n_inputs = 4)
-----------------------------
    0  visual_evidence   signed (side * coherence) in visual blocks, else noise
    1  audio_evidence    signed (side * coherence) in audio  blocks, else noise
    2  context_cue       +cue_gain (visual) / -cue_gain (audio), noisy
    3  go_pulse          1.0 during the decision window, else 0.0

Labels per trial
----------------
    context : int   1 = visual, 2 = audio      (matches GLM pipeline coding)
    side    : int  -1 = left,  +1 = right       (correct response side)
    choice_correct : int 0 = L, 1 = R           (the instructed/correct choice)
    coherence : float  evidence magnitude in [0, 1]
    Audio_Stim  : float  0.0 (L) / 90.0 (R) / np.nan   (pipeline stim coding)
    Visual_Stim : float -90.0 (L) / 90.0 (R) / np.nan

Stimulus coding matches testing/synthetic_session.py:
    Audio_Stim  :  0.0 = left cue,  90.0 = right cue
    Visual_Stim : -90.0 = left pref, 90.0 = right pref
    context 1 (visual) -> Audio_Stim = NaN ; context 2 (audio) -> Visual_Stim = NaN
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional

import numpy as np


# Channel indices (module-level constants so model/readout can reference them)
IDX_VISUAL  = 0
IDX_AUDIO   = 1
IDX_CONTEXT = 2
IDX_GO      = 3
N_INPUTS    = 4

CTX_VISUAL = 1
CTX_AUDIO  = 2


@dataclass
class TaskConfig:
    """Static configuration for CrossModalTask."""
    n_timesteps: int = 30          # timesteps per trial
    go_start: int = 20             # decision (go) window starts here; evidence before
    iti_timesteps: int = 5         # near-zero-input gap between trials in a rollout
    coherences: tuple = (0.06, 0.12, 0.25, 0.50)  # evidence magnitudes (unsigned)
    input_noise: float = 0.30      # per-timestep Gaussian noise on evidence channels
    context_noise: float = 0.30    # per-timestep Gaussian noise on the context cue
    irrelevant_mode: str = 'distractor'  # 'noise'      -> irrelevant modality = pure noise
                                         # 'distractor' -> irrelevant modality carries a
                                         #   RANDOM-side signal (uninformative about the
                                         #   correct answer). This makes context
                                         #   un-inferable within a trial, so the network
                                         #   must HOLD context in recurrent state -> a
                                         #   genuine, recurrence-dependent switch cost.
    cue_gain: float = 1.0          # amplitude of the (signed) context cue
    cue_duration: Optional[int] = None  # cue present only for first N timesteps
                                        # (None = whole trial).
    cue_prob: float = 1.0          # probability a trial shows the context cue at all.
                                   # <1 forces the network to HOLD context in
                                   # recurrent state across uncued trials -> a
                                   # recurrence-dependent post-switch cost.
    go_amp: float = 1.0            # amplitude of the go pulse
    block_len_range: tuple = (15, 30)   # trials per block (uniform int)


class CrossModalTask:
    """
    Generator for the cross-modal context-switching task.

    Two entry points:
      * generate_session(...)     — a continuous alternating-block rollout used
                                    for training and for the switch-cost readout.
      * make_test_battery(...)    — a balanced set of trials (equal counts across
                                    context x side x coherence) for behaviour and
                                    for the GLM readout export.

    All arrays are float32 NumPy; torch conversion happens in the model/trainer.
    """

    def __init__(self, config: Optional[TaskConfig] = None, seed: int = 0):
        self.cfg = config if config is not None else TaskConfig()
        self.rng = np.random.default_rng(seed)
        assert 0 < self.cfg.go_start < self.cfg.n_timesteps, \
            'go_start must be within (0, n_timesteps)'

    # ------------------------------------------------------------------
    # Single-trial construction
    # ------------------------------------------------------------------
    def _build_trial_inputs(self, context: int, side: int, coherence: float,
                            cued: bool, rng: np.random.Generator) -> np.ndarray:
        """
        Build the (n_timesteps, N_INPUTS) input array for one trial.

        Evidence is present on [0, go_start); the go pulse is on [go_start, T).
        The instructing modality carries side*coherence; the other carries only
        noise. The context cue is on (noisy) only if `cued`; otherwise the context
        channel is pure noise and the network must recall context from state.
        """
        cfg = self.cfg
        T = cfg.n_timesteps
        x = np.zeros((T, N_INPUTS), dtype=np.float32)

        stim_mask = np.zeros(T, dtype=bool)
        stim_mask[:cfg.go_start] = True          # evidence window
        signal = side * coherence

        # Irrelevant-modality drive: pure noise, or an uninformative random-side
        # distractor (independent side, same coherence family) that forces the
        # network to KNOW the context rather than infer it within-trial.
        if cfg.irrelevant_mode == 'distractor':
            distractor_side = int(rng.choice([-1, +1]))
            distractor_coh  = float(rng.choice(cfg.coherences))
            irrel = float(distractor_side * distractor_coh)
        else:
            distractor_side, distractor_coh, irrel = 0, 0.0, 0.0

        # Evidence channels: instructing modality carries `signal`; the other
        # carries the (uninformative) irrelevant drive.
        vis_signal = signal if context == CTX_VISUAL else irrel
        aud_signal = signal if context == CTX_AUDIO  else irrel
        x[stim_mask, IDX_VISUAL] = vis_signal
        x[stim_mask, IDX_AUDIO]  = aud_signal

        # Context cue: signed. Present for the whole trial, or only the first
        # `cue_duration` timesteps (transient). Absent entirely on uncued trials.
        if cued:
            cue = +cfg.cue_gain if context == CTX_VISUAL else -cfg.cue_gain
            if cfg.cue_duration is None:
                x[:, IDX_CONTEXT] = cue
            else:
                x[:min(cfg.cue_duration, T), IDX_CONTEXT] = cue

        # Go pulse: decision window
        x[cfg.go_start:, IDX_GO] = cfg.go_amp

        # Additive Gaussian noise: evidence + context channels, every timestep
        x[:, IDX_VISUAL]  += cfg.input_noise   * rng.standard_normal(T)
        x[:, IDX_AUDIO]   += cfg.input_noise   * rng.standard_normal(T)
        x[:, IDX_CONTEXT] += cfg.context_noise * rng.standard_normal(T)
        return x, distractor_side, distractor_coh

    @staticmethod
    def _side_to_audio(side: int) -> float:
        return 0.0 if side < 0 else 90.0     # 0 = left cue, 90 = right cue

    @staticmethod
    def _side_to_visual(side: int) -> float:
        return -90.0 if side < 0 else 90.0   # -90 = left pref, 90 = right pref

    def _stim_coding(self, context: int, side: int, distractor_side: int):
        """
        (Audio_Stim, Visual_Stim) pipeline codes. The RELEVANT modality carries
        the correct side; the IRRELEVANT modality carries the distractor side so
        the GLM can regress the distractor out (an unmodeled distractor would leak
        into the coupling term). With irrelevant_mode='noise' there is no
        distractor -> the irrelevant modality is NaN (pure noise, nothing to model).
        """
        has_distractor = distractor_side != 0
        if context == CTX_VISUAL:
            vis = self._side_to_visual(side)                                  # relevant
            aud = self._side_to_audio(distractor_side) if has_distractor else np.nan
        else:                                                                 # audio context
            aud = self._side_to_audio(side)                                   # relevant
            vis = self._side_to_visual(distractor_side) if has_distractor else np.nan
        return aud, vis

    def _trial_dict(self, context: int, side: int, coherence: float,
                    rng: np.random.Generator) -> Dict:
        """Assemble a single trial's inputs + ground-truth labels."""
        cued = bool(rng.random() < self.cfg.cue_prob)
        x, dist_side, dist_coh = self._build_trial_inputs(context, side, coherence, cued, rng)
        aud_stim, vis_stim = self._stim_coding(context, side, dist_side)
        return {
            'inputs':          x,                       # (T, N_INPUTS) float32
            'context':         int(context),            # 1=visual, 2=audio
            'side':            int(side),               # -1=L, +1=R
            'coherence':       float(coherence),
            'choice_correct':  int(side > 0),           # 0=L, 1=R
            'cued':            cued,
            'distractor_side': int(dist_side),          # -1/+1, or 0 if none
            'Audio_Stim':      aud_stim,
            'Visual_Stim':     vis_stim,
        }

    # ------------------------------------------------------------------
    # Session (continuous alternating-block rollout)
    # ------------------------------------------------------------------
    def generate_session(self, n_trials: int, start_context: Optional[int] = None,
                         rng: Optional[np.random.Generator] = None) -> Dict:
        """
        Build one continuous rollout of `n_trials` alternating-block trials.

        Returns
        -------
        dict with:
          'trials'        : list of per-trial dicts (see _trial_dict) +
                            'block_id', 'trial_in_block', 'is_switch'
          'sequence'      : (n_total_frames, N_INPUTS) float32  — trials joined by
                            ITI gaps, ready to roll the network over
          'trial_slices'  : list of (start, stop) frame indices into `sequence`
                            for each trial's own n_timesteps window (ITI excluded)
        """
        cfg = self.cfg
        rng = self.rng if rng is None else rng
        if start_context is None:
            start_context = int(rng.choice([CTX_VISUAL, CTX_AUDIO]))

        trials: List[Dict] = []
        block_id = 0
        context = start_context
        trials_left_in_block = int(rng.integers(*cfg.block_len_range))
        trial_in_block = 0

        for _ in range(n_trials):
            if trials_left_in_block == 0:
                # switch context, open a new block
                context = CTX_AUDIO if context == CTX_VISUAL else CTX_VISUAL
                block_id += 1
                trials_left_in_block = int(rng.integers(*cfg.block_len_range))
                trial_in_block = 0

            side = int(rng.choice([-1, +1]))
            coh  = float(rng.choice(cfg.coherences))
            td = self._trial_dict(context, side, coh, rng)
            td['block_id']       = block_id
            td['trial_in_block'] = trial_in_block
            td['is_switch']      = (trial_in_block == 0 and block_id > 0)
            trials.append(td)

            trial_in_block += 1
            trials_left_in_block -= 1

        sequence, trial_slices = self._concat_rollout(trials)
        return {'trials': trials, 'sequence': sequence, 'trial_slices': trial_slices}

    def _concat_rollout(self, trials: List[Dict]):
        """Join per-trial inputs into one sequence with ITI gaps between trials."""
        cfg = self.cfg
        T = cfg.n_timesteps
        iti = cfg.iti_timesteps
        blocks = []
        slices = []
        cursor = 0
        for i, td in enumerate(trials):
            blocks.append(td['inputs'])
            slices.append((cursor, cursor + T))
            cursor += T
            if iti > 0 and i < len(trials) - 1:
                blocks.append(np.zeros((iti, N_INPUTS), dtype=np.float32))
                cursor += iti
        sequence = np.concatenate(blocks, axis=0)
        return sequence, slices

    # ------------------------------------------------------------------
    # Balanced test battery
    # ------------------------------------------------------------------
    def make_test_battery(self, n_reps: int = 20,
                          rng: Optional[np.random.Generator] = None) -> Dict:
        """
        Build a balanced battery: n_reps trials per (context x side x coherence)
        cell, laid out as alternating blocks so the network still sees the block
        structure (and so carried state is realistic for the readout).

        Total trials = n_reps * 2 contexts * 2 sides * len(coherences).

        Returns the same dict shape as generate_session (trials/sequence/slices),
        with cells shuffled *within blocks* but block order alternating V,A,V,A…
        """
        cfg = self.cfg
        rng = self.rng if rng is None else rng

        # Build the full balanced list of (context, side, coherence) cells.
        cells = []
        for context in (CTX_VISUAL, CTX_AUDIO):
            for side in (-1, +1):
                for coh in cfg.coherences:
                    cells.extend([(context, side, coh)] * n_reps)

        # Group by context, shuffle within context, then interleave into blocks
        by_ctx = {CTX_VISUAL: [], CTX_AUDIO: []}
        for c in cells:
            by_ctx[c[0]].append(c)
        for c in by_ctx:
            rng.shuffle(by_ctx[c])

        # Emit alternating blocks drawing from each context's pool
        block_len = int(np.mean(cfg.block_len_range))
        ordered = []
        block_id = 0
        context = CTX_VISUAL
        while by_ctx[CTX_VISUAL] or by_ctx[CTX_AUDIO]:
            pool = by_ctx[context]
            if not pool:                      # this context exhausted; take the other
                context = CTX_AUDIO if context == CTX_VISUAL else CTX_VISUAL
                continue
            take = pool[:block_len]
            del pool[:block_len]
            for j, cell in enumerate(take):
                ordered.append((cell, block_id, j))
            block_id += 1
            context = CTX_AUDIO if context == CTX_VISUAL else CTX_VISUAL

        trials: List[Dict] = []
        for (context, side, coh), blk, tib in ordered:
            td = self._trial_dict(context, side, coh, rng)
            td['block_id']       = blk
            td['trial_in_block'] = tib
            td['is_switch']      = (tib == 0 and blk > 0)
            trials.append(td)

        sequence, trial_slices = self._concat_rollout(trials)
        return {'trials': trials, 'sequence': sequence, 'trial_slices': trial_slices}
