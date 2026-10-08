"""Stage 3: rule inferred from feedback (the paper's Fig. 5 / 6 analogue). Episodes of consecutive trials; the hidden state is carried
across trials; a feedback channel (+1 correct / -1 error for the previous trial, 200 ms at trial start) is the only rule information.

MouseFeedback   both cues present (visual side and auditory side independent); rule = which modality to follow, switching in blocks of
                `block_min`..`block_max` trials; the Stage 1 context channel is 0 (no rule cue). Inputs: 6 Stage 1 channels + feedback = 7.
MonkeyFeedback  saccade / pursuit cued as in Stage 1; rule = pro / anti (respond toward / away from the target direction) switching in
                blocks, no rule input. Inputs: 4 Stage 1 channels + feedback = 5. Response read from the shared eye-direction head.

episode(n_episodes, n_trials, rng) -> per-trial condition arrays; trial_inputs(spec, feedback) builds one trial's input tensor given the
feedback value from the previous trial (closed loop: computed by the trainer from the network's own response).
"""
from __future__ import annotations

import numpy as np

from .tasks import MouseLike, MonkeyLike


def _rule_sequence(rng, n_trials, block_min, block_max):
    rule = np.empty(n_trials, int); r = rng.integers(0, 2); t = 0
    while t < n_trials:
        L = rng.integers(block_min, block_max + 1); rule[t:t + L] = r; t += L; r = 1 - r
    return rule


class MouseFeedback(MouseLike):
    name = 'mouse_feedback'
    input_names = ('vis_L', 'vis_R', 'aud_L', 'aud_R', 'go', 'context', 'feedback')
    n_inputs = 7
    FB = 10                                                                  # feedback input on steps 0..9 (200 ms, the pre-cue period)

    def __init__(self, input_noise=(4.0, 4.0), context_gain=1.0, block_min=12, block_max=20, fb_mode='onset'):
        super().__init__(input_noise, context_gain); self.block_min, self.block_max = int(block_min), int(block_max); self.fb_mode = fb_mode

    def describe(self):
        d = super().describe(); d.update(stage=3, block=[self.block_min, self.block_max], fb_mode=self.fb_mode); return d

    def episode(self, n_ep, n_trials, rng):
        rule = np.stack([_rule_sequence(rng, n_trials, self.block_min, self.block_max) for _ in range(n_ep)])   # (E, T) 0 = follow visual
        vis = rng.integers(0, 2, (n_ep, n_trials)); aud = rng.integers(0, 2, (n_ep, n_trials))
        side = np.where(rule == 0, vis, aud)
        return dict(rule=rule, vis=vis, aud=aud, side=side, task=rule, congruent=(vis == aud).astype(int))

    def trial_inputs(self, spec, t, feedback, rng, noise_scale=1.0):
        """Inputs (E, T_trial, 7) for trial t of every episode; feedback (E,) in {-1, 0, +1} from the previous trial."""
        n = spec['rule'].shape[0]; T = self.T
        u = np.zeros((n, T, self.n_inputs), np.float32)
        for i in range(n):
            u[i, self.cue_window, spec['vis'][i, t]] = self.cue_amplitude
            u[i, self.cue_window, 2 + spec['aud'][i, t]] = self.cue_amplitude
        u[:, :, :4] += rng.standard_normal((n, T, 4)).astype(np.float32) * float(self.input_noise[0]) * noise_scale
        u[:, self.go_step:, 4] = 1.0
        u[:, :(self.FB if self.fb_mode == 'onset' else T), 6] = np.asarray(feedback, np.float32)[:, None]
        tgt = np.zeros((n, T, 1), np.float32); tgt[:, self.response_window, 0] = np.where(spec['side'][:, t] == 1, 1.0, -1.0)[:, None]
        return u, tgt, np.ones((n, T, 1), np.float32)


class MonkeyFeedback(MonkeyLike):
    name = 'monkey_feedback'
    input_names = ('fixation', 'target_position', 'target_velocity', 'context', 'feedback')
    n_inputs = 5
    FB = 10

    def __init__(self, input_noise=(5.0, 4.0), context_gain=1.0, p_forward=0.5, shared_readout=True, block_min=12, block_max=20, fb_mode='onset'):
        super().__init__(input_noise, context_gain, p_forward, shared_readout); self.block_min, self.block_max = int(block_min), int(block_max); self.fb_mode = fb_mode

    def describe(self):
        d = super().describe(); d.update(stage=3, block=[self.block_min, self.block_max], fb_mode=self.fb_mode); return d

    def episode(self, n_ep, n_trials, rng):
        rule = np.stack([_rule_sequence(rng, n_trials, self.block_min, self.block_max) for _ in range(n_ep)])   # 0 = pro, 1 = anti
        task = rng.integers(0, 2, (n_ep, n_trials)); cue = rng.integers(0, 2, (n_ep, n_trials))
        side = np.where(rule == 1, 1 - cue, cue)
        return dict(rule=rule, task=task, cue=cue, side=side, congruent=(rule == 0).astype(int))

    def trial_inputs(self, spec, t, feedback, rng, noise_scale=1.0):
        n = spec['rule'].shape[0]
        base = MonkeyLike.sample(self, n, rng, task=spec['task'][:, t], side=spec['cue'][:, t], noise_scale=noise_scale)
        u = np.zeros((n, self.T, self.n_inputs), np.float32); u[:, :, :4] = base['inputs'][:, :, :4]
        u[:, :(self.FB if self.fb_mode == 'onset' else self.T), 4] = np.asarray(feedback, np.float32)[:, None]
        flip = np.where(spec['rule'][:, t] == 1, -1.0, 1.0).astype(np.float32)[:, None, None]
        return u, base['targets'] * flip, base['mask']


STAGE3_TASKS = {'mouse_feedback': MouseFeedback, 'monkey_feedback': MonkeyFeedback}
STAGE1_OF3 = {'mouse_feedback': 'mouse_like', 'monkey_feedback': 'monkey_like'}
