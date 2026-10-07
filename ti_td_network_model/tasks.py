"""Task pairs for the TI / TD network model. Every task pair is one class with the same interface, registered in TASKS.

Adding a task pair = adding a subclass here (and a config); model.py, train.py and analysis.py never change.

Interface
    T, dt_ms, n_inputs, n_outputs, input_names, output_names, n_tasks (= 2)
    decision_window     slice of time steps: the window the TI / TD constraint and all decoding use
    postcue_window      slice of time steps: the whole post-cue period (constraint variant)
    response_window     slice of time steps over which the output is scored for the choice
    sample(n, rng, task=None, side=None, noise_scale=1.0, context_on=True, masked_loss=False) -> dict
        inputs (n, T, I) float32   targets (n, T, O) float32   mask (n, T, O) float32 (1 = scored)
        task (n,) int in {0, 1}    side (n,) int in {0 = left, 1 = right}
    choice(outputs, task) -> (n,) int in {0, 1}: the choice read from the output traces
    offhead(outputs, task) -> (n,) mean |unused head| in the response window (0 for a one-output task)

Time is in steps of dt_ms = 20 ms. Trials are generated in blocks of one task in train.py (interleaved within a batch
for the constraint; see train.py), so a task's trials are always identifiable by `task`.
"""
from __future__ import annotations

import numpy as np

DT_MS = 20


def _steps(ms):
    return int(round(ms / DT_MS))


class TaskPair:
    name = 'base'
    task_names = ('task1', 'task2')
    n_tasks = 2
    dt_ms = DT_MS

    def __init__(self, input_noise=(1.0, 1.0), context_gain=1.0):
        self.input_noise = tuple(float(x) for x in input_noise)     # noise SD on the sensory channels, per task
        self.context_gain = float(context_gain)

    # -- to implement --------------------------------------------------------------------------------------------------
    def sample(self, n, rng, task=None, side=None, noise_scale=1.0, context_on=True, masked_loss=False):
        raise NotImplementedError

    def choice(self, outputs, task):
        raise NotImplementedError

    def offhead(self, outputs, task):
        return np.zeros(len(task))

    # -- shared --------------------------------------------------------------------------------------------------------
    def _draw(self, n, rng, task, side):
        task = rng.integers(0, 2, n) if task is None else np.broadcast_to(np.asarray(task, int), (n,)).copy()
        side = rng.integers(0, 2, n) if side is None else np.broadcast_to(np.asarray(side, int), (n,)).copy()
        return task, side

    def balanced(self, n_per_cell, rng, **kw):
        """n_per_cell trials of every (task, side) cell, in random order."""
        task = np.repeat([0, 0, 1, 1], n_per_cell); side = np.tile(np.repeat([0, 1], n_per_cell), 2)
        p = rng.permutation(len(task))
        return self.sample(len(task), rng, task=task[p], side=side[p], **kw)

    def describe(self):
        return dict(name=self.name, T=self.T, dt_ms=self.dt_ms, n_inputs=self.n_inputs, n_outputs=self.n_outputs,
                    input_names=list(self.input_names), output_names=list(self.output_names),
                    decision_window=[self.decision_window.start, self.decision_window.stop],
                    postcue_window=[self.postcue_window.start, self.postcue_window.stop],
                    response_window=[self.response_window.start, self.response_window.stop],
                    input_noise=list(self.input_noise), task_names=list(self.task_names))


class MouseLike(TaskPair):
    """Different cues, same choice. Task 0 = visual (cue on the visual channels), task 1 = auditory.

    pre-cue 200 ms | cue on for 1000 ms, until turn onset | response 300 ms (go input on from turn onset). The cue stays on
    until turn onset, as in the corridor. One L/R output: 0 before turn onset, -1 (left) / +1 (right) in the response window.
    Decision window = 600 to 300 ms before turn onset (cue still on), the analogue of the data's window at a shorter trial.
    Context input: +1 in task 0, -1 in task 1, tonic.
    """
    name = 'mouse_like'
    task_names = ('visual', 'auditory')
    input_names = ('vis_L', 'vis_R', 'aud_L', 'aud_R', 'go', 'context')
    output_names = ('choice',)
    n_inputs, n_outputs = 6, 1
    PRE, CUE, RESP = _steps(200), _steps(1000), _steps(300)
    T = PRE + CUE + RESP                                                         # 75 steps = 1.5 s
    turn_onset = PRE + CUE                                                       # 60
    cue_window = slice(PRE, turn_onset)                                          # 10:60 (cue on until turn onset)
    decision_window = slice(turn_onset - _steps(600), turn_onset - _steps(300))  # 30:45  (-600 .. -300 ms before turn onset)
    postcue_window = slice(PRE, T)                                               # 10:75
    response_window = slice(turn_onset, T)                                       # 60:75
    go_step = turn_onset
    cue_amplitude = 1.0

    def sample(self, n, rng, task=None, side=None, noise_scale=1.0, context_on=True, masked_loss=False):
        task, side = self._draw(n, rng, task, side)
        T = self.T
        u = np.zeros((n, T, self.n_inputs), np.float32)
        ch = 2 * task + side                                                     # channel of the cue: 0 vis_L .. 3 aud_R
        for i in range(n):
            u[i, self.cue_window, ch[i]] = self.cue_amplitude
        sd = np.asarray(self.input_noise)[task] * noise_scale                     # (n,)
        u[:, :, :4] += rng.standard_normal((n, T, 4)).astype(np.float32) * sd[:, None, None].astype(np.float32)
        u[:, self.go_step:, 4] = 1.0
        if context_on:
            u[:, :, 5] = self.context_gain * np.where(task == 0, 1.0, -1.0)[:, None]
        tgt = np.zeros((n, T, 1), np.float32)
        tgt[:, self.response_window, 0] = np.where(side == 1, 1.0, -1.0)[:, None]
        mask = np.ones((n, T, 1), np.float32)
        return dict(inputs=u, targets=tgt, mask=mask, task=task, side=side)

    def choice(self, outputs, task):
        return (outputs[:, self.response_window, 0].mean(1) > 0).astype(int)


class MonkeyLike(TaskPair):
    """Same direction, different movement. Task 0 = saccade, task 1 = step-ramp pursuit. Left / right only.

    fixation 300 ms | (saccade: target at +1 / -1 for a 500 ms delay) | fixation off | movement onset 100 ms later |
    response 300 ms after onset. Pursuit: nothing but fixation until fixation off; then the target steps 0.5 to one side and
    ramps at 0.05 / step in the motion direction; velocity input = direction. Step direction (v2.2): backward (opposite to
    the motion, as in Monkey Y) with probability 1 - p_forward, forward (same side as the motion, as in part of Monkey S's
    trials) with probability p_forward; p_forward = 0 reproduces the v1 / v2 task.
    Outputs (v2.2, shared_readout=True): eye_direction (shared: +-1 after onset in BOTH tasks, the common movement-direction
    command), saccade (position step, saccade task only), pursuit (velocity, pursuit task only). The unused task head is
    scored against 0 (default) or dropped from the loss (masked_loss). shared_readout=False gives the v1 / v2 two-head task.
    Choice = sign of the shared eye_direction command in the response window (task head when shared_readout=False).
    Decision window = 300 ms centred on movement onset (15 steps). Context input: +1 saccade, -1 pursuit, tonic.
    """
    name = 'monkey_like'
    task_names = ('saccade', 'pursuit')
    input_names = ('fixation', 'target_position', 'target_velocity', 'context')
    FIX, DELAY, LAT, RESP = _steps(300), _steps(500), _steps(100), _steps(300)
    T = FIX + DELAY + LAT + RESP                                                 # 60 steps = 1.2 s
    target_on = FIX                                                              # 15 (saccade target appears)
    fix_off = FIX + DELAY                                                        # 40
    onset = FIX + DELAY + LAT                                                    # 45 movement onset
    decision_window = slice(onset - 7, onset + 8)                                # 38:53 (-140 .. +140 ms; v1 used onset-2:onset+3)
    postcue_window = slice(FIX, T)                                               # 15:60
    response_window = slice(onset, T)                                            # 45:60
    step_size, ramp_per_step = 0.5, 0.05
    n_inputs = 4

    def __init__(self, input_noise=(1.0, 1.0), context_gain=1.0, p_forward=0.5, shared_readout=True):
        super().__init__(input_noise, context_gain)
        self.p_forward = float(p_forward); self.shared_readout = bool(shared_readout)
        self.output_names = ('eye_direction', 'saccade', 'pursuit') if self.shared_readout else ('saccade', 'pursuit')
        self.n_outputs = len(self.output_names)

    def describe(self):
        d = super().describe(); d.update(p_forward=self.p_forward, shared_readout=self.shared_readout); return d

    def sample(self, n, rng, task=None, side=None, noise_scale=1.0, context_on=True, masked_loss=False, step_forward=None):
        task, side = self._draw(n, rng, task, side)
        T = self.T; d = np.where(side == 1, 1.0, -1.0).astype(np.float32)
        fwd = (rng.random(n) < self.p_forward) if step_forward is None else np.broadcast_to(np.asarray(step_forward, bool), (n,)).copy()
        u = np.zeros((n, T, self.n_inputs), np.float32)
        u[:, :self.fix_off, 0] = 1.0
        sac, pur = task == 0, task == 1
        u[sac, self.target_on:, 1] = d[sac, None]
        t_after = np.arange(T - self.fix_off, dtype=np.float32)
        step = np.where(fwd, self.step_size, -self.step_size).astype(np.float32)                 # signed step relative to the motion
        ramp = step[:, None] + self.ramp_per_step * t_after[None, :]                             # (n, T - fix_off)
        u[pur, self.fix_off:, 1] = d[pur, None] * ramp[pur]
        u[pur, self.fix_off:, 2] = d[pur, None]
        sd = np.asarray(self.input_noise)[task] * noise_scale
        u[:, :, 1:3] += rng.standard_normal((n, T, 2)).astype(np.float32) * sd[:, None, None].astype(np.float32)
        if context_on:
            u[:, :, 3] = self.context_gain * np.where(task == 0, 1.0, -1.0)[:, None]
        tgt = np.zeros((n, T, self.n_outputs), np.float32); mask = np.ones((n, T, self.n_outputs), np.float32)
        o = 1 if self.shared_readout else 0                                                    # index of the saccade head
        if self.shared_readout:
            tgt[:, self.onset:, 0] = d[:, None]
        tgt[sac, self.onset:, o] = d[sac, None]
        tgt[pur, self.onset:, o + 1] = d[pur, None]
        if masked_loss:
            mask[sac, :, o + 1] = 0.0; mask[pur, :, o] = 0.0
        return dict(inputs=u, targets=tgt, mask=mask, task=task, side=side, step_forward=fwd.astype(np.int64))

    def choice(self, outputs, task):
        if self.shared_readout:
            return (outputs[:, self.response_window, 0].mean(1) > 0).astype(int)
        head = outputs[np.arange(len(task)), :, task]
        return (head[:, self.response_window].mean(1) > 0).astype(int)

    def offhead(self, outputs, task):
        o = 1 if self.shared_readout else 0
        other = outputs[np.arange(len(task)), :, o + 1 - task]
        return np.abs(other[:, self.response_window]).mean(1)


TASKS = {'mouse_like': MouseLike, 'monkey_like': MonkeyLike}


def make_task(name, **kw):
    return TASKS[name](**kw)
