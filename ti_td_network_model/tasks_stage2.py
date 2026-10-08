"""Stage 2 task pairs: the Stage 1 inputs and outputs with a conflict / rule structure, so Stage 1 networks load unchanged.

MouseConflict   both cues present on every trial (visual side and auditory side drawn independently); the context channel is the
                rule: +1 = respond to the visual cue, -1 = to the auditory cue. 8 trial cells = rule x visual side x auditory side;
                congruent (sides agree) and incongruent trials. Stage 1's unimodal task is the special case with the irrelevant cue off.
MonkeyConflict  target position (+-1) and motion direction (+-1) both present from target onset in both tasks and may disagree;
                the saccade head follows position, the pursuit head follows motion, the shared eye-direction head follows the one the
                task makes relevant (saccade -> position, pursuit -> motion). 8 cells = task x position x motion.

Both: `train_cells` (list of cell ids) restricts sampling to those cells (held-out test: cells not in the list); `cell(task, a, b)` =
4 task + 2 a + b with a = relevant-cue side in Stage 1 terms (visual side / position) and b = the other (auditory side / motion).
sample() returns, besides the Stage 1 fields, `cell`, `congruent`, and `side` = the correct response side under the rule.
"""
from __future__ import annotations

import numpy as np

from .tasks import MouseLike, MonkeyLike

ALL_CELLS = list(range(8))


def cell_id(task, a, b):
    return 4 * np.asarray(task, int) + 2 * np.asarray(a, int) + np.asarray(b, int)


def _draw_cells(rng, n, task, train_cells):
    """Cells for n trials: uniform over the allowed cells of the requested task (or of both tasks)."""
    allowed = np.array(sorted(train_cells), int)
    if task is None:
        c = rng.choice(allowed, n)
    else:
        task = np.broadcast_to(np.asarray(task, int), (n,))
        c = np.empty(n, int)
        for t in (0, 1):
            pool = allowed[allowed // 4 == t]
            m = task == t
            c[m] = rng.choice(pool, int(m.sum()))
    return c


class MouseConflict(MouseLike):
    name = 'mouse_conflict'
    task_names = ('rule: visual', 'rule: auditory')
    input_names = ('vis_L', 'vis_R', 'aud_L', 'aud_R', 'go', 'rule')

    def __init__(self, input_noise=(4.0, 4.0), context_gain=1.0, train_cells=None):
        super().__init__(input_noise, context_gain)
        self.train_cells = list(ALL_CELLS if train_cells is None else train_cells)

    def describe(self):
        d = super().describe(); d.update(train_cells=self.train_cells, stage=2); return d

    def sample(self, n, rng, task=None, side=None, noise_scale=1.0, context_on=True, masked_loss=False, cells=None):
        c = _draw_cells(rng, n, task, self.train_cells) if cells is None else np.broadcast_to(np.asarray(cells, int), (n,)).copy()
        task, vis, aud = c // 4, (c // 2) % 2, c % 2                       # rule, visual side, auditory side
        side = np.where(task == 0, vis, aud)                                 # correct response under the rule
        T = self.T
        u = np.zeros((n, T, self.n_inputs), np.float32)
        for i in range(n):
            u[i, self.cue_window, vis[i]] = self.cue_amplitude                # visual channels 0 / 1
            u[i, self.cue_window, 2 + aud[i]] = self.cue_amplitude            # auditory channels 2 / 3
        sd = np.asarray(self.input_noise)[task] * noise_scale
        u[:, :, :4] += rng.standard_normal((n, T, 4)).astype(np.float32) * sd[:, None, None].astype(np.float32)
        u[:, self.go_step:, 4] = 1.0
        if context_on:
            u[:, :, 5] = self.context_gain * np.where(task == 0, 1.0, -1.0)[:, None]
        tgt = np.zeros((n, T, 1), np.float32)
        tgt[:, self.response_window, 0] = np.where(side == 1, 1.0, -1.0)[:, None]
        mask = np.ones((n, T, 1), np.float32)
        return dict(inputs=u, targets=tgt, mask=mask, task=task, side=side, cell=c, congruent=(vis == aud).astype(np.int64))

    def balanced(self, n_per_cell, rng, **kw):
        cells = np.repeat(self.train_cells, n_per_cell); p = rng.permutation(len(cells))
        return self.sample(len(cells), rng, cells=cells[p], **kw)


class MonkeyConflict(MonkeyLike):
    name = 'monkey_conflict'

    def __init__(self, input_noise=(5.0, 4.0), context_gain=1.0, p_forward=0.5, shared_readout=True, train_cells=None):
        super().__init__(input_noise, context_gain, p_forward, shared_readout)
        self.train_cells = list(ALL_CELLS if train_cells is None else train_cells)

    def describe(self):
        d = super().describe(); d.update(train_cells=self.train_cells, stage=2); return d

    def sample(self, n, rng, task=None, side=None, noise_scale=1.0, context_on=True, masked_loss=False, step_forward=None, cells=None):
        c = _draw_cells(rng, n, task, self.train_cells) if cells is None else np.broadcast_to(np.asarray(cells, int), (n,)).copy()
        task, pos, mot = c // 4, (c // 2) % 2, c % 2                        # task, target position side, motion direction
        side = np.where(task == 0, pos, mot)                                 # relevant direction: saccade -> position, pursuit -> motion
        T = self.T
        dp = np.where(pos == 1, 1.0, -1.0).astype(np.float32); dm = np.where(mot == 1, 1.0, -1.0).astype(np.float32)
        u = np.zeros((n, T, self.n_inputs), np.float32)
        u[:, :self.fix_off, 0] = 1.0
        u[:, self.target_on:, 1] = dp[:, None]                               # static target position, both tasks
        u[:, self.target_on:, 2] = dm[:, None]                               # motion direction, both tasks
        sd = np.asarray(self.input_noise)[task] * noise_scale
        u[:, :, 1:3] += rng.standard_normal((n, T, 2)).astype(np.float32) * sd[:, None, None].astype(np.float32)
        if context_on:
            u[:, :, 3] = self.context_gain * np.where(task == 0, 1.0, -1.0)[:, None]
        tgt = np.zeros((n, T, self.n_outputs), np.float32); mask = np.ones((n, T, self.n_outputs), np.float32)
        o = 1 if self.shared_readout else 0
        d = np.where(side == 1, 1.0, -1.0).astype(np.float32)
        sac, pur = task == 0, task == 1
        if self.shared_readout:
            tgt[:, self.onset:, 0] = d[:, None]
        tgt[sac, self.onset:, o] = dp[sac, None]
        tgt[pur, self.onset:, o + 1] = dm[pur, None]
        if masked_loss:
            mask[sac, :, o + 1] = 0.0; mask[pur, :, o] = 0.0
        return dict(inputs=u, targets=tgt, mask=mask, task=task, side=side, cell=c, congruent=(pos == mot).astype(np.int64),
                    step_forward=np.zeros(n, np.int64))

    def balanced(self, n_per_cell, rng, **kw):
        cells = np.repeat(self.train_cells, n_per_cell); p = rng.permutation(len(cells))
        return self.sample(len(cells), rng, cells=cells[p], **kw)


STAGE2_TASKS = {'mouse_conflict': MouseConflict, 'monkey_conflict': MonkeyConflict}
STAGE1_OF = {'mouse_conflict': 'mouse_like', 'monkey_conflict': 'monkey_like'}
# held-out design: one incongruent cell per task / rule, chosen so every input value and rule appears in training
HELD_OUT = {'mouse_conflict': [cell_id(0, 1, 0), cell_id(1, 0, 1)],     # rule visual: vis R / aud L;  rule auditory: vis L / aud R
            'monkey_conflict': [cell_id(0, 1, 0), cell_id(1, 0, 1)]}    # saccade: pos R / motion L;  pursuit: pos L / motion R


def make_stage2_task(name, held_out=False, **kw):
    cells = [c for c in ALL_CELLS if c not in HELD_OUT[name]] if held_out else ALL_CELLS
    if name.endswith('taskanti'):
        return STAGE2_TASKS[name](**kw)                                   # fixed 4-cell design, no held-out cells
    return STAGE2_TASKS[name](train_cells=cells, **kw)


# ═══ pro / anti remapping (Stage 2, main task) ═════════════════════════════════════════════════════════════════════
# One extra input channel, rule_pa: +1 pro (respond toward the relevant cue, as in Stage 1), -1 anti (respond away from it).
# Trial structure, cue, noise, windows as in Stage 1. 8 cells = task (modality / movement) x cue side x rule (0 pro, 1 anti):
# cell = 4 task + 2 cue_side + anti. `side` = correct response side (cue side, flipped on anti trials).
# Held-out design (compositional): anti trials of task 1 (auditory / pursuit) are never trained; the anti operation learned on task 0
# must transfer to task 1.

class MouseProAnti(MouseLike):
    name = 'mouse_proanti'
    input_names = ('vis_L', 'vis_R', 'aud_L', 'aud_R', 'go', 'context', 'rule_pa')
    n_inputs = 7

    def __init__(self, input_noise=(4.0, 4.0), context_gain=1.0, train_cells=None):
        super().__init__(input_noise, context_gain)
        self.train_cells = list(ALL_CELLS if train_cells is None else train_cells)

    def describe(self):
        d = super().describe(); d.update(train_cells=self.train_cells, stage=2, rule='pro_anti'); return d

    def sample(self, n, rng, task=None, side=None, noise_scale=1.0, context_on=True, masked_loss=False, cells=None):
        c = _draw_cells(rng, n, task, self.train_cells) if cells is None else np.broadcast_to(np.asarray(cells, int), (n,)).copy()
        task, cue, anti = c // 4, (c // 2) % 2, c % 2
        side = np.where(anti == 1, 1 - cue, cue)
        T = self.T
        u = np.zeros((n, T, self.n_inputs), np.float32)
        ch = 2 * task + cue
        for i in range(n):
            u[i, self.cue_window, ch[i]] = self.cue_amplitude
        sd = np.asarray(self.input_noise)[task] * noise_scale
        u[:, :, :4] += rng.standard_normal((n, T, 4)).astype(np.float32) * sd[:, None, None].astype(np.float32)
        u[:, self.go_step:, 4] = 1.0
        if context_on:
            u[:, :, 5] = self.context_gain * np.where(task == 0, 1.0, -1.0)[:, None]
        u[:, :, 6] = np.where(anti == 1, -1.0, 1.0)[:, None]
        tgt = np.zeros((n, T, 1), np.float32)
        tgt[:, self.response_window, 0] = np.where(side == 1, 1.0, -1.0)[:, None]
        mask = np.ones((n, T, 1), np.float32)
        return dict(inputs=u, targets=tgt, mask=mask, task=task, side=side, cell=c, cue=cue, anti=anti)

    def balanced(self, n_per_cell, rng, **kw):
        cells = np.repeat(self.train_cells, n_per_cell); p = rng.permutation(len(cells))
        return self.sample(len(cells), rng, cells=cells[p], **kw)


class MonkeyProAnti(MonkeyLike):
    name = 'monkey_proanti'
    input_names = ('fixation', 'target_position', 'target_velocity', 'context', 'rule_pa')
    n_inputs = 5

    def __init__(self, input_noise=(5.0, 4.0), context_gain=1.0, p_forward=0.5, shared_readout=True, train_cells=None):
        super().__init__(input_noise, context_gain, p_forward, shared_readout)
        self.train_cells = list(ALL_CELLS if train_cells is None else train_cells)

    def describe(self):
        d = super().describe(); d.update(train_cells=self.train_cells, stage=2, rule='pro_anti'); return d

    def sample(self, n, rng, task=None, side=None, noise_scale=1.0, context_on=True, masked_loss=False, step_forward=None, cells=None):
        c = _draw_cells(rng, n, task, self.train_cells) if cells is None else np.broadcast_to(np.asarray(cells, int), (n,)).copy()
        task, cue, anti = c // 4, (c // 2) % 2, c % 2                        # cue = target / motion direction
        side = np.where(anti == 1, 1 - cue, cue)
        base = MonkeyLike.sample(self, n, rng, task=task, side=cue, noise_scale=noise_scale, context_on=context_on, masked_loss=masked_loss, step_forward=step_forward)
        u = base['inputs']                                                   # (n, T, 5): the base fills columns 0-3, column 4 is the rule
        u[:, :, 4] = np.where(anti == 1, -1.0, 1.0)[:, None]
        flip = np.where(anti == 1, -1.0, 1.0).astype(np.float32)[:, None, None]
        tgt = base['targets'] * flip                                         # every head's movement command reverses on anti trials
        return dict(inputs=u, targets=tgt, mask=base['mask'], task=task, side=side, cell=c, cue=cue, anti=anti, step_forward=base['step_forward'])

    def balanced(self, n_per_cell, rng, **kw):
        cells = np.repeat(self.train_cells, n_per_cell); p = rng.permutation(len(cells))
        return self.sample(len(cells), rng, cells=cells[p], **kw)


STAGE2_TASKS.update({'mouse_proanti': MouseProAnti, 'monkey_proanti': MonkeyProAnti})
STAGE1_OF.update({'mouse_proanti': 'mouse_like', 'monkey_proanti': 'monkey_like'})
HELD_OUT.update({'mouse_proanti': [cell_id(1, 0, 1), cell_id(1, 1, 1)],       # anti x auditory (both cue sides)
                 'monkey_proanti': [cell_id(1, 0, 1), cell_id(1, 1, 1)]})     # anti x pursuit


# ═══ conjunctive mapping bound to the task (Stage 2b companion): pro in task 0, anti in task 1, NO rule input ════════
# Cells 0, 2 (task 0, pro) and 5, 7 (task 1, anti) only; the rule column stays 0, so the response is XOR(task, cue side) and the network
# must read the conjunction from its own task x cue representation. Same inputs as Stage 1 plus the (silent) rule column.
TASKANTI_CELLS = [cell_id(0, 0, 0), cell_id(0, 1, 0), cell_id(1, 0, 1), cell_id(1, 1, 1)]


class MouseTaskAnti(MouseProAnti):
    name = 'mouse_taskanti'

    def __init__(self, input_noise=(4.0, 4.0), context_gain=1.0, train_cells=None):
        super().__init__(input_noise, context_gain, train_cells=TASKANTI_CELLS)

    def sample(self, *a, **kw):
        d = super().sample(*a, **kw); d['inputs'][:, :, 6] = 0.0; return d


class MonkeyTaskAnti(MonkeyProAnti):
    name = 'monkey_taskanti'

    def __init__(self, input_noise=(5.0, 4.0), context_gain=1.0, p_forward=0.5, shared_readout=True, train_cells=None):
        super().__init__(input_noise, context_gain, p_forward, shared_readout, train_cells=TASKANTI_CELLS)

    def sample(self, *a, **kw):
        d = super().sample(*a, **kw); d['inputs'][:, :, 4] = 0.0; return d


STAGE2_TASKS.update({'mouse_taskanti': MouseTaskAnti, 'monkey_taskanti': MonkeyTaskAnti})
STAGE1_OF.update({'mouse_taskanti': 'mouse_like', 'monkey_taskanti': 'monkey_like'})
HELD_OUT.update({'mouse_taskanti': [], 'monkey_taskanti': []})
