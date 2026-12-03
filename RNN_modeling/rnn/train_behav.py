"""
train_behav.py
==============
BehavTrainer — closed-loop trainer for the behavioral-variance-dominance task
(`task_behav.BehavCrossModalTask`). Each timestep the network is stepped, its motor
command is read and fed back (detached) to advance the self-paced trajectory, and the
motor SEQUENCE is supervised toward the trial's variable movement targets:

  loss = MSE(motor_out, movement_target)   over [speed, steer, nuisance x2] x T
       + lambda_choice * choice_hinge      (steer in the turn window -> correct side)

Supervising the movement (a) makes the network GENERATE rich, trial-variable movement
that dominates single-trial variance (the Stringer/Musall regime) and (b) makes CHOICE a
motor event (the evidence-dependent turn in the steer target). Gradients flow through the
recurrent hidden state (TBPTT); the efference/position feedback is detached, so no RL is
needed. Same cue/coherence curriculum as the enriched trainer.
"""
import time
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .task_behav import BehavCrossModalTask, N_MOTOR, M_STEER


@dataclass
class BehavTrainConfig:
    lr: float = 3e-3
    n_iterations: int = 1200
    batch_size: int = 32
    rollout_trials: int = 30
    tbptt_trials: int = 6           # detach the hidden state every N trials
    grad_clip: float = 1.0
    lambda_choice: float = 1.0      # weight on the turn-window steer (choice) term
    lambda_motor: float = 1.0       # weight on the full movement-target MSE
    cue_gain0: float = 1.0
    cue_anneal_frac: float = 0.45
    coh0_scale: float = 0.70
    coh_anneal_frac: float = 0.45
    log_every: int = 200
    seed: int = 0


class BehavTrainer:
    def __init__(self, model, task: BehavCrossModalTask,
                 config: Optional[BehavTrainConfig] = None, device='cpu'):
        self.model = model.to(device)
        self.task = task
        self.cfg = config if config is not None else BehavTrainConfig()
        self.device = device
        self.opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=self.cfg.lr)
        self.history = {'iter': [], 'loss': [], 'acc': [], 'acc_ss': []}

    def _rollout(self, n_trials, cue_gain, coh_scale, noise, grad=True, collect_hidden=False):
        cfg = self.cfg; task = self.task
        B = cfg.batch_size if grad else self._eval_B
        task.cfg.coh_scale = coh_scale
        task.reset(B)
        h = self.model.init_hidden(B, self.device).detach()
        prev_choice = np.zeros(B, np.float32); prev_reward = np.zeros(B, np.float32)
        T = task.cfg.n_timesteps

        chunk_loss = torch.zeros((), device=self.device); n_chunk = 0
        total_correct = total_n = 0
        beh = {'context': [], 'correct_choice': [], 'net_choice': [], 'is_switch': [],
               'trial_in_block': [], 'coherence': [], 'side': [], 'distractor_side': [], 'outcome': []}
        hid_trials = []
        for it in range(n_trials):
            meta = task.new_trial(prev_choice, prev_reward)
            tgt = torch.tensor(task.targets(), device=self.device)      # (B, n_motor, T)
            W_eff_T = self.model.effective_W_rec().T
            motor_prev_np = None; motors = []; hids = []
            for t in range(T):
                x = torch.tensor(task.input_at(motor_prev_np, cue_gain), device=self.device)
                h = self.model.step(x, h, noise=noise, W_eff_T=W_eff_T)
                motor = self.model.motor_readout(h)                     # (B, n_motor)
                motor_prev_np = motor.detach().cpu().numpy()
                motors.append(motor)
                if collect_hidden:
                    hids.append(h.detach().cpu().numpy())
            motor_seq = torch.stack(motors, dim=2)                      # (B, n_motor, T)
            choice_np, reward_np = task.choice_and_reward()

            if grad:
                mloss = F.mse_loss(motor_seq, tgt)
                # explicit choice term: steer in the turn window should match the side sign
                turn = slice(task.cfg.turn_step, T)
                side_sign = torch.tensor((2 * meta['correct_side'] - 1).astype(np.float32),
                                         device=self.device)           # +1 R / -1 L
                steer_turn = motor_seq[:, M_STEER, turn].mean(dim=1)
                closs = F.relu(0.5 - side_sign * steer_turn).mean()     # hinge: steer toward side
                chunk_loss = chunk_loss + cfg.lambda_motor * mloss + cfg.lambda_choice * closs
                n_chunk += 1

            total_correct += int(reward_np.sum()); total_n += B
            prev_choice = (2 * choice_np - 1).astype(np.float32)
            prev_reward = (2 * reward_np - 1).astype(np.float32)

            if collect_hidden:
                hid_trials.append(np.stack(hids, axis=1))               # (B, T, N)
            if not grad:
                for k, v in [('context', meta['context']), ('correct_choice', meta['correct_side']),
                             ('net_choice', choice_np), ('is_switch', meta['is_switch']),
                             ('trial_in_block', meta['trial_in_block']), ('coherence', meta['coherence']),
                             ('side', meta['side']), ('distractor_side', meta['distractor_side']),
                             ('outcome', reward_np.astype(int))]:
                    beh[k].append(v)

            if grad and (n_chunk == cfg.tbptt_trials or it == n_trials - 1):
                self.opt.zero_grad(); (chunk_loss / n_chunk).backward()
                if cfg.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                self.opt.step(); h = h.detach()
                chunk_loss = torch.zeros((), device=self.device); n_chunk = 0

        out = {'acc': total_correct / max(total_n, 1)}
        if not grad:
            out['beh'] = {k: np.stack(v) for k, v in beh.items()}
        if collect_hidden:
            out['hidden'] = hid_trials
        return out

    def train(self, verbose=True) -> Dict:
        cfg = self.cfg; self.model.train(); t0 = time.time()
        base_coh = self.task.cfg.coh_scale
        for it in range(cfg.n_iterations):
            frac = it / max(cfg.n_iterations - 1, 1)
            cue_gain = max(0.0, cfg.cue_gain0 * (1.0 - frac / cfg.cue_anneal_frac)) if frac < cfg.cue_anneal_frac else 0.0
            coh_scale = (cfg.coh0_scale + (base_coh - cfg.coh0_scale) * (frac / cfg.coh_anneal_frac)
                         if frac < cfg.coh_anneal_frac else base_coh)
            res = self._rollout(cfg.rollout_trials, cue_gain, coh_scale, noise=True)
            if verbose and (it % cfg.log_every == 0 or it == cfg.n_iterations - 1):
                ss = self.evaluate(n_trials=60)
                self.history['iter'].append(it); self.history['acc'].append(res['acc'])
                self.history['acc_ss'].append(ss['acc_steady'])
                print(f"  [{it:4d}/{cfg.n_iterations}] train_acc={res['acc']:.3f} "
                      f"steady_acc={ss['acc_steady']:.3f} cue={cue_gain:.2f} coh={coh_scale:.2f} ({time.time()-t0:.0f}s)")
        return {'acc': res['acc']}

    @torch.no_grad()
    def evaluate(self, n_trials=80, eval_B=64):
        self.model.eval(); self._eval_B = eval_B
        r = self._rollout(n_trials, cue_gain=0.0, coh_scale=self.task.cfg.coh_scale, noise=True, grad=False)
        self.model.train()
        beh = r['beh']; tib = beh['trial_in_block']; steady = tib >= 10
        acc = (beh['net_choice'] == beh['correct_choice'])
        return {'acc': float(acc.mean()),
                'acc_steady': float(acc[steady].mean()) if steady.any() else float(acc.mean())}

    def save_checkpoint(self, path, extra=None):
        ckpt = {'model_state': self.model.state_dict(), 'model_config': self.model.cfg.__dict__,
                'task_config': self.task.cfg.__dict__}
        if extra:
            ckpt.update(extra)
        torch.save(ckpt, path); print(f"  ✓ behav checkpoint saved -> {path}")

    @staticmethod
    def load_checkpoint(path, map_location='cpu'):
        return torch.load(path, map_location=map_location, weights_only=False)
