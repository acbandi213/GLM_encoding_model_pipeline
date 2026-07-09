"""
train.py
========
Trainer — training loop + checkpointing for RecurrentNetwork on CrossModalTask.

The network is rolled over continuous alternating-block rollouts (hidden state
carried across trial boundaries), so it must learn to (a) integrate evidence
within a trial, (b) use the noisy context cue, and (c) recover after a block
switch. Loss = choice cross-entropy (pooled over each trial's go window)
             + lambda_l1 * ||W_rec||_1.

Behavioural readouts (evaluate):
  * overall / per-context accuracy
  * psychometric curve: P(choose R) vs signed evidence
  * switch cost: accuracy on the first N trials after a block switch vs mid-block
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, List
import time
import os

import numpy as np
import torch
import torch.nn.functional as F

from .task import CrossModalTask, CTX_VISUAL, CTX_AUDIO


@dataclass
class TrainConfig:
    lambda_l1: float = 1e-4        # L1 penalty on W_rec (the recurrence knob)
    lr: float = 3e-3
    n_iterations: int = 800
    batch_size: int = 16
    n_trials_per_rollout: int = 20
    grad_clip: float = 1.0
    log_every: int = 25
    seed: int = 0


class Trainer:
    def __init__(self, model, task: CrossModalTask,
                 config: Optional[TrainConfig] = None, device: str = 'cpu'):
        self.model = model.to(device)
        self.task = task
        self.cfg = config if config is not None else TrainConfig()
        self.device = device
        self.opt = torch.optim.Adam(
            [p for p in self.model.parameters() if p.requires_grad], lr=self.cfg.lr)
        self.rng = np.random.default_rng(self.cfg.seed)
        self.history: Dict[str, list] = {'iter': [], 'loss': [], 'ce': [],
                                         'l1': [], 'acc': []}
        # Cached per-trial frame layout (regular: every trial is T frames + iti gap)
        self._layout = None

    # ------------------------------------------------------------------
    def _trial_frame_layout(self, n_trials: int):
        """Return (trial_starts, go_idx) for the fixed rollout frame layout."""
        cfg = self.task.cfg
        T, iti, go_start = cfg.n_timesteps, cfg.iti_timesteps, cfg.go_start
        step = T + iti
        trial_starts = np.arange(n_trials) * step
        n_go = T - go_start
        # (n_trials, n_go) absolute frame indices of each trial's go window
        go_idx = trial_starts[:, None] + (go_start + np.arange(n_go))[None, :]
        return trial_starts, go_idx, n_go

    def _make_batch(self, batch_size: int, n_trials: int):
        """Generate a batch of continuous rollouts + targets + metadata."""
        seqs, targets, contexts, switches, sides, cohs = [], [], [], [], [], []
        for _ in range(batch_size):
            sess = self.task.generate_session(n_trials, rng=self.rng)
            seqs.append(sess['sequence'])
            trials = sess['trials']
            targets.append([t['choice_correct'] for t in trials])
            contexts.append([t['context'] for t in trials])
            switches.append([t['is_switch'] for t in trials])
            sides.append([t['side'] for t in trials])
            cohs.append([t['coherence'] for t in trials])
        x = torch.tensor(np.stack(seqs), dtype=torch.float32, device=self.device)
        y = torch.tensor(np.array(targets), dtype=torch.long, device=self.device)
        meta = {
            'context':  np.array(contexts),
            'is_switch': np.array(switches),
            'side':     np.array(sides),
            'coherence': np.array(cohs),
        }
        return x, y, meta

    def _pooled_logits(self, logits: torch.Tensor, go_idx: np.ndarray):
        """
        logits : (B, T_total, 2) -> pooled per-trial logits (B, n_trials, 2)
        by averaging over each trial's go-window frames.
        """
        go = torch.as_tensor(go_idx, device=logits.device)          # (n_trials, n_go)
        # gather: (B, n_trials, n_go, 2) then mean over n_go
        sel = logits[:, go.reshape(-1), :]                          # (B, n_trials*n_go, 2)
        sel = sel.reshape(logits.shape[0], go.shape[0], go.shape[1], 2)
        return sel.mean(dim=2)

    # ------------------------------------------------------------------
    def train(self, verbose: bool = True) -> Dict:
        cfg = self.cfg
        _, go_idx, _ = self._trial_frame_layout(cfg.n_trials_per_rollout)
        self.model.train()
        t0 = time.time()

        for it in range(cfg.n_iterations):
            x, y, _ = self._make_batch(cfg.batch_size, cfg.n_trials_per_rollout)
            _, logits, _ = self.model(x, noise=True)
            pooled = self._pooled_logits(logits, go_idx)             # (B, n_trials, 2)

            ce = F.cross_entropy(pooled.reshape(-1, 2), y.reshape(-1))
            l1 = self.model.l1_recurrent()
            loss = ce + cfg.lambda_l1 * l1

            self.opt.zero_grad()
            loss.backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
            self.opt.step()

            if it % cfg.log_every == 0 or it == cfg.n_iterations - 1:
                with torch.no_grad():
                    acc = (pooled.argmax(-1) == y).float().mean().item()
                self.history['iter'].append(it)
                self.history['loss'].append(loss.item())
                self.history['ce'].append(ce.item())
                self.history['l1'].append(float(l1.item()))
                self.history['acc'].append(acc)
                if verbose:
                    print(f'  [{it:4d}/{cfg.n_iterations}] loss={loss.item():.4f} '
                          f'ce={ce.item():.4f} l1={l1.item():.1f} acc={acc:.3f} '
                          f'({time.time()-t0:.1f}s)')
        if verbose:
            print(f'  training done in {time.time()-t0:.1f}s '
                  f'(final acc={self.history["acc"][-1]:.3f})')
        self.history['train_seconds'] = time.time() - t0
        return self.history

    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self, session: Optional[Dict] = None,
                 n_trials: int = 400, post_switch_window: int = 3) -> Dict:
        """
        Roll the (noise-off) network over one long session and compute behaviour.

        Returns a dict with accuracy, psychometric curve, and switch cost.
        """
        self.model.eval()
        if session is None:
            session = self.task.generate_session(n_trials, rng=self.rng)
        trials = session['trials']
        n_tr = len(trials)
        _, go_idx, _ = self._trial_frame_layout(n_tr)

        x = torch.tensor(session['sequence'][None], dtype=torch.float32,
                         device=self.device)
        _, logits, _ = self.model(x, noise=False)
        pooled = self._pooled_logits(logits, go_idx)[0]              # (n_trials, 2)
        pred = pooled.argmax(-1).cpu().numpy()                      # 0/1 choice

        correct = np.array([t['choice_correct'] for t in trials])
        context = np.array([t['context'] for t in trials])
        is_switch = np.array([t['is_switch'] for t in trials])
        side = np.array([t['side'] for t in trials])
        coh = np.array([t['coherence'] for t in trials])
        trial_in_block = np.array([t['trial_in_block'] for t in trials])
        acc_vec = (pred == correct).astype(float)

        # Psychometric: P(choose R=1) vs signed evidence (side * coherence)
        signed = side * coh
        levels = np.unique(signed)
        p_right = np.array([pred[signed == lv].mean() for lv in levels])

        # Per-context accuracy
        acc_by_ctx = {int(c): float(acc_vec[context == c].mean())
                      for c in (CTX_VISUAL, CTX_AUDIO)}

        # Switch cost: acc on first `post_switch_window` trials of a block vs rest.
        # (block 0 has no preceding switch, so exclude trial_in_block from block 0.)
        post_switch = (trial_in_block < post_switch_window) & \
                      np.array([t['block_id'] > 0 for t in trials])
        mid_block = (trial_in_block >= post_switch_window)
        acc_post = float(acc_vec[post_switch].mean()) if post_switch.any() else np.nan
        acc_mid  = float(acc_vec[mid_block].mean())  if mid_block.any() else np.nan

        return {
            'pred': pred, 'correct': correct, 'context': context,
            'acc_overall': float(acc_vec.mean()),
            'acc_by_context': acc_by_ctx,
            'psychometric': {'signed_evidence': levels, 'p_right': p_right},
            'acc_post_switch': acc_post,
            'acc_mid_block': acc_mid,
            'switch_cost': (acc_mid - acc_post) if np.isfinite(acc_post) else np.nan,
            'acc_vec': acc_vec,
            'trial_in_block': trial_in_block,
            'signed_evidence': signed,
        }

    # ------------------------------------------------------------------
    def save_checkpoint(self, path: str, extra: Optional[Dict] = None):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        ckpt = {
            'model_state': self.model.state_dict(),
            'model_config': self.model.cfg.__dict__,
            'task_config': self.task.cfg.__dict__,
            'train_config': self.cfg.__dict__,
            'history': self.history,
        }
        if extra:
            ckpt.update(extra)
        torch.save(ckpt, path)
        print(f'  ✓ checkpoint saved -> {path}')

    @staticmethod
    def load_checkpoint(path: str, map_location='cpu') -> Dict:
        return torch.load(path, map_location=map_location, weights_only=False)
