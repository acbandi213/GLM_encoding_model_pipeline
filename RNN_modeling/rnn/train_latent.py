"""
train_latent.py
===============
LatentTrainer — closed-loop trainer for the reward-inference (regime ii) task.

Closed loop: the network's own (sampled) choice on trial t determines the reward
fed back as input on trial t+1. The whole rollout carries hidden state h across
trials (gradient flows through the recurrence — that IS the inference machinery),
while the fed-back choice/reward tokens are DETACHED discrete constants.

Truncated BPTT: the graph is cut every `tbptt_trials` trials (h detached, one
optimiser step per chunk) so a long rollout stays cheap and stable while the
gradient still spans the few-trial switch-detection horizon.

Curriculum (de-risk bootstrapping):
  * cue annealing: start with the explicit context cue on (cue_gain=cue_gain0),
    linearly fade to 0 over the first `cue_anneal_frac` of training -> pure latent.
  * coherence annealing: start easy (coh_scale=coh0), fade to near-threshold
    (task's coh_scale) over `coh_anneal_frac`.

Loss = choice cross-entropy (go-window-pooled) + lambda_l1 * ||W_rec||_1.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict
import time
import os

import numpy as np
import torch
import torch.nn.functional as F

from .task_latent import LatentCrossModalTask, CTX_VISUAL, CTX_AUDIO


@dataclass
class LatentTrainConfig:
    lambda_l1: float = 0.0
    lambda_position: float = 0.0   # weight on the auxiliary position-decoding loss
                                   # (requires ModelConfig.aux_position=True). Forces the
                                   # hidden state to represent corridor position -> strong
                                   # position-locked temporal activity -> more GLM-readable.
    lr: float = 3e-3
    n_iterations: int = 1500
    batch_size: int = 32
    rollout_trials: int = 48       # trials per closed-loop rollout (must span switches)
    tbptt_trials: int = 12         # truncate BPTT every this many trials
    grad_clip: float = 1.0
    sample_choices: bool = True    # sample (explore) during training rollouts
    # curriculum
    cue_gain0: float = 1.0         # initial explicit-cue amplitude (faded to 0)
    cue_anneal_frac: float = 0.45  # fraction of training over which the cue fades
    coh0_scale: float = 0.60       # initial (easy) coherence scale (faded to task's)
    coh_anneal_frac: float = 0.45
    log_every: int = 100
    seed: int = 0


class LatentTrainer:
    def __init__(self, model, task: LatentCrossModalTask,
                 config: Optional[LatentTrainConfig] = None, device: str = 'cpu'):
        self.model = model.to(device)
        self.task = task
        self.cfg = config if config is not None else LatentTrainConfig()
        self.device = device
        self.opt = torch.optim.Adam(
            [p for p in self.model.parameters() if p.requires_grad], lr=self.cfg.lr)
        self.rng = np.random.default_rng(self.cfg.seed)
        self.history = {'iter': [], 'loss': [], 'acc': [], 'acc_ss': [], 'cue_gain': [], 'coh_scale': []}
        self._go = (task.cfg.go_start, task.cfg.n_timesteps)

    # ------------------------------------------------------------------
    def _pool_go(self, logits):
        g0, T = self._go
        return logits[:, g0:T, :].mean(dim=1)            # (B, 2)

    def _rollout(self, n_trials, cue_gain, coh_scale, noise, sample,
                 collect_hidden=False, grad=True):
        """
        One closed-loop rollout. Returns a dict. When grad=False everything is
        under no_grad and per-trial behaviour/hidden are collected.
        """
        cfg = self.cfg
        B = cfg.batch_size if grad else self._eval_B
        self.task.cfg.coh_scale = coh_scale
        self.task.reset(B)

        h = self.model.init_hidden(B, self.device).detach()
        prev_choice = np.zeros(B, dtype=np.float32)
        prev_reward = np.zeros(B, dtype=np.float32)

        chunk_ce = torch.zeros((), device=self.device)
        chunk_aux = torch.zeros((), device=self.device)
        n_chunk = 0
        aux_on = grad and cfg.lambda_position > 0 and getattr(self.model.cfg, 'aux_position', False)
        if aux_on:
            g0, T = self._go
            pos_t = np.ones(T, dtype=np.float32)
            pos_t[:g0] = np.linspace(0.0, 1.0, g0, dtype=np.float32)
            pos_target = torch.tensor(pos_t, device=self.device)      # (T,)
        total_correct, total_n = 0, 0
        beh = {'context': [], 'correct_choice': [], 'net_choice': [], 'is_switch': [],
               'trial_in_block': [], 'coherence': [], 'side': [], 'distractor_side': []}
        hid_trials = []   # list of (B, T, n_units) if collect_hidden

        for t in range(n_trials):
            x_np, correct, meta = self.task.next_trial(prev_choice, prev_reward, cue_gain)
            x = torch.tensor(x_np, device=self.device)
            hidden, logits, h = self.model(x, h0=h, noise=noise)
            pooled = self._pool_go(logits)                       # (B, 2)
            correct_t = torch.tensor(correct, device=self.device, dtype=torch.long)

            if grad:
                chunk_ce = chunk_ce + F.cross_entropy(pooled, correct_t)
                if aux_on:
                    pos_pred = self.model.position_readout(hidden)   # (B, T)
                    chunk_aux = chunk_aux + F.mse_loss(pos_pred, pos_target[None, :].expand_as(pos_pred))
                n_chunk += 1

            # choice for feedback (+ accuracy)
            with torch.no_grad():
                if sample:
                    choice = torch.distributions.Categorical(logits=pooled).sample()
                else:
                    choice = pooled.argmax(dim=1)
            choice_np = choice.cpu().numpy()
            reward_np = (choice_np == correct).astype(np.float32)
            total_correct += int(reward_np.sum()); total_n += B

            prev_choice = (2 * choice_np - 1).astype(np.float32)
            prev_reward = (2 * reward_np - 1).astype(np.float32)

            if collect_hidden:
                hid_trials.append(hidden.detach().cpu().numpy())
            if not grad:
                beh['context'].append(meta['context']); beh['correct_choice'].append(correct)
                beh['net_choice'].append(choice_np); beh['is_switch'].append(meta['is_switch'])
                beh['trial_in_block'].append(meta['trial_in_block']); beh['coherence'].append(meta['coherence'])
                beh['side'].append(meta['side']); beh['distractor_side'].append(meta['distractor_side'])

            # truncated BPTT update
            if grad and (n_chunk == cfg.tbptt_trials or t == n_trials - 1):
                l1 = self.model.l1_recurrent()
                loss = chunk_ce / n_chunk + cfg.lambda_l1 * l1
                if aux_on:
                    loss = loss + cfg.lambda_position * chunk_aux / n_chunk
                self.opt.zero_grad(); loss.backward()
                if cfg.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                self.opt.step()
                h = h.detach()
                chunk_ce = torch.zeros((), device=self.device)
                chunk_aux = torch.zeros((), device=self.device); n_chunk = 0

        out = {'acc': total_correct / max(total_n, 1)}
        if not grad:
            out['beh'] = {k: np.stack(v) for k, v in beh.items()}   # (n_trials, B)
        if collect_hidden:
            out['hidden'] = hid_trials                              # list of (B,T,N)
        return out

    # ------------------------------------------------------------------
    def train(self, verbose: bool = True) -> Dict:
        cfg = self.cfg
        self.model.train()
        t0 = time.time()
        base_coh = self.task.cfg.coh_scale
        for it in range(cfg.n_iterations):
            frac = it / max(cfg.n_iterations - 1, 1)
            cue_gain = max(0.0, cfg.cue_gain0 * (1.0 - frac / cfg.cue_anneal_frac)) \
                if cfg.cue_anneal_frac > 0 else 0.0
            coh_scale = base_coh + (cfg.coh0_scale - base_coh) * max(
                0.0, 1.0 - frac / cfg.coh_anneal_frac) if cfg.coh_anneal_frac > 0 else base_coh

            res = self._rollout(cfg.rollout_trials, cue_gain, coh_scale,
                                noise=True, sample=cfg.sample_choices, grad=True)

            if it % cfg.log_every == 0 or it == cfg.n_iterations - 1:
                self.model.eval()
                acc_ss = self._steady_state_accuracy()
                self.model.train()
                self.history['iter'].append(it); self.history['loss'].append(0.0)
                self.history['acc'].append(res['acc']); self.history['acc_ss'].append(acc_ss)
                self.history['cue_gain'].append(cue_gain); self.history['coh_scale'].append(coh_scale)
                if verbose:
                    print(f'  [{it:4d}/{cfg.n_iterations}] train_acc={res["acc"]:.3f} '
                          f'steady_acc={acc_ss:.3f} cue={cue_gain:.2f} coh={coh_scale:.2f} '
                          f'({time.time()-t0:.0f}s)')
        self.task.cfg.coh_scale = base_coh
        self.history['train_seconds'] = time.time() - t0
        if verbose:
            print(f'  latent training done in {time.time()-t0:.0f}s')
        return self.history

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _steady_state_accuracy(self, n_trials=200, B=64, drop_first=8):
        """Quick pure-latent accuracy, ignoring the first few post-switch trials."""
        self._eval_B = B
        r = self._rollout(n_trials, cue_gain=0.0, coh_scale=self.task.cfg.coh_scale,
                          noise=False, sample=False, grad=False)
        beh = r['beh']
        mask = beh['trial_in_block'] >= drop_first
        corr = (beh['net_choice'] == beh['correct_choice'])
        return float(corr[mask].mean()) if mask.any() else float(corr.mean())

    @torch.no_grad()
    def evaluate(self, n_trials=400, B=64, post_switch_window=3, seed_offset=999) -> Dict:
        """Full closed-loop behavioural evaluation in the PURE LATENT regime."""
        self.model.eval()
        self._eval_B = B
        self.task.rng = np.random.default_rng(self.cfg.seed + seed_offset)
        r = self._rollout(n_trials, cue_gain=0.0, coh_scale=self.task.cfg.coh_scale,
                          noise=False, sample=False, grad=False)
        beh = r['beh']                                   # each (n_trials, B)
        corr = (beh['net_choice'] == beh['correct_choice']).astype(float)
        ctx = beh['context']; tib = beh['trial_in_block']; blk = beh['is_switch']
        block_id_pos = tib  # trial-in-block position

        acc_overall = float(corr.mean())
        acc_by_ctx = {c: float(corr[ctx == c].mean()) for c in (CTX_VISUAL, CTX_AUDIO)}

        # recovery curve: accuracy vs trial-in-block
        maxpos = 10
        recovery = {p: float(corr[tib == p].mean()) for p in range(maxpos) if (tib == p).any()}

        # switch cost: first post_switch_window trials (of non-initial blocks) vs mid-block
        is_post = (tib < post_switch_window)
        # exclude block 0 (no preceding switch): approximate via block_id>0 -> use is_switch lineage
        post_mask = is_post
        mid_mask = (tib >= post_switch_window)
        acc_post = float(corr[post_mask].mean()) if post_mask.any() else np.nan
        acc_mid = float(corr[mid_mask].mean()) if mid_mask.any() else np.nan

        # psychometric: P(choose R) vs signed evidence (relevant modality)
        signed = (beh['side'] * beh['coherence']).ravel()
        pr = beh['net_choice'].ravel()
        levels = np.unique(signed)
        p_right = np.array([pr[signed == lv].mean() for lv in levels])

        return {
            'acc_overall': acc_overall, 'acc_by_context': acc_by_ctx,
            'recovery': recovery, 'acc_post_switch': acc_post, 'acc_mid_block': acc_mid,
            'switch_cost': (acc_mid - acc_post) if np.isfinite(acc_post) else np.nan,
            'psychometric': {'signed_evidence': levels, 'p_right': p_right},
        }

    # ------------------------------------------------------------------
    @torch.no_grad()
    def context_decodability(self, n_trials=300, B=64):
        """
        Is the ACTIVE context linearly decodable from the hidden state, and does
        decode accuracy rise across trials-in-block (evidence the recurrent state
        holds an inferred belief)? Uses go-window-mean hidden as the feature.
        """
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score
        self.model.eval(); self._eval_B = B
        self.task.rng = np.random.default_rng(self.cfg.seed + 4242)
        r = self._rollout(n_trials, cue_gain=0.0, coh_scale=self.task.cfg.coh_scale,
                          noise=False, sample=False, grad=False, collect_hidden=True)
        g0, T = self._go
        # per-trial feature = mean hidden over go window, flattened across (trial,B)
        feats = np.stack([hp[:, g0:T, :].mean(axis=1) for hp in r['hidden']])  # (n_trials,B,N)
        beh = r['beh']
        X = feats.reshape(-1, feats.shape[-1])
        y = beh['context'].ravel()
        tib = beh['trial_in_block'].ravel()
        clf = LogisticRegression(max_iter=1000, C=1.0)
        overall = float(cross_val_score(clf, X, y, cv=4).mean())
        early = tib < 3; late = tib >= 8
        def acc(mask):
            if mask.sum() < 20 or len(np.unique(y[mask])) < 2:
                return np.nan
            return float(cross_val_score(clf, X[mask], y[mask], cv=3).mean())
        return {'overall': overall, 'early_in_block': acc(early), 'late_in_block': acc(late)}

    # ------------------------------------------------------------------
    def save_checkpoint(self, path, extra=None):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        ckpt = {'model_state': self.model.state_dict(),
                'model_config': self.model.cfg.__dict__,
                'task_config': self.task.cfg.__dict__,
                'train_config': self.cfg.__dict__, 'history': self.history}
        if extra:
            ckpt.update(extra)
        torch.save(ckpt, path)
        print(f'  ✓ latent checkpoint saved -> {path}')

    @staticmethod
    def load_checkpoint(path, map_location='cpu'):
        return torch.load(path, map_location=map_location, weights_only=False)
