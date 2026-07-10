"""
train_enriched.py
=================
EnrichedTrainer — closed-loop trainer for the two-segment EnrichedCrossModalTask.
Each trial: run APPROACH -> read the choice at the turn -> run POST-TURN (choice-
conditioned) -> feed (choice, reward) back. Loss = choice cross-entropy at the turn
+ aux position decoding over the whole trial (approach corridor -> chosen arm), so
the hidden state carries GLM-readable position/velocity/choice/outcome structure.
Same cue-annealing + coherence curriculum as the latent trainer.
"""
import time
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .task_enriched import EnrichedCrossModalTask


@dataclass
class EnrichedTrainConfig:
    lambda_l1: float = 0.0
    lambda_position: float = 1.0
    # Metabolic activity penalty on hidden units (mean |h| over the trial). A small
    # value discourages a tonic context/belief DC offset held across BOTH contexts
    # (which costs activity everywhere) in favour of transient, context-gated place
    # responses — pushing extreme-|CPI| units to go genuinely silent in their
    # non-preferred context (place-gated, not belief-gated), which is what removes
    # the residual coupling bump at |CPI|≈1. Default 0.0 = no penalty (unchanged).
    lambda_act: float = 0.0
    lr: float = 3e-3
    n_iterations: int = 1200
    batch_size: int = 32
    rollout_trials: int = 44
    tbptt_trials: int = 12
    grad_clip: float = 1.0
    decision_win: int = 5           # approach steps pooled to read the turn choice
    sample_choices: bool = True
    cue_gain0: float = 1.0
    cue_anneal_frac: float = 0.45
    coh0_scale: float = 0.70
    coh_anneal_frac: float = 0.45
    log_every: int = 200
    seed: int = 0


class EnrichedTrainer:
    def __init__(self, model, task: EnrichedCrossModalTask,
                 config: Optional[EnrichedTrainConfig] = None, device='cpu'):
        self.model = model.to(device)
        self.task = task
        self.cfg = config if config is not None else EnrichedTrainConfig()
        self.device = device
        self.opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=self.cfg.lr)
        self.rng = np.random.default_rng(self.cfg.seed)
        self.history = {'iter': [], 'loss': [], 'acc': [], 'acc_ss': []}
        c = task.cfg
        # position target: approach 0->0.65 (turn), post-turn 0.65->1.0 (reward zone)
        self._pos_appr = torch.tensor(np.linspace(0.0, 0.65, c.n_approach, dtype=np.float32))
        self._pos_post = torch.tensor(np.linspace(0.65, 1.0, c.n_post, dtype=np.float32))

    def _rollout(self, n_trials, cue_gain, coh_scale, noise, sample, grad=True, collect_hidden=False):
        cfg = self.cfg; task = self.task
        B = cfg.batch_size if grad else self._eval_B
        task.cfg.coh_scale = coh_scale
        task.reset(B)
        h = self.model.init_hidden(B, self.device).detach()
        prev_choice = np.zeros(B, dtype=np.float32); prev_reward = np.zeros(B, dtype=np.float32)
        aux_on = grad and cfg.lambda_position > 0 and getattr(self.model.cfg, 'aux_position', False)
        pos_tgt = torch.cat([self._pos_appr, self._pos_post]).to(self.device)  # (T,)

        chunk_ce = torch.zeros((), device=self.device); chunk_aux = torch.zeros((), device=self.device)
        chunk_act = torch.zeros((), device=self.device); n_chunk = 0
        total_correct = total_n = 0
        beh = {'context': [], 'correct_choice': [], 'net_choice': [], 'is_switch': [],
               'trial_in_block': [], 'coherence': [], 'side': [], 'distractor_side': [], 'outcome': []}
        hid_trials = []
        for t in range(n_trials):
            x_ap, correct, meta = task.approach(prev_choice, prev_reward, cue_gain)
            hid_ap, log_ap, h = self.model(torch.tensor(x_ap, device=self.device), h0=h, noise=noise)
            pooled = log_ap[:, -cfg.decision_win:, :].mean(dim=1)   # (B,2) choice at the turn
            correct_t = torch.tensor(correct, device=self.device, dtype=torch.long)
            with torch.no_grad():
                choice = (torch.distributions.Categorical(logits=pooled).sample()
                          if sample else pooled.argmax(dim=1))
            choice_np = choice.cpu().numpy()
            x_pt, reward = task.postturn(choice_np, correct, cue_gain)
            hid_pt, log_pt, h = self.model(torch.tensor(x_pt, device=self.device), h0=h, noise=noise)

            if grad:
                chunk_ce = chunk_ce + F.cross_entropy(pooled, correct_t)
                hid = torch.cat([hid_ap, hid_pt], dim=1)            # (B,T,N)
                if aux_on:
                    pos_pred = self.model.position_readout(hid)     # (B,T)
                    chunk_aux = chunk_aux + F.mse_loss(pos_pred, pos_tgt[None, :].expand_as(pos_pred))
                if cfg.lambda_act > 0:
                    chunk_act = chunk_act + hid.abs().mean()
                n_chunk += 1

            reward_np = reward
            total_correct += int(reward_np.sum()); total_n += B
            prev_choice = (2 * choice_np - 1).astype(np.float32)
            prev_reward = (2 * reward_np - 1).astype(np.float32)

            if collect_hidden:
                hid_trials.append(torch.cat([hid_ap, hid_pt], dim=1).detach().cpu().numpy())
            if not grad:
                for k, v in [('context', meta['context']), ('correct_choice', correct),
                             ('net_choice', choice_np), ('is_switch', meta['is_switch']),
                             ('trial_in_block', meta['trial_in_block']), ('coherence', meta['coherence']),
                             ('side', meta['side']), ('distractor_side', meta['distractor_side']),
                             ('outcome', reward_np.astype(int))]:
                    beh[k].append(v)

            if grad and (n_chunk == cfg.tbptt_trials or t == n_trials - 1):
                loss = chunk_ce / n_chunk + cfg.lambda_l1 * self.model.l1_recurrent()
                if aux_on:
                    loss = loss + cfg.lambda_position * chunk_aux / n_chunk
                if cfg.lambda_act > 0:
                    loss = loss + cfg.lambda_act * chunk_act / n_chunk
                self.opt.zero_grad(); loss.backward()
                if cfg.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                self.opt.step(); h = h.detach()
                chunk_ce = torch.zeros((), device=self.device); chunk_aux = torch.zeros((), device=self.device)
                chunk_act = torch.zeros((), device=self.device); n_chunk = 0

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
            res = self._rollout(cfg.rollout_trials, cue_gain, coh_scale, noise=True, sample=cfg.sample_choices)
            if verbose and (it % cfg.log_every == 0 or it == cfg.n_iterations - 1):
                ss = self.evaluate(n_trials=60)
                self.history['iter'].append(it); self.history['loss'].append(0.0)
                self.history['acc'].append(res['acc']); self.history['acc_ss'].append(ss['acc_steady'])
                print(f"  [{it:4d}/{cfg.n_iterations}] train_acc={res['acc']:.3f} "
                      f"steady_acc={ss['acc_steady']:.3f} cue={cue_gain:.2f} coh={coh_scale:.2f} ({time.time()-t0:.0f}s)")
        return {'acc': res['acc']}

    @torch.no_grad()
    def evaluate(self, n_trials=80, eval_B=64):
        self.model.eval(); self._eval_B = eval_B
        r = self._rollout(n_trials, cue_gain=0.0, coh_scale=self.task.cfg.coh_scale,
                          noise=True, sample=False, grad=False)
        self.model.train()
        beh = r['beh']; tib = beh['trial_in_block']
        steady = tib >= 10
        acc = (beh['net_choice'] == beh['correct_choice'])
        return {'acc': float(acc.mean()),
                'acc_steady': float(acc[steady].mean()) if steady.any() else float(acc.mean())}

    def save_checkpoint(self, path, extra=None):
        ckpt = {'model_state': self.model.state_dict(),
                'model_config': self.model.cfg.__dict__,
                'task_config': self.task.cfg.__dict__}
        if extra:
            ckpt.update(extra)
        torch.save(ckpt, path)
        print(f"  ✓ enriched checkpoint saved -> {path}")

    @staticmethod
    def load_checkpoint(path, map_location='cpu'):
        return torch.load(path, map_location=map_location, weights_only=False)
