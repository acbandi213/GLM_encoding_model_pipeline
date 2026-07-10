"""
export_latent.py
================
LatentRNNSessionExporter — export a trained LATENT (regime ii) network's units to
a glm_data_dict, driving a CLOSED-LOOP rollout (the network's own choice sets the
reward fed back next trial). Reuses the parent's time-warp and injection tail; only
the rollout differs.

Both modalities carry a stimulus every trial (relevant side + distractor side), so
both Audio_Stim and Visual_Stim are populated and the GLM regresses the distractor
out — identical to the explicit-cue exporter, just fed by the latent closed loop.
"""

from collections import defaultdict

import numpy as np
import torch

from .export import RNNSessionExporter, ExportConfig      # noqa: F401 (ExportConfig re-exported)
from rnn.task_latent import CTX_VISUAL


def balance_trials(glm_data_dict, keys=('context', 'choice', 'outcome'),
                   rng=None, verbose=False):
    """
    Subsample a per-trial glm_data_dict to EQUAL counts per (keys) cell so the GLM
    is not biased by any condition. With keys=(context, choice, outcome) the two
    contexts end up with identical trial counts AND identical L/R-choice and
    correct/incorrect distributions — the balanced test battery the paper (and the
    CPI comparison) requires: context differences can't then be confounded by a
    choice/outcome imbalance, and neither context is over-fit.

    Returns (balanced_dict re-indexed 0..M-1, per_cell_n, n_cells).
    """
    rng = np.random.default_rng(0) if rng is None else rng
    cells = defaultdict(list)
    for k, td in glm_data_dict.items():
        cells[tuple(int(td[key]) for key in keys)].append(k)
    per_cell = min(len(v) for v in cells.values())
    keep = []
    for ks in cells.values():
        keep += list(rng.choice(ks, per_cell, replace=False))
    keep.sort()
    if verbose:
        print(f'  [balance] {len(cells)} cells x {per_cell} = {len(keep)} trials '
              f'(from {len(glm_data_dict)}); keys={keys}')
        for c in sorted(cells):
            print(f'    {c}: {len(cells[c])} -> {per_cell}')
    return {j: glm_data_dict[k] for j, k in enumerate(keep)}, per_cell, len(cells)


def _stim_codes(context, side, dist_side):
    """(Audio_Stim, Visual_Stim): relevant modality = side, irrelevant = distractor."""
    def aud(s):  return 0.0 if s < 0 else 90.0       # 0=L, 90=R
    def vis(s):  return -90.0 if s < 0 else 90.0     # -90=L, 90=R
    if context == CTX_VISUAL:
        return aud(dist_side), vis(side)             # audio is the distractor
    return aud(side), vis(dist_side)                 # visual is the distractor


class LatentRNNSessionExporter(RNNSessionExporter):
    """Closed-loop exporter for the latent task. `task` is a LatentCrossModalTask."""

    @torch.no_grad()
    def build_glm_data_dict(self, n_streams: int = 6, n_trials: int = 44,
                            rng_seed: int = 0, obs_rng=None, warmup: int = 4) -> dict:
        """
        Roll `n_streams` parallel closed-loop streams for `n_trials` each (pure
        latent, cue_gain=0), collect per-trial hidden activity + the network's own
        choices, then warp+inject. The first `warmup` trials of each stream are
        dropped (belief not yet settled after the initial reset).
        """
        cfg = self.cfg
        task = self.task
        task.rng = np.random.default_rng(rng_seed)
        task.cfg.cue_gain = 0.0                              # pure latent
        T = task.cfg.n_timesteps
        go_start = task.cfg.go_start
        B = n_streams

        torch.manual_seed(cfg.seed)
        task.reset(B)
        h = self.model.init_hidden(B, self.device)
        prev_choice = np.zeros(B, dtype=np.float32)
        prev_reward = np.zeros(B, dtype=np.float32)

        warped, per_trial = [], []
        for t in range(n_trials):
            x_np, correct, meta = task.next_trial(prev_choice, prev_reward, 0.0)
            x = torch.tensor(x_np, device=self.device)
            hidden, logits, h = self.model(x, h0=h, noise=cfg.rollout_noise)
            pooled = logits[:, go_start:, :].mean(axis=1)     # (B, 2)
            choice = pooled.argmax(dim=1).cpu().numpy()
            reward = (choice == correct).astype(np.float32)
            hid = hidden.cpu().numpy()                        # (B, T, N)

            if t >= warmup:
                for b in range(B):
                    ctx = int(meta['context'][b]); ch = int(choice[b])
                    a_stim, v_stim = _stim_codes(ctx, int(meta['side'][b]),
                                                 int(meta['distractor_side'][b]))
                    warped.append(self._warp_trial(hid[b]))   # (n_frames, N)
                    per_trial.append({
                        'choice': ch, 'outcome': int(ch == int(correct[b])),
                        'context': ctx, 'Audio_Stim': a_stim, 'Visual_Stim': v_stim})

            prev_choice = (2 * choice - 1).astype(np.float32)
            prev_reward = (2 * reward - 1).astype(np.float32)

        warped = np.stack(warped, axis=0)                     # (n_kept_trials, n_frames, N)
        print(f'  [LatentExport] {len(per_trial)} trials from {B} streams x '
              f'{n_trials} (warmup {warmup} dropped)')
        return self._finalize_glm_dict(warped, per_trial, obs_rng)
