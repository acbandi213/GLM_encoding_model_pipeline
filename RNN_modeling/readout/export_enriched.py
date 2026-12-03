"""
export_enriched.py
==================
EnrichedRNNSessionExporter — roll the two-segment EnrichedCrossModalTask closed-loop
and emit a glm_data_dict. The network's hidden activity now carries within-trial
position / velocity / choice x position / outcome structure (because it navigated
the corridor, committed at the turn, ran the chosen arm, and saw the outcome), so
the base GLM regresses that behavior out and the coupling term is left to reflect
recurrent structure. Reuses the parent warp + finalize (Poisson obs, schema, and
the choice-conditioned synthetic kinematics that match the enriched corridor).
"""
import numpy as np
import torch

from .export import RNNSessionExporter, ExportConfig      # noqa: F401
from .export_latent import _stim_codes


class EnrichedRNNSessionExporter(RNNSessionExporter):
    """`task` is an EnrichedCrossModalTask; `model` an RNN with matching n_inputs."""

    @torch.no_grad()
    def build_glm_data_dict(self, n_streams: int = 8, n_trials: int = 44,
                            rng_seed: int = 0, obs_rng=None, warmup: int = 4,
                            decision_win: int = 5, force_random_choice: bool = False) -> dict:
        """force_random_choice: impose random balanced L/R choices instead of the
        network's argmax. Needed for a frozen/untrained baseline net, whose choices are
        degenerate (always one side) so the readout's per-context L/R balance fails. The
        untrained baseline only probes the h->|CPI| input geometry, not the net's
        decisions, so imposed choices keep the |CPI| readout identical and comparable."""
        cfg = self.cfg
        task = self.task
        task.rng = np.random.default_rng(rng_seed)
        task.cfg.cue_gain = 0.0
        B = n_streams
        choice_rng = np.random.default_rng(rng_seed + 777)

        torch.manual_seed(cfg.seed)
        task.reset(B)
        h = self.model.init_hidden(B, self.device)
        prev_choice = np.zeros(B, dtype=np.float32)
        prev_reward = np.zeros(B, dtype=np.float32)

        warped, per_trial = [], []
        for t in range(n_trials):
            x_ap, correct, meta = task.approach(prev_choice, prev_reward, 0.0)
            hid_ap, log_ap, h = self.model(torch.tensor(x_ap, device=self.device),
                                           h0=h, noise=cfg.rollout_noise)
            pooled = log_ap[:, -decision_win:, :].mean(axis=1)
            if force_random_choice:
                choice = choice_rng.integers(0, 2, size=B)
            else:
                choice = pooled.argmax(dim=1).cpu().numpy()
            x_pt, reward = task.postturn(choice, correct, 0.0)
            hid_pt, log_pt, h = self.model(torch.tensor(x_pt, device=self.device),
                                           h0=h, noise=cfg.rollout_noise)
            hid = torch.cat([hid_ap, hid_pt], dim=1).cpu().numpy()   # (B, T, N)

            if t >= warmup:
                for b in range(B):
                    ctx = int(meta['context'][b]); ch = int(choice[b])
                    a_stim, v_stim = _stim_codes(ctx, int(meta['side'][b]),
                                                 int(meta['distractor_side'][b]))
                    warped.append(self._warp_trial(hid[b]))
                    per_trial.append({
                        'choice': ch, 'outcome': int(ch == int(correct[b])),
                        'context': ctx, 'Audio_Stim': a_stim, 'Visual_Stim': v_stim})

            prev_choice = (2 * choice - 1).astype(np.float32)
            prev_reward = (2 * reward - 1).astype(np.float32)

        warped = np.stack(warped, axis=0)
        print(f'  [EnrichedExport] {len(per_trial)} trials from {B} streams x '
              f'{n_trials} (warmup {warmup} dropped)')
        return self._finalize_glm_dict(warped, per_trial, obs_rng)
