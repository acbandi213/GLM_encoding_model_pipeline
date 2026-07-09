"""
export.py
=========
RNNSessionExporter — roll a trained RecurrentNetwork over the balanced test
battery and emit ONE glm_data_dict in the exact schema the GLM pipeline expects
(testing/synthetic_session.py), with RNN hidden-unit activity injected into
`neural.deconv`. Movement / events kinematics are reused verbatim from the
synthetic-session template; only the neural block is replaced (the pattern in
testing/simulated_neurons.py).

Time-warp: each RNN trial has an evidence window [0, go_start) and a
decision/go window [go_start, T). We map:
    RNN t in [0, go_start)  ->  frames [0, TURN_ONSET)      (approach)
    RNN t in [go_start, T)  ->  frames [TURN_ONSET, N_FRAMES)  (turn/decision)
so the network's decision aligns with the pipeline's turn_onset (frame 125),
which is where the turn/choice/outcome predictors are anchored.

Activity scaling: raw ReLU activity is globally rescaled so its mean equals
`target_deconv_mean` (deconv-like magnitude). The pipeline then applies its own
Y_SCALE (x10) + Gaussian smoothing (sigma=5) on load, identically to real data.
"""

import gzip
import os
import pickle
from dataclasses import dataclass
from typing import Optional, Dict

import numpy as np
import torch

# Reuse the synthetic-session kinematics template (schema source of truth)
import sys
_GLM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _GLM_ROOT not in sys.path:
    sys.path.insert(0, _GLM_ROOT)
from testing.synthetic_session import (          # noqa: E402
    _make_kinematics, _N_PRE_TURN, _N_POST_TURN, _N_FRAMES, _ITI_FRAME, _SOUND_ONSET,
)

from rnn.train import Trainer                    # noqa: E402


@dataclass
class ExportConfig:
    n_frames: int = _N_FRAMES          # 200
    n_pre_turn: int = _N_PRE_TURN      # 125 (turn onset frame)
    iti_frame: int = _ITI_FRAME        # 140
    sound_onset: int = _SOUND_ONSET    # 0
    target_deconv_mean: float = 0.08   # global mean firing RATE of injected deconv
    rollout_noise: bool = True         # inject recurrent noise xi_t during the rollout.
                                        # ESSENTIAL for a meaningful coupling readout:
                                        # in the recurrent net xi_t propagates through
                                        # W_rec -> SHARED trial-to-trial fluctuations
                                        # (noise correlations) that the coupling PCs
                                        # detect; in the feedforward net (W_rec=0) each
                                        # unit's noise stays independent -> no coupling.
                                        # With noise off, activity is a deterministic
                                        # function of inputs and nothing is recurrence-
                                        # specific for coupling to capture.
    observation_noise: str = 'poisson' # 'poisson' -> sample counts ~ Poisson(rate),
                                        #   mimicking sparse noisy deconv (SimulatedNeurons
                                        #   precedent). 'none' -> inject the smooth rate.
    drop_dead_units: bool = False      # keep all units by default (dead ones filter out later)
    seed: int = 0                      # RNG seed for rollout + Poisson sampling


class RNNSessionExporter:
    def __init__(self, model, task, config: Optional[ExportConfig] = None,
                 device: str = 'cpu'):
        self.model = model.to(device).eval()
        self.task = task
        self.cfg = config if config is not None else ExportConfig()
        self.device = device

    # ------------------------------------------------------------------
    def _warp_indices(self):
        """RNN-time sample points for each of the n_frames output frames."""
        cfg = self.cfg
        T = self.task.cfg.n_timesteps
        go_start = self.task.cfg.go_start
        n_pre = cfg.n_pre_turn
        n_frames = cfg.n_frames

        rnn_t = np.empty(n_frames, dtype=float)
        # approach frames [0, n_pre) <- rnn [0, go_start)
        appr = np.arange(n_pre)
        rnn_t[:n_pre] = appr / max(n_pre - 1, 1) * (go_start - 1) if n_pre > 1 else 0.0
        # decision frames [n_pre, n_frames) <- rnn [go_start, T-1]
        dec = np.arange(n_pre, n_frames)
        span = max(n_frames - 1 - n_pre, 1)
        rnn_t[n_pre:] = go_start + (dec - n_pre) / span * (T - 1 - go_start)
        return rnn_t

    def _warp_trial(self, hidden_trial: np.ndarray) -> np.ndarray:
        """
        Time-warp one trial's (T, n_units) hidden activity onto (n_frames, n_units)
        via per-unit linear interpolation along the two-segment schedule.
        """
        T, N = hidden_trial.shape
        rnn_t = self._warp_indices()
        src = np.arange(T)
        out = np.empty((self.cfg.n_frames, N), dtype=np.float32)
        for u in range(N):
            out[:, u] = np.interp(rnn_t, src, hidden_trial[:, u])
        return out

    # ------------------------------------------------------------------
    @torch.no_grad()
    def build_glm_data_dict(self, session: Optional[Dict] = None,
                            n_reps: int = 20, rng=None,
                            obs_rng=None) -> Dict:
        """
        Roll the network over the test battery and build the per-trial glm_data_dict.

        Returns the glm_data_dict ({trial_idx: trial_dict}) plus, as attributes on
        the returned object, diagnostics are printed. `context` is 1=visual/2=audio.
        """
        cfg = self.cfg
        if session is None:
            session = self.task.make_test_battery(n_reps=n_reps, rng=rng)
        trials = session['trials']
        slices = session['trial_slices']
        T = self.task.cfg.n_timesteps
        go_start = self.task.cfg.go_start

        # Roll network over the whole battery, carrying hidden state. Recurrent
        # noise ON (rollout_noise) so recurrence produces shared fluctuations.
        torch.manual_seed(cfg.seed)                        # reproducible rollout noise
        x = torch.tensor(session['sequence'][None], dtype=torch.float32, device=self.device)
        hidden, logits, _ = self.model(x, noise=cfg.rollout_noise)
        hidden = hidden[0].cpu().numpy()          # (T_total, n_units)
        logits = logits[0].cpu().numpy()          # (T_total, 2)
        n_units = hidden.shape[1]

        # Per-trial network choice from pooled go-window logits
        warped = []
        choices = []
        for (s, e), td in zip(slices, trials):
            trial_hidden = hidden[s:e]                     # (T, n_units)
            go_logits = logits[s + go_start:e].mean(axis=0)  # (2,)
            choices.append(int(go_logits.argmax()))
            warped.append(self._warp_trial(trial_hidden))  # (n_frames, n_units)

        warped = np.stack(warped, axis=0)                 # (n_trials, n_frames, n_units)
        per_trial = [
            {'choice': choices[i], 'outcome': int(choices[i] == td['choice_correct']),
             'context': td['context'], 'Audio_Stim': td['Audio_Stim'],
             'Visual_Stim': td['Visual_Stim']}
            for i, td in enumerate(trials)]
        return self._finalize_glm_dict(warped, per_trial, obs_rng)

    # ------------------------------------------------------------------
    def _finalize_glm_dict(self, warped: np.ndarray, per_trial, obs_rng=None) -> Dict:
        """
        Shared tail for both exporters: rescale warped activity to a deconv-like
        mean, apply the observation model, and assemble the per-trial glm_data_dict
        in the pipeline schema. `warped` is (n_trials, n_frames, n_units); each
        per_trial dict has choice/outcome/context/Audio_Stim/Visual_Stim.
        """
        cfg = self.cfg
        n_units = warped.shape[2]

        raw_mean = warped.mean()
        scale = (cfg.target_deconv_mean / raw_mean) if raw_mean > 0 else 1.0
        rate = warped * scale

        if cfg.observation_noise == 'poisson':
            obs_rng = obs_rng if obs_rng is not None else np.random.default_rng(cfg.seed)
            deconv = obs_rng.poisson(rate).astype(np.float64)
        else:
            deconv = rate.astype(np.float64)

        unit_keep = np.ones(n_units, dtype=bool)
        if cfg.drop_dead_units:
            unit_keep = deconv.reshape(-1, n_units).sum(axis=0) > 0
        deconv = deconv[:, :, unit_keep]
        n_kept = int(unit_keep.sum())

        glm_data_dict = {}
        for i, td in enumerate(per_trial):
            choice = int(td['choice']); context = int(td['context'])
            outcome = int(td['outcome'])
            glm_data_dict[i] = {
                'neural':   {'deconv': deconv[i]},
                'movement': _make_kinematics(choice, cfg.n_frames, cfg.n_pre_turn),
                'events': {
                    'trial_length': cfg.n_frames, 'sound_onset': cfg.sound_onset,
                    'turn_onset': cfg.n_pre_turn, 'iti_start': cfg.iti_frame,
                },
                'Audio_Stim':  td['Audio_Stim'],
                'Visual_Stim': td['Visual_Stim'],
                'choice':      choice, 'outcome': outcome, 'context': context,
                'trial_type':  context * 4 + choice * 2 + outcome,
            }

        n_correct = sum(d['outcome'] for d in glm_data_dict.values())
        print(f'  [Export] {len(glm_data_dict)} trials | {n_kept}/{n_units} units kept | '
              f'obs={cfg.observation_noise} | deconv mean={deconv.mean():.4f} '
              f'(rate target {cfg.target_deconv_mean}) max={deconv.max():.2f} '
              f'frac_zero={(deconv == 0).mean():.3f}')
        print(f'           network accuracy: {n_correct/len(glm_data_dict):.3f} | '
              f'V={sum(1 for d in glm_data_dict.values() if d["context"]==1)} '
              f'A={sum(1 for d in glm_data_dict.values() if d["context"]==2)}')
        return glm_data_dict

    # ------------------------------------------------------------------
    def export(self, base_data_path: str, mouse_ID: str, date: str,
               session: Optional[Dict] = None, n_reps: int = 20, rng=None) -> str:
        """
        Build and save the glm_data_dict as {base}/{mouse_ID}/{date}/glm_data_dict.pkl.gz
        (the path core.session_pipeline.extract_data reads from).
        """
        glm_data_dict = self.build_glm_data_dict(session=session, n_reps=n_reps, rng=rng)
        save_dir = os.path.join(base_data_path, mouse_ID, date)
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, 'glm_data_dict.pkl.gz')
        with gzip.open(save_path, 'wb') as f:
            pickle.dump(glm_data_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f'  ✓ exported glm_data_dict -> {save_path}')
        return save_path
