"""
export_behav.py
===============
BehavRNNSessionExporter — roll the closed-loop behavioral task and emit a glm_data_dict,
injecting the network's ACTUAL self-generated movement into the kinematics block (the
parent exporter uses a synthetic, choice-stereotyped template — wrong here, since the whole
point is that the GLM must model the network's real, trial-variable movement).

The behavioral net produces its own trajectory, so the rollout is CLOSED-LOOP (step the
model, read the motor command, advance the task, repeat) — unlike the parent's open-loop
model(sequence) call. Per trial we collect hidden activity + the motor traces + the
self-paced position, warp both onto the pipeline's frame grid, and put:
    speed  -> movement.y_velocity     steer -> movement.x_velocity
    position(cm) -> movement.y_position   (turn_onset fixed via the events block)
plus the two nuisance movement traces under movement.nuisance_* so a movement-aware readout
can regress ALL of the network's behavior out (the A2 falsification test).
"""
import numpy as np
import torch

from .export import RNNSessionExporter, ExportConfig      # noqa: F401
from .export_latent import _stim_codes
from rnn.task_behav import N_MOTOR, M_SPEED, M_STEER, M_NUIS0, M_NUIS1, CTX_VISUAL

_Y_TURN_CM = 500.0        # map self-paced position 1.0 (turn) -> 500 cm (pipeline stem scale)


class BehavRNNSessionExporter(RNNSessionExporter):
    """`task` is a BehavCrossModalTask; `model` a PPCRecurrentNetwork with a motor head."""

    def _warp_trace(self, trace: np.ndarray) -> np.ndarray:
        """Warp a scalar per-timestep trace (T,) onto (n_frames,) via the same schedule."""
        rnn_t = self._warp_indices()
        return np.interp(rnn_t, np.arange(len(trace)), trace).astype(np.float64)

    @torch.no_grad()
    def build_glm_data_dict(self, n_streams: int = 24, n_trials: int = 48,
                            rng_seed: int = 0, obs_rng=None, warmup: int = 4) -> dict:
        cfg = self.cfg
        task = self.task
        task.rng = np.random.default_rng(rng_seed)
        B = n_streams
        T = task.cfg.n_timesteps
        torch.manual_seed(cfg.seed)
        task.reset(B)
        prev_choice = np.zeros(B, np.float32); prev_reward = np.zeros(B, np.float32)

        warped, mov, per_trial = [], [], []
        gate_cd = hasattr(self.model, 'enable_cd_gate')
        if gate_cd:
            self.model.enable_cd_gate(True)                  # two-axis model: context-gate CD units' drive
        for t in range(n_trials):
            meta = task.new_trial(prev_choice, prev_reward)
            if gate_cd:
                self.model.set_context(meta['context'])      # per-trial context for the CD gate
            h = self.model.init_hidden(B, self.device); motor_prev = None
            W_eff_T = self.model.effective_W_rec().T
            hh, mm, pp = [], [], []
            for _ in range(T):
                x = torch.tensor(task.input_at(motor_prev, 0.0), device=self.device)
                h = self.model.step(x, h, noise=cfg.rollout_noise, W_eff_T=W_eff_T)
                motor = self.model.motor_readout(h).cpu().numpy()
                motor_prev = motor
                hh.append(h.cpu().numpy()); mm.append(motor); pp.append(task._pos.copy())
            hid = np.stack(hh, axis=1)                       # (B, T, N)
            motor_tr = np.stack(mm, axis=1)                  # (B, T, n_motor)
            pos_tr = np.stack(pp, axis=1)                    # (B, T)
            choice, reward = task.choice_and_reward()

            if t >= warmup:
                for b in range(B):
                    ctx = int(meta['context'][b]); ch = int(choice[b])
                    a_stim, v_stim = _stim_codes(ctx, int(meta['side'][b]),
                                                 int(meta['distractor_side'][b]))
                    warped.append(self._warp_trial(hid[b]))          # (n_frames, N)
                    mov.append({
                        'y_position': np.clip(self._warp_trace(pos_tr[b]) * _Y_TURN_CM, 0, None),
                        'y_velocity': self._warp_trace(motor_tr[b, :, M_SPEED]),
                        'x_velocity': self._warp_trace(motor_tr[b, :, M_STEER]),
                        'nuisance_0': self._warp_trace(motor_tr[b, :, M_NUIS0]),
                        'nuisance_1': self._warp_trace(motor_tr[b, :, M_NUIS1]),
                    })
                    per_trial.append({
                        'choice': ch, 'outcome': int(ch == int(meta['correct_side'][b])),
                        'context': ctx, 'Audio_Stim': a_stim, 'Visual_Stim': v_stim})
            prev_choice = (2 * choice - 1).astype(np.float32)
            prev_reward = (2 * reward - 1).astype(np.float32)

        warped = np.stack(warped, axis=0)                    # (n_trials, n_frames, N)
        print(f'  [BehavExport] {len(per_trial)} trials from {B} streams x {n_trials} '
              f'(warmup {warmup} dropped)')
        return self._finalize_behav(warped, mov, per_trial, obs_rng)

    # ------------------------------------------------------------------
    def _finalize_behav(self, warped, mov, per_trial, obs_rng=None) -> dict:
        """Like the parent _finalize_glm_dict but injects the ACTUAL movement traces."""
        cfg = self.cfg
        n_units = warped.shape[2]
        # Optional shared 'state' fluctuation on the OBSERVED activity (two-population model): a
        # per-trial MULTIPLICATIVE gain modulation shared across the CI backbone, applied AFTER the
        # clean rollout so it gives CI shared trial-to-trial residual (coupling) without touching the
        # modeled movement/behavior and without zeroing units (unlike an additive offset).
        if hasattr(self.model, 'ci_shared_modulation'):
            gain = self.model.ci_shared_modulation(warped.shape[0], seed=cfg.seed + 555)
            if gain is not None:
                warped = warped * gain[:, None, :]             # (n_trials,n_frames,N) * (n_trials,1,N)
        raw_mean = warped.mean()
        scale = (cfg.target_deconv_mean / raw_mean) if raw_mean > 0 else 1.0
        rate = warped * scale
        if cfg.observation_noise == 'poisson':
            obs_rng = obs_rng if obs_rng is not None else np.random.default_rng(cfg.seed)
            deconv = obs_rng.poisson(rate).astype(np.float64)
        else:
            deconv = rate.astype(np.float64)

        glm = {}
        for i, (td, mv) in enumerate(zip(per_trial, mov)):
            choice = int(td['choice']); context = int(td['context']); outcome = int(td['outcome'])
            glm[i] = {
                'neural':   {'deconv': deconv[i]},
                'movement': mv,                                  # the network's ACTUAL movement
                'events': {
                    'trial_length': cfg.n_frames, 'sound_onset': cfg.sound_onset,
                    'turn_onset': cfg.n_pre_turn, 'iti_start': cfg.iti_frame,
                },
                'Audio_Stim':  td['Audio_Stim'], 'Visual_Stim': td['Visual_Stim'],
                'choice':      choice, 'outcome': outcome, 'context': context,
                'trial_type':  context * 4 + choice * 2 + outcome,
            }
        n_correct = sum(d['outcome'] for d in glm.values())
        print(f'  [BehavExport] {len(glm)} trials | {n_units} units | deconv mean={deconv.mean():.4f} '
              f'| network accuracy={n_correct/len(glm):.3f} | '
              f'V={sum(1 for d in glm.values() if d["context"]==1)} '
              f'A={sum(1 for d in glm.values() if d["context"]==2)}')
        return glm
