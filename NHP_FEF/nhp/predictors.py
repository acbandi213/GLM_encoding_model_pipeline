"""
predictors.py
=============
`NHPPredictorBuilder` — oculomotor design matrix for macaque FEF.

Emits exactly the contract the mouse `generate_predictors` returns:

    (design_matrices, predictor_names, predictor_info)

where `design_matrices` is a list of per-trial (n_bins, n_features) arrays and
`predictor_info` maps group name -> {'start', 'end', 'names'} with contiguous,
ascending, non-overlapping column ranges covering every column. That contiguity
is load-bearing: `stack_design_matrices` builds `group_indices` by walking the
dict in order, `prepare_features_for_glm` derives `feature_group_size` from it,
and `GLM_CV`'s group lasso asserts the sizes sum to X.shape[1] and that columns
are laid out group by group.

Groups (default = shared across both tasks; see `SHARED_PREDICTORS_ONLY`)
------
  target              raised cosines after target onset
  movement            raised cosines around movement onset
  reward              raised cosines after reward (narrowed window when shared)
  direction           [cos t, sin t, cos 2t, sin 2t] x (target + movement kernels)
  context             task indicator x (1, target kernels, movement kernels)
  context_direction   task indicator x direction harmonics x movement kernels
  sustained           long raised cosines over the whole trial (pursuit ramp)
  sustained_direction direction harmonics x sustained kernels
  catchup_saccade     multi-event kernels on every non-primary detected saccade
  eye_position        eye h/v, each lag-expanded
  eye_velocity        |speed|, |accel|, signed vx/vy, each lag-expanded

Shared-predictor constraint (default on)
----------------------------------------
CPI compares FDE between two tasks, so both must get the same predictors. Two
groups are therefore DROPPED by default because every column in them is defined
on one task only and identically zero on the other:

  go              only the memory-guided saccade has a distinct go cue
  task_nuisance   delay boxcar + eccentricity (saccade), speed (pursuit)

Set `shared_only=False` to restore them (the asymmetric design). See
`config.SHARED_PREDICTORS_ONLY` for the measured imbalance this removes.

No intercept column is emitted: `GLM_CV` fits a per-neuron intercept (`w0`)
itself, and a constant column would in any case be annihilated by the z-scoring
in `stack_design_matrices` and leave a zero-variance lasso group.

The coupling group is deliberately absent — deferred to v2 per the plan.
"""

from __future__ import annotations

import os
import sys

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from core.predictor_builder import create_cosine_bumps   # noqa: E402

from . import config as C   # noqa: E402


def _flag(cfg, name, override, default=False):
    """Resolve an optional config flag, letting a call-site override win."""
    return getattr(cfg, name, default) if override is None else override


def _kernel_bank(win_ms, n_bases):
    """Raised-cosine centers/widths spanning `win_ms` = (lo, hi) in ms."""
    lo, hi = win_ms
    centers = np.linspace(lo, hi, n_bases)
    spacing = centers[1] - centers[0] if n_bases > 1 else (hi - lo)
    widths = np.full(n_bases, spacing * 2.0)
    return centers, widths


class NHPPredictorBuilder:
    """
    Build oculomotor design matrices for a converted NHP session.

    Parameters mirror `config`; override per-call for sensitivity analyses.
    """

    def __init__(self, bin_ms=None,
                 n_target=None, n_move=None, n_go=None, n_reward=None,
                 target_win=None, move_win=None, go_win=None, reward_win=None,
                 harmonics=None, verbose=True,
                 include_sustained=None, n_sustained=None, sustained_win=None,
                 include_signed_velocity=None, include_signed_accel=None,
                 include_catchup=None, n_catchup=None, catchup_win=None,
                 include_eye_lags=None, n_eye_lags=None, eye_lag_win=None,
                 shared_only=None, include_go=None, include_delay=None,
                 include_target_velocity=None, include_retinal_slip=None,
                 include_drift=None, n_drift=None,
                 include_step_direction=None, include_jump=None,
                 include_stim_offset=None, n_stim_offset=None,
                 stim_offset_win=None, include_catchup_direction=None,
                 catchup_harmonics=None, include_magnitude=None):
        self.bin_ms = C.BIN_MS if bin_ms is None else float(bin_ms)
        self.n_target = C.N_TARGET_BASES if n_target is None else n_target
        self.n_move = C.N_MOVE_BASES if n_move is None else n_move
        self.n_go = C.N_GO_BASES if n_go is None else n_go
        self.n_reward = C.N_REWARD_BASES if n_reward is None else n_reward
        self.target_win = C.TARGET_WIN_MS if target_win is None else target_win
        self.move_win = C.MOVE_WIN_MS if move_win is None else move_win
        self.go_win = C.GO_WIN_MS if go_win is None else go_win
        self.reward_win = C.REWARD_WIN_MS if reward_win is None else reward_win
        self.harmonics = C.DIRECTION_HARMONICS if harmonics is None else harmonics
        self.include_sustained = (C.INCLUDE_SUSTAINED if include_sustained is None
                                  else include_sustained)
        self.n_sustained = C.N_SUSTAINED_BASES if n_sustained is None else n_sustained
        self.sustained_win = C.SUSTAINED_WIN_MS if sustained_win is None else sustained_win
        self.include_signed_velocity = (C.INCLUDE_SIGNED_VELOCITY
                                        if include_signed_velocity is None
                                        else include_signed_velocity)
        self.include_signed_accel = (getattr(C, 'INCLUDE_SIGNED_ACCEL', False)
                                     if include_signed_accel is None
                                     else include_signed_accel)
        self.include_catchup = C.INCLUDE_CATCHUP if include_catchup is None else include_catchup
        self.n_catchup = C.N_CATCHUP_BASES if n_catchup is None else n_catchup
        self.catchup_win = C.CATCHUP_WIN_MS if catchup_win is None else catchup_win
        self.shared_only = (C.SHARED_PREDICTORS_ONLY if shared_only is None
                            else shared_only)
        if self.shared_only and reward_win is None:
            self.reward_win = C.REWARD_WIN_SHARED_MS
        # symmetric task-specific groups + drift
        self.include_go = C.INCLUDE_GO if include_go is None else include_go
        self.include_delay = C.INCLUDE_DELAY if include_delay is None else include_delay
        self.include_target_velocity = (C.INCLUDE_TARGET_VELOCITY
                                        if include_target_velocity is None
                                        else include_target_velocity)
        self.include_retinal_slip = (C.INCLUDE_RETINAL_SLIP
                                     if include_retinal_slip is None
                                     else include_retinal_slip)
        self.include_drift = C.INCLUDE_DRIFT if include_drift is None else include_drift
        self.n_drift = C.N_DRIFT_BASES if n_drift is None else n_drift
        # predictor additions from the variable inventory (see VARIABLES.md)
        self.include_step_direction = _flag(C, 'INCLUDE_STEP_DIRECTION',
                                            include_step_direction)
        self.include_jump = _flag(C, 'INCLUDE_JUMP', include_jump)
        self.include_stim_offset = _flag(C, 'INCLUDE_STIM_OFFSET',
                                         include_stim_offset)
        self.n_stim_offset = (getattr(C, 'N_STIM_OFFSET_BASES', 4)
                              if n_stim_offset is None else n_stim_offset)
        self.stim_offset_win = (getattr(C, 'STIM_OFFSET_WIN_MS', (0.0, 400.0))
                                if stim_offset_win is None else stim_offset_win)
        self.include_catchup_direction = _flag(C, 'INCLUDE_CATCHUP_DIRECTION',
                                               include_catchup_direction)
        self.catchup_harmonics = (getattr(C, 'CATCHUP_HARMONICS', 1)
                                  if catchup_harmonics is None
                                  else catchup_harmonics)
        self.include_magnitude = _flag(C, 'INCLUDE_MAGNITUDE', include_magnitude)
        self.include_eye_lags = (C.INCLUDE_EYE_LAGS if include_eye_lags is None
                                 else include_eye_lags)
        self.n_eye_lags = C.N_EYE_LAG_BASES if n_eye_lags is None else n_eye_lags
        self.eye_lag_win = C.EYE_LAG_WIN_MS if eye_lag_win is None else eye_lag_win
        self.verbose = verbose

    # -- primitives ----------------------------------------------------------
    def _event_kernels(self, n_bins, event_bin, win_ms, n_bases):
        """
        (n_bins, n_bases) raised-cosine kernels anchored on `event_bin`.

        All-zero when the event is absent (NaN) — e.g. the go cue on pursuit
        trials — so the group stays well defined for every trial.
        """
        out = np.zeros((n_bins, n_bases))
        if event_bin is None or not np.isfinite(event_bin):
            return out
        centers, widths = _kernel_bank(win_ms, n_bases)
        lag_ms = (np.arange(n_bins) - float(event_bin)) * self.bin_ms
        return create_cosine_bumps(lag_ms, centers, widths)

    def _multi_event_kernels(self, n_bins, event_bins, win_ms, n_bases,
                             weights=None):
        """
        (n_bins, n_bases) kernels for an arbitrary NUMBER of events in a trial.

        `_event_kernels` evaluates the basis at the lag from ONE anchor, which is
        equivalent to convolving a single delta with the basis. With several
        events per trial that no longer holds, so here the per-event kernels are
        summed — the actual convolution of the event train with the basis:

            col_k(t) = sum_e w_e b_k(t - t_e)

        `weights` scales each event's contribution (e.g. by cos/sin of that
        saccade's direction), defaulting to 1. It must align with `event_bins`;
        a length mismatch means the two were filtered inconsistently upstream,
        which would silently attach each weight to the wrong event, so it raises.

        Returns all zeros when the trial has no events, so the group stays well
        defined for every trial.
        """
        out = np.zeros((n_bins, n_bases))
        ev = np.asarray(event_bins, float).ravel()
        if weights is None:
            w = np.ones(ev.size)
        else:
            w = np.asarray(weights, float).ravel()
            if w.size != ev.size:
                raise ValueError(
                    f'{w.size} event weights for {ev.size} events — the two '
                    f'were filtered inconsistently')
        ok = np.isfinite(ev) & np.isfinite(w)
        ev, w = ev[ok], w[ok]
        if ev.size == 0:
            return out
        centers, widths = _kernel_bank(win_ms, n_bases)
        t = np.arange(n_bins)
        for e, wi in zip(ev, w):
            out += wi * create_cosine_bumps((t - e) * self.bin_ms,
                                            centers, widths)
        return out

    @staticmethod
    def _event_weights(dirs_deg, harmonic, fn):
        """cos/sin of `harmonic` x each event's direction, for _multi_event_kernels."""
        d = np.asarray(dirs_deg, float).ravel() if dirs_deg is not None else np.empty(0)
        return fn(harmonic * np.radians(d))

    def _lagged(self, x, win_ms, n_bases):
        """
        (n_bins, n_bases) temporal basis expansion of a CONTINUOUS regressor:

            col_k(t) = sum_d x(t - d) b_k(d)

        i.e. x convolved with each raised cosine. `win_ms` may extend to negative
        lags, in which case col_k(t) depends on FUTURE values of x — that is how
        neural activity is allowed to lead eye velocity, as FEF pursuit responses
        do by ~50-100 ms.

        Edge-padded rather than zero-padded: these are kinematic signals with no
        natural zero, and zero-padding would inject a spurious step at the trial
        boundary that the basis would then fit.
        """
        x = np.asarray(x, float)
        n = x.size
        lo, hi = win_ms
        d_lo = int(np.floor(lo / self.bin_ms))
        d_hi = int(np.ceil(hi / self.bin_ms))
        lags = np.arange(d_lo, d_hi + 1)
        centers, widths = _kernel_bank(win_ms, n_bases)
        B = create_cosine_bumps(lags * self.bin_ms, centers, widths)  # (n_lags, n_bases)

        out = np.zeros((n, n_bases))
        for j, d in enumerate(lags):
            if not B[j].any():
                continue
            if d > 0:        # past: x(t-d)
                xs = np.concatenate([np.full(min(d, n), x[0]), x[:max(n - d, 0)]])
            elif d < 0:      # future: x(t+|d|)
                k = min(-d, n)
                xs = np.concatenate([x[k:], np.full(k, x[-1])])
            else:
                xs = x
            out += np.outer(xs, B[j])
        return out

    def _direction_basis(self, angle_deg):
        """[cos t, sin t, cos 2t, sin 2t, ...] for one trial's target direction."""
        th = np.radians(angle_deg)
        vals = []
        for h in range(1, self.harmonics + 1):
            vals += [np.cos(h * th), np.sin(h * th)]
        return np.asarray(vals)

    @staticmethod
    def _zsafe(x):
        """Center/scale a within-trial continuous regressor, NaN-safe."""
        x = np.asarray(x, float)
        x = np.nan_to_num(x, nan=np.nanmean(x) if np.isfinite(x).any() else 0.0)
        return x

    # -- per-trial assembly ---------------------------------------------------
    def _build_trial(self, trial):
        """Return list of (group_name, array, names) for one trial."""
        ev = trial['events']
        n = int(ev['trial_length'])
        ang = float(trial['angle'])
        ctx = int(trial['context'])
        # Sum coding: +1 saccade, -1 pursuit. Sum coding (rather than 0/1 dummy)
        # keeps the interaction columns centered across the two tasks, so the
        # context groups do not absorb the task-averaged response that the
        # target/movement groups already carry.
        ctx_code = 1.0 if ctx == C.CTX_SACCADE else -1.0

        K_targ = self._event_kernels(n, ev.get('target_on'), self.target_win, self.n_target)
        K_move = self._event_kernels(n, ev.get('move_onset'), self.move_win, self.n_move)
        K_go = self._event_kernels(n, ev.get('go_cue'), self.go_win, self.n_go)
        K_rew = self._event_kernels(n, ev.get('reward'), self.reward_win, self.n_reward)

        parts = []
        parts.append(('target', K_targ,
                      [f'target_b{i}' for i in range(self.n_target)]))
        parts.append(('movement', K_move,
                      [f'move_b{i}' for i in range(self.n_move)]))
        # `go` (FP-offset / go cue) is a saccade-side predictor: K_go is zero on
        # pursuit trials (go_cue is NaN there). It is balanced on the pursuit side
        # by target_velocity / retinal_slip below, so the budget stays symmetric.
        if self.include_go:
            parts.append(('go', K_go, [f'go_b{i}' for i in range(self.n_go)]))
        parts.append(('reward', K_rew,
                      [f'reward_b{i}' for i in range(self.n_reward)]))

        # ---- direction: harmonics x (target, movement) kernels --------------
        # The TARGET-locked harmonics describe where the stimulus appeared; the
        # MOVEMENT-locked ones describe where the eye then went. Those are the
        # same angle everywhere except backward-step pursuit trials, where the
        # Rashbass step puts the target at angle+180 before it ramps through
        # fixation — so with both step directions pooled, one set of
        # target-locked columns would have to fit stimuli on opposite sides of
        # the fovea. `step_direction` re-signs them; it costs no extra columns
        # and reduces to `angle` when only one step direction is present.
        dbasis = self._direction_basis(ang)
        stim_ang = ang
        if self.include_step_direction:
            sd = trial.get('step_direction')
            if sd is not None and np.isfinite(sd):
                stim_ang = float(sd)
        tbasis = (dbasis if stim_ang == ang else self._direction_basis(stim_ang))

        hnames = []
        for h in range(1, self.harmonics + 1):
            hnames += [f'cos{h}', f'sin{h}']
        dir_cols, dir_names = [], []
        for K, tag, nb, basis in ((K_targ, 'targ', self.n_target, tbasis),
                                  (K_move, 'move', self.n_move, dbasis)):
            for d, hn in zip(basis, hnames):
                dir_cols.append(K * d)
                dir_names += [f'dir_{hn}_{tag}_b{i}' for i in range(nb)]
        parts.append(('direction', np.column_stack(dir_cols), dir_names))

        # ---- context: task indicator, main effect + event-locked ------------
        ctx_cols = [np.full((n, 1), ctx_code), K_targ * ctx_code, K_move * ctx_code]
        ctx_names = (['ctx_main']
                     + [f'ctx_targ_b{i}' for i in range(self.n_target)]
                     + [f'ctx_move_b{i}' for i in range(self.n_move)])
        parts.append(('context', np.column_stack(ctx_cols), ctx_names))

        # ---- context x direction (movement-locked) --------------------------
        cd_cols, cd_names = [], []
        for d, hn in zip(dbasis, hnames):
            cd_cols.append(K_move * d * ctx_code)
            cd_names += [f'ctxdir_{hn}_move_b{i}' for i in range(self.n_move)]
        parts.append(('context_direction', np.column_stack(cd_cols), cd_names))

        # ---- sustained epoch (covers the pursuit ramp) -----------------------
        # Long raised cosines anchored on target onset. Without these the only
        # event-locked predictors are short onset kernels, leaving ~28% of
        # pursuit bins with no coverage at all (see config.INCLUDE_SUSTAINED).
        # Interacted with direction so tuning can persist through the ramp,
        # which is how a pursuit response actually behaves.
        if self.include_sustained:
            K_sus = self._event_kernels(n, ev.get('target_on'),
                                        self.sustained_win, self.n_sustained)
            parts.append(('sustained', K_sus,
                          [f'sustained_b{i}' for i in range(self.n_sustained)]))
            sd_cols, sd_names = [], []
            for d, hn in zip(dbasis, hnames):
                sd_cols.append(K_sus * d)
                sd_names += [f'susdir_{hn}_b{i}' for i in range(self.n_sustained)]
            parts.append(('sustained_direction',
                          np.column_stack(sd_cols), sd_names))

        # ---- catch-up saccades ----------------------------------------------
        # A nuisance kernel shared across both tasks: no direction interaction
        # and no per-task split, so it cannot absorb variance the CPI measures.
        if self.include_catchup:
            K_cu = self._multi_event_kernels(n, ev.get('catchup_saccades'),
                                             self.catchup_win, self.n_catchup)
            parts.append(('catchup_saccade', K_cu,
                          [f'catchup_b{i}' for i in range(self.n_catchup)]))

            # Direction of each catch-up saccade. The group above is
            # amplitude- and direction-blind, but there are 4.35 catch-up
            # saccades per pursuit trial (100% of trials, median 1.34 deg,
            # p90 9.49) in a direction-selective area — so the largest
            # identifiable pool of unexplained pursuit variance is which WAY
            # each of them went. Each event's kernel is weighted by cos/sin of
            # its own executed direction, so the columns stay a nuisance
            # regressor (shared across tasks, no task split) while carrying
            # the tuning the plain bank cannot.
            if self.include_catchup_direction:
                cu_cols, cu_names = [], []
                for h in range(1, self.catchup_harmonics + 1):
                    for fn, tag in ((np.cos, 'cos'), (np.sin, 'sin')):
                        w = self._event_weights(ev.get('catchup_dirs'), h, fn)
                        cu_cols.append(self._multi_event_kernels(
                            n, ev.get('catchup_saccades'), self.catchup_win,
                            self.n_catchup, weights=w))
                        cu_names += [f'catchdir_{tag}{h}_b{i}'
                                     for i in range(self.n_catchup)]
                parts.append(('catchup_direction',
                              np.column_stack(cu_cols), cu_names))

        # ---- eye kinematics --------------------------------------------------
        # Split position from velocity so the group lasso can keep one and drop
        # the other; as a single group it was all-or-nothing.
        mv = trial['movement']
        pos = [('eye_h', mv['eye_h']), ('eye_v', mv['eye_v'])]
        vel = [('eye_speed', mv['eye_speed']), ('eye_acc', mv['eye_acc'])]
        if self.include_signed_velocity and 'eye_vx' in mv:
            # eye_speed/eye_acc are unsigned magnitudes; vx/vy carry the
            # direction of eye motion, the defining smooth-pursuit variable.
            vel += [('eye_vx', mv['eye_vx']), ('eye_vy', mv['eye_vy'])]
        if self.include_signed_accel and 'eye_ax' in mv:
            # signed acceleration — pursuit-initiation transient with direction.
            vel += [('eye_ax', mv['eye_ax']), ('eye_ay', mv['eye_ay'])]

        # eye kinematics (shared) + the pursuit-side sensory drive. Grouped into
        # position, eye velocity, and — the pursuit-specific additions —
        # target velocity and retinal slip, each zero on saccade trials.
        eye_groups = [('eye_position', pos), ('eye_velocity', vel)]
        if self.include_target_velocity and 'target_vx' in mv:
            eye_groups.append(('target_velocity',
                               [('target_vx', mv['target_vx']),
                                ('target_vy', mv['target_vy'])]))
        if self.include_retinal_slip and 'slip_x' in mv:
            # slip = target_vel - eye_vel, the canonical FEF pursuit drive.
            eye_groups.append(('retinal_slip',
                               [('slip_x', mv['slip_x']), ('slip_y', mv['slip_y'])]))

        for gname, sigs in eye_groups:
            cols, names = [], []
            for nm, sig in sigs:
                s = self._zsafe(sig)
                if self.include_eye_lags:
                    cols.append(self._lagged(s, self.eye_lag_win, self.n_eye_lags))
                    names += [f'{nm}_lag{i}' for i in range(self.n_eye_lags)]
                else:
                    cols.append(s[:, None])
                    names.append(nm)
            parts.append((gname, np.column_stack(cols), names))

        # ---- stimulus offset -------------------------------------------------
        # Each task's visual stimulus ENDS inside the analysis window and
        # neither end was modelled. On saccade that is TARG_OFF, the memory-
        # guided flash ending ~117 ms after onset — close enough to the `target`
        # kernels that they partly absorb it. On pursuit it is
        # PURSUIT_TARG_OFF, the ramp ending ~1017 ms after onset and followed
        # 17 ms later by a NEW fixation target, with nothing but the slow
        # `sustained` basis covering it. One shared group anchored on each
        # task's own offset event: symmetric budget, as with target/movement.
        if self.include_stim_offset:
            K_off = self._event_kernels(n, ev.get('stim_offset'),
                                        self.stim_offset_win, self.n_stim_offset)
            parts.append(('stim_offset', K_off,
                          [f'stimoff_b{i}' for i in range(self.n_stim_offset)]))

        # ---- jump: step direction x target-onset kernels ---------------------
        # Pursuit-side condition regressor (zero on saccade, where `jump` is
        # NaN), balancing the saccade side's `go`/`delay`. `step_direction`
        # above re-signs WHERE the onset response is tuned; this lets its size
        # and time course differ between forward and backward steps, which the
        # kinematics say they should: a forward step draws a catch-up saccade on
        # 100% of trials at median 125 ms, a backward step on 48% at 234 ms.
        if self.include_jump:
            j = trial.get('jump', np.nan)
            j_code = float(j) if j is not None and np.isfinite(j) else 0.0
            parts.append(('jump', K_targ * j_code,
                          [f'jump_targ_b{i}' for i in range(self.n_target)]))

        # ---- stimulus magnitude ---------------------------------------------
        # `magnitude_code` is each task's own magnitude z-scored WITHIN task:
        # target eccentricity (10/20 deg) on saccade, target speed (10/20 deg/s)
        # on pursuit. This is the half of "target location" the design never
        # read — only direction entered — and FEF is amplitude-tuned as well as
        # direction-tuned. Within-task standardisation is what stops the column
        # from being a task contrast; it is applied in the converter, where the
        # per-task distributions are known.
        if self.include_magnitude:
            mag = trial.get('magnitude_code', 0.0)
            mag = float(mag) if mag is not None and np.isfinite(mag) else 0.0
            parts.append(('magnitude',
                          np.column_stack([K_targ * mag, K_move * mag]),
                          [f'mag_targ_b{i}' for i in range(self.n_target)]
                          + [f'mag_move_b{i}' for i in range(self.n_move)]))

        # ---- delay: saccade memory period (target onset -> go cue) ----------
        # The saccade-side counterpart to the pursuit `sustained` group: it
        # models sustained delay-period activity. Zero on pursuit (no delay).
        if self.include_delay:
            delay = np.zeros((n, 1))
            t_on, g_on = ev.get('target_on'), ev.get('go_cue')
            if ctx == C.CTX_SACCADE and np.isfinite(t_on) and np.isfinite(g_on):
                a, b = int(np.ceil(t_on)), int(np.floor(g_on))
                if b > a:
                    delay[max(a, 0):min(b, n), 0] = 1.0
            parts.append(('delay', delay, ['delay_boxcar']))

        # ---- drift: slow baseline over session time (shared) ----------------
        # Orthogonal cosine trend basis cos(k*pi*t_norm), k = 1..n_drift, constant
        # within a trial. NOT partition-of-unity raised cosines: those sum to a
        # constant and, with no intercept column, make the design rank-deficient.
        # These half-cosines carry no DC term, so the group is full rank.
        if self.include_drift and 'time_norm' in trial:
            tn = float(trial['time_norm'])
            vals = [np.cos((k + 1) * np.pi * tn) for k in range(self.n_drift)]
            drift = np.tile(np.asarray(vals), (n, 1))
            parts.append(('drift', drift,
                          [f'drift_b{i}' for i in range(self.n_drift)]))

        return parts

    # -- post-processing ------------------------------------------------------
    # The saccade-only `delay` boxcar is nonzero only on saccade frames, so
    # uncentered it correlates with the task indicator (r = 0.606 with ctx_main
    # on kendra_scrappy_0136a). Centering it within its own support makes it
    # orthogonal to ctx_main, so it cannot steal the task variance CPI reads off.
    _NUISANCE_SUPPORT = {
        'delay_boxcar': C.CTX_SACCADE,
    }
    _NUISANCE_GROUP = 'delay'

    def _center_nuisance_within_task(self, design_matrices, predictor_info, ctx_frames):
        """
        Center the task-specific nuisance column(s) using only the frames of
        their own task, in place.

        Centering within the support makes the column orthogonal to that task's
        indicator: their inner product is the sum of a centered variable over
        exactly its support, which is zero. This mirrors the treatment
        `add_coupling_predictor` applies to context-masked coupling columns.
        """
        info = predictor_info.get(self._NUISANCE_GROUP)
        if info is None:
            return
        big = np.vstack(design_matrices)
        for off, name in enumerate(info['names']):
            task = self._NUISANCE_SUPPORT.get(name)
            if task is None:
                continue
            col = info['start'] + off
            m = ctx_frames == task
            if not m.any():
                continue
            mu = big[m, col].mean()
            if mu == 0.0:
                continue
            row = 0
            for d in design_matrices:
                n = d.shape[0]
                sub = m[row:row + n]
                d[sub, col] -= mu
                row += n

    # -- public API -----------------------------------------------------------
    def build(self, glm_data_dict):
        """
        Build design matrices for every trial.

        Returns
        -------
        design_matrices : list of (n_bins, n_features) ndarray
        predictor_names : list of str
        predictor_info  : dict  group -> {'start', 'end', 'names'}
        """
        keys = (sorted(glm_data_dict.keys()) if isinstance(glm_data_dict, dict)
                else range(len(glm_data_dict)))

        design_matrices = []
        template = None
        contexts = []
        for i, k in enumerate(keys):
            trial = glm_data_dict[k]
            parts = self._build_trial(trial)
            if i == 0:
                template = parts
            design_matrices.append(np.column_stack([p[1] for p in parts]))
            contexts.append(np.full(design_matrices[-1].shape[0], trial['context']))

        predictor_names, predictor_info = [], {}
        cur = 0
        for group, arr, names in template:
            w = arr.shape[1]
            if len(names) != w:
                raise ValueError(
                    f'group {group}: {w} columns but {len(names)} names')
            predictor_info[group] = {'start': cur, 'end': cur + w, 'names': names}
            predictor_names.extend(names)
            cur += w

        self._center_nuisance_within_task(design_matrices, predictor_info,
                                          np.concatenate(contexts))

        # Contract checks — a violation here silently corrupts the group lasso.
        assert cur == design_matrices[0].shape[1], (
            f'predictor_info covers {cur} columns but design matrix has '
            f'{design_matrices[0].shape[1]}')
        widths = [design_matrices[0].shape[1]] + [d.shape[1] for d in design_matrices]
        assert len(set(widths)) == 1, 'design matrices differ in width across trials'

        if self.verbose:
            print(f'Trials: {len(design_matrices)} | Predictors: {cur}')
            print('Predictor groups:')
            for g, info in predictor_info.items():
                print(f'  {g:20s}: {info["end"] - info["start"]:3d}  '
                      f'(cols {info["start"]}-{info["end"] - 1})')
        return design_matrices, predictor_names, predictor_info
