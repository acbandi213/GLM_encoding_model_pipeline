"""
wp4_predictor_validation.py
===========================
One figure per predictor family, each validating the predictor against the
BEHAVIOR on one example saccade trial and one example pursuit trial: the
behavioral variable on top, the predictor columns it generates below, sharing
a time axis. The check is visual and direct — does the predictor light up
exactly where the measured behavior says it should?

Outputs figures/wp4/validate_*.png/.svg (S session 0136a lFEF by default).

    cd FEF_v2 && python scripts/wp4_predictor_validation.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                      # noqa: E402

os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')

_V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _V2 not in sys.path:
    sys.path.insert(0, _V2)

from fef import config as C                              # noqa: E402
from fef.design.predictors import FEFPredictorBuilder    # noqa: E402
from fef.io import NHPSessionConverter                   # noqa: E402

SAC_COL, PUR_COL = '#EC008C', '#27AAE1'      # paper convention
EVENT_COLS = {'target_on': '#2a9d5c', 'move_onset': '#d1495b',
              'go_cue': '#e8a020', 'reward': '#3d6bb3',
              'stim_offset': '#7b5ea7'}
OUT = os.path.join(_V2, 'figures', 'wp4')


def _events_ms(tr, bin_ms):
    t0 = tr['events']['target_on']
    return {k: (v - t0) * bin_ms
            for k, v in tr['events'].items()
            if k not in ('trial_length', 'catchup_saccades', 'catchup_dirs',
                         'catchup_amps')
            and v is not None and np.isscalar(v) and np.isfinite(v)}


def _tvec(tr, bin_ms):
    n = int(tr['events']['trial_length'])
    return (np.arange(n) - tr['events']['target_on']) * bin_ms


def _mark_events(ax, tr, bin_ms, which=None):
    for k, t in _events_ms(tr, bin_ms).items():
        if which is not None and k not in which:
            continue
        ax.axvline(t, color=EVENT_COLS.get(k, '0.6'), lw=1.1, alpha=0.9)
    t0 = tr['events']['target_on']
    for e in np.atleast_1d(tr['events'].get('catchup_saccades', [])):
        if np.isfinite(e):
            ax.axvline((e - t0) * bin_ms, color='0.55', lw=0.6, ls=':',
                       alpha=0.8)


def _cols(X, pinfo, group):
    m = pinfo[group]
    return X[:, m['start']:m['end']], m['names']


def _pair_fig(title, note, n_rows=2, height=2.1):
    fig, axes = plt.subplots(n_rows, 2, figsize=(9.6, height * n_rows),
                             sharex='col', squeeze=False)
    fig.suptitle(title, fontsize=11, y=1.0)
    fig.text(0.5, -0.06, note, ha='center', fontsize=8.2, style='italic',
             wrap=True)
    return fig, axes


def _save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'), dpi=150,
                    bbox_inches='tight')
    plt.close(fig)
    print(f'  wrote figures/wp4/{name}.png')


def _behavior_row(ax, tr, bin_ms, label=True, events=None):
    t = _tvec(tr, bin_ms)
    ax.plot(t, tr['movement']['eye_speed'], color='0.25', lw=1.2,
            label='|eye speed|')
    _mark_events(ax, tr, bin_ms, which=events)
    if label:
        ax.set_ylabel('deg/s', fontsize=8)
    ax.tick_params(labelsize=7)


def fig_event_kernels(trs, X, pinfo, bin_ms, group, events, note, fname):
    """Event-locked kernels: behavior + events on top, kernel columns below."""
    fig, axes = _pair_fig(
        f'`{group}` — raised-cosine kernels locked to '
        + '/'.join(events), note)
    for c, tr in enumerate(trs):
        tag = 'SACCADE' if tr['context'] == C.CTX_SACCADE else 'PURSUIT'
        col = SAC_COL if tr['context'] == C.CTX_SACCADE else PUR_COL
        t = _tvec(tr, bin_ms)
        _behavior_row(axes[0][c], tr, bin_ms, label=(c == 0), events=events)
        axes[0][c].set_title(f'{tag} trial, {tr["angle"]:.0f}°', fontsize=9,
                             color=col)
        Xg, names = _cols(X[tr['_key']], pinfo, group)
        for j in range(Xg.shape[1]):
            axes[1][c].plot(t, Xg[:, j], lw=1.1)
        _mark_events(axes[1][c], tr, bin_ms, which=events)
        axes[1][c].tick_params(labelsize=7)
        axes[1][c].set_xlabel('time from target onset (ms)', fontsize=8)
        if c == 0:
            axes[1][c].set_ylabel(f'{group}\ncolumns', fontsize=8)
    _save(fig, fname)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', default='0136a')
    ap.add_argument('--monkey', default='S')
    ap.add_argument('--probe', type=int, default=0)
    a = ap.parse_args()

    name = a.session if a.monkey == 'Y' else f'kendra_scrappy_{a.session}'
    path = os.path.join(C.SESSIONS_DIR, f'{name}_g0-{C.EXPORT_HASH}.mat')
    cv = NHPSessionConverter(path, verbose=False)
    glm = cv.build(a.probe, skip_spikes=True)
    bin_ms = cv.bin_ms
    builder = FEFPredictorBuilder(verbose=False)
    dms, names, pinfo = builder.build(glm, monkey=a.monkey)
    keys = sorted(glm)
    X = {k: dms[i] for i, k in enumerate(keys)}
    for k in keys:
        glm[k]['_key'] = k

    # example trials: one 45° saccade, one 45° pursuit with catch-ups
    def pick(ctx, want_catchups=False):
        cands = [glm[k] for k in keys if glm[k]['context'] == ctx
                 and glm[k]['angle'] == 45.0]
        if want_catchups:
            cands = ([t for t in cands
                      if np.atleast_1d(t['events']['catchup_saccades']).size >= 3]
                     or cands)
        return cands[len(cands) // 2]

    tr_sac = pick(C.CTX_SACCADE)
    tr_pur = pick(C.CTX_PURSUIT, want_catchups=True)
    trs = [tr_sac, tr_pur]
    print(f'{a.session} probe {a.probe}: saccade trial {tr_sac["_key"]}, '
          f'pursuit trial {tr_pur["_key"]}')

    # ---- 1. simple event kernels -------------------------------------------
    fig_event_kernels(
        trs, X, pinfo, bin_ms, 'target', ['target_on'],
        'Kernels start at target onset in BOTH tasks and are zero before it — '
        'the visual transient. Identical placement in the two tasks = shared '
        'predictor.', 'validate_01_target')
    fig_event_kernels(
        trs, X, pinfo, bin_ms, 'movement', ['move_onset'],
        'Kernels are anchored on the MEASURED movement onset (red line, from '
        'the eye trace): late after the go cue on saccade trials, ~100-150 ms '
        'after target onset on pursuit trials. The predictor follows the '
        'behavior, not the clock.', 'validate_02_movement')
    fig_event_kernels(
        trs, X, pinfo, bin_ms, 'go', ['go_cue'],
        'Go-cue kernels exist ONLY on saccade trials (right panel is exactly '
        'zero): in step-ramp pursuit the fixation offset coincides with '
        'target onset, so a pursuit go kernel would duplicate `target`.',
        'validate_03_go')
    fig_event_kernels(
        trs, X, pinfo, bin_ms, 'reward', ['reward'],
        'Reward kernels at reward delivery — late in both tasks. For Monkey Y '
        'the window is shortened to (0, 80) ms because reward falls ~90 ms '
        'before the trial ends (see WP4_design.md Result 2).',
        'validate_04_reward')
    fig_event_kernels(
        trs, X, pinfo, bin_ms, 'stim_offset', ['stim_offset'],
        'Each task\'s own stimulus ending: the memory flash off (~117 ms, '
        'saccade) vs the ramp end (~1017 ms, pursuit). Same columns, '
        'different anchor per task — a shared predictor for a task-specific '
        'event time.', 'validate_05_stim_offset')

    # ---- 2. delay boxcar ----------------------------------------------------
    fig, axes = _pair_fig(
        '`delay` — memory-period boxcar (saccade only), centered within task',
        'High from target onset to go cue on saccade trials, then centered '
        'over saccade frames so its mean is zero — the centering is what '
        'keeps it from doubling as a task indicator (raw r with task 0.606 '
        '-> 0.000).')
    for c, tr in enumerate(trs):
        t = _tvec(tr, bin_ms)
        _behavior_row(axes[0][c], tr, bin_ms, label=(c == 0),
                      events=['target_on', 'go_cue'])
        axes[0][c].set_title('SACCADE' if c == 0 else 'PURSUIT', fontsize=9,
                             color=SAC_COL if c == 0 else PUR_COL)
        Xg, _ = _cols(X[tr['_key']], pinfo, 'delay')
        axes[1][c].step(t, Xg[:, 0], where='mid', color='0.2', lw=1.3)
        axes[1][c].axhline(0, color='0.8', lw=0.7)
        _mark_events(axes[1][c], tr, bin_ms, which=['target_on', 'go_cue'])
        axes[1][c].set_xlabel('time from target onset (ms)', fontsize=8)
        axes[1][c].tick_params(labelsize=7)
        if c == 0:
            axes[1][c].set_ylabel('delay boxcar', fontsize=8)
    _save(fig, 'validate_06_delay')

    # ---- 3. jump ------------------------------------------------------------
    # find one forward- and one backward-step pursuit trial
    fwd = next(glm[k] for k in keys if glm[k]['context'] == C.CTX_PURSUIT
               and np.isfinite(glm[k]['jump']) and glm[k]['jump'] > 0)
    bwd = next(glm[k] for k in keys if glm[k]['context'] == C.CTX_PURSUIT
               and np.isfinite(glm[k]['jump']) and glm[k]['jump'] < 0)
    fig, axes = _pair_fig(
        '`jump` — step direction × target kernels (pursuit only)',
        'The Rashbass step: on a FORWARD trial (left) the target appears in '
        'the ramp direction; on a BACKWARD trial (right) it appears opposite '
        'and ramps through fixation. The kernels carry the step sign (+1/-1) '
        '— compare the flipped sign between columns. Dropped for Monkey Y '
        '(all steps backward, no contrast).')
    for c, tr in enumerate((fwd, bwd)):
        t = _tvec(tr, bin_ms)
        th = _tvec(tr, bin_ms)
        axes[0][c].plot(th, tr['movement']['eye_h'], color='#1f4e79', lw=1.2,
                        label='eye h')
        axes[0][c].plot(th, tr['movement']['eye_v'], color='#c77b30', lw=1.2,
                        label='eye v')
        _mark_events(axes[0][c], tr, bin_ms, which=['target_on'])
        axes[0][c].set_title(
            f'PURSUIT {"FORWARD" if c == 0 else "BACKWARD"} step, '
            f'{tr["angle"]:.0f}°', fontsize=9, color=PUR_COL)
        axes[0][c].tick_params(labelsize=7)
        if c == 0:
            axes[0][c].set_ylabel('deg', fontsize=8)
            axes[0][c].legend(fontsize=7, frameon=False)
        Xg, _ = _cols(X[tr['_key']], pinfo, 'jump')
        for j in range(Xg.shape[1]):
            axes[1][c].plot(t, Xg[:, j], lw=1.1)
        _mark_events(axes[1][c], tr, bin_ms, which=['target_on'])
        axes[1][c].set_xlabel('time from target onset (ms)', fontsize=8)
        axes[1][c].tick_params(labelsize=7)
        if c == 0:
            axes[1][c].set_ylabel('jump\ncolumns', fontsize=8)
    _save(fig, 'validate_07_jump')

    # ---- 4. catch-up saccades ----------------------------------------------
    fig, axes = _pair_fig(
        '`catchup_saccade` — multi-event kernels at every non-primary saccade',
        'Grey dotted lines are DETECTED saccades (excluding the primary '
        'movement). Each adds one copy of the kernel bank; overlapping events '
        'sum. Pursuit trials carry ~4.4 catch-up saccades on average — the '
        'largest previously-unmodelled event class.')
    for c, tr in enumerate(trs):
        t = _tvec(tr, bin_ms)
        _behavior_row(axes[0][c], tr, bin_ms, label=(c == 0),
                      events=['move_onset'])
        axes[0][c].set_title('SACCADE' if c == 0 else 'PURSUIT', fontsize=9,
                             color=SAC_COL if c == 0 else PUR_COL)
        Xg, _ = _cols(X[tr['_key']], pinfo, 'catchup_saccade')
        for j in range(Xg.shape[1]):
            axes[1][c].plot(t, Xg[:, j], lw=1.1)
        _mark_events(axes[1][c], tr, bin_ms, which=[])
        axes[1][c].set_xlabel('time from target onset (ms)', fontsize=8)
        axes[1][c].tick_params(labelsize=7)
        if c == 0:
            axes[1][c].set_ylabel('catchup\ncolumns', fontsize=8)
    _save(fig, 'validate_08_catchup')

    # ---- 5. direction: shared vs diff --------------------------------------
    # For one movement-locked cos1 column, show its amplitude across the 8
    # directions (tuning wiring) and the diff sign flip between tasks.
    col_sh = pinfo['direction_shared']['names'].index('dir_cos1_move_b2')
    col_df = pinfo['direction_diff']['names'].index('dirdiff_cos1_move_b2')
    amp_sh = {1: {}, 2: {}}
    amp_df = {1: {}, 2: {}}
    for k in keys:
        tr = glm[k]
        Xk = X[k]
        s = pinfo['direction_shared']['start'] + col_sh
        d = pinfo['direction_diff']['start'] + col_df
        peak = np.argmax(np.abs(Xk[:, s]))
        amp_sh[tr['context']].setdefault(tr['angle'], []).append(Xk[peak, s])
        amp_df[tr['context']].setdefault(tr['angle'], []).append(Xk[peak, d])

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    fig.suptitle('`direction_shared` vs `direction_diff` — the tuning wiring '
                 'and the task sign flip (column dir_cos1_move_b2)',
                 fontsize=11)
    th = np.linspace(0, 360, 181)
    for ax, amp, ttl in ((axes[0], amp_sh, 'direction_shared: cos(θ), SAME '
                          'sign in both tasks'),
                         (axes[1], amp_df, 'direction_diff: cos(θ) × task '
                          '(+sac/−pur) — sign FLIPS')):
        for ctx, colr, lab in ((1, SAC_COL, 'saccade'), (2, PUR_COL, 'pursuit')):
            angs = sorted(amp[ctx])
            m = [np.mean(amp[ctx][a]) for a in angs]
            ax.plot(angs, m, 'o', color=colr, ms=5, label=lab)
        sgn = 1.0
        ax.plot(th, np.cos(np.radians(th)) * np.max(np.abs(
            [v for d in amp.values() for vs in d.values() for v in vs])),
            color='0.6', lw=1.0, ls='--', label='cos θ (scaled)')
        if ax is axes[1]:
            ax.plot(th, -np.cos(np.radians(th)) * np.max(np.abs(
                [v for d in amp.values() for vs in d.values() for v in vs])),
                color='0.8', lw=1.0, ls=':', label='−cos θ')
        ax.axhline(0, color='0.85', lw=0.7)
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel('target direction (deg)', fontsize=8)
        ax.set_ylabel('column peak value', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7, frameon=False)
    fig.text(0.5, -0.02,
             'Each dot = one direction\'s trials. The shared column follows '
             'cos θ identically in both tasks; the diff column is the same '
             'cosine multiplied by the task sign, so per-task tuning is '
             'w_sac = w_shared + w_diff, w_pur = w_shared − w_diff.',
             ha='center', fontsize=8.2, style='italic')
    _save(fig, 'validate_09_direction')

    # ---- 6. eye kinematics with lags ---------------------------------------
    fig, axes = _pair_fig(
        '`eye_velocity` — measured vx and its lagged basis copies',
        'Top: measured horizontal eye velocity. Bottom: the vx columns after '
        'the ±200 ms lag basis — time-shifted smoothed copies that let FEF '
        'activity LEAD or LAG the eye. The saccade spike and the sustained '
        'pursuit plateau both survive, shifted per lag.')
    for c, tr in enumerate(trs):
        t = _tvec(tr, bin_ms)
        axes[0][c].plot(t, tr['movement']['eye_vx'], color='#2a9d5c', lw=1.2)
        _mark_events(axes[0][c], tr, bin_ms, which=['move_onset'])
        axes[0][c].set_title('SACCADE' if c == 0 else 'PURSUIT', fontsize=9,
                             color=SAC_COL if c == 0 else PUR_COL)
        axes[0][c].tick_params(labelsize=7)
        if c == 0:
            axes[0][c].set_ylabel('vx (deg/s)', fontsize=8)
        Xg, gnames = _cols(X[tr['_key']], pinfo, 'eye_velocity')
        vx_idx = [j for j, nm in enumerate(gnames) if nm.startswith('eye_vx')]
        for j in vx_idx:
            axes[1][c].plot(t, Xg[:, j], lw=1.0, label=gnames[j])
        _mark_events(axes[1][c], tr, bin_ms, which=['move_onset'])
        axes[1][c].set_xlabel('time from target onset (ms)', fontsize=8)
        axes[1][c].tick_params(labelsize=7)
        if c == 0:
            axes[1][c].set_ylabel('vx lag\ncolumns', fontsize=8)
            axes[1][c].legend(fontsize=6, frameon=False, ncol=2)
    _save(fig, 'validate_10_eye_velocity')

    # ---- 7. context ---------------------------------------------------------
    fig, axes = _pair_fig(
        '`context` — the task indicator (+1 saccade / −1 pursuit) and its '
        'event-locked interactions',
        'ctx_main is a constant +1/−1 per trial (sum coding, so interaction '
        'columns stay centered across tasks); ctx_targ/ctx_move are the '
        'target/movement kernels times that sign — they absorb "this neuron '
        'responds to the same event differently in the two tasks".')
    for c, tr in enumerate(trs):
        t = _tvec(tr, bin_ms)
        Xg, gnames = _cols(X[tr['_key']], pinfo, 'context')
        axes[0][c].step(t, Xg[:, 0], where='mid', color='0.2', lw=1.4)
        axes[0][c].set_ylim(-1.4, 1.4)
        axes[0][c].axhline(0, color='0.85', lw=0.7)
        axes[0][c].set_title('SACCADE' if c == 0 else 'PURSUIT', fontsize=9,
                             color=SAC_COL if c == 0 else PUR_COL)
        axes[0][c].tick_params(labelsize=7)
        if c == 0:
            axes[0][c].set_ylabel('ctx_main', fontsize=8)
        for j in range(1, Xg.shape[1]):
            axes[1][c].plot(t, Xg[:, j], lw=1.0)
        _mark_events(axes[1][c], tr, bin_ms,
                     which=['target_on', 'move_onset'])
        axes[1][c].set_xlabel('time from target onset (ms)', fontsize=8)
        axes[1][c].tick_params(labelsize=7)
        if c == 0:
            axes[1][c].set_ylabel('ctx × kernel\ncolumns', fontsize=8)
    _save(fig, 'validate_11_context')

    # ---- 8. sustained -------------------------------------------------------
    fig_event_kernels(
        trs, X, pinfo, bin_ms, 'sustained', ['target_on'],
        'Eight long bumps tiling the WHOLE trial from target onset — the slow '
        'envelope that carries the pursuit ramp\'s sustained drive (without '
        'it, 28% of pursuit bins had <2% of peak predictor energy in v1).',
        'validate_12_sustained')

    cv.close()
    print('done.')


if __name__ == '__main__':
    main()
