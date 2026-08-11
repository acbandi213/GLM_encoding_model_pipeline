"""
wp4_design_figure.py
====================
Design-vs-behaviour QC figure (port of v1 `nhp/plot_design.py`; plan §3.3).

For a handful of real trials: behaviour on top (eye position, eye velocity),
one heatmap row per predictor group beneath, spike raster at the bottom. Read
a column top-to-bottom and check each group lights up where it should:
`movement` at movement onset, `catchup_saccade` at the grey ticks, `sustained`
across the pursuit ramp, `direction_diff` flipping sign between tasks.

Run on 0136a lFEF (Monkey S reference) and Ya_250619_s412 (Monkey Y, where
the dropped `jump` row and the shorter 1350 ms window are visible).

The design is built from a skip_spikes conversion (fast; the design does not
depend on spikes). Real spikes are then fetched for ONLY the displayed trials
— a full-probe spike read is ~10^6 SMB dereferences, the displayed trials are
~10^4. The raster is real data; the trial SET is the correct-trial set, not
the production artifact-gated set.

    cd FEF_v2 && python scripts/wp4_design_figure.py [--bin-ms 40] [--probe 0]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.gridspec import GridSpec             # noqa: E402

os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')

_V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _V2 not in sys.path:
    sys.path.insert(0, _V2)

from fef import config as C                              # noqa: E402
from fef.design.predictors import FEFPredictorBuilder    # noqa: E402
from fef.io import NHPSessionConverter                   # noqa: E402
from fef.io.convert import _bin_spikes, _scalar_col      # noqa: E402

EVENT_STYLE = {
    'target_on':  ('#2a9d5c', 'target on'),
    'move_onset': ('#d1495b', 'move onset'),
    'reward':     ('#3d6bb3', 'reward'),
}

SESSIONS = [('0136a', 'S'), ('Ya_250619_s412', 'Y')]


def _pick_trials(glm, n_each=3, seed=0):
    """A few trials per task, spread across directions so tuning is visible."""
    rng = np.random.default_rng(seed)
    out = []
    for ctx in (C.CTX_SACCADE, C.CTX_PURSUIT):
        keys = [k for k, t in glm.items() if t['context'] == ctx]
        by_dir = {}
        for k in keys:
            by_dir.setdefault(glm[k]['trial_type'], []).append(k)
        dirs = sorted(by_dir)[::max(1, len(by_dir) // n_each)][:n_each]
        out += [rng.choice(by_dir[d]) for d in dirs]
    return out


def _fetch_spikes(cv, glm, picks, probe):
    """Real spike counts for just the displayed trials: {key: (n_bins, n_units)}.
    Anchored exactly as the converter anchors them (t0 = target_on + win_pre,
    from the block table's raw ms event, not the bin index)."""
    tables = {}
    out = {}
    for k in picks:
        tr = glm[k]
        block, src = tr['block'], tr['src_trial']
        if block not in tables:
            tbl = cv.mat.read_table(block)
            targ = ('TARG_ON' if block.startswith(C.SACCADE_BLOCK_PREFIX)
                    else 'PURSUIT_TARG_ON')
            tables[block] = _scalar_col(tbl, targ, cv.mat.n_trials(block))
        t0 = tables[block][src] + cv.win_pre
        spk = cv.mat.trial_spiketimes(block, probe, src)
        out[k] = np.column_stack(
            [_bin_spikes(s, t0, cv.n_bins, cv.bin_ms) for s in spk])
    return out


def _draw_events(ax, tr, t_ms, lw=1.2):
    for name, (col, _) in EVENT_STYLE.items():
        e = tr['events'].get(name)
        if e is not None and np.isfinite(e):
            ax.axvline(t_ms[min(int(round(e)), len(t_ms) - 1)],
                       color=col, lw=lw, alpha=0.9, zorder=5)
    for e in np.atleast_1d(tr['events'].get('catchup_saccades', [])):
        if np.isfinite(e):
            ax.axvline(t_ms[min(int(round(e)), len(t_ms) - 1)],
                       color='0.55', lw=0.7, ls=':', alpha=0.9, zorder=4)


def make_figure(sess, monkey, probe, n_each, n_units_show, out_dir):
    name = sess if monkey == 'Y' else f'kendra_scrappy_{sess}'
    path = os.path.join(C.SESSIONS_DIR, f'{name}_g0-{C.EXPORT_HASH}.mat')
    cv = NHPSessionConverter(path, verbose=False)
    glm = cv.build(probe, skip_spikes=True)
    builder = FEFPredictorBuilder(verbose=False)
    dm, names, pinfo = builder.build(glm, monkey=monkey)

    keys = sorted(glm)
    pick = _pick_trials(glm, n_each)
    pos = {k: i for i, k in enumerate(keys)}
    spikes = _fetch_spikes(cv, glm, pick, probe)

    # Units with the most spikes on the DISPLAYED trials, so the raster is
    # not empty (the design build itself never reads spikes).
    tot = sum(S.sum(axis=0) for S in spikes.values())
    units = np.argsort(-tot)[:n_units_show]

    groups = list(pinfo)
    n_col = len(pick)
    # One colour scale per GROUP across every displayed trial: the sign flip
    # in `direction_diff` / `context` between tasks IS the thing to look at.
    gscale = {g: (np.abs(np.stack([dm[pos[k]][:, pinfo[g]['start']:pinfo[g]['end']]
                                   for k in pick])).max() or 1.0)
              for g in groups}
    height = [1.15, 1.15] + [max(0.42, 0.055 * (pinfo[g]['end'] - pinfo[g]['start']))
                             for g in groups] + [1.35]
    fig = plt.figure(figsize=(3.05 * n_col, 0.62 * sum(height) + 2.2))
    gs = GridSpec(len(height), n_col, figure=fig, height_ratios=height,
                  hspace=0.16, wspace=0.07, left=0.135, right=0.985,
                  top=0.945, bottom=0.04)

    for c, k in enumerate(pick):
        tr = glm[k]
        n = int(tr['events']['trial_length'])
        t0 = tr['events']['target_on']
        t_ms = (np.arange(n) - t0) * cv.bin_ms          # ms from target onset
        X = dm[pos[k]]
        is_sac = tr['context'] == C.CTX_SACCADE
        tag = 'SACCADE' if is_sac else 'PURSUIT'

        # ---- row 0: eye position ----
        ax = fig.add_subplot(gs[0, c])
        ax.plot(t_ms, tr['movement']['eye_h'], color='#1f4e79', lw=1.3, label='horiz')
        ax.plot(t_ms, tr['movement']['eye_v'], color='#c77b30', lw=1.3, label='vert')
        _draw_events(ax, tr, t_ms)
        ax.set_title(f'{tag}   {tr["angle"]:.0f}$\\degree$'
                     + (f'   {tr["speed"]:.0f}$\\degree$/s' if not is_sac else ''),
                     fontsize=10, pad=4,
                     color='#8c2f39' if is_sac else '#1f4e79')
        if c == 0:
            ax.set_ylabel('eye pos\n(deg)', fontsize=8.5)
            ax.legend(fontsize=6.5, loc='upper left', frameon=False, ncol=2)
        ax.tick_params(labelbottom=False, labelsize=7)
        if c:
            ax.tick_params(labelleft=False)

        # ---- row 1: eye velocity ----
        ax = fig.add_subplot(gs[1, c])
        ax.plot(t_ms, tr['movement']['eye_speed'], color='0.25', lw=1.3, label='|speed|')
        if 'eye_vx' in tr['movement']:
            ax.plot(t_ms, tr['movement']['eye_vx'], color='#2a9d5c', lw=1.0,
                    alpha=0.85, label='vx')
            ax.plot(t_ms, tr['movement']['eye_vy'], color='#7b5ea7', lw=1.0,
                    alpha=0.85, label='vy')
        _draw_events(ax, tr, t_ms)
        if c == 0:
            ax.set_ylabel('eye vel\n(deg/s)', fontsize=8.5)
            ax.legend(fontsize=6.5, loc='upper left', frameon=False, ncol=3)
        ax.tick_params(labelbottom=False, labelsize=7)
        if c:
            ax.tick_params(labelleft=False)

        # ---- predictor groups ----
        for r, g in enumerate(groups, start=2):
            ax = fig.add_subplot(gs[r, c])
            sl = slice(pinfo[g]['start'], pinfo[g]['end'])
            M = X[:, sl].T                                  # (n_cols, n_bins)
            v = gscale[g]
            ax.imshow(M, aspect='auto', interpolation='nearest',
                      extent=[t_ms[0], t_ms[-1], M.shape[0] - 0.5, -0.5],
                      cmap='RdBu_r', vmin=-v, vmax=v)
            _draw_events(ax, tr, t_ms, lw=0.8)
            ax.set_yticks([])
            ax.tick_params(labelbottom=False, labelsize=7)
            if c == 0:
                ax.set_ylabel(f'{g}\n({M.shape[0]})', fontsize=7.6,
                              rotation=0, ha='right', va='center', labelpad=6)

        # ---- last row: spike raster ----
        ax = fig.add_subplot(gs[-1, c])
        S = spikes[k][:, units]
        for u in range(S.shape[1]):
            idx = np.where(S[:, u] > 0)[0]
            if idx.size:
                ax.scatter(t_ms[idx], np.full(idx.size, u),
                           s=np.clip(S[idx, u], 1, 4) * 5.5, marker='|',
                           color='k', linewidths=0.8)
        _draw_events(ax, tr, t_ms, lw=0.8)
        ax.set_ylim(S.shape[1] - 0.5, -0.5)
        ax.set_xlabel('time from target onset (ms)', fontsize=8)
        ax.tick_params(labelsize=7)
        if c == 0:
            ax.set_ylabel(f'spikes\n({n_units_show} units)', fontsize=7.6,
                          rotation=0, ha='right', va='center', labelpad=6)
        else:
            ax.tick_params(labelleft=False)
        ax.set_yticks([])

    handles = [plt.Line2D([], [], color=c_, lw=1.6, label=l)
               for c_, l in EVENT_STYLE.values()]
    handles.append(plt.Line2D([], [], color='0.55', lw=1.0, ls=':',
                              label='catch-up saccade'))
    fig.legend(handles=handles, loc='upper center', ncol=4, fontsize=8.5,
               frameon=False, bbox_to_anchor=(0.5, 0.998))
    dropped = (', dropped: ' + ', '.join(sorted(builder.dropped_groups))
               if builder.dropped_groups else '')
    fig.suptitle(f'FEF v2 design vs behaviour — {sess} '
                 f'{cv.probe_labels[probe]} (Monkey {monkey}), '
                 f'{cv.bin_ms:.0f} ms bins, window {cv.win_pre:.0f}..'
                 f'+{cv.win_post:.0f} ms, {len(names)} predictors{dropped}',
                 fontsize=10.5, y=0.978)

    out = os.path.join(out_dir,
                       f'design_vs_behaviour_{sess}_{cv.probe_labels[probe]}')
    os.makedirs(out_dir, exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(f'{out}.{ext}', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {out}.png / .svg')
    print(f'  trials: {[int(k) for k in pick]}')
    print(f'  groups: {[(g, pinfo[g]["end"] - pinfo[g]["start"]) for g in groups]}')
    cv.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--probe', type=int, default=0)
    ap.add_argument('--n-each', type=int, default=3)
    ap.add_argument('--n-units', type=int, default=10)
    ap.add_argument('--sessions', nargs='*', default=None,
                    help='subset of session keys (default: 0136a + s412)')
    a = ap.parse_args()

    out_dir = os.path.join(_V2, 'figures', 'wp4')
    for sess, monkey in SESSIONS:
        if a.sessions and sess not in a.sessions:
            continue
        make_figure(sess, monkey, a.probe, a.n_each, a.n_units, out_dir)


if __name__ == '__main__':
    main()
