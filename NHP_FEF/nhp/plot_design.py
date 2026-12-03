"""
plot_design.py
==============
Show, for a handful of real trials, what the animal did and how every predictor
group encodes it — behaviour on top, one row per predictor group beneath, spikes
at the bottom.

The point is to be able to read a column top-to-bottom and check that each group
lights up where it should: `movement` at movement onset, `catchup_saccade` at the
grey ticks, `sustained` across the pursuit ramp, `eye_velocity` tracking the
speed trace.

    cd NHP_FEF && python -m nhp.plot_design [--bin-ms 25] [--probe 0]
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.gridspec import GridSpec             # noqa: E402

_NHP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _NHP not in sys.path:
    sys.path.insert(0, _NHP)

from nhp import config as C                          # noqa: E402
from nhp.convert import NHPSessionConverter          # noqa: E402
from nhp.predictors import NHPPredictorBuilder       # noqa: E402

EVENT_STYLE = {
    'target_on':  ('#2a9d5c', 'target on'),
    'move_onset': ('#d1495b', 'move onset'),
    'reward':     ('#3d6bb3', 'reward'),
}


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bin-ms', type=float, default=25.0)
    ap.add_argument('--probe', type=int, default=0)
    ap.add_argument('--n-each', type=int, default=3)
    ap.add_argument('--n-units', type=int, default=10)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    mat = glob.glob(os.path.join(_NHP, 'kendra_scrappy_0136a*.mat'))[0]
    cv = NHPSessionConverter(mat, bin_ms=a.bin_ms, verbose=False)
    glm = cv.build(a.probe)
    builder = NHPPredictorBuilder(bin_ms=a.bin_ms, verbose=False)
    dm, names, pinfo = builder.build(glm)

    keys = sorted(glm)
    pick = _pick_trials(glm, a.n_each)
    pos = {k: i for i, k in enumerate(keys)}

    # Units with the most spikes, so the raster is not empty.
    tot = sum(glm[k]['neural']['spikes'].sum(axis=0) for k in keys)
    units = np.argsort(-tot)[:a.n_units]

    groups = list(pinfo)
    n_col = len(pick)
    # One colour scale per GROUP across every displayed trial. Scaling each
    # panel independently would give the same group a different colormap in
    # different columns purely because of the sign its direction basis happens
    # to take, which makes the saccade/pursuit comparison unreadable — and the
    # sign flip in `context`/`context_direction` IS the thing to look at.
    gscale = {g: (np.abs(np.stack([dm[pos[k]][:, pinfo[g]['start']:pinfo[g]['end']]
                                   for k in pick])).max() or 1.0)
              for g in groups}
    height = [1.15, 1.15] + [max(0.42, 0.055 * (pinfo[g]['end'] - pinfo[g]['start']))
                             for g in groups] + [1.35]
    fig = plt.figure(figsize=(3.05 * n_col, 0.62 * sum(height) + 2.2))
    gs = GridSpec(len(height), n_col, figure=fig, height_ratios=height,
                  hspace=0.16, wspace=0.07, left=0.135, right=0.985,
                  top=0.935, bottom=0.045)

    for c, k in enumerate(pick):
        tr = glm[k]
        n = tr['neural']['spikes'].shape[0]
        t0 = tr['events']['target_on']
        t_ms = (np.arange(n) - t0) * a.bin_ms          # ms from target onset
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
        S = tr['neural']['spikes'][:, units]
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
            ax.set_ylabel(f'spikes\n({a.n_units} units)', fontsize=7.6,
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
    fig.suptitle(f'FEF design matrix vs behaviour — {cv.sess_name} '
                 f'{cv.probe_labels[a.probe]}, {a.bin_ms:.0f} ms bins, '
                 f'{len(names)} predictors (shared across both tasks)',
                 fontsize=11, y=0.972)

    out = a.out or os.path.join(_NHP, 'figures', 'design_vs_behaviour')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(f'{out}.{ext}', dpi=150, bbox_inches='tight')
    print(f'wrote {out}.png / .svg')
    print(f'  trials: {pick}')
    print(f'  groups: {[(g, pinfo[g]["end"] - pinfo[g]["start"]) for g in groups]}')
    cv.close()


if __name__ == '__main__':
    main()
