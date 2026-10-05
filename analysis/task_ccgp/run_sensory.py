"""Task-type decoding in the sensory period: TD vs size-matched TI vs random neurons of the whole population.
    python -m analysis.task_ccgp.run_sensory            (all sessions; resumable)"""
from __future__ import annotations

import gc
import json
import os
import time
import warnings

import numpy as np
import pandas as pd

from analysis.task_ccgp.lib import paths as P, sensory as SE
from analysis.reuse_separation.lib import data as RSD, stats as ST

PAIRS = (('TD', 'TI'), ('TD', 'random_pop'), ('TD', 'random_choice'), ('TI', 'random_pop'))
LABEL = {'TI': 'TI', 'TD': 'TD', 'random_pop': 'random\n(all)', 'random_choice': 'random\n({})'}
GROUP = {'mouse': 'choice', 'fef': 'direction'}
TEST_LABEL = {'TD vs TI': 'TD − TI', 'TD vs random_pop': 'TD − random (all)'}
COLS = {'TI': P.COL['TI'], 'TD': P.COL['TD'], 'random_pop': P.COL['random'], 'random_choice': '#EBD9A0'}
PRIMARY = {'mouse': 'sensory', 'fef': 'sensory'}
PRE = ('pre_target', 'pre_target_matched')            # FEF, before target onset (second pass, its own store)
YLAB = {'sensory': 'sensory period', 'pre_target': '−100..0 ms before target'}


def tests(M):
    rows = []
    for (tag, win), d in M.groupby(['tag', 'window']):
        for col in ('acc_task', 'acc_task_blk', 'acc_choice'):
            if col not in d or d[col].notna().sum() == 0:
                continue
            for sub, dd in (('all', d), ('n >= 6', d[d.n >= 6])):
                W = ST.wide(dd.dropna(subset=[col]), col, SE.SETS)
                if len(W) < 2:
                    continue
                for s in SE.SETS:
                    if s in W:
                        rows.append(dict(tag=tag, window=win, metric=col, sessions=sub, **ST.one_sample(W, s, .5, f'{s} vs 0.5')))
                for a, b in PAIRS:
                    if a in W and b in W:
                        rows.append(dict(tag=tag, window=win, metric=col, sessions=sub, **ST.paired(W, a, b, f'{a} vs {b}')))
    return pd.DataFrame(rows)


def figure(M, T, primary=PRIMARY, name='sensory_task_decoding'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from analysis.ti_td_profile.lib import plots as TPL
    TPL.style()
    order = ['TI', 'TD', 'random_pop', 'random_choice']
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.2), sharey=True)
    for ax, tag in zip(axes, ('mouse', 'fef')):
        win = primary[tag]; d = M[(M.tag == tag) & (M.window == win)]
        W = ST.wide(d, 'acc_task', order).dropna()
        x = np.arange(len(order))
        for _, r in W.iterrows():
            ax.plot(x, r[order].to_numpy(float), color='#BBBBBB', lw=.4, alpha=.6, zorder=1)
        for i, s in enumerate(order):
            lo, hi = ST.hier_boot_ci(W[s], W.animal)
            ax.scatter(np.full(len(W), i), W[s], s=5, color=COLS[s], edgecolor='none', alpha=.75, zorder=2)
            ax.errorbar(i + .28, W[s].mean(), yerr=[[W[s].mean() - lo], [hi - W[s].mean()]], fmt='o', ms=3.2, color=COLS[s], mec='k', mew=.4, ecolor='k', elinewidth=.7, capsize=1.5, zorder=3)
        ax.axhline(.5, color='#999999', lw=.6, ls=':')
        ax.set_xticks(x + .14); ax.set_xticklabels([LABEL[s].format(GROUP[tag]) for s in order])
        t = T[(T.tag == tag) & (T.window == win) & (T.metric == 'acc_task') & (T.sessions == 'all')].set_index('test')
        txt = '\n'.join(f'{TEST_LABEL[k]}: {t.loc[k, "effect"]:+.3f}, p = {t.loc[k, "p"]:.2g}' for k in ('TD vs TI', 'TD vs random_pop') if k in t.index)
        ax.set_title(f'{P.SPECIES_LABEL[tag]}, {YLAB[win]} (n = {len(W)})\n{txt}', fontsize=6)
        ax.set_xlim(-.5, len(order) - .2)
    axes[0].set_ylabel('task-type decoding accuracy\n(5-fold)')
    fig.tight_layout()
    os.makedirs(P.FIGURES, exist_ok=True)
    out = []
    for ext in ('pdf', 'png'):
        f = os.path.join(P.FIGURES, f'{name}.{ext}'); fig.savefig(f, dpi=300, bbox_inches='tight', facecolor='white'); out.append(f)
    plt.close(fig)
    return out


if __name__ == '__main__':
    warnings.simplefilter('ignore'); os.makedirs(P.RESULTS, exist_ok=True); pd.set_option('display.width', 250); t0 = time.time()
    parts, secs = [], {}
    for tag in ('mouse', 'fef'):
        for i, sid in enumerate(RSD.sessions(tag)):
            S, dt = SE.session_job(tag, sid); secs[f'{tag}/{sid}'] = round(dt, 1)
            if len(S):
                parts.append(S)
            if i == 0 and dt:
                print(f'{tag} {sid}: {dt:.0f} s -> projected {dt * len(RSD.sessions(tag)) / 60:.1f} min for the species; RSS {P.rss_gb():.2f} GB (+ workers {P.kids_gb():.2f} GB)', flush=True)
            gc.collect()
        print(f'{tag}: done at {time.time() - t0:.0f} s; RSS {P.rss_gb():.2f} GB (+ workers {P.kids_gb():.2f} GB)', flush=True)
    for sid in RSD.sessions('fef'):                                  # second pass: FEF before target onset
        S, dt = SE.session_job('fef', sid, store='pretarget', windows=PRE); secs[f'fef-pre/{sid}'] = round(dt, 1)
        if len(S):
            parts.append(S)
    M = SE.session_means(pd.concat(parts, ignore_index=True))
    M.to_csv(os.path.join(P.RESULTS, 'sensory_sessions.csv'), index=False)
    T = tests(M); T.to_csv(os.path.join(P.RESULTS, 'sensory_tests.csv'), index=False)
    A = M.groupby(['tag', 'window', 'animal', 'set'], as_index=False).agg(n_sessions=('sid', 'size'), acc_task=('acc_task', 'mean'), acc_task_blk=('acc_task_blk', 'mean'))
    A.to_csv(os.path.join(P.RESULTS, 'sensory_per_animal.csv'), index=False)
    figs = figure(M, T) + figure(M, T, {'mouse': 'sensory', 'fef': 'pre_target'}, 'task_decoding_mouse_sensory_fef_pretarget')
    show = T[(T.sessions == 'all') & T.metric.isin(['acc_task', 'acc_task_blk']) & T.window.isin(PRE)]
    print(show[['tag', 'window', 'metric', 'test', 'n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_sessions']].round(4).to_string(index=False))
    json.dump(dict(wall_s=round(time.time() - t0, 1), n_draws=P.N_DRAWS, n_rep=P.N_REP, min_n=SE.MIN_N, session_seconds=secs),
              open(os.path.join(P.RESULTS, 'sensory_summary.json'), 'w'), indent=1)
    print('figures:', *figs, sep='\n  ')
