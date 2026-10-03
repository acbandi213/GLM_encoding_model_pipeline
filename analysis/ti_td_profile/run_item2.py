"""Item 2 — task identity from small groups of choice / direction neurons, and from single neurons along the snCCGP continuum.

    python -m analysis.ti_td_profile.run_item2 [--draws 100] [--n-jobs 4] [--time-only]

Sessions run one at a time (parallel over the 20 split x direction units inside a session); one session is timed first
and the projected total printed. Checkpoints per session in ~/scratch/ti_td_profile/item2/.

Outputs (results/): item2_sessions.csv (session x window x n x set), item2_tests.csv, item2_match_quality.csv,
item2_neurons_<tag>.csv (per neuron and window: single-neuron task accuracy), item2_spearman.csv /
item2_spearman_sessions.csv, block_structure.csv. Figures: figures/item2_*.pdf / .png. summary.json gets the key 'item2'.
The drift control for blocked tasks (task vs time in session) is NOT run here; block_structure.csv records the blocks.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time

import numpy as np
import pandas as pd
import psutil

from analysis.ti_td_profile.lib import paths as P
from analysis.ti_td_profile.lib import stats as ST, store, taskdec as TD
from analysis.reuse_separation.lib import data as RSD

PAIRS = [('TD', 'matchTD', 'TD vs tuning-matched'), ('TI', 'matchTI', 'TI vs tuning-matched'), ('TI', 'TD', 'TI vs TD'),
         ('TD', 'random', 'TD vs random'), ('TI', 'random', 'TI vs random'),
         ('calTD', 'calmatchTD', 'TD vs caliper-matched (|Δd′| ≤ 0.1)'), ('calTI', 'calmatchTI', 'TI vs caliper-matched (|Δd′| ≤ 0.1)')]


def children_gb():
    return sum(c.memory_info().rss for c in psutil.Process().children(recursive=True)) / 2 ** 30


def run_sessions(n_draws, n_jobs, windows=TD.DEFAULT_WINDOWS, store='item2', tags=tuple(P.SPECIES), sizes=TD.SIZES):
    jobs = [(t, s) for t in tags for s in RSD.sessions(t)]
    S, N, secs, peak = [], [], {}, 0.0
    t0 = time.time(); timed = False
    for t, s in jobs:
        r0 = P.rss_gb()
        a, b, dt = TD.session_job(t, s, n_draws=n_draws, n_jobs=n_jobs, windows=windows, store=store, sizes=sizes)
        peak = max(peak, P.rss_gb() + children_gb())
        if dt > 0:
            secs[f'{t}/{s}'] = round(dt, 1)
            print(f'  {t} {s}: {dt:.1f} s; RSS {r0:.2f} -> {P.rss_gb():.2f} GB (+ workers {children_gb():.2f} GB)', flush=True)
            if not timed:
                todo = sum(not os.path.exists(P.scratch(store, t_, f'{s_}_sets.parquet')) for t_, s_ in jobs) + 1
                print(f'  [first session {dt:.1f} s -> projected total about {dt * todo / 60:.1f} min for {todo} sessions]', flush=True)
                timed = True
        S.append(a); N.append(b)
        del a, b; gc.collect()
    return pd.concat(S, ignore_index=True), pd.concat([n for n in N if len(n)], ignore_index=True), secs, time.time() - t0, peak


def session_means(S):
    """One row per (tag, sid, window, n, set): mean over the split x direction units (the paper's aggregation)."""
    return S.groupby(['tag', 'sid', 'animal', 'window', 'n', 'set'], as_index=False).agg(
        acc_task=('acc_task', 'mean'), acc_choice=('acc_choice', 'mean'), strength=('strength', 'mean'),
        m_trials=('m_trials', 'mean'), n_units=('seed', 'size'), **({'n_actual': ('n_actual', 'mean')} if 'n_actual' in S else {}))


def tests(M):
    rows = []
    for (tag, win, n), d in M.groupby(['tag', 'window', 'n'], sort=False):
        W = d.pivot(index='sid', columns='set', values='acc_task').join(d.drop_duplicates('sid').set_index('sid').animal)
        for a, b, lab in PAIRS:
            if a in W and b in W:
                rows.append(dict(tag=tag, window=win, size=n, **ST.paired(W, a, b, lab)))
        for k in TD.SETS:
            if k in W:
                rows.append(dict(tag=tag, window=win, size=n, **ST.one_sample(W, k, 0.5, f'{k} vs chance')))
    return pd.DataFrame(rows)


def match_quality(M):
    rows = []
    for (tag, n), d in M[M.window == 'decode'].groupby(['tag', 'n'], sort=False):
        W = d.pivot(index='sid', columns='set', values='strength')
        for a, b in (('TI', 'matchTI'), ('TD', 'matchTD'), ('calTI', 'calmatchTI'), ('calTD', 'calmatchTD'), ('TI', 'random'), ('TD', 'random')):
            if a in W and b in W:
                w = W[[a, b]].dropna(); sd = np.sqrt((w[a].var() + w[b].var()) / 2)
                rows.append(dict(tag=tag, n=n, target=a, control=b, n_sessions=len(w), strength_target=w[a].mean(), strength_control=w[b].mean(),
                                 smd=(w[a] - w[b]).mean() / sd if sd > 0 else np.nan))
    return pd.DataFrame(rows)


def single_neuron(N):
    """Per-neuron table (mean over units; all-trial snCCGP attached) and the within-session Spearman of the label-half
    snCCGP with the decode-half single-neuron task accuracy (computed per unit, averaged per session)."""
    NN = N.groupby(['tag', 'sid', 'animal', 'col', 'window'], as_index=False).agg(
        acc_task=('acc_task', 'mean'), acc_choice=('acc_choice', 'mean'), snCCGP_label=('snCCGP_label', 'mean'),
        strength=('strength', 'mean'), n_units=('seed', 'size'))
    A = pd.concat([store.neurons(t)[['tag', 'sid', 'col', 'snCCGP', 'ti_td']] for t in N.tag.unique()], ignore_index=True)
    NN = NN.merge(A, on=['tag', 'sid', 'col'], how='left')
    rows, per = [], []
    for (tag, win), d in N.groupby(['tag', 'window'], sort=False):
        R = []
        for (seed, dr), u in d.groupby(['seed', 'dir']):
            r = ST.spearman_sessions(u, 'snCCGP_label', 'acc_task', partial='strength')
            R.append(r)
        R = pd.concat(R).groupby(['sid', 'animal'], as_index=False).agg(rho=('rho', 'mean'), rho_partial=('rho_partial', 'mean'), n=('n', 'mean'))
        lo, hi = ST.hier_boot_ci(R.rho, R.animal); plo, phi = ST.hier_boot_ci(R.rho_partial, R.animal)
        rows.append(dict(tag=tag, window=win, n_sessions=len(R), n_neurons=int(R.n.sum()), rho_mean=R.rho.mean(), ci_lo=lo, ci_hi=hi, p=ST.wsr(R.rho),
                         frac_sessions_pos=float((R.rho > 0).mean()), rho_partial_strength=R.rho_partial.mean(), partial_ci_lo=plo,
                         partial_ci_hi=phi, p_partial=ST.wsr(R.rho_partial), per_animal=ST._animal_str(R.rho, R.animal)))
        per.append(R.assign(tag=tag, window=win))
    # TI vs TD single-neuron accuracy (all-trial classes), session means
    cls = []
    for (tag, win), d in NN.groupby(['tag', 'window'], sort=False):
        W = ST.class_means(d, 'acc_task')
        cls.append(dict(tag=tag, window=win, mean_Int=W.Int.mean(), **ST.paired(W, 'TD', 'TI', 'single-neuron task accuracy: TD vs TI')))
    return NN, pd.DataFrame(rows), pd.concat(per, ignore_index=True), pd.DataFrame(cls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--draws', type=int, default=100); ap.add_argument('--n-jobs', type=int, default=P.N_JOBS)
    ap.add_argument('--epochs', action='store_true', help='stimulus- and choice-epoch windows instead of decode / pre-stimulus')
    ap.add_argument('--matched', action='store_true', help='session-matched size n = min(n_TI, n_TD), all four windows')
    ap.add_argument('--tags', nargs='+', default=list(P.SPECIES))
    ap.add_argument('--time-only', action='store_true', help='time one session per species (not checkpointed) and stop')
    a = ap.parse_args()
    os.makedirs(P.RESULTS, exist_ok=True)
    if a.time_only:
        for t in P.SPECIES:
            sid = max(RSD.sessions(t), key=lambda s: len(RSD.load(t, s, cache=False)['group']))
            print(f'{t} {sid}: single-neuron rule vs population rule, max |diff| = {TD.check_single_neuron(t, sid):.2e}')
            t1 = time.time(); rows, _ = TD.unit(t, sid, RSD.sessions(t).index(sid), 0, 0, a.draws)
            dt = time.time() - t1
            print(f'  largest session, one of 20 units: {dt:.1f} s -> about {dt * 20 / a.n_jobs:.0f} s per session at {a.n_jobs} workers, '
                  f'upper bound {dt * 20 / a.n_jobs * len(RSD.sessions(t)) / 60:.1f} min for {len(RSD.sessions(t))} sessions; RSS {P.rss_gb():.2f} GB')
        return
    sfx, key = ('_epochs', 'item2_epochs') if a.epochs else ('', 'item2')
    wins = TD.EPOCH_WINDOWS if a.epochs else TD.DEFAULT_WINDOWS
    sizes = TD.SIZES
    if a.matched:
        sfx, key, wins, sizes = '_matched', 'item2_matched', ('prestim', 'stim', 'choice', 'decode'), (0,)
    S, N, secs, wall, peak = run_sessions(a.draws, a.n_jobs, wins, key, tuple(a.tags), sizes)
    M = session_means(S); T = tests(M); MQ = match_quality(M)
    NN, RHO, RHO_S, CLS = single_neuron(N)
    BL = pd.concat([store.block_table(t) for t in a.tags], ignore_index=True)
    M = M.merge(BL[['tag', 'sid', 'n_task_blocks', 'repeated_blocks']], on=['tag', 'sid'], how='left')
    for name, df in (('item2_sessions', M), ('item2_tests', T), ('item2_match_quality', MQ), ('item2_spearman', RHO),
                     ('item2_spearman_sessions', RHO_S), ('item2_single_neuron_classes', CLS), ('block_structure', BL)):
        if not (a.epochs and name == 'block_structure'):
            df.to_csv(os.path.join(P.RESULTS, name.replace('item2', key) + '.csv'), index=False)
    for t in a.tags:
        NN[NN.tag == t].to_csv(os.path.join(P.RESULTS, f'{key}_neurons_{t}.csv'), index=False)

    import matplotlib
    matplotlib.use('Agg')
    from analysis.ti_td_profile.lib import plots as PL
    PL.style()
    if a.matched:
        PL.fig_ti_td_task_bars(M, 'item2_matched_ti_td_task_bars', [(t, w) for t in a.tags for w in wins if len(M[(M.tag == t) & (M.window == w)])], n=0)
    elif a.epochs:
        PL.fig_groups(M, name='item2_epochs_task_by_group', windows=wins, tags=a.tags)
        PL.fig_single_neuron(NN, RHO, name='item2_epochs_single_neuron_task_vs_snccgp', windows=wins, tags=a.tags)
    else:
        PL.fig_groups(M); PL.fig_groups_show(M); PL.fig_single_neuron(NN, RHO)

    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 70)
    main_sets = M[M.set.isin(TD.SETS)]
    print('\n── task accuracy, mean over sessions ──')
    print(main_sets.groupby(['tag', 'window', 'n', 'set']).acc_task.agg(['mean', 'size']).unstack('set')['mean'].reindex(columns=list(TD.SETS)).round(3).to_string())
    print('\n── choice accuracy on the same tensors (sanity) ──')
    print(main_sets.groupby(['tag', 'window', 'n', 'set']).acc_choice.mean().unstack('set').reindex(columns=list(TD.SETS)).round(3).to_string())
    print('\n── paired tests ──')
    print(T[~T.test.str.contains('chance')][["tag", "window", "size", "test", "n", "mean_a", 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_sessions']].round(4).to_string(index=False))
    print('\n── match quality ──'); print(MQ.round(3).to_string(index=False))
    print('\n── single neurons: Spearman (label-half snCCGP vs decode-half task accuracy), within session ──')
    print(RHO.drop(columns='per_animal').round(4).to_string(index=False))
    print(CLS[['tag', 'window', 'n', 'mean_a', 'mean_b', 'mean_Int', 'effect', 'ci_lo', 'ci_hi', 'p']].rename(columns={'mean_a': 'TD', 'mean_b': 'TI'}).round(4).to_string(index=False))
    print('\n── blocks ──'); print(BL.groupby('tag').agg(sessions=('sid', 'size'), repeated=('repeated_blocks', 'sum'), median_blocks=('n_task_blocks', 'median')).to_string())
    print('\nfigures:'); [print('  ' + f) for f in PL.SAVED]

    f = os.path.join(P.HERE, 'summary.json')
    J = json.load(open(f)) if os.path.exists(f) else {}
    prev = J.get(key, {})
    J[key] = dict(wall_s=round(wall, 1) if secs else prev.get('wall_s'), n_draws=a.draws, n_jobs=a.n_jobs,
                      peak_rss_gb=round(peak, 2) if secs else prev.get('peak_rss_gb'),
                      session_seconds=secs or prev.get('session_seconds'),
                      tests=T[~T.test.str.contains('chance')].drop(columns='per_animal').to_dict('records'),
                      spearman=RHO.drop(columns='per_animal').to_dict('records'))
    json.dump(J, open(f, 'w'), indent=1, default=float)
    print(f'\nItem 2: sessions {wall:.0f} s; peak RSS (parent + workers) {peak:.2f} GB')


if __name__ == '__main__':
    main()
