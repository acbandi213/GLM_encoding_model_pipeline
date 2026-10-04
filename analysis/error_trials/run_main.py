"""Phases 2-5 and the controls.   python -m analysis.error_trials.run_main

Sessions run one at a time (4 workers over the 20 split x direction units inside a session), checkpointed in
~/scratch/error_trials/<variant>/. Tables go to results/, summary to summary.json.
"""
from __future__ import annotations

import gc
import json
import os
import time

import numpy as np
import pandas as pd
import psutil

from analysis.error_trials.lib import paths as P, engine as E
from analysis.ti_td_profile.lib import stats as ST, store as TSTORE
from analysis.reuse_separation.lib import data as RSD

R5 = ['TI', 'matchTI', 'random', 'matchTD', 'TD', 'all']


def run_variant(variant):
    G, N, secs, peak, t0 = [], [], {}, 0.0, time.time()
    for i, sid in enumerate(RSD.sessions('mouse')):
        r0 = P.rss_gb()
        g, n, dt = E.session_job(sid, store=variant, variant=variant)
        kids = sum(c.memory_info().rss for c in psutil.Process().children(recursive=True)) / 2 ** 30
        peak = max(peak, P.rss_gb() + kids)
        if dt > 0:
            secs[sid] = round(dt, 1)
            print(f'  [{variant}] {sid}: {dt:.1f} s; RSS {r0:.2f} -> {P.rss_gb():.2f} GB (+ workers {kids:.2f} GB)' +
                  (f'   [projected total {dt * 39 / 60:.1f} min]' if len(secs) == 1 else ''), flush=True)
        G.append(g); N.append(n); del g, n; gc.collect()
    return pd.concat(G, ignore_index=True), pd.concat(N, ignore_index=True), dict(wall_s=round(time.time() - t0, 1), peak_rss_gb=round(peak, 2), n_computed=len(secs))


def with_mean(A):
    """Add task = 'mean': per session, reader and mode the mean over the tasks with a defined error-trial accuracy; the
    action index is recomputed from the averaged accuracies."""
    d = A.dropna(subset=['acc_error'])
    M = d.groupby(['sid', 'animal', 'reader', 'mode'], as_index=False).agg(acc_correct=('acc_correct', 'mean'), acc_error=('acc_error', 'mean'),
                                                                         n_error=('n_error', 'sum'), n_correct=('n_correct', 'sum'), n_reader=('n_reader', 'first'), n_tasks=('task', 'size'))
    M['task'] = 'mean'; M['acc_error_vs_cue'] = 1 - M.acc_error
    den = M.acc_correct - .5
    M['action_index'] = np.where(den > .02, (M.acc_error - .5) / den, np.nan)
    return pd.concat([A.assign(n_tasks=1), M], ignore_index=True)


def wide(A, mode, task):
    d = A[(A['mode'] == mode) & (A.task == task)].dropna(subset=['acc_error'])
    W = d.pivot(index='sid', columns='reader', values=['acc_correct', 'acc_error', 'action_index'])
    W.columns = [f'{r}_{dict(acc_correct="cor", acc_error="err", action_index="idx")[c]}' for c, r in W.columns]
    return W.join(d.drop_duplicates('sid').set_index('sid')[['animal', 'n_error']])


def ratio_index(W, r, n_boot=5000, seed=0):
    """Action index from the session means: (mean error acc - .5) / (mean correct acc - .5), hierarchical-bootstrap CI."""
    w = W[[f'{r}_err', f'{r}_cor', 'animal']].dropna()
    f = lambda k: (w[f'{r}_err'].to_numpy()[k].mean() - .5) / (w[f'{r}_cor'].to_numpy()[k].mean() - .5)
    rng = np.random.default_rng(seed)
    b = np.array([f(ST._hier_indices(w.animal.to_numpy(), rng)) for _ in range(n_boot)])
    return f(np.arange(len(w))), np.percentile(b, 2.5), np.percentile(b, 97.5)


def tests(A, mode):
    rows, idx = [], []
    for task in ('visual', 'audio', 'mean'):
        W = wide(A, mode, task)
        if not len(W):
            continue
        T = [ST.paired(W, 'TI_err', 'TI_cor', 'TI: error vs correct accuracy'), ST.paired(W, 'TD_err', 'TD_cor', 'TD: error vs correct accuracy'),
             ST.paired(W, 'TD_err', 'matchTD_err', 'TD vs matched-to-TD, error accuracy'), ST.paired(W, 'TI_err', 'matchTI_err', 'TI vs matched-to-TI, error accuracy'),
             ST.paired(W, 'TI_err', 'TD_err', 'TI vs TD, error accuracy'), ST.paired(W, 'TI_idx', 'TD_idx', 'TI vs TD, action index (per session)'),
             ST.paired(W, 'TD_idx', 'matchTD_idx', 'TD vs matched-to-TD, action index (per session)')]
        T += [ST.one_sample(W, f'{r}_err', .5, f'{r}: error accuracy vs 0.5') for r in R5]
        rows += [dict(mode=mode, task=task, **t) for t in T]
        for r in R5:
            v, lo, hi = ratio_index(W, r)
            w = W[[f'{r}_err', f'{r}_cor', f'{r}_idx']].dropna(subset=[f'{r}_err'])
            idx.append(dict(mode=mode, task=task, reader=r, n=len(w), acc_correct=w[f'{r}_cor'].mean(), acc_error=w[f'{r}_err'].mean(),
                            acc_error_vs_cue=1 - w[f'{r}_err'].mean(), index_of_means=v, ci_lo=lo, ci_hi=hi, index_median_session=w[f'{r}_idx'].median()))
    return pd.DataFrame(rows), pd.DataFrame(idx)


def per_neuron(N, inv):
    """Phase 4. Per unit and task: index = sel_err * sign(sel_cor) / |sel_cor|, clipped to [-2, 2] (needs >= 3 error trials
    per turn side in that decode half). Returns the per-neuron table (mean over units and tasks, all-trial snCCGP attached),
    the within-session Spearman summary (label-half snCCGP vs index, per unit and task, averaged per session) and class tests."""
    N = N[(N.n_err_side >= 3) & (N.sel_cor.abs() > 0)].copy()
    N['idx'] = np.clip(N.sel_err * np.sign(N.sel_cor) / N.sel_cor.abs(), -2, 2)
    N['task_name'] = N.task.map(P.TASK)
    NN = N.groupby(['sid', 'animal', 'col'], as_index=False).agg(idx=('idx', 'mean'), strength=('strength', 'mean'), n_units=('seed', 'size'))
    NT = N.groupby(['sid', 'animal', 'col', 'task_name'], as_index=False).agg(idx=('idx', 'mean'))
    A = TSTORE.neurons('mouse')[['sid', 'col', 'snCCGP', 'ti_td']]
    NN = NN.merge(A, on=['sid', 'col']); NT = NT.merge(A, on=['sid', 'col'])
    rho, cls = [], []
    for nm, d in [('mean', N)] + [(t, N[N.task_name == t]) for t in ('visual', 'audio')]:
        R = pd.concat([ST.spearman_sessions(u, 'snCCGP_label', 'idx', partial='strength') for _, u in d.groupby(['seed', 'dir', 'task'])])
        R = R.groupby(['sid', 'animal'], as_index=False).agg(rho=('rho', 'mean'), rho_partial=('rho_partial', 'mean'), n=('n', 'mean'))
        lo, hi = ST.hier_boot_ci(R.rho, R.animal); plo, phi = ST.hier_boot_ci(R.rho_partial, R.animal)
        rho.append(dict(task=nm, n_sessions=len(R), rho_mean=R.rho.mean(), ci_lo=lo, ci_hi=hi, p=ST.wsr(R.rho), frac_sessions_pos=float((R.rho > 0).mean()),
                        rho_partial_strength=R.rho_partial.mean(), partial_ci_lo=plo, partial_ci_hi=phi, per_animal=ST._animal_str(R.rho, R.animal)))
        src = NN if nm == 'mean' else NT[NT.task_name == nm]
        W = ST.class_means(src, 'idx')
        cls.append(dict(task=nm, **ST.paired(W, 'TI', 'TD', 'per-neuron index: TI vs TD')))
        for c in ('TI', 'Int', 'TD'):
            cls.append(dict(task=nm, **ST.one_sample(W, c, 0.0, f'per-neuron index, {c} vs 0')))
    return NN, NT, pd.DataFrame(rho), pd.DataFrame(cls)


def disagreement(G, n_shuffle=1000):
    """Control 5. Reader prediction on a held-out trial = majority of its predictions (frac > .5 means it predicts the turn
    that was made). A trial is a disagreement when the TI and TD readers differ. Per session: P(error | disagree),
    P(error | agree), log odds ratio (0.5 added to each cell). Nulls: TD predictions shuffled across trials within session
    and task; TD replaced by the tuning-matched-to-TD reader."""
    d = G[G['mode'] == 'within'].pivot_table(index=['sid', 'animal', 'trial', 'task', 'correct'], columns='reader', values='frac').reset_index().dropna(subset=['TI', 'TD', 'matchTD'])
    d['err'] = ~d.correct
    for r in ('TI', 'TD', 'matchTD'):
        d[r + '_ok'] = d[r] > .5

    def per_session(dd, other):
        rows = []
        for (sid, animal), s in dd.groupby(['sid', 'animal']):
            dis = s.TI_ok != s[other]
            if dis.sum() < 5 or (~dis).sum() < 5 or s.err.sum() < 5:
                continue
            a, b, c_, e_ = (dis & s.err).sum(), (dis & ~s.err).sum(), (~dis & s.err).sum(), (~dis & ~s.err).sum()
            rows.append(dict(sid=sid, animal=animal, n=len(s), n_disagree=int(dis.sum()), p_err_disagree=s.err[dis].mean(), p_err_agree=s.err[~dis].mean(),
                             log_or=float(np.log((a + .5) * (e_ + .5) / ((b + .5) * (c_ + .5))))))
        return pd.DataFrame(rows)
    S = per_session(d, 'TD_ok'); Sm = per_session(d, 'matchTD_ok')
    rng = np.random.default_rng(0); null = []
    for _ in range(n_shuffle):
        sh = d.copy(); sh['TD_ok'] = d.groupby(['sid', 'task']).TD_ok.transform(lambda v: rng.permutation(v.to_numpy()))
        s = per_session(sh, 'TD_ok'); null.append((s.p_err_disagree - s.p_err_agree).mean())
    null = np.array(null); obs = (S.p_err_disagree - S.p_err_agree).mean()
    import statsmodels.api as sm
    keep = d[d.sid.isin(S.sid)]
    X = pd.concat([(keep.TI_ok != keep.TD_ok).astype(float).rename('disagree'), pd.get_dummies(keep.sid, dtype=float)], axis=1)
    fit = sm.Logit(keep.err.astype(float), X).fit(disp=0)
    summ = pd.DataFrame([
        dict(comparison='TI vs TD readers', **ST.paired(S.set_index('sid'), 'p_err_disagree', 'p_err_agree', 'P(error | disagree) vs P(error | agree)'),
             mean_log_or=S.log_or.mean(), p_log_or=ST.wsr(S.log_or), shuffle_null_mean=null.mean(), shuffle_null_p=float((1 + (null >= obs).sum()) / (1 + n_shuffle)),
             logit_beta=float(fit.params['disagree']), logit_se=float(fit.bse['disagree']), logit_p=float(fit.pvalues['disagree'])),
        dict(comparison='TI vs matched-to-TD readers (null)', **ST.paired(Sm.set_index('sid'), 'p_err_disagree', 'p_err_agree', 'P(error | disagree) vs P(error | agree)'),
             mean_log_or=Sm.log_or.mean(), p_log_or=ST.wsr(Sm.log_or))])
    return S.assign(comparison='TD'), Sm.assign(comparison='matchTD'), summ, null


def fef():
    f = P.scratch('fef', 'units.parquet')
    if os.path.exists(f):
        U = pd.read_parquet(f)
    else:
        from joblib import Parallel, delayed
        rows = []
        for i, sid in enumerate(RSD.sessions('fef')):
            t1 = time.time()
            out = Parallel(n_jobs=P.N_JOBS, backend='loky')(delayed(E.fef_unit)(sid, i, s, d) for _, s in P.SPLITS for d in (0, 1))
            rows += [r for o in out for r in o]
            if i == 0:
                print(f'  [fef] {sid}: {time.time() - t1:.1f} s -> projected {(time.time() - t1) * 26 / 60:.1f} min', flush=True)
        U = pd.DataFrame(rows); U.to_parquet(f)
    S = U.groupby(['sid', 'animal', 'reader'], as_index=False).agg(acc_saccade=('acc_saccade', 'mean'), acc_pursuit=('acc_pursuit', 'mean'), n_reader=('n_reader', 'mean'))
    S['retained'] = np.where(S.acc_saccade - .5 > .02, (S.acc_pursuit - .5) / (S.acc_saccade - .5), np.nan)
    W = S.pivot(index='sid', columns='reader', values=['acc_saccade', 'acc_pursuit', 'retained'])
    W.columns = [f'{r}_{dict(acc_saccade="cor", acc_pursuit="err", retained="idx")[c]}' for c, r in W.columns]
    W = W.join(S.drop_duplicates('sid').set_index('sid').animal)
    T = [ST.paired(W, 'TI_idx', 'TD_idx', 'retained fraction: TI vs TD'), ST.paired(W, 'TI_idx', 'matchTI_idx', 'retained fraction: TI vs matched-to-TI'),
         ST.paired(W, 'TD_idx', 'matchTD_idx', 'retained fraction: TD vs matched-to-TD'), ST.paired(W, 'TD_err', 'matchTD_err', 'pursuit accuracy: TD vs matched-to-TD'),
         ST.one_sample(W, 'TD_err', .5, 'TD: pursuit accuracy vs 0.5'), ST.one_sample(W, 'TI_err', .5, 'TI: pursuit accuracy vs 0.5')]
    I = []
    for r in R5:
        v, lo, hi = ratio_index(W, r); w = W[[f'{r}_cor', f'{r}_err']].dropna()
        I.append(dict(reader=r, n=len(w), acc_saccade=w[f'{r}_cor'].mean(), acc_pursuit=w[f'{r}_err'].mean(), retained_of_means=v, ci_lo=lo, ci_hi=hi))
    return S, pd.DataFrame(T), pd.DataFrame(I)


def main():
    os.makedirs(P.RESULTS, exist_ok=True)
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
    save = lambda df, n: df.to_csv(os.path.join(P.RESULTS, n + '.csv'), index=False)
    J = {}
    show = ['mode', 'task', 'test', 'n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_sessions']
    for variant in ('main', 'switch', 'correct_labels'):
        G, N, info = run_variant(variant); J[variant] = info
        A = with_mean(E.accuracies(G))
        sfx = '' if variant == 'main' else f'_{variant}'
        save(A, 'accuracies' + sfx)
        for mode in (('within', 'across') if variant == 'main' else ('within',)):
            T, I = tests(A, mode); save(T, f'tests_{mode}{sfx}'); save(I, f'index_{mode}{sfx}')
            print(f'\n══ {variant} · {mode} ══'); print(I.round(3).to_string(index=False))
            print(T[~T.test.str.contains('vs 0.5') | T.test.str.startswith(('TD', 'TI'))][show].round(4).to_string(index=False))
        if variant == 'main':
            inv = pd.read_csv(os.path.join(P.RESULTS, 'inventory_trials.csv'))
            NN, NT, RHO, CLS = per_neuron(N, inv)
            save(NN, 'neurons'); save(NT, 'neurons_by_task'); save(RHO, 'neuron_spearman'); save(CLS, 'neuron_class_tests')
            print('\n══ per neuron ══'); print(RHO.drop(columns='per_animal').round(4).to_string(index=False))
            print(CLS[['task', 'test', 'n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p']].round(4).to_string(index=False))
            S, Sm, DS, null = disagreement(G)
            save(pd.concat([S, Sm]), 'disagreement_sessions'); save(DS, 'disagreement'); np.save(os.path.join(P.RESULTS, 'disagreement_null.npy'), null)
            print('\n══ disagreement ══'); print(DS.drop(columns='per_animal').round(4).T.to_string())
            # switch distribution of error vs correct trials (is there anything to match?)
            t = G[(G.reader == 'TI') & (G['mode'] == 'within')]
            sw = t.groupby(['sid', 'animal', 'correct']).since_switch.mean().unstack().rename(columns={True: 'correct', False: 'error'}).reset_index().set_index('sid')
            save(sw.reset_index(), 'since_switch_sessions'); J['since_switch'] = {k: v for k, v in ST.paired(sw, 'error', 'correct', 'trials since switch: error vs correct').items() if k != 'per_animal'}
            print('\ntrials since switch, error vs correct:', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in J['since_switch'].items()})
        del G, N; gc.collect()
    FS, FT, FI = fef(); save(FS, 'fef_sessions'); save(FT, 'fef_tests'); save(FI, 'fef_index')
    print('\n══ FEF ══'); print(FI.round(3).to_string(index=False)); print(FT[['test', 'n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p']].round(4).to_string(index=False))
    json.dump(J, open(os.path.join(P.HERE, 'summary.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
