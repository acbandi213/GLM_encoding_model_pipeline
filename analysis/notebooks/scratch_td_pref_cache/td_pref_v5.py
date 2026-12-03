"""Scratch (2026-11-10): within-task decoding from TD neurons, separately in their preferred and non-preferred task.
Paper setting of figure_s4.ipynb (window pre_2_1, 20 % classes, zctx, coding-direction decoder, 10 splits); nothing in the paper
notebooks or the sandbox cache is changed (the label table is read from the shared cache).

Every choice neuron gets a preferred task on the LABEL half of the trials:
    pref 'acc': the task where its single-neuron choice accuracy is higher (w1 vs w2)
    pref 'act': the task where its mean activity in the window is higher ("the task it is active in")
On the DECODE half, for each task c, size-matched populations are built from neurons that prefer c and scored within c
(preferred), within the other task (non-preferred) and across the two:
    TD_pref     TD neurons that prefer c
    TI_pref     TI neurons that prefer c
    rand_pref   any choice neurons that prefer c (same selection step as TD_pref)
    rand_match  choice neurons that prefer c, matched to the TD draw on the quintile of best-task accuracy
    rand        any choice neurons
    TD_mixed    TD neurons of either preference (the current Fig. S4 d / j population, at the same size)
Output: td_pref_v5_<pref>.csv (one row per session, split, direction, task, population).
"""
import os, sys, time
import numpy as np, pandas as pd
ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + '/paper_figures')
from joblib import Parallel, delayed
from analysis.sandbox import sandbox as sb
from windows import PAPER_WINDOW
OUT = os.path.dirname(os.path.abspath(__file__))
MIN_N = 3                                   # rows are kept down to 3 neurons; the analysis filters on n_units

def job(name, sid, seed, e, six, Ls, S, pref_def):
    rows = []
    A, B = sb.make_halves(e['y'], e['ctx'], seed=seed, mode=S['halves'])
    for d, ti, td, g, Xd, yd, cd, _ in sb.split_setup(e, seed, Ls, S):
        lab = Ls[Ls.half == d[0]].set_index('col'); rng = np.random.default_rng([31, seed, six, d[0] == 'A'])
        w1, w2 = lab.w1.reindex(g).to_numpy(), lab.w2.reindex(g).to_numpy()
        if pref_def == 'acc':
            v1, v2 = w1, w2
        else:                               # mean activity per task on the label half
            m = A if d[0] == 'A' else B; X = np.asarray(e['X'][m][:, g], float); c_ = e['ctx'][m]
            v1, v2 = X[c_ == 1].mean(0), X[c_ == 2].mean(0)
        pref = np.where(v1 > v2, 1, np.where(v2 > v1, 2, rng.integers(1, 3, len(g))))      # ties broken at random
        pref = pd.Series(pref, index=g); wmax = pd.Series(np.fmax(w1, w2), index=g)
        q = pd.Series(pd.qcut(wmax.rank(method='first'), 5, labels=False).to_numpy(), index=g)
        for c in (1, 2):
            o = 3 - c; TDc, TIc, Gc = td[pref[td].to_numpy() == c], ti[pref[ti].to_numpy() == c], g[pref.to_numpy() == c]
            n = min(len(TDc), len(TIc))
            if n < MIN_N: continue
            K = S['draws_cls']; draw = lambda pool: [pool if len(pool) == n else rng.choice(pool, n, replace=False) for _ in range(K)]
            pops = {'TD_pref': draw(TDc), 'TI_pref': draw(TIc), 'rand_pref': draw(Gc), 'rand': draw(g), 'TD_mixed': draw(td)}
            pops['rand_match'] = [np.concatenate([rng.choice(g[(q.to_numpy() == k) & (pref.to_numpy() == c)], int((q[dr] == k).sum()), replace=False) for k in range(5)]) for dr in pops['TD_pref']]
            for pop, draws in pops.items():
                res = sb.mean_res([sb.cd_decode(Xd[:, cc], yd, cd, S, seed=42 + i) for i, cc in enumerate(draws)])
                if res is None: continue
                rows.append(dict(dataset=name, sid=sid, seed=seed, dir=d, task=c, pop=pop, n_units=n, n_TDc=len(TDc), n_TIc=len(TIc), n_td=len(td),
                                 w_pref=res[f'within_{c}'], w_non=res[f'within_{o}'], a_pref_to_non=res[f'across_{c}{o}'], a_non_to_pref=res[f'across_{o}{c}'],
                                 within_cd=res['within_cd'], across_cd=res['across_cd']))
    return rows

if __name__ == '__main__':
    S = sb.settings(mode='full', window=PAPER_WINDOW, sn_method='fast', sn_weights=None, gate=None, index='snCCGP',
                    rule=('bins', {'Mouse PPC — choice': 2, 'Macaque FEF — hemifield': 1}), n_bins={'Mouse PPC — choice': 10, 'Macaque FEF — hemifield': 5},
                    norm='zctx', axis='meandiff', min_units=6, n_per_bin={'Mouse PPC — choice': 10, 'Macaque FEF — hemifield': 6})
    sb.init(os.path.join(ROOT, 'figures', 'scratch', 'Fig4_td_preferred_task', 'v5') + '/', window=S['window'])
    L = sb.label_table(S); L.to_pickle(os.path.join(OUT, 'td_pref_v5_labels.pkl'))
    for name, SS in sb.SESS_OF.items():
        e = next(iter(SS.values())); print(name, 'keys', sorted(e.keys()), 'ctx values', np.unique(e['ctx'], return_counts=True), {k: e[k] for k in e if 'name' in k or 'task' in k})
    for pref_def in sys.argv[1:] or ['acc', 'act']:
        t0 = time.time()
        jobs = [(n, s, sd, sb.SESS_OF[n][s], sb.SID_IX[n][s], L[(L.dataset == n) & (L.sid == s) & (L.seed == sd)], S, pref_def) for n in sb.SESS_OF for s in sb.SESS_OF[n] for sd in range(S['splits'])]
        out = Parallel(n_jobs=-1)(delayed(job)(*j) for j in jobs)
        T = pd.DataFrame([r for rr in out for r in rr]); T['animal'] = [sb.SESS_OF[n][s]['animal'] for n, s in zip(T.dataset, T.sid)]
        T.to_csv(os.path.join(OUT, f'td_pref_v5_{pref_def}.csv'), index=False); print(pref_def, len(T), 'rows', round(time.time() - t0), 's')
