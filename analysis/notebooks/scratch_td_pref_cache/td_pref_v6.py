"""Scratch (2026-11-10): TD-only within-task decoding in the preferred vs non-preferred task, using every session that has TD neurons.
Same paper setting as figure_s4.ipynb. For each split and direction: TD labels and each TD neuron's preferred task come from the LABEL
half; on the DECODE half, for each task c, ALL TD neurons that prefer c form one population (no subsampling, no TI requirement) that is
scored within c (preferred) and within the other task (non-preferred), 5-fold cross-validated.
Preferred-task definitions compared (all on the label half only):
    acc     higher cross-validated single-neuron choice accuracy (the w1 / w2 that also enter the neuron's index)
    dprime  larger |d'| between left and right choices
    act     higher mean activity in the window
Output: td_pref_v6.csv (one row per session, split, direction, definition, preferred task) and td_pref_v6_defs.csv (per-neuron agreement)."""
import os, sys, time
import numpy as np, pandas as pd
ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + '/paper_figures')
from joblib import Parallel, delayed
from analysis.sandbox import sandbox as sb
from windows import PAPER_WINDOW
OUT = os.path.dirname(os.path.abspath(__file__))

def dprime(X, y):
    a, b = X[y == 1], X[y == 0]; s = np.sqrt(.5 * (a.var(0) + b.var(0))); s[s == 0] = np.inf
    return np.abs(a.mean(0) - b.mean(0)) / s

def job(name, sid, seed, e, six, Ls, S):
    rows, defs = [], []
    A, B = sb.make_halves(e['y'], e['ctx'], seed=seed, mode=S['halves'])
    for d, ti, td, g, Xd, yd, cd, _ in sb.split_setup(e, seed, Ls, S):
        if len(td) == 0: continue
        lab = Ls[Ls.half == d[0]].set_index('col'); rng = np.random.default_rng([32, seed, six, d[0] == 'A'])
        m = A if d[0] == 'A' else B; X = np.asarray(e['X'][m][:, td], float); c_, y_ = e['ctx'][m], e['y'][m]
        V = {'acc': (lab.w1.reindex(td).to_numpy(), lab.w2.reindex(td).to_numpy()),
             'dprime': (dprime(X[c_ == 1], y_[c_ == 1]), dprime(X[c_ == 2], y_[c_ == 2])),
             'act': (X[c_ == 1].mean(0), X[c_ == 2].mean(0)),
             'fde': (e['fde'][td, 0], e['fde'][td, 1])}                 # GLM test FDE of the full model in each task (one value per neuron, all trials)
        P = {}
        for k, (v1, v2) in V.items():
            tie = v1 == v2; P[k] = np.where(v1 > v2, 1, 2)
            if k == 'acc': P[k] = np.where(tie, np.where(V['dprime'][0] >= V['dprime'][1], 1, 2), P[k]); ntie = int(tie.sum())   # accuracy ties -> the larger |d'|
        defs.append(dict(dataset=name, sid=sid, seed=seed, dir=d, n_td=len(td), n_tie_acc=ntie, agree_acc_dprime=float((P['acc'] == P['dprime']).mean()), agree_acc_act=float((P['acc'] == P['act']).mean()), agree_acc_fde=float((P['acc'] == P['fde']).mean()), share_task1_fde=float((P['fde'] == 1).mean()), fde_nan=int(np.isnan(e['fde'][td]).any(1).sum()),
                         share_task1_acc=float((P['acc'] == 1).mean())))
        for k, pref in P.items():
            for c in (1, 2):
                cols = td[pref == c]
                if len(cols) < 1: continue
                r = sb.cd_decode(Xd[:, cols], yd, cd, S, seed=42)
                if r is None: continue
                rows.append(dict(dataset=name, sid=sid, seed=seed, dir=d, pref_def=k, task=c, n_units=len(cols), n_td=len(td), n_ti=len(ti), w_pref=r[f'within_{c}'], w_non=r[f'within_{3 - c}']))
    return rows, defs

if __name__ == '__main__':
    S = sb.settings(mode='full', window=PAPER_WINDOW, sn_method='fast', sn_weights=None, gate=None, index='snCCGP',
                    rule=('bins', {'Mouse PPC — choice': 2, 'Macaque FEF — hemifield': 1}), n_bins={'Mouse PPC — choice': 10, 'Macaque FEF — hemifield': 5},
                    norm='zctx', axis='meandiff', min_units=6, n_per_bin={'Mouse PPC — choice': 10, 'Macaque FEF — hemifield': 6})
    sb.init(os.path.join(ROOT, 'figures', 'scratch', 'Fig4_td_preferred_task', 'v5') + '/', window=S['window'])
    L = sb.label_table(S, verbose=False); t0 = time.time()
    NS = sb.NS                                    # per-task test FDE of the full GLM, one row per data column
    for sid, e in sb.SESS_OF['Mouse PPC — choice'].items():
        mouse, date = sid.split('_', 1); full = NS['load_pkl'](os.path.join(NS['BASE_DATA_PATH'], mouse, date, 'GLM_uni_results'), 'glm_uni_full.pkl')
        e['fde'] = np.stack([np.asarray(full['test_frac_dev_per_ctx'][1], float), np.asarray(full['test_frac_dev_per_ctx'][2], float)], 1); assert len(e['fde']) == e['X'].shape[1]
    LES = NS['LES']
    for sid, e in sb.SESS_OF['Macaque FEF — hemifield'].items():
        e['fde'] = np.full((e['X'].shape[1], 2), np.nan)
        for p, u, f1, f2 in zip(LES.unit_key, LES.neuron_idx, LES.fde_ctx1, LES.fde_ctx2):
            if p.rsplit('_', 1)[0] == sid and (p, u) in NS['COL']: e['fde'][NS['COL'][(p, u)]] = (f1, f2)
    jobs = [(n, s, sd, sb.SESS_OF[n][s], sb.SID_IX[n][s], L[(L.dataset == n) & (L.sid == s) & (L.seed == sd)], S) for n in sb.SESS_OF for s in sb.SESS_OF[n] for sd in range(S['splits'])]
    out = Parallel(n_jobs=-1)(delayed(job)(*j) for j in jobs)
    T = pd.DataFrame([r for rr, _ in out for r in rr]); T['animal'] = [sb.SESS_OF[n][s]['animal'] for n, s in zip(T.dataset, T.sid)]
    T.to_csv(os.path.join(OUT, 'td_pref_v6.csv'), index=False); pd.DataFrame([r for _, dd in out for r in dd]).to_csv(os.path.join(OUT, 'td_pref_v6_defs.csv'), index=False)
    C5 = sb.three_point(L, S); C5.to_csv(os.path.join(OUT, 'td_pref_v6_three_point.csv'), index=False)      # the cached Fig. S4 d / j table, for the layout preview
    print(len(T), 'rows', round(time.time() - t0), 's')
