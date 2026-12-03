"""Summaries of td_pref_v5_*.csv (session means, Wilcoxon) and the single-neuron held-out picture from the label table."""
import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
def wsr(a, b):
    d = np.asarray(a) - np.asarray(b); return np.nan if len(d) < 6 or np.allclose(d, 0) else wilcoxon(d).pvalue
POPS = ['TD_mixed', 'TD_pref', 'rand_match', 'rand_pref', 'rand', 'TI_pref']
for pref in ('acc', 'act'):
    T = pd.read_csv(f'td_pref_v5_{pref}.csv')
    for minn in (6, 4):
        print(f'\n===== preference = {pref}, populations of >= {minn} neurons =====')
        t = T[T.n_units >= minn]
        for name, d in t.groupby('dataset', sort=False):
            C = d.groupby(['sid', 'pop'])[['w_pref', 'w_non', 'a_pref_to_non', 'a_non_to_pref', 'within_cd', 'n_units']].mean().unstack('pop').dropna()
            print(f'\n{name}: {len(C)} sessions, mean population size {C["n_units"]["TD_pref"].mean():.1f}; share of rows with task 1 preferred {(d[d["pop"] == "TD_pref"].task == 1).mean():.2f}')
            R = pd.DataFrame({k: C[k][POPS].mean() for k in ('w_pref', 'w_non', 'a_pref_to_non', 'a_non_to_pref', 'within_cd')}).round(3); print(R.to_string())
            w = C['w_pref']; wn = C['w_non']
            print('  p: TD pref vs non-pref %.2g | TD_pref vs rand %.2g | vs rand_pref %.2g | vs rand_match %.2g | vs TI_pref %.2g | vs TD_mixed(within_cd) %.2g' % (
                wsr(w.TD_pref, wn.TD_pref), wsr(w.TD_pref, w['rand']), wsr(w.TD_pref, w.rand_pref), wsr(w.TD_pref, w.rand_match), wsr(w.TD_pref, w.TI_pref), wsr(w.TD_pref, C['within_cd'].TD_mixed)))
            print('  p: TD non-pref vs rand non-pref %.2g | vs rand_match non-pref %.2g | TD non-pref vs 0.5 %.2g | TI pref vs non-pref %.2g | rand_pref pref vs non %.2g' % (
                wsr(wn.TD_pref, wn['rand']), wsr(wn.TD_pref, wn.rand_match), wsr(wn.TD_pref, np.full(len(wn), .5)), wsr(w.TI_pref, wn.TI_pref), wsr(w.rand_pref, wn.rand_pref)))
            if minn == 6:
                bt = d[d['pop'].isin(['TD_pref', 'rand_match', 'TI_pref'])].groupby(['task', 'pop'])[['w_pref', 'w_non']].mean().round(3); bt['n_sess'] = d[d['pop'] == 'TD_pref'].groupby('task').sid.nunique().reindex(bt.index.get_level_values(0)).to_numpy()
                print('  by preferred task:'); print(bt.to_string())

# ── single neurons: class and preferred task from one half, accuracies from the other half ──
L = pd.read_pickle('td_pref_v5_labels.pkl'); L = L[L.seed >= 0]
A = L[L.half == 'A'].set_index(['dataset', 'sid', 'seed', 'col']); B = L[L.half == 'B'].set_index(['dataset', 'sid', 'seed', 'col'])
rows = []
for lab, held in ((A, B), (B, A)):
    ix = lab.index.intersection(held.index); lab, held = lab.loc[ix], held.loc[ix]
    p1 = lab.w1 >= lab.w2
    rows.append(pd.DataFrame(dict(cls=lab.cls, pref_task=np.where(p1, 1, 2), lab_pref=np.where(p1, lab.w1, lab.w2), lab_non=np.where(p1, lab.w2, lab.w1),
                                  held_pref=np.where(p1, held.w1, held.w2), held_non=np.where(p1, held.w2, held.w1), same_pref=(p1 == (held.w1 >= held.w2)),
                                  held_cls=held.cls, tuned_pref=np.where(p1, held.w1, held.w2) >= .55, tuned_non=np.where(p1, held.w2, held.w1) >= .55), index=ix))
N = pd.concat(rows).reset_index()
print('\n===== single neurons: class + preferred task (accuracy) on one half, numbers from the other half; mean over sessions =====')
g = N.groupby(['dataset', 'cls', 'sid'])[['pref_task', 'lab_pref', 'lab_non', 'held_pref', 'held_non', 'same_pref', 'tuned_pref', 'tuned_non']].mean().groupby(['dataset', 'cls']).mean().round(3)
g['pref_task'] = (2 - g['pref_task']).round(2); print(g.rename(columns={'pref_task': 'share_pref_task1'}).to_string())
N.groupby(['dataset', 'sid', 'cls'])[['held_pref', 'held_non', 'same_pref']].mean().reset_index().to_csv('td_pref_v5_single_neuron_sessions.csv', index=False)
