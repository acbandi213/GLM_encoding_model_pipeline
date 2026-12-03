"""Scratch: Figure S4 monkey panels when the smallest TI / TD population allowed is lowered from 6 (sandbox setting min_units).
Every table is computed by the sandbox runner under its own settings hash (new cache folders; the paper cache at min_units = 6 is untouched)."""
import os, sys, time
import matplotlib; matplotlib.use('Agg')
import numpy as np, pandas as pd
from scipy.stats import linregress, wilcoxon
ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + '/paper_figures')
from analysis.sandbox import sandbox as sb
from windows import PAPER_WINDOW
HERE = os.path.dirname(os.path.abspath(__file__)); FEF = 'Macaque FEF — hemifield'
mk = lambda k: sb.settings(mode='full', window=PAPER_WINDOW, sn_method='fast', sn_weights=None, gate=None, index='snCCGP',
                           rule=('bins', {'Mouse PPC — choice': 2, 'Macaque FEF — hemifield': 1}), n_bins={'Mouse PPC — choice': 10, 'Macaque FEF — hemifield': 5},
                           norm='zctx', axis='meandiff', min_units=k, n_per_bin={'Mouse PPC — choice': 10, 'Macaque FEF — hemifield': 6})
sb.init(os.path.join(ROOT, 'figures', 'scratch', 'Fig4_td_preferred_task', 'v5') + '/', window=PAPER_WINDOW)
T = pd.read_csv(HERE + '/td_pref_v6.csv'); T = T[T.pref_def == 'acc']; rows = []
for k in [int(a) for a in sys.argv[1:]] or [6, 5, 4, 3, 2]:
    t0 = time.time(); S = mk(k); L = sb.label_table(S, verbose=False)
    C = sb.three_point(L, S); H = sb.heterogeneity(L, S); W = sb.sweep(L, S)
    for name in sb.SESS_OF:
        P = C[C.dataset == name].pivot(index='sid', columns='pop', values='within_cd').dropna(); cs = set(P.index); an = pd.Series({s: sb.SESS_OF[name][s]['animal'] for s in cs}).value_counts().to_dict()
        r = dict(dataset=sb.SHORT[name], floor=k, sessions=len(cs), animals=str(an), TD=P.TD.mean(), rand=P['random'].mean(), TI=P.TI.mean(), p_TD_rand=wilcoxon(P.TD - P['random']).pvalue, p_TI_rand=wilcoxon(P.TI - P['random']).pvalue)
        t = T[(T.dataset == name) & (T[['n_ti', 'n_td']].min(1) >= k)].groupby('sid')[['w_pref', 'w_non']].mean(); t = t[t.index.isin(cs)]
        r.update(pref=t.w_pref.mean(), non=t.w_non.mean(), p_pref=wilcoxon(t.w_pref - t.w_non).pvalue, n_pref=len(t))
        h = H[(H.dataset == name) & (H.design == 'neuron_split') & H.sid.isin(cs)].dropna(subset=['pct_TI', 'pct_TD', 'within_cd'])
        for c in ('TD', 'TI'): lr = linregress(h[f'pct_{c}'], h.within_cd); r[f'r_pct{c}'] = lr.rvalue; r[f'p_pct{c}'] = lr.pvalue
        r['n_ab'] = len(h)
        SL = sb.sweep_slopes(W[(W.dataset == name) & W.sid.isin(cs)])
        for c in ('TD', 'TI'): v = SL[SL.cls == c].slope_within.dropna(); r[f'sweep{c}'] = v.mean(); r[f'p_sweep{c}'] = wilcoxon(v).pvalue; r[f'n_sweep{c}'] = len(v)
        rows.append(r)
    print('floor', k, round(time.time() - t0), 's', flush=True)
R = pd.DataFrame(rows); R.to_csv(HERE + '/td_pref_v8_floor.csv', index=False)
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40); print(R.round(4).to_string(index=False))
