"""Follow-up: (a) single-neuron accuracy on the DECODE half in the preferred context, by class; trial counts.
(b) TD decoded in preferred task, restricted to tuned TD (label-half max(w) >= GATE) and a tuning-matched random control."""
import os, sys, runpy, numpy as np, pandas as pd
ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
fig_dir = ROOT + '/figures/scratch/Fig4_td_preferred_task/'
G = runpy.run_path(ROOT + '/analysis/paper/setup_population.py', init_globals={'fig_dir': fig_dir})
globals().update({k: v for k, v in G.items() if not k.startswith('__')})
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from td_pref_test import cd_decode_ctx, labels, OUT, SEEDS, DIRS, GATE, COMP_NORM, SID_IX
from joblib import Parallel, delayed
pd.set_option('display.width', 250)

# (a) single-neuron accuracy in the preferred context on the decode half
N = pd.read_csv(os.path.join(OUT, 'neurons.csv'))
N['w_pref_label'] = np.where(N.pref == 1, N.w1, N.w2); N['w_pref_dec'] = np.where(N.pref == 1, N.w1_dec, N.w2_dec)
N['w_non_dec'] = np.where(N.pref == 1, N.w2_dec, N.w1_dec); N['wmax_label'] = N[['w1', 'w2']].max(1)
print('=== single-neuron accuracy, DECODE half, in the context preferred on the LABEL half (mean over neurons) ===')
print(N.groupby(['dataset', 'cls'])[['w_pref_label', 'w_pref_dec', 'w_non_dec']].mean().round(3))
N['tuned'] = N.wmax_label >= GATE
print('\n-- same, tuned TD only (label-half max(w1,w2) >= 0.55) vs tuned others --')
print(N[N.tuned].groupby(['dataset', 'cls'])[['w_pref_label', 'w_pref_dec', 'w_non_dec']].mean().round(3))
print('\ntrials per session (median): ', {name: int(np.median([len(e['y']) for e in S.values()])) for name, S in SESS_OF.items()},
      ' per context per half ~', {name: int(np.median([len(e['y']) for e in S.values()]) / 4) for name, S in SESS_OF.items()})

# (b) decoding
def job(name, sid, seed, n_draws=N_DRAWS_CLS):
    e = SESS_OF[name][sid]; g = np.asarray(e['group'], int); A, B = make_halves(e['y'], e['ctx'], seed=seed)
    L = labels(name, seed); L = L[L.sid == sid]; rows = []
    rng = np.random.default_rng(9_000_003 + 1_009 * seed + SID_IX[name][sid])
    for lh, dh in DIRS:
        ml, md = (A, B) if lh == 'A' else (B, A)
        M = sn._decode_matrix(e['X'][ml][:, g].astype(float), e['y'][ml].astype(int), e['ctx'][ml].astype(int), method='fast')
        cl = L[L.half == lh].set_index('col').cls; w = {1: M['1_1'], 2: M['2_2']}; pref = np.where(w[1] >= w[2], 1, 2)
        Xd, yd, cd = prep(e['X'][md], e['ctx'][md], COMP_NORM), e['y'][md], e['ctx'][md]
        isTD = np.array([cl.get(c) == 'TD' for c in g]); isTI = np.array([cl.get(c) == 'TI' for c in g])
        for c in (1, 2):
            pc = pref == c; wc = w[c]
            td_c = np.flatnonzero(isTD & pc); ti_c = np.flatnonzero(isTI & pc); td_ct = np.flatnonzero(isTD & pc & (wc >= GATE))
            n_c = min(len(td_c), len(ti_c))
            if n_c < MIN_UNITS: continue
            pops = {'TD_pref': [td_c if len(td_c) == n_c else rng.choice(td_c, n_c, replace=False) for _ in range(n_draws)],
                    'TI_pref': [ti_c if len(ti_c) == n_c else rng.choice(ti_c, n_c, replace=False) for _ in range(n_draws)],
                    'random': [rng.choice(len(g), n_c, replace=False) for _ in range(n_draws)]}
            # tuning-matched random: for every TD_pref neuron, a non-TD neuron with pref == c and the nearest label-half w_c (without replacement)
            cand = np.flatnonzero(~isTD & pc); draws = []
            for d_ in pops['TD_pref']:
                avail = list(cand); pick = []
                for u in rng.permutation(d_):
                    if not avail: break
                    j = avail[int(np.argmin(np.abs(wc[avail] - wc[u])))]; pick.append(j); avail.remove(j)
                draws.append(np.array(pick, int))
            if all(len(d_) == n_c for d_ in draws): pops['random_matched'] = draws
            if len(td_ct) >= MIN_UNITS:
                nt = min(n_c, len(td_ct)); pops['TD_pref_tuned'] = [td_ct if len(td_ct) == nt else rng.choice(td_ct, nt, replace=False) for _ in range(n_draws)]
            for pop, dr in pops.items():
                res = _mean_res([cd_decode_ctx(Xd[:, g[d_]], yd, cd, seed=42 + i) for i, d_ in enumerate(dr)])
                if res is None: continue
                o = 3 - c
                rows.append(dict(dataset=name, sid=sid, seed=seed, dir=f'{lh}>{dh}', pop=pop, c_pref=c, n_units=len(dr[0]), n_td_c=len(td_c), n_td_ct=len(td_ct),
                                 w_label_mean=float(np.mean([wc[d_].mean() for d_ in dr])), acc_pref=res[f'within_{c}'], acc_nonpref=res[f'within_{o}'],
                                 across_pref_to_non=res[f'across_{c}to{o}']))
    return rows

jobs = [(name, sid, seed) for name in SESS_OF for sid in SESS_OF[name] for seed in SEEDS]
res = Parallel(n_jobs=-1, verbose=0)(delayed(job)(*j) for j in jobs)
D = pd.DataFrame([r for rr in res for r in rr]); D.to_csv(os.path.join(OUT, 'decoding2.csv'), index=False)
PS = D.groupby(['dataset', 'sid', 'pop'])[['acc_pref', 'acc_nonpref', 'across_pref_to_non', 'n_units', 'w_label_mean']].mean().reset_index(); PS.to_csv(os.path.join(OUT, 'pref2_sessions.csv'), index=False)
print('\n=== (b) preferred-task decoding with tuned-only TD and tuning-matched random (per-session means) ===')
print(PS.groupby(['dataset', 'pop'])[['acc_pref', 'acc_nonpref', 'across_pref_to_non', 'n_units', 'w_label_mean']].mean().round(3))
print(PS.groupby(['dataset', 'pop']).sid.nunique())
for name, d in PS.groupby('dataset'):
    for a, b in [('TD_pref', 'random_matched'), ('TD_pref_tuned', 'random'), ('TD_pref_tuned', 'TI_pref'), ('random_matched', 'random')]:
        W = d.pivot(index='sid', columns='pop', values='acc_pref')[[a, b]].dropna()
        print(f'{name}: {a} - {b}: {(W[a]-W[b]).mean():+.3f}  p={wsr(W[a], W[b]):.2g}  n={len(W)}  frac>0 {(W[a]>W[b]).mean():.2f}')
