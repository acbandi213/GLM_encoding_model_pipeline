"""Fig4 three-point when the choice-selectivity gate is computed on ALL trials (so it holds on the decode half too):
shuffle p<0.05, tuned on both halves, GLM choice dFDE top half (mouse). Labels = quartiles among gated neurons on the label half."""
import os, sys, runpy, numpy as np, pandas as pd
ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
fig_dir = ROOT + '/figures/scratch/Fig4_td_preferred_task/'
G = runpy.run_path(ROOT + '/analysis/paper/setup_population.py', init_globals={'fig_dir': fig_dir})
globals().update({k: v for k, v in G.items() if not k.startswith('__')})
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from td_pref_test import cd_decode_ctx, OUT, SEEDS, DIRS, COMP_NORM, SID_IX
from joblib import Parallel, delayed
pd.set_option('display.width', 250)
C = pd.read_csv(os.path.join(OUT, 'gate_census.csv'))
GATES = {'all: shuffle p<0.05': C.p_shuffle < .05, 'all: both halves wmax>=0.55': (C.wmaxA >= .55) & (C.wmaxB >= .55), 'all: wmax>=0.60': C.wmax >= .60,
         'mouse GLM dFDE top half': C.delta_choice >= C[C.dataset.str.startswith('Mouse')].delta_choice.median()}
KEEP = {g: set(zip(C.dataset[m], C.sid[m], C.col[m])) for g, m in GATES.items()}

def label_rows(name, sid, seed):
    e = SESS_OF[name][sid]; g = np.asarray(e['group'], int); A, B = make_halves(e['y'], e['ctx'], seed=seed); rows = []
    for lh, dh in DIRS:
        ml = A if lh == 'A' else B
        M = sn._decode_matrix(e['X'][ml][:, g].astype(float), e['y'][ml].astype(int), e['ctx'][ml].astype(int), method='fast')
        rows.append(pd.DataFrame(dict(dataset=name, sid=sid, seed=seed, dir=f'{lh}>{dh}', col=g, snCCGP=np.nanmean([M['1_2'], M['2_1']], 0))))
    return rows
LAB = pd.concat([r for rr in Parallel(n_jobs=-1)(delayed(label_rows)(n, s, sd) for n in SESS_OF for s in SESS_OF[n] for sd in SEEDS) for r in rr], ignore_index=True)
LAB = LAB[np.isfinite(LAB.snCCGP)]

def dec(name, sid, seed, lab, gname):
    e = SESS_OF[name][sid]; A, B = make_halves(e['y'], e['ctx'], seed=seed); out = []
    rng = np.random.default_rng(13_000_003 + 1_009 * seed + SID_IX[name][sid])
    for lh, dh in DIRS:
        md = B if lh == 'A' else A; L = lab[(lab.sid == sid) & (lab.seed == seed) & (lab.dir == f'{lh}>{dh}')]
        gg = L.col.values; ti = L[L.cls == 'TI'].col.values; td = L[L.cls == 'TD'].col.values; n = min(len(ti), len(td))
        if n < MIN_UNITS: continue
        Xd, yd, cd = prep(e['X'][md], e['ctx'][md], COMP_NORM), e['y'][md], e['ctx'][md]
        for pop, pool in (('TI', ti), ('TD', td), ('random', gg)):
            draws = [pool if len(pool) == n else rng.choice(pool, n, replace=False) for _ in range(N_DRAWS_CLS)]
            res = _mean_res([cd_decode_ctx(Xd[:, d_], yd, cd, seed=42 + i) for i, d_ in enumerate(draws)])
            if res: out.append(dict(gate=gname, dataset=name, sid=sid, seed=seed, dir=f'{lh}>{dh}', pop=pop, n_units=n, n_gated=len(gg), within=.5 * (res['within_1'] + res['within_2']), across=.5 * (res['across_1to2'] + res['across_2to1'])))
    return out
ALL = []
for gname, keep in KEEP.items():
    lab = LAB[[(d, s, c) in keep for d, s, c in zip(LAB.dataset, LAB.sid, LAB.col)]].copy(); lab['cls'] = 'Int'
    for (name, seed, d), gg in lab.groupby(['dataset', 'seed', 'dir']):
        hi, lo = gg.snCCGP.quantile(.75), gg.snCCGP.quantile(.25); lab.loc[gg.index, 'cls'] = np.where(gg.snCCGP >= hi, 'TI', np.where(gg.snCCGP <= lo, 'TD', 'Int'))
    names = [n for n in SESS_OF if not (gname.startswith('mouse') and 'FEF' in n)]
    ALL += [r for rr in Parallel(n_jobs=-1)(delayed(dec)(n, s, sd, lab[lab.dataset == n], gname) for n in names for s in SESS_OF[n] for sd in SEEDS) for r in rr]
D = pd.DataFrame(ALL); D.to_csv(os.path.join(OUT, 'gate_three_point_alltrials.csv'), index=False)
PS = D.groupby(['gate', 'dataset', 'sid', 'pop'])[['within', 'across', 'n_units', 'n_gated']].mean().reset_index(); PS.to_csv(os.path.join(OUT, 'gate_three_point_alltrials_sessions.csv'), index=False)
print('=== Fig4 three-point, gate computed on ALL trials, quartiles among gated neurons on the label half (per-session means) ===')
print(PS.groupby(['gate', 'dataset', 'pop'])[['within', 'across', 'n_units', 'n_gated']].mean().round(3))
for (gt, name), d in PS.groupby(['gate', 'dataset']):
    W = d.pivot(index='sid', columns='pop', values='within').dropna(); Wa = d.pivot(index='sid', columns='pop', values='across').dropna()
    print(f'{gt} | {name.split(" — ")[0]}: within TD-random {(W.TD - W.random).mean():+.3f} p={wsr(W.TD, W.random):.2g} | TI-random {(W.TI - W.random).mean():+.3f} p={wsr(W.TI, W.random):.2g} || across TD-random {(Wa.TD - Wa.random).mean():+.3f} p={wsr(Wa.TD, Wa.random):.2g} | TI-random {(Wa.TI - Wa.random).mean():+.3f} p={wsr(Wa.TI, Wa.random):.2g}  n={len(W)}')
