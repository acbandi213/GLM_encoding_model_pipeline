"""Staged runner: computes and caches the tables the notebook plots. `python -m analysis.transfer_extremes.run index`

Stage 'index': per-cell gate + snCCGP for M2, PPC, FEF, human (task) and human (effector), the shuffle-null centres,
and the regression checks against the paper's cached GLM-group index.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

from analysis.transfer_extremes import data_animals, data_human, data_m2, index

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache')
PAPER_INDEX = '/Volumes/Akhil Data/Akhil/ProcessedData/_ti_td_snccgp_dial_cache/{tag}_raw_index.csv'
N_PERM_GATE, N_PERM_NULL = 1000, 200


def load_all():
    """{dataset: {sid: session dict}} plus the context key each dataset is analysed on."""
    M2 = data_m2.m2_sessions()
    PPC, FEF, _ = data_animals.load_animals()
    HS, _, _, _ = data_human.load_human()
    return {'M2': (M2, 'ctx'), 'PPC': (PPC, 'ctx'), 'FEF': (FEF, 'ctx'),
            'Human task': (HS, 'ctx'), 'Human effector': (HS, 'eff')}


def build_index(rebuild=False, verbose=True):
    f_tab, f_null = os.path.join(CACHE, 'cells.parquet'), os.path.join(CACHE, 'nulls.csv')
    if os.path.exists(f_tab) and os.path.exists(f_null) and not rebuild:
        return pd.read_parquet(f_tab), pd.read_csv(f_null)
    D = load_all()
    tabs, nulls = [], []
    for name, (S, key) in D.items():
        t0 = time.time()
        T = index.neuron_table(S, name, ctx_key=key, n_perm=N_PERM_GATE)
        tabs.append(T)
        variants = [('ctx', True)] + ([('ctx_stim', True), ('ctx', False)] if name in ('M2', 'PPC') else [])
        for within, weighted in variants:
            r = index.shuffle_null(S, T, ctx_key=key, within=within, n_perm=N_PERM_NULL, weighted=weighted)
            nulls.append(dict(dataset=name, within=within, weighted=weighted, centre=r['centre'], lo=r['lo'], hi=r['hi'],
                              n_cells=r['n_cells']))
        if verbose:
            print(f'{name}: {len(T):,} cells, {int(T.choice.sum()):,} pass the gate ({T.choice.mean():.1%}); '
                  f'{time.time() - t0:.0f} s')
    T = pd.concat(tabs, ignore_index=True)
    # human effector rows: carry the TASK gate so the same neurons can be compared across task and effector
    ht = T[T.dataset == 'Human task'].set_index(['sid', 'col']).choice.rename('choice_task')
    T = T.join(ht, on=['sid', 'col'])
    os.makedirs(CACHE, exist_ok=True)
    T.to_parquet(f_tab)
    N = pd.DataFrame(nulls)
    N.to_csv(f_null, index=False)
    return T, N


def regression_checks(T):
    """The paper's GLM-group snCCGP (unweighted, all trials) must be reproduced cell for cell."""
    out = []
    for name, tag in (('PPC', 'mouse'), ('FEF', 'fef')):
        ref = pd.read_csv(PAPER_INDEX.format(tag=tag))
        ref = ref[ref.half.astype(str) == 'all']
        mine = T[(T.dataset == name) & T.glm].copy()
        if name == 'PPC':
            mine['sid_ref'] = mine.sid.str.replace('/', '_', n=1)
            mine['col_ref'] = mine.col
        else:   # FEF columns were re-indexed to the QC pool; map back to setup_population's column numbers
            PPC, FEF, _ = data_animals.load_animals()
            mine['sid_ref'] = mine.sid
            mine['col_ref'] = [FEF[s]['cols'][c] for s, c in zip(mine.sid, mine.col)]
        m = mine.merge(ref, left_on=['sid_ref', 'col_ref'], right_on=['sid', 'col'], suffixes=('', '_paper'))
        out.append(dict(dataset=name, n_paper=len(ref), n_matched=len(m),
                        max_abs_diff=float(np.nanmax(np.abs(m.snCCGP_raw - m.snCCGP_paper))),
                        mean_paper=float(ref.snCCGP.mean()), mean_mine=float(m.snCCGP_raw.mean())))
    return pd.DataFrame(out)


def build_heldout(rebuild=False, verbose=True):
    """Held-out single-cell table (gate on one half, score on the other; 10 splits x 2 directions) + survival summary."""
    f_h, f_s = os.path.join(CACHE, 'heldout.parquet'), os.path.join(CACHE, 'survival.csv')
    if os.path.exists(f_h) and os.path.exists(f_s) and not rebuild:
        return pd.read_parquet(f_h), pd.read_csv(f_s)
    D = load_all()
    HS = D['Human task'][0]
    parts = []
    for name, (S, gk, mk) in {'M2': (D['M2'][0], 'ctx', 'ctx'), 'PPC': (D['PPC'][0], 'ctx', 'ctx'),
                              'FEF': (D['FEF'][0], 'ctx', 'ctx'), 'Human task': (HS, 'ctx', 'ctx'),
                              'Human effector': (HS, 'ctx', 'eff')}.items():
        t0 = time.time()
        parts.append(index.heldout_table(S, name, gate_key=gk, measure_key=mk))
        if verbose:
            print(f'held-out {name}: {len(parts[-1]):,} rows ({time.time() - t0:.0f} s)')
    H = pd.concat(parts, ignore_index=True)
    H.to_parquet(f_h)
    rows = []
    for (name, sub), h in survival_sets(H).items():
        cl = 'participant' if name.startswith(('dACC', 'preSMA', 'MFC')) else 'sid'
        rows.append(dict(set=name, **index.survival(h, cluster=cl)))
    S = pd.DataFrame(rows)
    S.to_csv(f_s, index=False)
    return H, S


def survival_sets(H):
    """The populations the figure compares, from the held-out table."""
    same = [f'{m}/{d}' for m, ds in data_m2.PPC_SAME_MICE.items() for d in ds]
    ht, he = H[H.dataset == 'Human task'], H[H.dataset == 'Human effector']
    return {('M2', ''): H[H.dataset == 'M2'], ('PPC', ''): H[H.dataset == 'PPC'],
            ('PPC same mice', ''): H[(H.dataset == 'PPC') & H.sid.isin(same)], ('FEF', ''): H[H.dataset == 'FEF'],
            ('dACC task', ''): ht[ht.region == 'dACC'], ('preSMA task', ''): ht[ht.region == 'preSMA'],
            ('MFC task', ''): ht[ht.region.isin(data_human.MFC)],
            ('dACC effector', ''): he[he.region == 'dACC'], ('preSMA effector', ''): he[he.region == 'preSMA'],
            ('MFC effector', ''): he[he.region.isin(data_human.MFC)]}


def build_population(rebuild=False, verbose=True):
    """Population within / across: animals per session (all cells + N = 100 draws); human pseudopopulation per region
    and factor (12 rotations; paper decoder + NB2 decoder; N = 100 draws; 200-permutation null)."""
    from analysis.transfer_extremes import decode
    f_a, f_h, f_n = (os.path.join(CACHE, f) for f in ('pop_animals.csv', 'pop_human.csv', 'pop_human_null.csv'))
    if all(os.path.exists(f) for f in (f_a, f_h, f_n)) and not rebuild:
        return pd.read_csv(f_a), pd.read_csv(f_h), pd.read_csv(f_n)
    D = load_all()
    A = pd.concat([decode.animal_population(D[k][0], k, N=100, n_draws=50) for k in ('M2', 'PPC', 'FEF')], ignore_index=True)
    A.to_csv(f_a, index=False)
    _, sessions, roles, neurons = data_human.load_human()
    R, Nl = [], []
    for region in ('dACC', 'preSMA', 'MFC'):
        for factor in ('task', 'effector'):
            r, n = decode.human_population(sessions, roles, neurons, region, factor, N=100, n_draws=20, n_perm=200)
            R.append(r); Nl.append(n)
            if verbose:
                print(f'human {region} {factor}: within {r.within.mean():.3f} across {r.across.mean():.3f} '
                      f'(null across {n.groupby("perm").across.mean().mean():.3f})')
    Hh, Hn = pd.concat(R, ignore_index=True), pd.concat(Nl, ignore_index=True)
    Hh.to_csv(f_h, index=False)
    Hn.to_csv(f_n, index=False)
    return A, Hh, Hn


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else 'index'
    if stage in ('index', 'all'):
        T, N = build_index(rebuild='--rebuild' in sys.argv)
        pd.set_option('display.width', 200)
        print(N.to_string(index=False))
        print(regression_checks(T).to_string(index=False))
    if stage in ('heldout', 'all'):
        H, S = build_heldout(rebuild='--rebuild' in sys.argv)
        print(S.round(3).to_string(index=False))
    if stage in ('population', 'all'):
        A, Hh, Hn = build_population(rebuild='--rebuild' in sys.argv)
        print(A.groupby('dataset')[['within', 'across', 'within_N', 'across_N']].mean().round(3))
        print(Hh.groupby(['region', 'factor'])[['cells', 'within', 'across', 'across_auc', 'within_N', 'across_N',
                                                 'nb2_within', 'nb2_across']].mean().round(3))
