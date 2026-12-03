"""Phase 1 — gate. Reproduces the audited numbers and validates this analysis' own code path.

    python -m analysis.adapted_methods.run_gate [--skip-fig2]

Writes results/gate_table.csv (the table shown at STOP 1), results/gate_new_path_sessions.csv,
results/gate_new_path_sets.csv, results/gate_fig2_sessions.csv and results/gate_summary.json.

Three different things are checked, because the gate table of the prompt mixes two pipelines:
  1. Figure 4 three-point (choice-neuron group, decode half, 10 splits x 2 directions): the notebook's own code.
  2. Figure 2 population accuracy and axis cosine (ALL neurons, Figure 2 loader / window / normalisation): the paper's
     own setup_fig2. This is not a code path of the new analyses; its choice-group equivalent (cd_decode on the whole
     group, decode half) is reproduced beside it.
  3. This analysis' code path (shared cache -> canonical split -> lib/readout.py): identical to the notebook's rows of
     that split-direction when given the notebook's neuron draws, and its own-draw numbers for the record.
"""
from __future__ import annotations

import argparse
import json
import time

from analysis.adapted_methods.lib import paths as P                         # first
import numpy as np                                                          # noqa: E402
import pandas as pd                                                         # noqa: E402

from analysis.adapted_methods.lib import gate as GT                         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-fig2', action='store_true')
    a = ap.parse_args()
    T = {}
    rows = []
    t0 = time.time()

    # 1. Figure 4 three-point, the notebook's own code on all 20 split-directions
    (T3, S3, COMP3), T['reference_s'] = GT.timed(GT.reference)
    for tag in P.SPECIES:
        ref = S3[(S3.dataset == P.SPECIES[tag]) & (S3.y == 'across_cd')].iloc[0]
        for p in ('TD', 'random', 'TI', 'n'):
            q = 'three-point n sessions' if p == 'n' else f'three-point across {p}'
            aud = GT.AUDITED[(tag, q)]; got = float(ref[p])
            rows.append(dict(species=tag, quantity=q, target=aud, reproduced=got, diff=got - aud, tol=0 if p == 'n' else GT.TOL,
                             code_path="notebook's three_point_job, 10 splits x 2 directions, its 5 draws"))

    # 2. choice-group population numbers, the paper's cd_decode, all 20 split-directions
    (Tg, Sg), T['group_s'] = GT.timed(GT.group_level)
    for tag in P.SPECIES:
        d = Sg[Sg.tag == tag]
        for q, col in (('group within', 'pipe_within'), ('group across', 'pipe_across'), ('group cosine', 'pipe_cos')):
            ref = GT.GROUP_REF[(tag, q)]; got = float(d[col].mean())
            rows.append(dict(species=tag, quantity=q + ' (choice neurons, decode half)', target=ref, reproduced=got, diff=got - ref, tol=GT.TOL,
                             code_path='cd_decode on the whole group, 10 splits x 2 directions'))
        ref = GT.GROUP_REF[(tag, 'group n sessions')]
        rows.append(dict(species=tag, quantity='group n sessions', target=ref, reproduced=float(len(d)), diff=float(len(d) - ref), tol=0,
                         code_path='group >= 12 neurons and >= 8 trials per task x side'))

    # 3. this analysis' code path
    (Sn, Rn), T['new_path_s'] = GT.timed(GT.new_path)
    rc, M = GT.rowcheck(Rn, T3)
    Sn.to_csv(P.results('gate_new_path_sessions.csv'), index=False); Rn.to_csv(P.results('gate_new_path_sets.csv'), index=False)
    own = GT.three_point(Rn, 'own').set_index('tag'); pap = GT.three_point(Rn, 'paper').set_index('tag')
    own_w = GT.three_point(Rn, 'own', 'within').set_index('tag')
    for tag in P.SPECIES:
        for p in ('TD', 'random', 'TI'):
            aud = GT.AUDITED[(tag, f'three-point across {p}')]
            rows.append(dict(species=tag, quantity=f'canonical split: three-point across {p}', target=aud, reproduced=float(own.loc[tag, p]),
                             diff=float(own.loc[tag, p]) - aud, tol=np.nan,
                             code_path=f'shared cache + lib/readout, split 7 A>B, own 50 draws (notebook draws: {pap.loc[tag, p]:.4f})'))
        rows.append(dict(species=tag, quantity='canonical split: three-point n sessions', target=GT.AUDITED[(tag, 'three-point n sessions')],
                         reproduced=float(own.loc[tag, 'n']), diff=float(own.loc[tag, 'n']) - GT.AUDITED[(tag, 'three-point n sessions')], tol=np.nan,
                         code_path='one split-direction (the audited n is the union over 20)'))
        if 'matchTD' in own:
            rows.append(dict(species=tag, quantity='canonical split: across, tuning-matched to TD', target=np.nan, reproduced=float(own.loc[tag, 'matchTD']),
                             diff=np.nan, tol=np.nan, code_path='own 50 draws; matched on label-half |d\'| and activity'))
        d = Sn[(Sn.tag == tag) & Sn.decodable & (Sn.n_group >= P.MIN_GROUP)]
        for q, col in (('group within', 'full_within'), ('group across', 'full_across'), ('group cosine', 'full_cos')):
            ref = GT.GROUP_REF[(tag, q)]; got = float(d[col].mean())
            rows.append(dict(species=tag, quantity=f'canonical split: {q}', target=ref, reproduced=got, diff=got - ref, tol=np.nan,
                             code_path=f'shared cache + lib/readout, split 7 decode half B, n = {len(d)}'))

    # 4. Figure 2 all-neuron numbers, the paper's own setup
    if not a.skip_fig2:
        (F2, h2), T['fig2_s'] = GT.timed(GT.fig2)
        F2.to_csv(P.results('gate_fig2_sessions.csv'), index=False)
        for tag in P.SPECIES:
            s = F2[F2.species == tag]
            for q, col in (('population within (Fig 2, all neurons)', 'within'), ('population across (Fig 2, all neurons)', 'across'),
                           ('coding-direction cosine (Fig 2, all neurons)', 'cos_across')):
                aud = GT.AUDITED[(tag, q)]; got = float(s[col].mean())
                rows.append(dict(species=tag, quantity=q, target=aud, reproduced=got, diff=got - aud, tol=GT.TOL,
                                 code_path=f'setup_fig2.py + pg_alignment, n = {len(s)} sessions'))
    else:
        h2 = None

    G = pd.DataFrame(rows)
    G['pass'] = np.where(G.tol.isna(), '', np.where(G['diff'].abs() <= G.tol + 1e-9, 'yes', 'NO'))
    G.to_csv(P.results('gate_table.csv'), index=False)
    T['total_s'] = time.time() - t0
    summ = dict(timings=T, rowcheck=rc, readout_vs_cd_decode=dict(max_d_within=float(Sn.d_within.max()), max_d_across=float(Sn.d_across.max()),
                                                                  max_d_cos=float(Sn.d_cos.max()), n_sessions=int(Sn.d_across.notna().sum())),
                source_hash=dict(P.RSD.meta()['source_hash']), fig2_hash=h2,
                split=dict(mode=P.SPLIT_MODE, seed=P.SPLIT_SEED, label=P.LABEL_HALF, decode=P.DECODE_HALF),
                all_pass=bool((G['pass'] != 'NO').all()))
    with open(P.results('gate_summary.json'), 'w') as fh:
        json.dump(summ, fh, indent=1)
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 90)
    print(G.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
