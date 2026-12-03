"""Q5 — timing: is task information present before choice information?

    python -m analysis.reuse_separation.run_q5 [--smoke]

Steps: (1) FEF target-onset-locked binned counts from the raw session files (lib/fef_target.py; verified against the
stored pre-target counts), (2) per-session time-resolved arrays (lib/timeres.build_*), (3) time-resolved decoding with
200 label shuffles (lib/timeres.session_job), (4) cluster-based permutation latencies and the paired latency test.

Latencies are measured on segment 0 (mouse: stimulus-onset-locked; FEF: target-onset-locked), where the pre-stimulus
period is on the axis. A session without a significant cluster in that segment has no latency (counted, not imputed).

Outputs (results/): q5_curves.csv (mean and hierarchical-bootstrap band per species, set, quantity, window),
q5_latency_sessions.csv, q5_tests.csv.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from analysis.reuse_separation.lib import cli, data, labels as LB, paths as P, stats as ST, timeres as TR


def build_inputs(args):
    sids = cli.sids(args) or {t: data.sessions(t) for t in P.SPECIES}
    T = {}
    from analysis.reuse_separation.lib import fef_target as FT
    t0 = time.time()
    res = Parallel(n_jobs=min(4, len(sids['fef'])), backend='loky')(delayed(FT.extract_session)(FT.path_for(s)) for s in sids['fef'])
    T['fef_target_extract_s'] = time.time() - t0
    T['fef_target_per_probe_s'] = {r[0]: round(r[1], 1) for rr in res for r in rr}
    t0 = time.time()
    Parallel(n_jobs=min(4, len(sids['mouse'])), backend='loky')(delayed(TR.build_mouse)(s, args.overwrite) for s in sids['mouse'])
    T['mouse_build_s'] = time.time() - t0
    t0 = time.time()
    Parallel(n_jobs=min(8, len(sids['fef'])), backend='loky')(delayed(TR.build_fef)(s, args.overwrite) for s in sids['fef'])
    T['fef_build_s'] = time.time() - t0
    T['mouse_align_check_max'] = float(np.nanmax([TR.load('mouse', s)['align_check'] for s in sids['mouse']]))
    return T


def latencies(T):
    rows = []
    for (tag, sid, animal), d in T.groupby(['tag', 'sid', 'animal'], sort=False):
        N = TR.load_null(tag, sid); t, seg = N['t'], N['seg']
        r = dict(tag=tag, sid=sid, animal=animal)
        for name, metric, key in (('TD', 'acc_task', 'null_TD_task'), ('full', 'acc_choice', 'null_full_choice')):
            c = d[(d.set == name) & (d.metric == metric)].sort_values('w')
            for s in (0, 1):
                m = seg == s; lab = f'{"task_TD" if name == "TD" else "choice_full"}_seg{s}'
                if len(c) != len(t) or N[key].shape[0] == 0:
                    r[f'lat_{lab}'] = np.nan; r[f'has_{lab}'] = False; continue
                L = ST.cluster_latency(c.value.to_numpy()[m], N[key][:, m], t[m])
                r[f'lat_{lab}'], r[f'p_{lab}'], r[f'has_{lab}'] = L['latency'], L['p'], True
                r[f'first_window_sig_{lab}'] = bool(np.isfinite(L['latency']) and L['latency'] == t[m][0])
        rows.append(r)
    return pd.DataFrame(rows)


def curves(T):
    rows = []
    for (tag, name, metric, w), d in T.groupby(['tag', 'set', 'metric', 'w'], sort=False):
        lo, hi = ST.hier_boot_ci(d.value, d.animal, n_boot=1000)
        rows.append(dict(tag=tag, set=name, metric=metric, w=w, t=d.t.iloc[0], seg=d.seg.iloc[0], n=len(d), mean=d.value.mean(), lo=lo, hi=hi))
    return pd.DataFrame(rows)


def tests(L):
    rows = []
    for tag, d in L.groupby('tag', sort=False):
        d = d.set_index('sid')
        for s in (0, 1):
            a, b = f'lat_task_TD_seg{s}', f'lat_choice_full_seg{s}'
            if a not in d:
                continue
            both = d[[a, b, 'animal']].dropna()
            r = ST.paired(both, a, b, f'latency: task in TD − choice in full group (segment {s})', sign=-1) if len(both) else dict(test='latency', n=0)
            rows.append(dict(tag=tag, segment=s, primary=s == 0, n_sessions=int(d[f'has_task_TD_seg{s}'].sum()),
                             n_task_sig=int(d[a].notna().sum()), n_choice_sig=int(d[b].notna().sum()),
                             n_task_sig_first_window=int(d.get(f'first_window_sig_task_TD_seg{s}', pd.Series(dtype=bool)).fillna(False).sum()),
                             n_task_only=int((d[a].notna() & d[b].isna()).sum()), n_choice_only=int((d[a].isna() & d[b].notna()).sum()), **r))
    return pd.DataFrame(rows)


def main():
    args = cli.parse(__doc__)
    LB.build_all()
    tb = build_inputs(args)
    T, wall = TR.run(sids=cli.sids(args), n_jobs=args.n_jobs, overwrite=args.overwrite)
    cli.log_timing(args, 'timeres', wall, cli.job_seconds(T), extra=dict(inputs=tb, n_shuffle=TR.N_SHUFFLE))
    L = latencies(T); C = curves(T); TT = tests(L)
    cli.save(args, 'q5_curves.csv', C); cli.save(args, 'q5_latency_sessions.csv', L); cli.save(args, 'q5_tests.csv', TT)
    print(f'\nQ5 — inputs {tb}\n     decoding wall {wall:.0f} s')
    piv = C[C.metric.isin(['acc_task', 'acc_xor', 'acc_choice', 'task_heldout']) & C.set.isin(['TD', 'TI', 'full', 'context'])]
    cli.show(piv.pivot_table(index=['tag', 'seg', 't'], columns=['set', 'metric'], values='mean').round(3).reset_index(), n=140)
    cli.show(L); cli.show(TT)


if __name__ == '__main__':
    main()
