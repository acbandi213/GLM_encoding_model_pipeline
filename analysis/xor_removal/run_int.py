"""Removal of intermediate-snCCGP neurons, to set next to the TI and TD removals of run_main.

    python -m analysis.xor_removal.run_int [--smoke] [--n-jobs N] [--overwrite]

Int = group neurons between the TD and TI quartile cuts of snCCGP (cls == 'Int' in the label tables; half of the group).
Same splits, label halves, decode halves, trials ('all') and decoders as run_main (lib/engine.evaluate). New sets:

  size-matched Int    -IntTI, -IntTD     the group without n_TI (n_TD) random Int neurons, redrawn N_DRAWS times.
                                         Controls are run_main's own -rTI / -rTD (same number of random group neurons).
  quartile ladder     -IntLo, -IntHi     the group without every Int neuron below / at or above the median snCCGP of the
                                         pooled label half (the pool on which the TI / TD cuts were set), i.e. the second
                                         and third quartile. With -TD and -TI these are the four quartiles.
                      -rIntLo, -rIntHi   without the same number of random group neurons.

Nothing of run_main is recomputed or overwritten: this run has its own RNG stream, its own checkpoints
(~/scratch/xor_removal/int/) and its own table. 'full', '-TI' and '-TD' are evaluated again only as a check that the
code path is the same (the paper's cd_decode is deterministic for a fixed neuron set: pipe_across / pipe_within must
equal the run_main checkpoint exactly).

Output: results/sessions_int.csv, one row per session and new set: the mean over its rows (split × direction) of each
quantity, of its difference from the whole group in the same row (d_full_*) and from its size-matched random removal
in the same row (d_ctrl_*). 'full', '-rTI' and '-rTD' are read from the run_main checkpoints, not recomputed. A set
can be missing in some rows of a session (fewer Int than TI neurons; an empty quartile; fewer than 6 neurons left);
results/int_rows.csv has the number of rows per session and set.
"""
from __future__ import annotations

import argparse
import os

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--smoke', action='store_true')
ap.add_argument('--n-jobs', type=int, default=None)
ap.add_argument('--overwrite', action='store_true')
args = ap.parse_args()
if args.smoke:
    os.environ['XR_SMOKE'] = '1'

from analysis.xor_removal.lib import paths as P                             # noqa: E402  (first)

import time                                                                 # noqa: E402

import numpy as np                                                          # noqa: E402
import pandas as pd                                                         # noqa: E402

from analysis.nulls_labelfree import reuse                                  # noqa: E402
from analysis.reuse_separation.lib import data as RSD, decoders as D, labels as LB   # noqa: E402
from analysis.xor_removal.lib import engine as EN                           # noqa: E402

NEW = ('-IntTI', '-IntTD', '-IntLo', '-IntHi', '-rIntLo', '-rIntHi')
CHECK = ('full', '-TI', '-TD')                                              # recomputed only to check the code path
SALT = 7                                                                    # RNG stream of this run (run_main has none)
KEY = ['mode', 'seed', 'dir']
_MED = {}


def pooled_median(tag, mode, seed):
    """{half: median snCCGP of all group neurons of the species in that label half} (the pool of the quartile cuts)."""
    k = (tag, mode, seed)
    if k not in _MED:
        L = LB.label_table(tag, mode, seed); L = L[np.isfinite(L.snCCGP)]
        _MED[k] = L.groupby('half').snCCGP.median().to_dict()
    return _MED[k]


def draw_sets(rng, lab, g, med, n_draws):
    """{set: candidate-matrix columns kept}, {set: number of neurons removed}; {} if the group is too small."""
    allg = np.arange(len(g)); ti, td = lab['ti'], lab['td']
    it = np.flatnonzero(lab['cls'] == 'Int'); sn = lab['snCCGP']
    if len(g) < 2 * P.MIN_UNITS:
        return {}, {}
    sets, k_of = {'full': g[allg]}, {'full': 0}

    def rand_out(pool, k):
        return g[np.stack([np.setdiff1d(allg, rng.choice(pool, k, replace=False)) for _ in range(n_draws)])]

    for cls, pool in (('TI', ti), ('TD', td)):
        k = len(pool)
        if k < 1 or len(g) - k < P.MIN_UNITS:
            continue
        sets[f'-{cls}'] = g[np.setdiff1d(allg, pool)]; k_of[f'-{cls}'] = k
        if len(it) >= k:
            sets[f'-Int{cls}'] = rand_out(it, k); k_of[f'-Int{cls}'] = k
    for name, pool in (('Lo', it[sn[it] < med]), ('Hi', it[sn[it] >= med])):
        k = len(pool)
        if k < 1 or len(g) - k < P.MIN_UNITS:
            continue
        sets[f'-Int{name}'] = g[np.setdiff1d(allg, pool)]; sets[f'-rInt{name}'] = rand_out(allg, k)
        k_of[f'-Int{name}'] = k_of[f'-rInt{name}'] = k
    return sets, k_of


def session_job(tag, sid, n_draws=P.N_DRAWS, overwrite=False):
    f = P.scratch('int', 'all', tag, f'{sid}.parquet')
    if os.path.exists(f) and not overwrite:
        return pd.read_parquet(f)
    t0 = time.time()
    ns = reuse.function_namespace()
    e = RSD.load(tag, sid); g = np.asarray(e['group'], int)
    order = RSD.sessions(tag)
    rows = []
    for mode, seed in P.SPLITS:
        A, B = ns['make_halves'](e['y'], e['ctx'], seed=seed, mode=mode)
        lab = LB.session_labels(tag, sid, mode, seed, len(g)); med = pooled_median(tag, mode, seed)
        for di, (lh, dh) in enumerate((('A', 'B'), ('B', 'A'))):
            msk = A if dh == 'A' else B
            y, c = e['y'][msk], e['ctx'][msk]
            cond = D.conditions(y, c)
            mmin = int(np.bincount(cond, minlength=4).min())
            if mmin < P.MIN_PER:
                continue
            Xd = e['X'][msk]
            Zp, Zc = D.zpool(Xd), ns['zctx'](Xd, c)
            rng = np.random.default_rng([P.SEED, P.TAG_CODE[tag], order.index(sid), seed, di, 0, SALT])
            sets, k_of = draw_sets(rng, lab[lh], g, med[lh], n_draws)
            n_int = int((lab[lh]['cls'] == 'Int').sum())
            for name, q in EN.evaluate(Zp, cond, mmin, sets, rng, n_draws, Zc, y, c, ns).items():
                rows.append(dict(tag=tag, sid=sid, animal=e['animal'], trials='all', mode=mode, seed=seed, dir=f'{lh}>{dh}', set=name,
                                 m_trials=mmin, n_ti=len(lab[lh]['ti']), n_td=len(lab[lh]['td']), n_int=n_int, n_group=len(g),
                                 n_removed=k_of[name], **q))
    T = pd.DataFrame(rows)
    T['job_seconds'] = time.time() - t0
    T.to_parquet(f)
    return T


def old_rows(tag, sid):
    f = os.path.join(P.SCRATCH, *((('smoke',) if P.smoke() else ()) + ('main', 'all', tag, f'{sid}.parquet')))
    return pd.read_parquet(f) if os.path.exists(f) else pd.DataFrame()


if __name__ == '__main__':
    from joblib import Parallel, delayed
    n_jobs = P.N_JOBS if args.n_jobs is None else args.n_jobs
    jobs = [(t, s) for t in ('mouse', 'fef') for s in (P.SMOKE[t] if args.smoke else RSD.sessions(t))]
    jobs.sort(key=lambda j: -len(RSD.load(*j, cache=False)['group']))
    t0 = time.time()
    out = Parallel(n_jobs=min(n_jobs, len(jobs)), backend='loky')(delayed(session_job)(t, s, overwrite=args.overwrite) for t, s in jobs)
    T = pd.concat([o for o in out if len(o)], ignore_index=True)
    print(f'{T.sid.nunique()} sessions with rows, wall {time.time() - t0:.0f} s', flush=True)
    O = pd.concat([old_rows(t, s) for t, s in jobs], ignore_index=True)

    # check: the deterministic sets give the run_main numbers exactly
    M = T[T.set.isin(CHECK)].merge(O[O.set.isin(CHECK)], on=['tag', 'sid', 'set'] + KEY, suffixes=('', '_main'))
    chk = {c: float((M[c] - M[c + '_main']).abs().max()) for c in ('pipe_across', 'pipe_within')}
    print(f"code-path check on {len(M)} rows of {CHECK}: max |this run − run_main| = {chk}")
    assert max(chk.values()) < 1e-12, 'this run does not reproduce run_main on the deterministic sets'
    print('same sets, quantities with their own random trial draws (session means, mean |difference|):',
          {c: round(float((M.groupby(['tag', 'sid', 'set'])[c].mean() - M.groupby(['tag', 'sid', 'set'])[c + '_main'].mean()).abs().mean()), 4) for c in ('acc_xor',)})

    # per session and new set: mean over its rows (split × direction) of the value, of the row-matched difference from the
    # whole group (d_full_*) and from its size-matched random removal (d_ctrl_*); 'full' and the controls of the
    # size-matched Int removals are the run_main checkpoint rows
    Q = ['pipe_within', 'pipe_across', 'acc_xor', 'acc_task', 'acc_choice']
    ix = ['tag', 'sid'] + KEY
    N = T[T.set.isin(NEW)]
    full = O[O.set == 'full'][ix + Q].rename(columns={q: 'full_' + q for q in Q})
    C = pd.concat([O[O.set == '-rTI'].assign(of='-IntTI'), O[O.set == '-rTD'].assign(of='-IntTD'),
                   N[N.set == '-rIntLo'].assign(of='-IntLo'), N[N.set == '-rIntHi'].assign(of='-IntHi')])[ix + ['of'] + Q]
    C = C.rename(columns={q: 'ctrl_' + q for q in Q} | {'of': 'set'})
    N = N.merge(full, on=ix, how='left').merge(C, on=ix + ['set'], how='left')
    assert N[['full_' + q for q in Q]].notna().all().all(), 'a row of this run has no run_main row for the whole group'
    for q in Q:
        N['d_full_' + q] = N[q] - N['full_' + q]; N['d_ctrl_' + q] = N[q] - N['ctrl_' + q]
    num = Q + ['full_' + q for q in Q] + [p + q for p in ('d_full_', 'd_ctrl_') for q in Q] + ['n_units', 'n_removed', 'n_ti', 'n_td', 'n_int', 'n_group', 'm_trials']
    S = N.groupby(['tag', 'sid', 'animal', 'set'], as_index=False).agg(n_rows=('seed', 'size'), **{c: (c, 'mean') for c in num})
    S.to_csv(P.results('sessions_int.csv'), index=False)
    ROWS = S.pivot(index=['tag', 'sid'], columns='set', values='n_rows').reindex(columns=list(NEW)).fillna(0).astype(int)
    ROWS.insert(0, 'rows', T[T.set == 'full'].groupby(['tag', 'sid']).size().reindex(ROWS.index).to_numpy()); ROWS.to_csv(P.results('int_rows.csv'))

    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 400)
    print('\n── sessions per set ──'); print(S.groupby(['set', 'tag']).sid.nunique().unstack().to_string())
    print('\n── sessions with a set missing in some rows (rows per set) ──'); print(ROWS[ROWS[list(NEW)].lt(ROWS.rows, axis=0).any(axis=1)].to_string())
    print('\n── means over sessions ──'); print(S.groupby(['tag', 'set'])[['n_removed'] + [p + q for q in Q[:3] for p in ('d_full_', 'd_ctrl_')]].mean().round(4).to_string())
