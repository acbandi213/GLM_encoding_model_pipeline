"""Phase 1 — reproduction gate.

Recomputes, from the raw session matrices and with the paper's own code (reuse.py / engine.py), every audited number the
null models will be compared against, and checks the recomputed rows against the notebooks' cached tables:

  1. snCCGP cuts (setup_population.index_table + classify, recomputed into scratch)
  2. Fig 4 labels / three-point / ablation for the 10 interleaved splits + the blocked split (engine.run_split)
  3. Fig 2 population within / across (setup_fig2.pg_headline) and split-half axis cosine (Fig 2 notebook pg_alignment)
  4. the group-level population numbers (full-group cd_decode on the decode half = ablation 'none' rows) that Phase 2
     will calibrate the nulls against — fixed here, before any null is run
  5. wall time per (species, split) -> cost of one surrogate pass

Results are cached in ~/scratch/ti_nulls/cache/phase1/ (run(recompute=True) rebuilds); small tables go to
analysis/nulls_labelfree/results/.
"""
from __future__ import annotations

import json
import os
import platform
import time

for _v in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from analysis.nulls_labelfree import reuse, engine

CACHE = os.path.join(reuse.SCRATCH, 'cache', 'phase1')
RESULTS = os.path.join(reuse.HERE, 'results')
N_JOBS = 20
DROP_40TH = 'KO-6-00_2026-04-06'          # in Fig 2's 40-session pickle, not in the 39-session registry

# the audited table (prompt), keyed (species, quantity) -> value
AUDITED = {
    ('mouse', 'TI cut (all trials)'): 0.644, ('mouse', 'TD cut (all trials)'): 0.500,
    ('fef', 'TI cut (all trials)'): 0.570, ('fef', 'TD cut (all trials)'): 0.464,
    ('mouse', 'Fig 2 population within'): 0.90, ('mouse', 'Fig 2 population across'): 0.83,
    ('fef', 'Fig 2 population within'): 0.85, ('fef', 'Fig 2 population across'): 0.63,
    ('mouse', 'Fig 2 axis cosine across tasks'): 0.40, ('fef', 'Fig 2 axis cosine across tasks'): 0.14,
    ('mouse', 'three-point across TD'): 0.548, ('mouse', 'three-point across random'): 0.808, ('mouse', 'three-point across TI'): 0.908,
    ('fef', 'three-point across TD'): 0.321, ('fef', 'three-point across random'): 0.580, ('fef', 'three-point across TI'): 0.778,
    ('mouse', 'three-point within TD'): 0.727, ('mouse', 'three-point within random'): 0.858, ('mouse', 'three-point within TI'): 0.937,
    ('fef', 'three-point within TD'): 0.809, ('fef', 'three-point within random'): 0.794, ('fef', 'three-point within TI'): 0.855,
    ('mouse', 'three-point n sessions'): 35, ('fef', 'three-point n sessions'): 17,
    ('mouse', 'ablation -TI across'): -0.096, ('mouse', 'ablation -TI within'): -0.058,
    ('fef', 'ablation -TI across'): -0.203, ('fef', 'ablation -TI within'): -0.034,
    ('mouse', 'ablation -TD across'): 0.024, ('mouse', 'ablation -TD within'): 0.016,
    ('fef', 'ablation -TD across'): 0.111, ('fef', 'ablation -TD within'): -0.012,
}


def _log(msg, t0=[time.time()]):
    print(f'[{time.time() - t0[0]:7.1f}s] {msg}', flush=True)


# ═══ 1. cuts ═════════════════════════════════════════════════════════════════════════════════════════════════════════
def cuts_from_scratch(ns):
    """index_table recomputed into scratch (never reads the paper's cache) -> classify -> cuts; compared with the
    paper's cached {tag}_raw_index.csv row by row."""
    orig_cache = os.path.join(ns['BASE_DATA_PATH'], '_ti_td_snccgp_dial_cache')
    rows, checks = [], []
    for tag, name in reuse.SPECIES.items():
        d = os.path.join(CACHE, 'index'); os.makedirs(d, exist_ok=True)
        ns['CACHE'] = d
        IDX = ns['index_table'](ns['SESS_OF'][name], tag)
        IDX, PCT, cuts = ns['classify'](IDX)
        for h, (ti, td) in cuts.items():
            rows.append(dict(species=tag, half=h, TI_cut=ti, TD_cut=td))
        ref = pd.read_csv(os.path.join(orig_cache, f'{tag}_raw_index.csv'), dtype={'sid': str, 'half': str})
        m = IDX.merge(ref, on=['sid', 'col', 'half'], suffixes=('', '_ref'), how='outer', indicator=True)
        checks.append(dict(table=f'{tag}_raw_index', n_rows=len(m), n_unmatched=int((m._merge != 'both').sum()),
                           max_abs_diff_snCCGP=float(np.nanmax(np.abs(m.snCCGP - m.snCCGP_ref))),
                           max_abs_diff_sn_within=float(np.nanmax(np.abs(m.sn_within - m.sn_within_ref)))))
    return pd.DataFrame(rows), checks


# ═══ 2. Fig 4 composition pipeline ═══════════════════════════════════════════════════════════════════════════════════
def _task(tag, mode, seed):
    r = engine.run_split(tag, mode, seed, cache_dir=os.path.join(CACHE, 'labels', f'{tag}_{mode}_s{seed}'))
    L = engine.to_original_cols(r['labels'], engine.load_sessions(tag))
    return dict(tag=tag, mode=mode, seed=seed, labels=L, three=r['three'], ablation=r['ablation'],
                seconds=r['seconds'], seconds_labels=r['seconds_labels'], pid=os.getpid())


def composition(ns, recompute=False, n_jobs=N_JOBS):
    files = {k: os.path.join(CACHE, f'{k}.csv') for k in ('labels', 'three', 'ablation', 'timing')}
    if not recompute and all(os.path.exists(f) for f in files.values()):
        return {k: pd.read_csv(f, dtype={'sid': str}) for k, f in files.items()}
    splits = ns['SPLITS']
    tasks = [(tag, mode, seed) for tag in reuse.SPECIES for mode, seed in splits]
    t0 = time.time()
    out = Parallel(n_jobs=n_jobs, backend='loky', verbose=0)(delayed(_task)(*t) for t in tasks)
    wall = time.time() - t0
    labels = pd.concat([o['labels'].assign(mode=o['mode'], seed=o['seed'], tag=o['tag']) for o in out], ignore_index=True)
    three = pd.concat([o['three'] for o in out], ignore_index=True)
    abl = pd.concat([o['ablation'] for o in out], ignore_index=True)
    timing = pd.DataFrame([dict(tag=o['tag'], mode=o['mode'], seed=o['seed'], seconds=o['seconds'],
                                seconds_labels=o['seconds_labels'], pid=o['pid']) for o in out])
    timing.attrs['wall'] = wall
    res = dict(labels=labels, three=three, ablation=abl, timing=timing)
    os.makedirs(CACHE, exist_ok=True)
    for k, df in res.items():
        df.to_csv(files[k], index=False)
    with open(os.path.join(CACHE, 'composition_wall.json'), 'w') as fh:
        json.dump(dict(wall_seconds=wall, n_jobs=n_jobs, n_tasks=len(tasks)), fh)
    return res


def rowcheck(ns, comp):
    """Recomputed rows vs the notebook's cached tables in _ti_td_snccgp_dial_cache (labels per split, three, ablation)."""
    orig = os.path.join(ns['BASE_DATA_PATH'], '_ti_td_snccgp_dial_cache')
    out = []
    # labels
    for (tag, mode, seed), L in comp['labels'].groupby(['tag', 'mode', 'seed']):
        ref = pd.read_csv(os.path.join(orig, f'comp_labels_{tag}_{mode}_s{seed}.csv'), dtype={'sid': str})
        m = L.merge(ref, on=['sid', 'col', 'half'], suffixes=('', '_ref'), how='outer', indicator=True)
        out.append(dict(table=f'comp_labels_{tag}_{mode}_s{seed}', n_rows=len(m), n_unmatched=int((m._merge != 'both').sum()),
                        max_abs_diff=float(np.nanmax(np.abs(np.r_[m.snCCGP - m.snCCGP_ref, m.sn_within - m.sn_within_ref]))),
                        frac_label_equal=float((m.cls == m.cls_ref).mean())))
    # three-point and ablation rows
    for key, f, idx in (('three', 'comp_three_zctx.csv', ['dataset', 'sid', 'mode', 'seed', 'dir', 'pop']),
                        ('ablation', 'comp_ablation_zctx.csv', ['dataset', 'sid', 'mode', 'seed', 'dir', 'removed'])):
        ref = pd.read_csv(os.path.join(orig, f), dtype={'sid': str})
        new = comp[key]
        m = new.merge(ref, on=idx, suffixes=('', '_ref'), how='outer', indicator=True)
        num = [c for c in ('within_cd', 'across_cd', 'cos_cd', 'n_units', 'n_removed', 'n_group') if c in new and c + '_ref' in m]
        d = np.nanmax(np.abs(np.concatenate([(m[c] - m[c + '_ref']).to_numpy(float) for c in num])))
        out.append(dict(table=f, n_rows=len(m), n_unmatched=int((m._merge != 'both').sum()), max_abs_diff=float(d),
                        frac_label_equal=np.nan))
    return pd.DataFrame(out)


def composition_stats(ns, comp):
    COMP3, ABL = reuse.aggregate(ns, comp['three'], comp['ablation'])
    S3 = ns['three_point_stats'](COMP3)
    AD = ns['ablation_deltas'](ABL)
    AS = ns['ablation_stats'](AD)
    S3b = ns['three_point_stats'](COMP3, mode='blocked')
    ASb = ns['ablation_stats'](ns['ablation_deltas'](ABL, mode='blocked'))
    # the group-level population numbers the nulls will be calibrated against (full group, decode half, interleaved)
    full = ABL[(ABL['mode'] == 'interleaved') & (ABL.removed == 'none')]
    POP = full.groupby('dataset').agg(n=('sid', 'nunique'), within=('within_cd', 'mean'), within_sem=('within_cd', 'sem'),
                                     across=('across_cd', 'mean'), across_sem=('across_cd', 'sem'),
                                     cos=('cos_cd', 'mean'), cos_sem=('cos_cd', 'sem')).reset_index()
    return dict(COMP3=COMP3, ABL=ABL, S3=S3, AD=AD, AS=AS, S3_blocked=S3b, AS_blocked=ASb, POP_GROUP=POP,
                POP_GROUP_SESS=full[['dataset', 'sid', 'animal', 'within_cd', 'across_cd', 'cos_cd', 'n_group']])


# ═══ 3. Fig 2 population numbers ═════════════════════════════════════════════════════════════════════════════════════
def fig2_numbers(recompute=False):
    f = os.path.join(CACHE, 'fig2_sessions.csv')
    if os.path.exists(f) and not recompute:
        return pd.read_csv(f)
    t0 = time.time()
    ns2 = reuse.load_fig2()
    rows = []
    for tag in ('mouse', 'fef'):
        P = ns2['PG'][tag]
        sess = P['sess'][['session', 'animal', 'within', 'across']].copy()
        al = ns2['pg_session_level'](ns2['pg_alignment'](P['units']))[['session', 'cos_across', 'cos_within', 'cos_full']]
        sess = sess.merge(al, on='session', how='left')
        sid_of = {u['session']: u['session_id'] for u in P['units']}
        sess['session_id'] = sess.session.map(sid_of).astype(str)
        sess['species'] = tag
        rows.append(sess)
    out = pd.concat(rows, ignore_index=True)
    out.attrs['seconds'] = time.time() - t0
    out.to_csv(f, index=False)
    with open(os.path.join(CACHE, 'fig2_meta.json'), 'w') as fh:
        json.dump(dict(seconds=time.time() - t0, source_hash=ns2['_SOURCE_HASH'], redirected=reuse.REDIRECTED), fh)
    del ns2
    return out


def _mouse_sid_key(session_id):
    """Fig 2 pickle session ids -> the registry form 'MOUSE_YYYY-MM-DD' (format checked at run time)."""
    return str(session_id).replace('/', '_')


# ═══ 4. the reproduction table ═══════════════════════════════════════════════════════════════════════════════════════
def reproduction_table(cuts, cs, f2):
    got = {}
    for tag in ('mouse', 'fef'):
        c = cuts[(cuts.species == tag) & (cuts.half == 'all')].iloc[0]
        got[(tag, 'TI cut (all trials)')], got[(tag, 'TD cut (all trials)')] = c.TI_cut, c.TD_cut
        s = f2[f2.species == tag]
        got[(tag, 'Fig 2 population within')], got[(tag, 'Fig 2 population across')] = s.within.mean(), s.across.mean()
        got[(tag, 'Fig 2 axis cosine across tasks')] = s.cos_across.mean()
        name = reuse.SPECIES[tag]
        S3 = cs['S3'][cs['S3'].dataset == name].set_index('y')
        for y, lab in (('across_cd', 'across'), ('within_cd', 'within')):
            for p in ('TD', 'random', 'TI'):
                got[(tag, f'three-point {lab} {p}')] = S3.loc[y, p]
        got[(tag, 'three-point n sessions')] = int(S3.loc['across_cd', 'n'])
        AS = cs['AS'][cs['AS'].dataset == name].set_index('cls')
        for cls in ('TI', 'TD'):
            got[(tag, f'ablation -{cls} across')] = AS.loc[cls, 'd_across']
            got[(tag, f'ablation -{cls} within')] = AS.loc[cls, 'd_within']
    rows = []
    for (tag, q), a in AUDITED.items():
        g = float(got[(tag, q)])
        tol = 0 if 'n sessions' in q else (0.005 if q.startswith('Fig 2') else 0.01)   # Fig 2 audited to 2 decimals
        rows.append(dict(species=tag, quantity=q, audited=a, reproduced=g, diff=g - a, within_tol=abs(g - a) <= tol + 1e-12))
    # extra rows, not audited: Fig 2 mouse on the 39 registry sessions
    s = f2[f2.species == 'mouse']; s39 = s[s.session_id.map(_mouse_sid_key) != DROP_40TH]
    extra = [dict(species='mouse', quantity=f'Fig 2 {q} (39 sessions, {DROP_40TH} dropped)', audited=np.nan,
                  reproduced=float(v), diff=np.nan, within_tol=np.nan)
             for q, v in (('population within', s39.within.mean()), ('population across', s39.across.mean()),
                          ('axis cosine across tasks', s39.cos_across.mean()))]
    return pd.DataFrame(rows + extra), len(s), len(s39)


# ═══ 5. timing -> runtime estimate ═══════════════════════════════════════════════════════════════════════════════════
def runtime_estimate(timing, n_surr=200, n_variants=5, n_jobs=N_JOBS):
    """Core-seconds for one surrogate pass = sum over the 10 interleaved splits of one (species, split) task."""
    t = timing[timing['mode'] == 'interleaved']
    per = t.groupby('tag').seconds.sum()
    rows = []
    for tag, s in per.items():
        total = s * n_surr * n_variants
        rows.append(dict(species=tag, core_s_per_surrogate=s, core_h_all_variants=total / 3600,
                         wall_h_at_20_workers=total / n_jobs / 3600))
    return pd.DataFrame(rows)


# ═══ driver ══════════════════════════════════════════════════════════════════════════════════════════════════════════
def run(recompute=False, n_jobs=N_JOBS):
    os.makedirs(CACHE, exist_ok=True); os.makedirs(RESULTS, exist_ok=True)
    T = {}
    t = time.time(); ns = reuse.load_population(); T['load_population_s'] = time.time() - t
    _log(f'setup_population loaded ({T["load_population_s"]:.0f} s)')
    order = engine.dump_sessions(ns)
    t = time.time(); cuts, idx_checks = cuts_from_scratch(ns); T['cuts_s'] = time.time() - t
    _log('cuts recomputed')
    t = time.time(); comp = composition(ns, recompute=recompute, n_jobs=n_jobs); T['composition_s'] = time.time() - t
    _log(f'composition pipeline done ({T["composition_s"]:.0f} s)')
    RC = pd.concat([pd.DataFrame(idx_checks).rename(columns={'max_abs_diff_snCCGP': 'max_abs_diff'}), rowcheck(ns, comp)],
                   ignore_index=True)
    cs = composition_stats(ns, comp)
    t = time.time(); f2 = fig2_numbers(recompute=recompute); T['fig2_s'] = time.time() - t
    _log(f'Fig 2 numbers done ({T["fig2_s"]:.0f} s)')
    # report compute times of the run that built the caches (a cached re-run only measures loading)
    with open(os.path.join(CACHE, 'composition_wall.json')) as fh:
        T['composition_s'] = json.load(fh)['wall_seconds']
    with open(os.path.join(CACHE, 'fig2_meta.json')) as fh:
        T['fig2_s'] = json.load(fh)['seconds']
    REP, n40, n39 = reproduction_table(cuts, cs, f2)
    EST = runtime_estimate(comp['timing'])
    REP.to_csv(os.path.join(RESULTS, 'phase1_reproduction.csv'), index=False)
    RC.to_csv(os.path.join(RESULTS, 'phase1_rowcheck.csv'), index=False)
    cs['POP_GROUP'].to_csv(os.path.join(RESULTS, 'phase1_group_population.csv'), index=False)
    import joblib, scipy, sklearn
    runlog = dict(date=time.strftime('%Y-%m-%d %H:%M'), python=platform.python_version(), numpy=np.__version__,
                  pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__, joblib=joblib.__version__,
                  machine=platform.machine(), n_jobs=n_jobs, timings=T, source_hash=ns['_SOURCE_HASH'],
                  fig2_source_hash=json.load(open(os.path.join(CACHE, 'fig2_meta.json')))['source_hash'],
                  worker_source_hash=reuse.function_namespace()['_SOURCE_HASH'],
                  seeds=dict(splits=[list(s) for s in ns['SPLITS']], index_split='make_halves seed=7 (setup_population)',
                             comp_rng='1_000_003*salt + 1_009*seed + SID_IX (three-point salt 1, ablation salt 3)',
                             cd_decode='StratifiedKFold random_state 42 + draw index', fig2='PG_SPECIES seeds 42 (mouse) / 0 (FEF)'),
                  redirected_writes=reuse.REDIRECTED, n_fig2_mouse_sessions=(n40, n39))
    with open(os.path.join(RESULTS, 'phase1_timing.json'), 'w') as fh:
        json.dump(dict(runlog=runlog, per_task=comp['timing'].to_dict('records'), estimate=EST.to_dict('records')), fh, indent=1,
                  default=str)
    return dict(ns=ns, cuts=cuts, rowcheck=RC, comp=comp, stats=cs, fig2=f2, reproduction=REP, estimate=EST,
                runlog=runlog, order=order)
