"""Part A2 — null surrogates through the unchanged Figure-4 pipeline.

A task = (null, species, surrogate k, replaced task). It builds a surrogate of EVERY session of the species (the
quartile cuts are pooled over sessions), runs the paper's labels / three-point / ablation on the 10 interleaved
splits, and stores (a) one row per session of summary statistics and (b) one row per neuron (all-trial snCCGP,
sn_within, d′ in each task). Checkpoint = one parquet pair per task in ~/scratch/ti_nulls/nulls/.

Calibration (fixed before any null statistic is looked at): the population statistic is the Fig-4 decoder `cd_decode`
on the whole choice / direction group, z-scored per task (`prep(..., 'zctx')`), on ALL trials of the session (so every
session has a value). N1: gain g so that the surrogate's within-task accuracy matches (task A is untouched, so this is
within-B). N3: correlation rho so that across-task accuracy matches (grid, 5 surrogates per point). N3b: rho so that
the cosine between the two tasks' coding directions matches.
"""
from __future__ import annotations

import json
import os
import time

for _v in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import skew

from analysis.nulls_labelfree import reuse, engine, surrogate as SG

OUT = os.path.join(reuse.SCRATCH, 'nulls')
RESULTS = os.path.join(reuse.HERE, 'results')
SPLITS_NULL = [('interleaved', s) for s in range(10)]
RHO_GRID = np.array([-0.6, -0.4, -0.2, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0])
N_CAL = 5                       # surrogates per grid point
G_MAX = 6.0                     # N1 gain search range [0, G_MAX]
OBS_CUTS = {'mouse': (0.6435, 0.5001), 'fef': (0.5698, 0.4636)}   # Phase-1 all-trials cuts (TI >=, TD <=)
N_SURR = 200


# ═══ the population statistic used for calibration ════════════════════════════════════════════════════════════════════
def pop_all_trials(e):
    ns = reuse.function_namespace()
    return ns['cd_decode'](ns['prep'](e['X'], e['ctx'], 'zctx'), e['y'], e['ctx'])


def _interp_cross(xs, ys, target):
    """x where the (monotonised) curve ys(xs) reaches target; clipped to the grid ends."""
    ys = np.maximum.accumulate(np.asarray(ys, float))
    if target <= ys[0]:
        return float(xs[0]), 'below_grid'
    if target >= ys[-1]:
        return float(xs[-1]), 'above_grid'
    j = int(np.searchsorted(ys, target))
    x0, x1, y0, y1 = xs[j - 1], xs[j], ys[j - 1], ys[j]
    return float(x0 + (x1 - x0) * (target - y0) / max(y1 - y0, 1e-12)), 'ok'


def calibrate_session(tag, sid, i, null, replace_ctx):
    """Returns dict(sid, null, replace_ctx, param, status, target, achieved, curve)."""
    e = engine.load_sessions(tag)[sid]
    obs = pop_all_trials(e)
    row = dict(species=tag, sid=sid, null=null, replace_ctx=replace_ctx)
    if obs is None:
        return dict(row, param=np.nan, status='no_population_value', target=np.nan, achieved=np.nan, curve=None)
    if null == 'N1':
        target = obs['within_cd']
        f = lambda g: pop_all_trials(SG.surrogate_session(e, 'N1', g, None, replace_ctx))['within_cd']
        lo, hi = 0.0, G_MAX
        if f(hi) < target:
            g, status = hi, 'above_grid'
        else:
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
            g, status = 0.5 * (lo + hi), 'ok'
        return dict(row, param=g, status=status, target=target, achieved=f(g), curve=None)
    key = 'across_cd' if null == 'N3' else 'cos_cd'
    target = obs[key]
    curve = []
    for rho in RHO_GRID:
        vals = []
        for r in range(N_CAL):
            s = SG.surrogate_session(e, 'N3', rho, SG.rng_for(null, tag, 10_000 + r, i, replace_ctx, extra=int(1000 * rho) + 5000), replace_ctx)
            p = pop_all_trials(s)
            if p is not None:
                vals.append(p[key])
        curve.append(np.mean(vals) if vals else np.nan)
    rho, status = _interp_cross(RHO_GRID, curve, target)
    return dict(row, param=rho, status=status, target=target, achieved=np.nan, curve=json.dumps([float(c) for c in curve]))


def calibrate(n_jobs=20, recompute=False):
    f = os.path.join(OUT, 'calibration.csv')
    if os.path.exists(f) and not recompute:
        return pd.read_csv(f, dtype={'sid': str})
    os.makedirs(OUT, exist_ok=True)
    jobs = []
    for tag in reuse.SPECIES:
        for i, sid in enumerate(engine.load_sessions(tag)):
            for null, rc in (('N1', 2), ('N1', 1), ('N3', 2), ('N3', 1), ('N3b', 2)):
                jobs.append((tag, sid, i, null, rc))
    out = Parallel(n_jobs=n_jobs, backend='loky')(delayed(calibrate_session)(*j) for j in jobs)
    C = pd.DataFrame(out)
    # sessions without a population value borrow the median parameter of their species / null / direction
    for (tag, null, rc), g in C.groupby(['species', 'null', 'replace_ctx']):
        med = g.loc[g.status != 'no_population_value', 'param'].median()
        C.loc[g.index[g.status == 'no_population_value'], 'param'] = med
    C.to_csv(f, index=False)
    return C


# ═══ one surrogate pass ═══════════════════════════════════════════════════════════════════════════════════════════════
def summarize(tag, sessions, splits=SPLITS_NULL):
    """Per-session and per-neuron statistics of one (real or surrogate) dataset, with the paper's pipeline."""
    ns = reuse.function_namespace()
    name = reuse.SPECIES[tag]
    T3, TA = [], []
    for mode, seed in splits:
        r = engine.run_split(tag, mode, seed, sessions=sessions, keep_cache=False)
        T3.append(r['three']); TA.append(r['ablation'])
    reuse.set_sessions(ns, {name: sessions})
    COMP3, ABL = reuse.aggregate(ns, pd.concat(T3, ignore_index=True), pd.concat(TA, ignore_index=True))
    rows = {sid: dict(sid=sid, animal=e['animal'], n_group=e['X'].shape[1]) for sid, e in sessions.items()}
    C = COMP3[COMP3['mode'] == 'interleaved']
    for _, r in C.iterrows():
        rows[r.sid][f'across_{r["pop"]}'] = r.across_cd; rows[r.sid][f'within_{r["pop"]}'] = r.within_cd
    AD = ns['ablation_deltas'](ABL)
    for _, r in AD.iterrows():
        rows[r.sid][f'abl_across_{r.cls}'] = r.d_across; rows[r.sid][f'abl_within_{r.cls}'] = r.d_within
    for _, r in ABL[(ABL['mode'] == 'interleaved') & (ABL.removed == 'none')].iterrows():
        rows[r.sid].update(pop_within=r.within_cd, pop_across=r.across_cd, pop_cos=r.cos_cd)
    neur = []
    for sid, e in sessions.items():
        cc, ww = ns['snccgp'](e['X'][:, e['group']], e['y'], e['ctx'])
        dA = SG.task_stats(e['X'], e['y'], e['ctx'] == 1)['d']; dB = SG.task_stats(e['X'], e['y'], e['ctx'] == 2)['d']
        neur.append(pd.DataFrame(dict(sid=sid, col=np.arange(len(cc)), snCCGP=cc, sn_within=ww, d1=dA, d2=dB)))
        rows[sid].update(sn_stats(cc, *OBS_CUTS[tag]))
        rows[sid]['frac_reversed'] = frac_reversed(dA, dB)
    S = pd.DataFrame(list(rows.values()))
    for c in ('TI', 'TD', 'random'):
        if f'across_{c}' in S:
            S[f'aw_{c}'] = S[f'across_{c}'] - S[f'within_{c}']
    if 'across_TI' in S:
        S['gap_TI_random'] = S.across_TI - S.across_random
        S['gap_random_TD'] = S.across_random - S.across_TD
    if 'abl_across_TI' in S:
        S['abl_asym'] = -S.abl_across_TI - S.abl_across_TD
    return S, pd.concat(neur, ignore_index=True)


def sn_stats(v, ti_cut, td_cut):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    q1, q3 = np.percentile(v, [25, 75])
    return dict(sn_sd=v.std(ddof=1), sn_iqr=q3 - q1, sn_skew=skew(v), sn_frac_below_half=(v < .5).mean(),
                sn_frac_ge_TIcut=(v >= ti_cut).mean(), sn_frac_le_TDcut=(v <= td_cut).mean(), sn_mean=v.mean())


def frac_reversed(dA, dB, thr=0.3):
    """Fraction of neurons tuned in both tasks (|d′| >= thr) whose preferred side differs between the tasks."""
    m = (np.abs(dA) >= thr) & (np.abs(dB) >= thr)
    return float((np.sign(dA[m]) != np.sign(dB[m])).mean()) if m.any() else np.nan


def species_stats(neur, tag):
    """Pooled-over-sessions shape of the all-trial snCCGP distribution (P4)."""
    d = sn_stats(neur.snCCGP, *OBS_CUTS[tag])
    v = neur.snCCGP.to_numpy(float); v = v[np.isfinite(v)]
    d.update(cut_TI=np.quantile(v, .75), cut_TD=np.quantile(v, .25), frac_reversed=frac_reversed(neur.d1.to_numpy(), neur.d2.to_numpy()))
    return d


def task_files(null, tag, k, replace_ctx):
    base = os.path.join(OUT, null, f'{tag}_r{replace_ctx}_k{k:03d}')
    return base + '_sess.parquet', base + '_neur.parquet'


def run_task(null, tag, k, replace_ctx, params=None, sessions_subset=None):
    fs, fn = task_files(null, tag, k, replace_ctx)
    if os.path.exists(fs) and os.path.exists(fn) and sessions_subset is None:
        return 'cached'
    t0 = time.time()
    real = engine.load_sessions(tag)
    if sessions_subset is not None:
        real = {s: real[s] for s in sessions_subset}
    order = list(engine.load_sessions(tag))
    sess = {}
    for sid, e in real.items():
        i = order.index(sid)
        if null == 'observed':
            sess[sid] = e
        else:
            p = None if params is None else params.get(sid)
            sess[sid] = SG.surrogate_session(e, null, p, SG.rng_for(null, tag, k, i, replace_ctx), replace_ctx)
    S, N = summarize(tag, sess)
    S['seconds'] = time.time() - t0
    for df in (S, N):
        df['null'], df['k'], df['replace_ctx'] = null, k, replace_ctx
    if sessions_subset is None:
        os.makedirs(os.path.dirname(fs), exist_ok=True)
        S.to_parquet(fs); N.to_parquet(fn)
    return S, N


def param_dict(C, null, tag, replace_ctx):
    g = C[(C['null'] == null) & (C.species == tag) & (C.replace_ctx == replace_ctx)]
    return dict(zip(g.sid, g.param))


def task_list(C, n_surr=N_SURR):
    tasks = []
    for tag in reuse.SPECIES:
        tasks.append(('observed', tag, 0, 2, None))
        tasks.append(('identity_swap', tag, 0, 2, None))
        for null, rc in (('N1', 2), ('N1', 1)):
            tasks.append((null, tag, 0, rc, param_dict(C, null, tag, rc)))
        for rc in (2, 1):
            tasks.append(('N2', tag, 0, rc, None))
    for k in range(n_surr):                       # interleave species and variants so partial runs are balanced
        for tag in reuse.SPECIES:
            tasks.append(('N3', tag, k, 2, param_dict(C, 'N3', tag, 2)))
            tasks.append(('N3', tag, k, 1, param_dict(C, 'N3', tag, 1)))
            tasks.append(('N3b', tag, k, 2, param_dict(C, 'N3b', tag, 2)))
    return tasks


def run_all(n_jobs=20, n_surr=N_SURR, log=print):
    C = calibrate(n_jobs=n_jobs)
    log('calibration done')
    tasks = [t for t in task_list(C, n_surr) if not all(os.path.exists(f) for f in task_files(*t[:4]))]
    log(f'{len(tasks)} tasks to run')
    Parallel(n_jobs=n_jobs, backend='loky', verbose=5)(delayed(run_task)(*t) for t in tasks)
    log('all null tasks done')


# ═══ reading the results ═════════════════════════════════════════════════════════════════════════════════════════════
def load(null, tag=None, replace_ctx=None, what='sess'):
    d = os.path.join(OUT, null)
    if not os.path.isdir(d):
        return pd.DataFrame()
    fs = sorted(f for f in os.listdir(d) if f.endswith(f'_{what}.parquet')
                and (tag is None or f.startswith(tag + '_')) and (replace_ctx is None or f'_r{replace_ctx}_' in f))
    return pd.concat([pd.read_parquet(os.path.join(d, f)) for f in fs], ignore_index=True) if fs else pd.DataFrame()
