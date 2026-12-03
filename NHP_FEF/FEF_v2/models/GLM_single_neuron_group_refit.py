#!/usr/bin/env python
"""
GLM_single_neuron_group_refit.py
================================
The simple per-group coupling gain for macaque FEF — the monkey counterpart of the mouse Figure-5a model.

For every TI / TD target unit, fitted alone:
    base           : [task design]                                   (reused from GLM_single_neuron_coupling_results)
    one refit per group : [task design | coupling predictors of N_PER_GROUP units of that group]
    ΔFDE(group) = FDE(task + group) − FDE(task),  scored on the same held-out trials (asserted).

Groups (the mouse Figure-5a categories): same-side TI, opposite-side TI, same-side TD, opposite-side TD, control
(FDE-matched non-Direction units, control_units.csv).  Side = the unit's preferred hemifield from the movement-locked
counts, judged INSIDE each task (FEF TD units flip between saccades and pursuit): a group's predictors are the N chosen
units for the saccade task masked to saccade frames plus the N chosen units for the pursuit task masked to pursuit frames
(for TI and control the same units are normally chosen in both tasks).  Predictors = spike train x 4 causal lag bases
(12 bins), z-scored inside the task mask, one lasso group per (source, task).  The target is never a source.  No unit is
excluded in the fit; the distance of the nearest source is stored so near-source targets can be dropped afterwards.
A target is fitted only if every group has >= N_PER_GROUP candidates in both tasks.

Outputs  {RESULTS_DIR}/fits/{probe}/GLM_single_neuron_group_refit_results/target_u{unit}.pkl
         --collect -> {RESULTS_DIR}/single_neuron_coupling/group_refit.pkl

Usage
-----
python models/GLM_single_neuron_group_refit.py --all --workers 12 --tf-threads 2
python models/GLM_single_neuron_group_refit.py --collect
"""
import argparse
import contextlib
import io
import os
import pickle
import subprocess
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import GLM_single_neuron_coupling as SN                                   # noqa: E402
import GLM_single_neuron_coupling_tasksplit as TS                         # noqa: E402
from GLM_single_neuron_coupling import C, stacking, PRODUCTION_FIT_KWARGS, assert_production_balancing, fits_dir  # noqa: E402

MODEL_NAME, MODEL_DIR = 'GLM_single_neuron_group_refit', 'GLM_single_neuron_group_refit_results'
GROUPS = ['TI same', 'TI opp', 'TD same', 'TD opp', 'control']
N_PER_GROUP = 2
TASKS = TS.TASKS


def side_table(key, units):
    """{task code: {unit: +1/-1}} from the movement-locked hemifield d' (analysis/ti_td_noise_corr.fef_movement_side)."""
    sys.path.insert(0, SN.GLM_DIR)
    import analysis.ti_td_noise_corr as NC
    d = NC.fef_movement_side(key, units)
    return {c: dict(zip(units, np.sign(v))) for c, v in d.items()}


def candidates(key):
    """Per target: the candidate units of each group in each task.  Returns (labelled, ctl, cls, side, per-target dict)."""
    lab = SN.load_labels(); lab = lab[lab.probe == key].sort_values('neuron_idx')
    labelled = lab.neuron_idx.values.astype(int)
    ctl = pd.read_csv(TS.CONTROL_CSV); ctl = np.sort(ctl.neuron_idx.values[ctl.probe.values == key].astype(int))
    cls = dict(zip(labelled, lab.cls.values))
    side = side_table(key, labelled) if len(labelled) else {}
    per = {}
    for t in labelled:
        if cls[int(t)] not in ('TI', 'TD'):
            continue
        cand = {}
        for code, tag in TASKS:
            for g in ('TI', 'TD'):
                for rel in ('same', 'opp'):
                    cand[(f'{g} {rel}', tag)] = [int(u) for u in labelled if u != t and cls[int(u)] == g and
                                                  ((side[code][u] == side[code][t]) == (rel == 'same'))]
            cand[('control', tag)] = [int(u) for u in ctl]
        per[int(t)] = cand
    return labelled, ctl, cls, side, per


def run_shard(key, shard, n_shards, skip_existing=True, tf_threads=None):
    import core.session_pipeline as sp
    from core.session_pipeline import prepare_features_for_glm
    if tf_threads:
        try:
            import tensorflow as tf
            tf.config.threading.set_intra_op_parallelism_threads(tf_threads)
            tf.config.threading.set_inter_op_parallelism_threads(1)
        except (ImportError, RuntimeError):
            pass
    labelled, ctl, cls, side, per = candidates(key)
    targets = [t for t in sorted(per) if all(len(v) >= N_PER_GROUP for v in per[t].values())]
    targets = targets[shard::n_shards]
    units = np.concatenate([labelled, ctl])
    dp = os.path.join(SN.DEPTHS, f'{key}.npy')
    depth = dict(zip(units, np.load(dp)[units])) if os.path.exists(dp) else None

    stack = stacking.load_probe_stack(key)
    X, Y, meta = stack['X'], stack['Y'], stack['metadata']
    mask = np.isin(meta['context'], PRODUCTION_FIT_KWARGS['contexts'])
    X, Y = X[mask], Y[mask]
    meta = {k: v[mask] for k, v in meta.items()}
    pinfo, n_base = stack['predictor_info'], X.shape[1]
    with open(os.path.join(fits_dir(), key, 'GLM_base_results', 'glm_base_full.pkl'), 'rb') as f:
        big = pickle.load(f)
    L = SN.lag_features(Y[:, units].astype(np.float32)); n_b = L.shape[2]
    LT = np.zeros((L.shape[0], L.shape[1], len(TASKS), n_b), np.float32)
    for ti, (code, _) in enumerate(TASKS):
        f = meta['context'] == code; blk = L[f]; sd = blk.std(0, keepdims=True); sd[sd == 0] = 1.0
        LT[f, :, ti, :] = (blk - blk.mean(0, keepdims=True)) / sd
    del L
    pos = {int(u): i for i, u in enumerate(units)}
    fit_kwargs = dict(PRODUCTION_FIT_KWARGS, context_names=SN.CONTEXT_NAMES)
    assert_production_balancing(fit_kwargs, where=f'{MODEL_NAME}/{key}')
    sp.BASE_DATA_PATH = fits_dir()
    out_dir = os.path.join(fits_dir(), key, MODEL_DIR); os.makedirs(out_dir, exist_ok=True)
    print(f'[{MODEL_NAME}] {key} shard {shard}/{n_shards}: {len(targets)} targets with >= {N_PER_GROUP} candidates in every group and task', flush=True)

    def fit(Xa, pi, t, prefix):
        with contextlib.redirect_stdout(io.StringIO()):
            ps, fgs = prepare_features_for_glm(pi); assert int(fgs.sum()) == Xa.shape[1]
            _, res, _, _ = sp.fit_glm_single_session(Xa, Y[:, [t]], meta, fgs, ps, key, MODEL_DIR, model_dir='.', model_prefix=prefix, **fit_kwargs)
        assert np.array_equal(res['combined_test_mask'], big['combined_test_mask']), 'scored on different test trials'
        return res

    t00 = time.time()
    for t in targets:
        f_out = os.path.join(out_dir, f'target_u{t}.pkl')
        if skip_existing and os.path.exists(f_out):
            continue
        t0 = time.time()
        old = os.path.join(fits_dir(), key, SN.MODEL_DIR, f'target_u{t}.pkl')      # same-regime single-unit base fit
        if os.path.exists(old):
            with open(old, 'rb') as f: o = pickle.load(f)
            fde_base, fde_base_ctx = o['fde_base'], o['fde_base_ctx']
        else:
            b = fit(X, dict(pinfo), t, f'grp_base_u{t}')
            fde_base = float(np.ravel(b['test_frac_dev'])[0]); fde_base_ctx = {c: float(np.ravel(b['test_frac_dev_per_ctx'][c])[0]) for c in SN.CONTEXT_NAMES}
        rng = np.random.default_rng((zlib.crc32(key.encode()) + t) % (2**32))
        r = dict(probe=key, neuron_idx=t, target_cls=cls[t], n_per_group=N_PER_GROUP, fde_base=fde_base, fde_base_ctx=fde_base_ctx, chosen={}, fde={}, fde_ctx={}, min_dist={})
        for g in GROUPS:
            cols, pi, chosen = [], dict(pinfo), {}
            for ti, (code, tag) in enumerate(TASKS):
                sel = sorted(rng.choice(per[t][(g, tag)], N_PER_GROUP, replace=False).tolist()); chosen[tag] = sel
                for u in sel:
                    a = n_base + len(cols) * n_b
                    pi[f'cpl_u{u}_{tag}'] = {'start': a, 'end': a + n_b, 'names': [f'cpl_u{u}_{tag}_lag{q}' for q in range(n_b)]}
                    cols.append(LT[:, pos[u], ti, :])
            res = fit(np.hstack([X] + cols), pi, t, f'grp_{g.replace(" ", "_")}_u{t}')
            r['chosen'][g], r['fde'][g] = chosen, float(np.ravel(res['test_frac_dev'])[0])
            r['fde_ctx'][g] = {c: float(np.ravel(res['test_frac_dev_per_ctx'][c])[0]) for c in SN.CONTEXT_NAMES}
            r['min_dist'][g] = (float(min(abs(depth[u] - depth[t]) for s in chosen.values() for u in s)) if depth is not None else np.nan)
        r['seconds'] = time.time() - t0
        with open(f_out, 'wb') as f: pickle.dump(r, f)
        print(f'  u{t} [{cls[t]}]: base {fde_base:.3f} | ' + '  '.join(f'{g} {r["fde"][g] - fde_base:+.4f}' for g in GROUPS) + f' | {r["seconds"]:.0f} s', flush=True)
    print(f'[{MODEL_NAME}] {key} shard {shard}/{n_shards} done in {(time.time() - t00) / 60:.1f} min', flush=True)


def collect():
    rows = []
    for key in sorted(os.listdir(fits_dir())):
        d = os.path.join(fits_dir(), key, MODEL_DIR)
        if not os.path.isdir(d):
            continue
        for fn in sorted(f for f in os.listdir(d) if f.startswith('target_u')):
            with open(os.path.join(d, fn), 'rb') as f: r = pickle.load(f)
            row = dict(probe=key, unit=key.rsplit('_', 1)[0], animal='Y' if key.startswith('Ya_') else 'S', target=r['neuron_idx'], target_cls=r['target_cls'],
                       fde_base=r['fde_base'], n_per_group=r['n_per_group'], seconds=r['seconds'])
            for g in GROUPS:
                row[g] = r['fde'][g] - r['fde_base']; row['fde_' + g] = r['fde'][g]; row['dist_' + g] = r['min_dist'][g]
                for c, nm in ((C.CTX_SACCADE, 'sac'), (C.CTX_PURSUIT, 'pur')):
                    row[f'{g}_{nm}'] = r['fde_ctx'][g][c] - r['fde_base_ctx'][c]
            rows.append(row)
    T = pd.DataFrame(rows); T['near'] = T[[f'dist_{g}' for g in GROUPS]].min(axis=1) < SN.MIN_DIST_UM
    os.makedirs(TS.OUT_DIR, exist_ok=True); T.to_pickle(os.path.join(TS.OUT_DIR, 'group_refit.pkl'))
    print(f'collected {len(T)} targets from {T.probe.nunique()} probes / {T.unit.nunique()} sessions -> {TS.OUT_DIR}/group_refit.pkl')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--probe-key'); ap.add_argument('--shard', nargs=2, type=int, default=[0, 1])
    ap.add_argument('--all', action='store_true'); ap.add_argument('--collect', action='store_true')
    ap.add_argument('--workers', type=int, default=12); ap.add_argument('--tf-threads', type=int, default=2); ap.add_argument('--no-skip', action='store_true')
    a = ap.parse_args()
    if a.collect:
        return collect()
    if a.probe_key:
        return run_shard(a.probe_key, a.shard[0], a.shard[1], not a.no_skip, a.tf_threads)
    if not a.all:
        ap.error('give --probe-key, --all or --collect')
    jobs = []
    for key in sorted(SN.load_labels().probe.unique()):
        n = sum(all(len(v) >= N_PER_GROUP for v in c.values()) for c in candidates(key)[4].values())
        jobs += [(key, s, int(np.ceil(n / SN.SHARD_SIZE))) for s in range(int(np.ceil(n / SN.SHARD_SIZE)))]
    log_dir = os.path.join(SN.FEF_V2, 'logs', MODEL_NAME); os.makedirs(log_dir, exist_ok=True)
    print(f'{MODEL_NAME}: {len(jobs)} shards on {len(set(j[0] for j in jobs))} probes | {a.workers} workers x {a.tf_threads} threads | logs {log_dir}', flush=True)

    def work(job):
        key, s, ns = job
        cmd = [sys.executable, os.path.abspath(__file__), '--probe-key', key, '--shard', str(s), str(ns), '--tf-threads', str(a.tf_threads)] + (['--no-skip'] if a.no_skip else [])
        env = dict(os.environ, OMP_NUM_THREADS=str(a.tf_threads), VECLIB_MAXIMUM_THREADS=str(a.tf_threads))
        with open(os.path.join(log_dir, f'{key}_s{s}.log'), 'w') as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
        print(f'  {key} shard {s}/{ns}: rc={rc}', flush=True); return job, rc
    with ThreadPoolExecutor(a.workers) as ex:
        done = list(ex.map(work, jobs))
    print('FAILED:', [j for j, rc in done if rc] or 'none', flush=True)
    collect()


if __name__ == '__main__':
    main()
