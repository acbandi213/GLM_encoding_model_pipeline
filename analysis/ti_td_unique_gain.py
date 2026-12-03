"""
ti_td_unique_gain.py
====================
Coupling gain (ΔFDE) by source category from the ALREADY-FITTED joint coupling models — no refits.

Both species have one model per target that contains every source category at once
    mouse : GLM_ti_td_side_joint            [task | TI_L | TI_R | TD_L | TD_R | CTL]        (equal-size blocks)
    FEF   : GLM_single_neuron_coupling_tasksplit   [task | every other labelled unit + control units, one weight per task]
For each target the fitted prediction is rebuilt exactly on the held-out frames, then the predictors of ONE source category are
switched off (their weights set to zero, everything else untouched) and the held-out FDE is recomputed:

    ΔFDE(category) = FDE(full model) − FDE(full model without that category)

= the held-out variance that only that category accounts for.  Categories: same-/opposite-side TI, same-/opposite-side TD,
control.  FEF categories differ in size per target, so the same number n of sources is switched off in every category
(n = the smallest category for that target and task, 5 random draws averaged); side is judged inside each task and ΔFDE is
scored on that task's held-out frames, then the two tasks are averaged.  Mouse blocks are equal-size by construction.

A sanity check asserts that the rebuilt full-model FDE equals the FDE the fit stored.

    python analysis/ti_td_unique_gain.py         # builds both caches
"""
import contextlib
import io
import os
import pickle
import sys
import zlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEF_V2 = os.path.join(ROOT, 'NHP_FEF', 'FEF_v2')
for p in (ROOT, FEF_V2, os.path.join(FEF_V2, 'models'), os.path.join(ROOT, 'models', 'unisensory')):
    if p not in sys.path:
        sys.path.insert(0, p)

import analysis.ti_td_noise_corr as NC                                      # noqa: E402
from core.glm_class import make_prediction, deviance                        # noqa: E402

FIVE = ['TI same', 'TI opp', 'TD same', 'TD opp', 'control']
N_DRAWS = 5


def _fde(X, w, w0, y):
    return max(float(np.ravel(deviance(make_prediction(X, w, w0, activation='exp'), y)[0])[0]), 0.0)


# ── FEF ────────────────────────────────────────────────────────────────────────────────────────────
def _fef_probe(key):
    import GLM_single_neuron_coupling_tasksplit as TS
    SN, C = TS.SN, TS.C
    lab = SN.load_labels(); lab = lab[lab.probe == key].sort_values('neuron_idx')
    d = os.path.join(TS.fits_dir(), key, TS.MODEL_DIR)
    if len(lab) < 2 or not os.path.isdir(d):
        return None
    labelled = lab.neuron_idx.values.astype(int)
    ctl = pd.read_csv(TS.CONTROL_CSV); ctl = np.sort(ctl.neuron_idx.values[ctl.probe.values == key].astype(int))
    units = np.concatenate([labelled, ctl])
    cls = dict(zip(labelled, lab.cls.values)); cls.update({int(u): 'CTL' for u in ctl})
    side = NC.fef_movement_side(key, labelled)                              # {ctx: d'} for the labelled units
    side = {c: dict(zip(labelled, np.sign(v))) for c, v in side.items()}
    st = TS.stacking.load_probe_stack(key)
    X, Y, meta = st['X'], st['Y'], st['metadata']
    m = np.isin(meta['context'], TS.PRODUCTION_FIT_KWARGS['contexts'])
    X, Y, ctx = X[m], Y[m], meta['context'][m]
    L = SN.lag_features(Y[:, units].astype(np.float32)); n_b = L.shape[2]
    LT = np.zeros((L.shape[0], L.shape[1], len(TS.TASKS), n_b), np.float32)
    for ti, (code, _) in enumerate(TS.TASKS):
        f = ctx == code; blk = L[f]; sd = blk.std(0, keepdims=True); sd[sd == 0] = 1.0
        LT[f, :, ti, :] = (blk - blk.mean(0, keepdims=True)) / sd
    del L
    pos = {int(u): i for i, u in enumerate(units)}
    rows = []
    for t in labelled:
        if cls[int(t)] not in ('TI', 'TD'):
            continue
        f_t, f_raw = os.path.join(d, f'target_u{t}.pkl'), os.path.join(d, f'sn_ts_u{t}_full.pkl')
        if not (os.path.exists(f_t) and os.path.exists(f_raw)):
            continue
        with open(f_t, 'rb') as f: r = pickle.load(f)
        with open(f_raw, 'rb') as f: R = pickle.load(f)
        src = np.array([pos[int(s)] for s in r['sources']])
        Xa = np.hstack([X, LT[:, src].reshape(len(X), -1)])
        w, w0, y = np.asarray(R['weights'], float), np.asarray(R['w0'], float), Y[:, [int(t)]].astype(float)
        te = np.asarray(R['combined_test_mask'], bool)
        full_all = _fde(Xa[te], w, w0, y[te])
        assert abs(full_all - max(float(np.ravel(R['test_frac_dev'])[0]), 0.0)) < 1e-6, f'{key} u{t}: rebuilt prediction does not reproduce the fit'
        rng = np.random.default_rng((zlib.crc32(key.encode()) + int(t)) % (2**32))
        out = {k: [] for k in FIVE}; n_used = []
        for ti, (code, tag) in enumerate(TS.TASKS):
            mt = np.asarray(R['test_masks'][code], bool)
            if mt.sum() < 50:
                continue
            cats = {k: [] for k in FIVE}
            for s in r['sources']:
                s = int(s); c = cls[s]
                if c == 'CTL': cats['control'].append(s)
                elif c in ('TI', 'TD'): cats[f'{c} ' + ('same' if side[code][s] == side[code][int(t)] else 'opp')].append(s)
            n = min(len(v) for v in cats.values())
            if n < 1:
                continue
            Xt, yt = Xa[mt], y[mt]; full = _fde(Xt, w, w0, yt); n_used.append(n)
            for k, members in cats.items():
                vals = []
                for _ in range(1 if len(members) == n else N_DRAWS):
                    w2 = w.copy()
                    for s in rng.choice(members, n, replace=False):
                        g = R['predictor_info'][f'cpl_u{int(s)}_{tag}']; w2[g['start']:g['end']] = 0.0
                    vals.append(full - _fde(Xt, w2, w0, yt))
                out[k].append(np.mean(vals))
        if n_used:
            rows.append(dict(unit=key.rsplit('_', 1)[0], probe=key, animal='Y' if key.startswith('Ya_') else 'S', target=int(t),
                             target_cls=cls[int(t)], n_matched=float(np.mean(n_used)), fde_full=full_all, **{k: float(np.mean(v)) for k, v in out.items()}))
    return pd.DataFrame(rows)


# ── mouse ──────────────────────────────────────────────────────────────────────────────────────────
def _mouse_session(mouse, date):
    import GLM_ti_td_side_coupling as M
    from core.session_pipeline import BASE_DATA_PATH, open_glm_stacked_data
    d = os.path.join(BASE_DATA_PATH, mouse, date, M.VARIANTS['main'])
    if not os.path.exists(os.path.join(d, 'side_joint_session.pkl')):
        return None
    with contextlib.redirect_stdout(io.StringIO()):
        X, Y, meta = open_glm_stacked_data(mouse, date, print_summary=False)[:3]
    m = np.isin(meta['context'], M.CONTEXTS); X, Y = X[m], Y[m]
    with open(os.path.join(d, f'{M.PREFIX}_session.pkl'), 'rb') as f: S = pickle.load(f)
    side_of = {(int(t), int(k)): s for t, k, s in zip(S['target_idx'], S['fold'], S['side'])}
    rows = []
    for k in (1, 2):
        with open(os.path.join(d, f'{M.PREFIX}_fold{k}_design.pkl'), 'rb') as f: D = pickle.load(f)
        with open(os.path.join(d, f'{M.PREFIX}_fold{k}_JOINT_full.pkl'), 'rb') as f: R = pickle.load(f)
        targets, tcls = np.asarray(D['targets'], int), np.asarray(D['target_cls']).astype(str)
        src = np.array([int(s) for b in M.BLOCKS for s in D['sources'][b]], int)
        Xa = np.hstack([X, M.lag_features(Y[:, src].astype(np.float32))])
        te = np.asarray(R['combined_test_mask'], bool); Xt, Yt = Xa[te], Y[te][:, targets].astype(float)
        W, w0 = np.asarray(R['weights'], float), np.asarray(R['w0'], float).reshape(1, -1)
        full = np.maximum(np.ravel(deviance(make_prediction(Xt, W, w0, activation='exp'), Yt)[0]), 0)
        assert np.allclose(full, np.maximum(np.asarray(R['test_frac_dev'], float), 0), atol=1e-6), f'{mouse}/{date} fold {k}: rebuilt prediction does not reproduce the fit'
        drop = {}
        for b in M.BLOCKS:
            cols = np.concatenate([np.arange(R['predictor_info'][f'cpl_{b}_n{int(s)}']['start'], R['predictor_info'][f'cpl_{b}_n{int(s)}']['end']) for s in D['sources'][b]])
            W2 = W.copy(); W2[cols, :] = 0.0
            drop[b] = full - np.maximum(np.ravel(deviance(make_prediction(Xt, W2, w0, activation='exp'), Yt)[0]), 0)
        for i, (t, c) in enumerate(zip(targets, tcls)):
            s = side_of[(int(t), k)]; o = 'R' if s == 'L' else 'L'
            rows.append({'unit': f'{mouse}_{date}', 'animal': mouse, 'target': int(t), 'target_cls': c, 'fold': k, 'n_matched': float(D['n_block']), 'fde_full': float(full[i]),
                         'TI same': drop[f'TI_{s}'][i], 'TI opp': drop[f'TI_{o}'][i], 'TD same': drop[f'TD_{s}'][i], 'TD opp': drop[f'TD_{o}'][i], 'control': drop['CTL'][i]})
    T = pd.DataFrame(rows)
    return T.groupby(['unit', 'animal', 'target', 'target_cls'], as_index=False)[FIVE + ['n_matched', 'fde_full']].mean()


def build(species, n_jobs=6, force=False):
    f = os.path.join(NC.CACHE, f'{species}_unique_gain.pkl')
    if os.path.exists(f) and not force:
        return pd.read_pickle(f)
    if species == 'mouse':
        from config.session_registry import PPC_AVC
        jobs = [delayed(_mouse_session)(m, d) for m, ds in PPC_AVC.items() for d in ds]
    else:
        jobs = [delayed(_fef_probe)(k) for k in sorted(NC.fef_labels().probe.unique())]
    out = [o for o in Parallel(n_jobs=n_jobs)(jobs) if o is not None and len(o)]
    T = pd.concat(out, ignore_index=True)
    T.to_pickle(f)
    return T


if __name__ == '__main__':
    for sp in ('fef', 'mouse'):
        T = build(sp, force='--force' in sys.argv)
        print(f'{sp}: {len(T):,} targets, {T.unit.nunique()} sessions | matched sources per category: median {T.n_matched.median():.0f}')
        for c in ('TI', 'TD'):
            s = T[T.target_cls == c].groupby('unit')[FIVE].mean().dropna()
            print(f'   {c} targets (n={len(s)} sessions): ' + '  '.join(f'{k} {s[k].mean():+.4f}' for k in FIVE))
