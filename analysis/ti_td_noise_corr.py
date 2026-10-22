"""
ti_td_noise_corr.py
===================
Pairwise noise correlations between TI / Int / TD neurons, mouse PPC and macaque FEF.

No model is fitted.  The base encoding model (mouse GLM_uni, FEF GLM_base) is already on disk with
its weights, so its prediction is rebuilt exactly (rate = exp(X w + w0); reproduces the saved
held-out FDE to 0.0) and subtracted from the activity.  What is left — the residual — is the part of
each neuron's activity the task variables do not explain.  Two neurons whose residuals rise and fall
together share something beyond their tuning: that is the noise correlation.

Per session (mouse) / probe = hemisphere (FEF), for every pair of labelled neurons:
    r_frame       Pearson r of the residuals over all frames (contexts 1 + 2)
    r_frame_test  same, held-out test frames only (the base model never saw them)
    r_trial       residuals summed within a trial, the mean of each (context x trial type) condition
                  removed, correlated over trials — the classic spike-count correlation
    r_signal      Pearson r of the two model-predicted rates = tuning similarity
    dist          mouse: distance between ROI centres (pixels); FEF: depth difference on the probe (um)

Labels: Updated_Figure_4 snCCGP quartile classes (TI top 25 %, TD bottom 25 %, pooled cuts).

    python analysis/ti_td_noise_corr.py            # builds both caches (skips what exists)
"""
import contextlib
import io
import os
import pickle
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEF_V2 = os.path.join(ROOT, 'NHP_FEF', 'FEF_v2')
for p in (ROOT, FEF_V2):
    if p not in sys.path:
        sys.path.insert(0, p)

from core.session_pipeline import BASE_DATA_PATH, open_glm_stacked_data   # noqa: E402
from config.session_registry import PPC_AVC                               # noqa: E402

def _cache_dir(name, base='/Volumes/Akhil Data/Akhil/ProcessedData'):
    """Analysis caches sit directly under ProcessedData (they were under ProcessedData/analysis until 2026-09-20)."""
    for d in (os.path.join(base, name), os.path.join(base, 'analysis', name)):
        if os.path.isdir(d):
            return d
    return os.path.join(base, name)


DIAL_CACHE = _cache_dir('_ti_td_snccgp_dial_cache')
CACHE = _cache_dir('_ti_td_noise_corr_cache')
PROP_TI, PROP_TD = 0.25, 0.25
MOUSE_WINDOW = 'fig3f'          # window of the mouse index labels (paper_figures/windows.py); set to windows.PAPER_WINDOW by the paper notebook
_wtag = lambda: '' if MOUSE_WINDOW == 'fig3f' else f'_{MOUSE_WINDOW}'
CONTEXTS = [1, 2]


def classify(t, prop=None):
    """prop = fraction in each tail (default PROP_TI / PROP_TD = quartiles; 0.20 = the Figure 4 bottom / top 20 % tails)."""
    p_ti, p_td = (PROP_TI, PROP_TD) if prop is None else (prop, prop)
    hi, lo = float(t.snCCGP.quantile(1 - p_ti)), float(t.snCCGP.quantile(p_td))
    t = t.copy()
    t['cls'] = np.where(t.snCCGP >= hi, 'TI', np.where(t.snCCGP <= lo, 'TD', 'Int'))
    return t


def mouse_labels(prop=None):
    t = pd.read_csv(os.path.join(DIAL_CACHE, f'mouse{_wtag()}_raw_index.csv'))      # written by setup_population for that window
    t = t[(t.half.astype(str) == 'all') & np.isfinite(t.snCCGP)]
    return classify(t, prop).rename(columns={'col': 'neuron_idx'})


def fef_labels(prop=None):
    return classify(pd.read_csv(os.path.join(DIAL_CACHE, 'fef_probe_crosswalk_labels.csv')), prop)


def _corr(A):
    """Column-wise Pearson correlation matrix."""
    A = A - A.mean(0)
    sd = A.std(0)
    sd[sd == 0] = np.nan
    return (A / sd).T @ (A / sd) / len(A)


def pair_table(X, Y, meta, res, lab, pos=None):
    """All pairs among the labelled neurons of one simultaneously recorded population."""
    idx = lab.neuron_idx.values.astype(int)
    m = np.isin(meta['context'], CONTEXTS)
    X, Yg = X[m], Y[m][:, idx].astype(float)
    trial, ctx, ttype = meta['trial_id'][m], meta['context'][m], meta['trial_type'][m]
    te = np.asarray(res['combined_test_mask'], bool)
    assert len(te) == len(X), 'test mask and context-filtered frames disagree'
    mu = np.exp(X @ np.asarray(res['weights'])[:, idx] + np.ravel(res['w0'])[idx][None, :])
    R = Yg - mu

    # trial-summed residuals, (context x trial type) condition mean removed
    tr = pd.DataFrame(R).groupby(trial).sum()
    cond = pd.Series(ctx * 100 + ttype).groupby(trial).first()
    Rt = (tr - tr.groupby(cond.values).transform('mean')).values

    C = dict(r_frame=_corr(R), r_frame_test=_corr(R[te]), r_trial=_corr(Rt), r_signal=_corr(mu))
    i, j = np.triu_indices(len(idx), 1)
    out = pd.DataFrame({k: v[i, j] for k, v in C.items()})
    fde = np.asarray(res['test_frac_dev'], float)[idx]
    rate = Yg.mean(0)
    for k, v in (('neuron', idx), ('cls', lab.cls.values), ('snCCGP', lab.snCCGP.values),
                 ('sn_within', lab.sn_within.values), ('fde', fde), ('rate', rate)):
        out[f'{k}_i'], out[f'{k}_j'] = v[i], v[j]
    out['dist'] = np.nan if pos is None else np.linalg.norm(pos[i] - pos[j], axis=1)
    out['n_trials'], out['n_frames'] = len(Rt), len(R)
    return out, dict(r_frame=C['r_frame'].astype(np.float32), cls=lab.cls.values, snCCGP=lab.snCCGP.values)


def side_labels(meta, species):
    """Per-frame side: mouse = choice (0/1); FEF = movement hemifield (right 315/0/45 = 1, left 135/180/225 = 0,
    vertical = -1), the labels snCCGP was computed on."""
    if species == 'mouse':
        return np.asarray(meta['choice']).astype(int)
    ang = np.round(np.asarray(meta['visual_stim'], float) / 45.0) % 8
    return np.where(np.isin(ang, [7, 0, 1]), 1, np.where(np.isin(ang, [3, 4, 5]), 0, -1))


def pair_table_ctx(X, Y, meta, res, lab, species, sel_override=None):
    """Per-context version: noise correlation inside each context, plus each neuron's side preference there.

    sel = d' of the trial-mean activity between the two sides (right − left / choice 1 − choice 0) within the context.
    A pair is 'same' in a context when the two d' have the same sign, 'opposite' otherwise.
    """
    idx = lab.neuron_idx.values.astype(int)
    m = np.isin(meta['context'], CONTEXTS)
    X, Yg = X[m], Y[m][:, idx].astype(float)
    trial, ctx, side = meta['trial_id'][m], meta['context'][m], side_labels(meta, species)[m]
    ttype = meta['trial_type'][m]
    R = Yg - np.exp(X @ np.asarray(res['weights'])[:, idx] + np.ravel(res['w0'])[idx][None, :])
    i, j = np.triu_indices(len(idx), 1)
    rows = []
    for c in CONTEXTS:
        f = ctx == c
        if f.sum() < 100:
            continue
        ym = pd.DataFrame(Yg[f]).groupby(trial[f]).mean()
        s = pd.Series(side[f]).groupby(trial[f]).first().reindex(ym.index).values
        a, b = ym.values[s == 1], ym.values[s == 0]
        sel = (a.mean(0) - b.mean(0)) / np.sqrt((a.var(0) + b.var(0)) / 2 + 1e-12)
        if sel_override is not None:
            sel = sel_override[c]
        tr = pd.DataFrame(R[f]).groupby(trial[f]).sum()
        cond = pd.Series(ttype[f]).groupby(trial[f]).first()
        Rt = (tr - tr.groupby(cond.values).transform('mean')).values
        Cf, Ct = _corr(R[f]), _corr(Rt)
        rows.append(pd.DataFrame(dict(ctx=c, neuron_i=idx[i], neuron_j=idx[j], cls_i=lab.cls.values[i], cls_j=lab.cls.values[j],
                                      sel_i=sel[i], sel_j=sel[j], r_frame=Cf[i, j], r_trial=Ct[i, j])))
    return pd.concat(rows, ignore_index=True)


def _ctx_mouse(mouse, date, LAB):
    lab = LAB[LAB.sid == f'{mouse}_{date}'].sort_values('neuron_idx')
    if len(lab) < 2:
        return None
    with contextlib.redirect_stdout(io.StringIO()):
        X, Y, meta = open_glm_stacked_data(mouse, date, print_summary=False)[:3]
    with open(os.path.join(BASE_DATA_PATH, mouse, date, 'GLM_uni_results', 'GLM_uni_full.pkl'), 'rb') as f:
        res = pickle.load(f)
    t = pair_table_ctx(X, Y, meta, res, lab, 'mouse')
    t['unit'], t['animal'] = f'{mouse}_{date}', mouse
    return t


def fef_movement_side(key, idx):
    """d' between right and left movement hemifields from the MOVEMENT-LOCKED epoch counts, per context — the data the
    snCCGP labels were computed on.  (A whole-trial d' mislabels ~30 % of FEF units: it mixes the visual response to the
    target with the movement response.  With this definition 99 % of TI keep their side across contexts and ~0 % of TD.)"""
    from fef import config as C
    sess, hemi = key.rsplit('_', 1)
    name = sess if sess.startswith('Ya_') else f'kendra_scrappy_{sess}'
    z = np.load(os.path.join(C.RESULTS_DIR, 'epochs', f'{name}_{hemi}.npz'), allow_pickle=True)
    ctx, ang, trunc = z['trial_context'].astype(int), z['trial_movement_direction'], z['trial_truncated'].astype(bool)
    d = np.where(np.isfinite(ang), np.round(ang / 45.0) % 8, -1).astype(int)
    side = np.where(np.isin(d, [7, 0, 1]), 1, np.where(np.isin(d, [3, 4, 5]), 0, -1))
    cnt = np.where(ctx[:, None] == int(C.CTX_SACCADE), z['counts_saccade'], z['counts_pursuit']).astype(float)
    out = {}
    for c in CONTEXTS:
        ok = (~trunc) & (ctx == c) & (side >= 0)
        a, b = cnt[ok & (side == 1)][:, idx], cnt[ok & (side == 0)][:, idx]
        out[c] = (a.mean(0) - b.mean(0)) / np.sqrt((a.var(0) + b.var(0)) / 2 + 1e-12)
    return out


def _ctx_fef(key, LAB):
    from fef import config as C
    from fef.fit import stacking
    lab = LAB[LAB.probe == key].sort_values('neuron_idx')
    if len(lab) < 2:
        return None
    st = stacking.load_probe_stack(key)
    with open(os.path.join(C.RESULTS_DIR, 'fits', key, 'GLM_base_results', 'glm_base_full.pkl'), 'rb') as f:
        res = pickle.load(f)
    t = pair_table_ctx(st['X'], st['Y'], st['metadata'], res, lab, 'fef',
                       sel_override=fef_movement_side(key, lab.neuron_idx.values.astype(int)))
    t['unit'], t['animal'] = key, ('Y' if key.startswith('Ya_') else 'S')
    return t


def build_ctx(species, n_jobs=4, force=False):
    """Per-context pair table (cached): side preference of both neurons + noise correlation inside that context."""
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, f'{species}_pairs_ctx' + (_wtag() if species == 'mouse' else '') + '.pkl')
    if os.path.exists(f) and not force:
        return pd.read_pickle(f)
    if species == 'mouse':
        LAB = mouse_labels()
        jobs = [delayed(_ctx_mouse)(m, d, LAB) for m, ds in PPC_AVC.items() for d in ds]
    else:
        LAB = fef_labels()
        jobs = [delayed(_ctx_fef)(k, LAB) for k in sorted(LAB.probe.unique())]
    t = pd.concat([o for o in Parallel(n_jobs=n_jobs)(jobs) if o is not None], ignore_index=True)
    t['pair'] = ['–'.join(sorted((a, b), key='TI Int TD'.split().index)) for a, b in zip(t.cls_i, t.cls_j)]
    t['same_side'] = np.sign(t.sel_i) == np.sign(t.sel_j)
    t.to_pickle(f)
    return t


# ── time-resolved control: is the same-side excess noise, or un-modelled signal? ──────────────────
def _dprime(a, b):
    return (a.mean(0) - b.mean(0)) / np.sqrt((a.var(0) + b.var(0)) / 2 + 1e-12)


def epoch_table(unit, X, Y, meta, res, lab, species, edges, sel_override=None):
    """Noise correlation by pair type x same/opposite side inside windows of the trial, next to the side information the
    TI neurons carry in that window (d' along each neuron's own preferred side)."""
    idx, cls = lab.neuron_idx.values.astype(int), lab.cls.values
    m = np.isin(meta['context'], CONTEXTS)
    X, Yg = X[m], Y[m][:, idx].astype(float)
    tr, ctx, fit, side = meta['trial_id'][m], meta['context'][m], meta['frame_in_trial'][m], side_labels(meta, species)[m]
    R = Yg - np.exp(X @ np.asarray(res['weights'])[:, idx] + np.ravel(res['w0'])[idx][None, :])
    i, j = np.triu_indices(len(idx), 1)
    types = (('TI–TI', (cls[i] == 'TI') & (cls[j] == 'TI')), ('TD–TD', (cls[i] == 'TD') & (cls[j] == 'TD')),
             ('TI–TD', ((cls[i] == 'TI') & (cls[j] == 'TD')) | ((cls[i] == 'TD') & (cls[j] == 'TI'))))
    out = []
    for c in CONTEXTS:
        fc = ctx == c
        if sel_override is not None:
            sel = sel_override[c]
        else:
            ym = pd.DataFrame(Yg[fc]).groupby(tr[fc]).mean()
            s = pd.Series(side[fc]).groupby(tr[fc]).first().reindex(ym.index).values
            sel = _dprime(ym.values[s == 1], ym.values[s == 0])
        same = np.sign(sel[i]) == np.sign(sel[j])
        for w, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            f = fc & (fit >= lo) & (fit < hi)
            if f.sum() < 200:
                continue
            yw = pd.DataFrame(Yg[f]).groupby(tr[f]).mean()
            sw = pd.Series(side[f]).groupby(tr[f]).first().reindex(yw.index).values
            dw = _dprime(yw.values[sw == 1], yw.values[sw == 0]) * np.sign(sel)
            C = _corr(R[f])[i, j]
            for pair, mk in types:
                for ss in (True, False):
                    k = mk & (same == ss)
                    if k.sum() >= 3:
                        out.append(dict(unit=unit, ctx=c, win=w, pair=pair, same=ss, r=np.nanmean(C[k]), n=int(k.sum()),
                                        side_info_TI=np.nanmean(dw[cls == 'TI'])))
    return pd.DataFrame(out)


def _epoch_mouse(mouse, date, LAB):
    lab = LAB[LAB.sid == f'{mouse}_{date}'].sort_values('neuron_idx')
    if (lab.cls == 'TI').sum() < 5:
        return None
    with contextlib.redirect_stdout(io.StringIO()):
        X, Y, meta = open_glm_stacked_data(mouse, date, print_summary=False)[:3]
    with open(os.path.join(BASE_DATA_PATH, mouse, date, 'GLM_uni_results', 'GLM_uni_full.pkl'), 'rb') as f:
        res = pickle.load(f)
    q = np.quantile(meta['frame_in_trial'][np.isin(meta['context'], CONTEXTS)], np.linspace(0, 1, 7))   # six equal-count windows
    q[-1] += 1
    return epoch_table(f'{mouse}_{date}', X, Y, meta, res, lab, 'mouse', q)


def _epoch_fef(key, LAB):
    from fef import config as C
    from fef.fit import stacking
    lab = LAB[LAB.probe == key].sort_values('neuron_idx')
    if (lab.cls == 'TI').sum() < 3:
        return None
    st = stacking.load_probe_stack(key)
    with open(os.path.join(C.RESULTS_DIR, 'fits', key, 'GLM_base_results', 'glm_base_full.pkl'), 'rb') as f:
        res = pickle.load(f)
    edges = np.array([0, 5, 10, 15, 20, 25, 30, 36, 100])          # 40-ms bins; window 0 = the 200 ms BEFORE target onset
    return epoch_table(key, st['X'], st['Y'], st['metadata'], res, lab, 'fef', edges,
                       sel_override=fef_movement_side(key, lab.neuron_idx.values.astype(int)))


def build_epoch(species, n_jobs=6, force=False):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, f'{species}_epoch' + (_wtag() if species == 'mouse' else '') + '.pkl')
    if os.path.exists(f) and not force:
        return pd.read_pickle(f)
    if species == 'mouse':
        LAB = mouse_labels()
        jobs = [delayed(_epoch_mouse)(m, d, LAB) for m, ds in PPC_AVC.items() for d in ds]
    else:
        LAB = fef_labels()
        jobs = [delayed(_epoch_fef)(k, LAB) for k in sorted(LAB.probe.unique())]
    t = pd.concat([o for o in Parallel(n_jobs=n_jobs)(jobs) if o is not None], ignore_index=True)
    t.to_pickle(f)
    return t


# ── five-category version (same axes as the coupling-gain bars): same/opposite-side TI, same/opposite-side TD, control ──
FIVE = ['TI same', 'TI opp', 'TD same', 'TD opp', 'control']


def _fde_match(pool, fde, ref, n, rng):
    """n neurons from `pool` whose base FDE matches a random n of `ref` (greedy nearest neighbour, no replacement)."""
    pool = list(pool)
    want = np.sort(fde[rng.choice(ref, size=min(n, len(ref), len(pool)), replace=False)])[::-1]
    out = []
    for v in want:
        j = min(pool, key=lambda i: abs(fde[i] - v))
        out.append(j)
        pool.remove(j)
    return np.sort(np.array(out, int))


def five_table(unit, X, Y, meta, res, lab, ctl_pool, species, sel_override=None, seed=0):
    """Per target class (TI, TD) and context: mean noise correlation of a target with same-/opposite-side TI partners,
    same-/opposite-side TD partners, and FDE-matched control neurons outside the class.  One row per target neuron x context."""
    rng = np.random.default_rng(seed)
    idx, cls = lab.neuron_idx.values.astype(int), lab.cls.values
    fde = np.asarray(res['test_frac_dev'], float)
    ti = idx[cls == 'TI']
    ctl = _fde_match(ctl_pool, fde, ti if len(ti) else idx, max((cls == 'TI').sum(), (cls == 'TD').sum()), rng)
    allu = np.concatenate([idx, ctl]); is_ctl = np.r_[np.zeros(len(idx), bool), np.ones(len(ctl), bool)]
    c_all = np.r_[cls, np.full(len(ctl), 'CTL', dtype=object)]
    m = np.isin(meta['context'], CONTEXTS)
    X, Yg = X[m], Y[m][:, allu].astype(float)
    trial, ctx, side = meta['trial_id'][m], meta['context'][m], side_labels(meta, species)[m]
    R = Yg - np.exp(X @ np.asarray(res['weights'])[:, allu] + np.ravel(res['w0'])[allu][None, :])
    rows = []
    for c in CONTEXTS:
        f = ctx == c
        if f.sum() < 100:
            continue
        if sel_override is not None:
            sel = np.r_[sel_override[c], np.zeros(len(ctl))]
        else:
            ym = pd.DataFrame(Yg[f]).groupby(trial[f]).mean()
            s = pd.Series(side[f]).groupby(trial[f]).first().reindex(ym.index).values
            a, b = ym.values[s == 1], ym.values[s == 0]
            sel = (a.mean(0) - b.mean(0)) / np.sqrt((a.var(0) + b.var(0)) / 2 + 1e-12)
        C = _corr(R[f]); np.fill_diagonal(C, np.nan)
        sg = np.sign(sel)
        for t in np.where(np.isin(c_all, ['TI', 'TD']))[0]:
            same = sg == sg[t]
            r = dict(unit=unit, ctx=c, neuron=int(allu[t]), target_cls=c_all[t], fde=fde[allu[t]])
            for k, mk in (('TI same', (c_all == 'TI') & same), ('TI opp', (c_all == 'TI') & ~same),
                          ('TD same', (c_all == 'TD') & same), ('TD opp', (c_all == 'TD') & ~same), ('control', is_ctl)):
                v = C[t, mk]
                r[k], r['n_' + k] = (np.nanmean(v) if np.isfinite(v).any() else np.nan), int(np.isfinite(v).sum())
            rows.append(r)
    out = pd.DataFrame(rows)
    out['fde_ctl'], out['fde_ti'] = fde[ctl].mean() if len(ctl) else np.nan, fde[ti].mean() if len(ti) else np.nan
    return out


def _five_mouse(mouse, date, LAB):
    lab = LAB[LAB.sid == f'{mouse}_{date}'].sort_values('neuron_idx')
    if len(lab) < 4:
        return None
    with contextlib.redirect_stdout(io.StringIO()):
        X, Y, meta = open_glm_stacked_data(mouse, date, print_summary=False)[:3]
    with open(os.path.join(BASE_DATA_PATH, mouse, date, 'GLM_uni_results', 'GLM_uni_full.pkl'), 'rb') as f:
        res = pickle.load(f)
    fde = np.asarray(res['test_frac_dev'], float)
    pool = np.setdiff1d(np.where(fde > 0.10)[0], lab.neuron_idx.values)          # responsive, outside the Choice-class group
    t = five_table(f'{mouse}_{date}', X, Y, meta, res, lab, pool, 'mouse')
    t['animal'] = mouse
    return t


def _five_fef(key, LAB, QC):
    from fef import config as C
    from fef.fit import stacking
    lab = LAB[LAB.probe == key].sort_values('neuron_idx')
    if len(lab) < 4:
        return None
    st = stacking.load_probe_stack(key)
    with open(os.path.join(C.RESULTS_DIR, 'fits', key, 'GLM_base_results', 'glm_base_full.pkl'), 'rb') as f:
        res = pickle.load(f)
    fde = np.asarray(res['test_frac_dev'], float)
    pool = np.setdiff1d(np.intersect1d(np.where(fde > 0.05)[0], QC.get(key, np.array([], int))), lab.neuron_idx.values)   # responsive, QC-passed, outside the Direction group
    t = five_table(key, st['X'], st['Y'], st['metadata'], res, lab, pool, 'fef',
                   sel_override=fef_movement_side(key, lab.neuron_idx.values.astype(int)))
    t['animal'] = 'Y' if key.startswith('Ya_') else 'S'
    return t


def build_five(species, n_jobs=6, force=False, prop=None):
    """prop: tail fraction of the TI / TD labels (None = quartiles, cached as <species>_five.pkl; e.g. 0.2 -> <species>_five_tails20.pkl)."""
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, (f'{species}_five' if prop is None else f'{species}_five_tails{int(round(100 * prop))}') + (_wtag() if species == 'mouse' else '') + '.pkl')
    if os.path.exists(f) and not force:
        return pd.read_pickle(f)
    if species == 'mouse':
        LAB = mouse_labels(prop)
        jobs = [delayed(_five_mouse)(m, d, LAB) for m, ds in PPC_AVC.items() for d in ds]
    else:
        import analysis.glm_classes as GC
        from fef import config as C
        LAB = fef_labels(prop)
        les = GC.load_fef_table(C.RESULTS_DIR, verbose=False)
        QC = {k: g.neuron_idx.values[g.pass_qc.values.astype(bool)].astype(int) for k, g in les.groupby('unit_key')}
        jobs = [delayed(_five_fef)(k, LAB, QC) for k in sorted(LAB.probe.unique())]
    t = pd.concat([o for o in Parallel(n_jobs=n_jobs)(jobs) if o is not None], ignore_index=True)
    t.to_pickle(f)
    return t


# ── mouse ────────────────────────────────────────────────────────────────────
def _mouse_positions(mouse, date, n_neurons):
    d = os.path.join(BASE_DATA_PATH, mouse, date, 'suite2p', 'plane0')
    try:
        ic = np.load(os.path.join(d, 'iscell.npy'))[:, 0] > 0
        st = np.load(os.path.join(d, 'stat.npy'), allow_pickle=True)
        if ic.sum() != n_neurons:
            return None
        return np.array([s['med'] for s in st[ic]], float)
    except Exception:
        return None


def mouse_session(mouse, date, LAB):
    sid = f'{mouse}_{date}'
    lab = LAB[LAB.sid == sid].sort_values('neuron_idx')
    if len(lab) < 2:
        return None
    with contextlib.redirect_stdout(io.StringIO()):
        X, Y, meta = open_glm_stacked_data(mouse, date, print_summary=False)[:3]
    with open(os.path.join(BASE_DATA_PATH, mouse, date, 'GLM_uni_results', 'GLM_uni_full.pkl'), 'rb') as f:
        res = pickle.load(f)
    pos = _mouse_positions(mouse, date, Y.shape[1])
    t, M = pair_table(X, Y, meta, res, lab, None if pos is None else pos[lab.neuron_idx.values.astype(int)])
    t['unit'], t['animal'] = sid, mouse
    return t, (sid, M)


# ── FEF ──────────────────────────────────────────────────────────────────────
def _fef_depths(key):
    """Per-unit depth (um) in design-column order, cached; None if the .mat cannot be read."""
    from fef.fit import stacking
    from fef.io.matio import NHPMatFile
    f = os.path.join(CACHE, 'fef_depths', f'{key}.npy')
    if os.path.exists(f):
        return np.load(f)
    sess, label = key.rsplit('_', 1)
    try:
        with NHPMatFile(stacking.session_mat_path(sess, 'Y' if key.startswith('Ya_') else 'S')) as mf:
            depths, _ = mf.unit_depths(list(mf.probe_labels).index(label))
        os.makedirs(os.path.dirname(f), exist_ok=True)
        np.save(f, depths)
        return depths
    except Exception as e:                                   # noqa: BLE001
        print(f'  {key}: no depths ({type(e).__name__}: {e})')
        return None


def fef_probe(key, LAB, depths):
    from fef import config as C
    from fef.fit import stacking
    lab = LAB[LAB.probe == key].sort_values('neuron_idx')
    if len(lab) < 2:
        return None
    st = stacking.load_probe_stack(key)
    with open(os.path.join(C.RESULTS_DIR, 'fits', key, 'GLM_base_results', 'glm_base_full.pkl'), 'rb') as f:
        res = pickle.load(f)
    pos = None
    if depths is not None and len(depths) == st['Y'].shape[1]:
        pos = depths[lab.neuron_idx.values.astype(int)][:, None]
    t, M = pair_table(st['X'], st['Y'], st['metadata'], res, lab, pos)
    t['unit'], t['animal'] = key, ('Y' if key.startswith('Ya_') else 'S')
    return t, (key, M)


def build(species, n_jobs=4, force=False):
    os.makedirs(CACHE, exist_ok=True)
    f_pairs, f_mats = os.path.join(CACHE, f'{species}_pairs' + (_wtag() if species == 'mouse' else '') + '.pkl'), os.path.join(CACHE, f'{species}_matrices' + (_wtag() if species == 'mouse' else '') + '.pkl')
    if os.path.exists(f_pairs) and not force:
        return pd.read_pickle(f_pairs)
    if species == 'mouse':
        LAB = mouse_labels()
        jobs = [delayed(mouse_session)(m, d, LAB) for m, ds in PPC_AVC.items() for d in ds]
    else:
        LAB = fef_labels()
        keys = sorted(LAB.probe.unique())
        depths = {k: _fef_depths(k) for k in keys}           # .mat reads stay serial (single HDF5 reader)
        jobs = [delayed(fef_probe)(k, LAB, depths[k]) for k in keys]
    out = [o for o in Parallel(n_jobs=n_jobs)(jobs) if o is not None]
    pairs = pd.concat([o[0] for o in out], ignore_index=True)
    pairs['pair'] = ['–'.join(sorted((a, b), key='TI Int TD'.split().index)) for a, b in zip(pairs.cls_i, pairs.cls_j)]
    pairs.to_pickle(f_pairs)
    with open(f_mats, 'wb') as f:
        pickle.dump(dict(o[1] for o in out), f)
    return pairs


if __name__ == '__main__':
    for sp in ('fef', 'mouse'):
        p = build(sp, force='--force' in sys.argv)
        print(f'{sp}: {p.unit.nunique()} sessions/probes, {len(p):,} pairs | '
              + ', '.join(f'{k} {v:,}' for k, v in p.pair.value_counts().items())
              + f' | dist available for {p.dist.notna().mean()*100:.0f}% of pairs')
