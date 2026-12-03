"""Per-neuron selectivity tables for the Posani et al. 2026 supplementary analyses (FigS_7 categorical structure,
FigS_8 separability / dimensionality). Same neuron groups, trials and windows as the paper notebooks:

  mouse  39 PPC sessions, gate0 epoch cache. Choice group = GLM lesion 'Choice' class (analysis/glm_classes.py,
         FDE > 0.10); responsive = FDE > 0.10. Dial window 'fig3f' (frames 0-60 + 75-120; where snCCGP / TI-TD are
         defined); epochs = stimulus window (frames 15-60) and choice window (frames 60-105), as in TI_TD_geometry_8cond.
  FEF    26 sessions (S 16, Y 10), bilateral probes pooled. Direction group = lesion 'Direction' class (QC, FDE > 0.05);
         responsive = QC & FDE > 0.05. Dial window = -50..+50 ms around movement onset (rate); epochs = onset (-50..+50)
         and steady state (+100..+400 ms), as in TI_TD_geometry_8cond. Output = hemifield (verticals dropped).

Design of the 8 conditions (both species): context (-1 = visual / saccade, +1 = audio / pursuit) x output (-1 = left
choice / left hemifield, +1 = right) x epoch (-1 = early, +1 = late). Every trial contributes to both epochs.

Per neuron (one row), everything in units of the neuron's pooled within-condition SD:
  s1, s2, v1, v2      output selectivity (d') in context 1 / 2 in the dial window, and its sampling variance
  a_<contrast>, va_<contrast>   the 7 orthogonal contrasts of the 8 condition means and their sampling variances
                      (ctx, out, ep, ctx_out, ctx_ep, out_ep, ctx_out_ep); unit-normalised they are exactly the
                      published z-scored condition profile up to a fixed rotation
  m0..m7              raw condition means (for the published raw-space pipeline); order = (ctx, out, ep) binary
  snCCGP, sn_within, cls   the paper's all-trial index and TI / Int / TD quartile label (group neurons only)
"""
from __future__ import annotations

import os
import pickle
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
FEF_V2 = os.path.join(ROOT, 'NHP_FEF', 'FEF_v2')
if FEF_V2 not in sys.path:
    sys.path.insert(0, FEF_V2)

from core.session_pipeline import BASE_DATA_PATH  # noqa: E402

CACHE = os.path.join(BASE_DATA_PATH, '_categorical_structure_cache')
DIAL_CACHE = os.path.join(BASE_DATA_PATH, '_ti_td_snccgp_dial_cache')
CONTRASTS = ['ctx', 'out', 'ep', 'ctx_out', 'ctx_ep', 'out_ep', 'ctx_out_ep']
PROP_TI = PROP_TD = 0.25


# ── session loaders (logic copied from analysis/paper/setup_population.py and build_ti_td_geometry_8cond_notebook.py) ──

def load_mouse():
    import analysis.glm_classes as GC
    import analysis.sn_ccgp as sn
    from config.session_registry import PPC_AVC

    def load_pkl(d, name):
        for nm in (name, name.replace('glm_uni', 'GLM_uni')):
            p = os.path.join(d, nm)
            if os.path.exists(p):
                with open(p, 'rb') as f:
                    return pickle.load(f)
        return None
    rows = []
    for mouse, dates in PPC_AVC.items():
        for date in dates:
            d = os.path.join(BASE_DATA_PATH, mouse, date, 'GLM_uni_results')
            full, les = load_pkl(d, 'glm_uni_full.pkl'), load_pkl(d, 'glm_uni_lesion_all.pkl')
            if full is None or les is None:
                continue
            n = len(full['test_frac_dev'])
            r = pd.DataFrame({'session_id': f'{mouse}_{date}', 'mouse': mouse, 'neuron_idx': np.arange(n),
                              'test_frac_dev': full['test_frac_dev']})
            for grp in les['groups']:
                r[f'delta_{grp}'] = les['delta_frac_dev'].get(grp, np.full(n, np.nan))
            rows.append(r)
    mdf = GC.classify(pd.concat(rows, ignore_index=True), 'mouse')
    mdf['pass_qc'] = True
    mdf['is_choice'] = GC.group_neurons(mdf, 'mouse')
    with open(os.path.join(BASE_DATA_PATH, 'gate0_epoch_cache.pkl'), 'rb') as f:
        G0 = pickle.load(f)
    S = {}
    for sid in mdf.session_id.unique():
        k = sid.replace('_', '/', 1)
        if k not in G0:
            continue
        t, Xd = sn.prepare_session(G0[k], 'fig3f')
        _, Xe = sn.prepare_session(G0[k], 'stim')
        _, Xl = sn.prepare_session(G0[k], 'choice')
        g = mdf[mdf.session_id == sid]
        if Xd.shape[1] != len(g):
            print(sid, 'neuron count mismatch - skipped')
            continue
        S[sid] = dict(X_dial=Xd.astype(np.float32), X_early=Xe.astype(np.float32), X_late=Xl.astype(np.float32),
                      y=(t['ch'].to_numpy() > 0).astype(int), ctx=t['context'].to_numpy().astype(int),
                      valid=np.ones(len(t), bool), group=g[g.is_choice].neuron_idx.values.astype(int),
                      resp=g[g.is_responsive].neuron_idx.values.astype(int), animal=g.mouse.iloc[0])
    return S


def load_fef():
    import analysis.glm_classes as GC
    from fef import config as CFG
    FITS, EPOCHDIR, BINDIR = (os.path.join(CFG.RESULTS_DIR, d) for d in ('fits', 'epochs', 'epochs_binned'))
    WP2 = os.path.join(CFG.RESULTS_DIR, 'WP2')
    session_of = lambda p: p.rsplit('_', 1)[0]
    monkey_of = lambda p: 'Y' if p.startswith('Ya_') else 'S'

    def epoch_file(probe):
        sess, hemi = probe.rsplit('_', 1)
        return f"{sess if sess.startswith('Ya_') else 'kendra_scrappy_' + sess}_{hemi}.npz"
    rows = []
    for key in sorted(os.listdir(FITS)):
        p = os.path.join(FITS, key, 'GLM_base_results', 'glm_base_full.pkl')
        if not os.path.exists(p):
            continue
        with open(p, 'rb') as f:
            R = pickle.load(f)
        rows.append(pd.DataFrame({'probe': key, 'neuron_idx': np.arange(len(R['test_frac_dev'])),
                                  'test_frac_dev': R['test_frac_dev']}))
    fdf = pd.concat(rows, ignore_index=True)
    fdf['session'] = fdf.probe.map(session_of)
    fdf['is_responsive'] = fdf.test_frac_dev > 0.05
    w2 = pd.read_csv(os.path.join(WP2, 'dgi_units.csv'))
    w2['probe'] = w2['session'].str.replace('kendra_scrappy_', '', regex=False) + '_' + w2['probe']
    w2 = w2.rename(columns={'unit': 'neuron_idx'})[['probe', 'neuron_idx', 'pass_qc']]
    w2['pass_qc'] = w2.pass_qc.astype(str) == 'True'
    fdf = fdf.merge(w2, on=['probe', 'neuron_idx'], how='left')
    fdf['pass_qc'] = fdf.pass_qc.fillna(False).astype(bool)
    LES = GC.load_fef_table(CFG.RESULTS_DIR, verbose=False)
    LES['is_direction'] = GC.group_neurons(LES, 'fef')
    fdf = fdf.merge(LES[['unit_key', 'neuron_idx', 'is_direction']].rename(columns={'unit_key': 'probe'}),
                    on=['probe', 'neuron_idx'], how='left')
    fdf['is_direction'] = fdf.is_direction.fillna(False).astype(bool)
    assert int(fdf.is_direction.sum()) == int(LES.is_direction.sum()), 'direction neurons lost in the join'
    RIGHT, LEFT = {7, 0, 1}, {3, 4, 5}
    S_CTX, P_CTX = int(CFG.CTX_SACCADE), int(CFG.CTX_PURSUIT)
    ONSET_S, STEADY_S = 0.100, 0.300
    S = {}
    for sess_, probes in fdf.groupby('session').probe.unique().items():
        mats, smats, ref, col = [], [], None, {}
        for key in sorted(probes):
            z = np.load(os.path.join(EPOCHDIR, epoch_file(key)), allow_pickle=True)
            zb = np.load(os.path.join(BINDIR, epoch_file(key)), allow_pickle=True)
            ctx = z['trial_context'].astype(int)
            ang = z['trial_movement_direction']
            trunc = z['trial_truncated'].astype(bool)
            binned = zb['counts_move_binned']
            assert binned.shape[0] == len(ctx) and np.allclose(zb['bin_edges_ms'][[16, 20, 32]], [0, 100, 400]), key
            ident = (ctx, np.nan_to_num(ang), z['trial_block'], z['trial_trial'])
            if ref is None:
                ref, ang_ref, trunc_any, valid = ident, ang, trunc.copy(), binned[:, 0, 0] >= 0
            else:
                assert all(np.array_equal(a, b) for a, b in zip(ref, ident)), f'{sess_}: bilateral trial tables differ'
                trunc_any |= trunc
                valid &= binned[:, 0, 0] >= 0
            counts = np.where(ctx[:, None] == S_CTX, z['counts_saccade'], z['counts_pursuit']).astype(float)
            off = sum(m.shape[1] for m in mats)
            for u in range(counts.shape[1]):
                col[(key, u)] = off + u
            mats.append(counts / ONSET_S)
            smats.append(binned[:, :, 20:32].astype(float).sum(2) / STEADY_S)
        ctx = ref[0]
        dirs = np.where(np.isfinite(ang_ref), np.round(ang_ref / 45.0) % 8, -1).astype(int)
        hemi = np.full(len(ctx), -1)
        hemi[np.isin(dirs, list(RIGHT))] = 1
        hemi[np.isin(dirs, list(LEFT))] = 0
        ok = (~trunc_any) & np.isfinite(ang_ref) & np.isin(ctx, [S_CTX, P_CTX]) & (hemi >= 0)
        g = fdf[fdf.session == sess_]
        idx = lambda m: np.array([col[(p, u)] for p, u in zip(g[m].probe, g[m].neuron_idx)], int)
        X = np.concatenate(mats, 1)[ok].astype(np.float32)
        S[sess_] = dict(X_dial=X, X_early=X, X_late=np.concatenate(smats, 1)[ok].astype(np.float32),
                        y=hemi[ok], ctx=ctx[ok], valid=valid[ok], dirs=dirs[ok],
                        group=idx(g.is_direction.to_numpy()), resp=idx((g.pass_qc & g.is_responsive).to_numpy()),
                        animal=monkey_of(sorted(probes)[0]))
    return S


LOADERS = {'mouse': load_mouse, 'fef': load_fef}


# ── per-neuron selectivity ────────────────────────────────────────────────────────────────────────────────────────

def _dprime(X, y, m):
    """d' of every column between y==1 and y==0 on trials m, with its sampling variance."""
    a, b = X[m & (y == 1)], X[m & (y == 0)]
    n1, n0 = len(a), len(b)
    sd = np.sqrt((a.var(0, ddof=1) + b.var(0, ddof=1)) / 2)
    with np.errstate(invalid='ignore', divide='ignore'):
        d = (a.mean(0) - b.mean(0)) / sd
    v = (n1 + n0) / (n1 * n0) + d ** 2 / (2 * (n1 + n0))
    return d, v, n1, n0


def session_table(sid, e, cols):
    X_d, X_e, X_l = e['X_dial'][:, cols], e['X_early'][:, cols], e['X_late'][:, cols]
    y, ctx, valid = e['y'], e['ctx'], e['valid']
    c1, c2 = ctx == ctx.min(), ctx == ctx.max()
    s1, v1, _, _ = _dprime(X_d, y, c1)
    s2, v2, _, _ = _dprime(X_d, y, c2)
    # 8 condition means; condition index = 4*ctx01 + 2*out + ep
    M, W, n_cell = np.zeros((len(cols), 8)), [], []
    U, Dd = [], []
    for ci, cm in enumerate((c1, c2)):
        for o in (0, 1):
            m = cm & (y == o) & valid
            xe, xl = X_e[m], X_l[m]
            M[:, 4 * ci + 2 * o + 0], M[:, 4 * ci + 2 * o + 1] = xe.mean(0), xl.mean(0)
            W += [xe.var(0, ddof=1), xl.var(0, ddof=1)]
            U.append(((xe + xl) / 2).var(0, ddof=1) / m.sum())    # var of the epoch-summed cell mean
            Dd.append(((xl - xe) / 2).var(0, ddof=1) / m.sum())   # var of the epoch-difference cell mean
            n_cell.append(int(m.sum()))
    sd = np.sqrt(np.mean(W, 0))
    codes = np.array([[(-1 if (c >> 2) & 1 == 0 else 1), (-1 if (c >> 1) & 1 == 0 else 1), (-1 if c & 1 == 0 else 1)]
                      for c in range(8)], float)                   # ctx, out, ep
    C = np.column_stack([codes[:, 0], codes[:, 1], codes[:, 2], codes[:, 0] * codes[:, 1], codes[:, 0] * codes[:, 2],
                         codes[:, 1] * codes[:, 2], codes[:, 0] * codes[:, 1] * codes[:, 2]])
    with np.errstate(invalid='ignore', divide='ignore'):
        A = (M @ C) / 8 / sd[:, None]
        vs, vd = np.sum(U, 0) / 16 / sd ** 2, np.sum(Dd, 0) / 16 / sd ** 2
    VA = np.column_stack([vs, vs, vd, vs, vd, vd, vd])            # contrasts summing vs differencing the two epochs
    out = pd.DataFrame({'sid': sid, 'animal': e['animal'], 'col': cols, 's1': s1, 's2': s2, 'v1': v1, 'v2': v2,
                        'min_cell': min(n_cell)})
    for j, c in enumerate(CONTRASTS):
        out[f'a_{c}'], out[f'va_{c}'] = A[:, j], VA[:, j]
    for c in range(8):
        out[f'm{c}'] = M[:, c]
    return out


def ti_td_labels(tag):
    I = pd.read_csv(os.path.join(DIAL_CACHE, f'{tag}_raw_index.csv'), dtype={'sid': str, 'half': str})
    I = I[(I.half == 'all') & np.isfinite(I.snCCGP)].copy()
    hi, lo = I.snCCGP.quantile(1 - PROP_TI), I.snCCGP.quantile(PROP_TD)
    I['cls'] = np.where(I.snCCGP >= hi, 'TI', np.where(I.snCCGP <= lo, 'TD', 'Int'))
    return I[['sid', 'col', 'snCCGP', 'sn_within', 'cls']]


def selectivity_table(tag, rebuild=False):
    """One row per group-or-responsive neuron. Cached as CSV in CACHE."""
    f = os.path.join(CACHE, f'{tag}_selectivity.csv')
    if os.path.exists(f) and not rebuild:
        return pd.read_csv(f, dtype={'sid': str})
    os.makedirs(CACHE, exist_ok=True)
    S = LOADERS[tag]()
    parts = []
    for sid, e in S.items():
        cols = np.union1d(e['group'], e['resp'])
        t = session_table(sid, e, cols)
        t['is_group'] = np.isin(cols, e['group'])
        t['is_resp'] = np.isin(cols, e['resp'])
        parts.append(t)
    T = pd.concat(parts, ignore_index=True)
    T = T.merge(ti_td_labels(tag), on=['sid', 'col'], how='left')
    T.to_csv(f, index=False)
    return T
