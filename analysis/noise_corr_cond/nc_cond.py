"""
nc_cond.py
==========
Condition-matched noise correlations of TI / TD neurons, mouse PPC and macaque FEF.

Why a second version: Figure S6 correlates GLM residuals frame by frame over all trials of a task. Anything the GLM misses
that is locked to the side and the time in the trial survives in those residuals with the same sign for neurons that
prefer the same side, so part of the "same-side noise correlation" can be leftover signal. Here nothing is modelled:

    1. activity is summed in a fixed window per trial (spike-count / calcium-count correlation)
    2. each neuron is z-scored inside each FULL condition, so every condition-locked mean is gone
           mouse: task x stimulus x choice            (errors are their own conditions)
           FEF:   task x target direction (+ step direction x speed in pursuit), correct trials only
    3. optionally regress out, inside each condition, slow drift (trial time) and movement vigour
           mouse: lateral and forward running velocity in the window
           FEF:   reaction time, movement amplitude, angular error of the movement
    4. correlate the z-scores of every pair inside groups of trials:
           mouse: choice side x outcome     FEF: each of the 8 directions
    5. a tuning-matched control: for every TI / TD pair, the mean r of the 10 non-TI/TD pairs with the closest
       side tuning (same preferred sides, nearest |d'| of both neurons and geometric-mean rate)

Outputs (cached under ProcessedData/_noise_corr_cond_cache):
    <species>_agg.pkl    one row per session x window x variant x task x group x pair class x side relation:
                         mean r, mean tuning-matched control r, number of pairs
    <species>_pairs.pkl  pair-level table (primary window, 'plain' variant): r in each task, split-half r inside each
                         task, side tuning of both neurons in each task -> the cross-task questions

    python analysis/noise_corr_cond/nc_cond.py [mouse|fef] [--force]
"""
import contextlib
import glob
import io
import os
import pickle
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FEF_V2 = os.path.join(ROOT, 'NHP_FEF', 'FEF_v2')
for p in (ROOT, FEF_V2):
    if p not in sys.path:
        sys.path.insert(0, p)

from analysis.ti_td_noise_corr import _cache_dir, _corr, mouse_labels, fef_labels   # noqa: E402

CACHE = _cache_dir('_noise_corr_cond_cache')
TASKS = [1, 2]                       # mouse: visual / audio; FEF: saccade / pursuit
TAIL = 0.20                          # TI / TD = bottom / top 20 % of snCCGP (Figure 4 definition)
MIN_PER_COND = 5                     # trials a condition needs to be z-scored
MIN_PER_GROUP = 20                   # trials a group needs for a correlation
K_MATCH = 10                         # control pairs averaged per TI / TD pair
VARIANTS = ('plain', 'drift', 'drift_move')
PAIR_CLASSES = {('TI', 'TI'): 'TI–TI', ('TD', 'TD'): 'TD–TD', ('TI', 'TD'): 'TI–TD', ('TD', 'TI'): 'TI–TD'}

MOUSE_WINDOWS = {                    # frames relative to trial start ('early') or turn onset (others), 15 Hz
    'early':    ('start', 0, 8),     # first ~0.5 s of the trial
    'premove':  ('turn', -30, -15),  # -2 to -1 s before the turn (Figure 2 window)
    'preturn':  ('turn', -15, 0),    # last second before the turn
    'postturn': ('turn', 0, 15),     # first second after the turn
}
MOUSE_SIDE_WINDOW = ('turn', -30, 15)   # side preference: -2 s to +1 s around the turn, correct trials
FEF_WINDOWS = ('baseline', 'visual', 'premove', 'move')   # -100..0 before target | 50..150 after target | -200..0 | -50..50 movement
PRIMARY = {'mouse': 'premove', 'fef': 'move'}


# ── core: z-score inside conditions, regress covariates, correlate inside groups ─────────────────
def cond_residuals(A, cond, cov=None):
    """A (trials, neurons) -> z-scores inside each condition, after regressing `cov` (trials, k) inside the condition.
    Trials of conditions with < MIN_PER_COND trials are NaN."""
    E = np.full(A.shape, np.nan)
    for c in np.unique(cond):
        m = cond == c
        if m.sum() < MIN_PER_COND:
            continue
        a = A[m] - A[m].mean(0)
        if cov is not None and cov.shape[1]:
            k = cov[m] - cov[m].mean(0)
            k = k[:, k.std(0) > 0]
            if k.shape[1] and m.sum() > k.shape[1] + 3:
                a = a - k @ np.linalg.lstsq(k, a, rcond=None)[0]
        sd = a.std(0)
        a = np.where(sd > 0, a / np.where(sd > 0, sd, 1), 0.0)
        E[m] = a
    return E


def group_corr(E, g):
    m = g & np.isfinite(E[:, 0])
    return _corr(E[m]) if m.sum() >= MIN_PER_GROUP else None


def dprime(a, b):
    return (a.mean(0) - b.mean(0)) / np.sqrt((a.var(0) + b.var(0)) / 2 + 1e-12)


# ── tuning-matched control ───────────────────────────────────────────────────
def matched_control(R, cls, sel, rate, iu, ju, rng):
    """For every TI / TD pair (iu, ju): mean r of the K_MATCH non-TI/TD pairs with the same preferred sides and the nearest
    (|d'| smaller, |d'| larger, log geometric-mean rate). Returns an array aligned to (iu, ju)."""
    ctl = np.where(~np.isin(cls, ['TI', 'TD']))[0]
    out = np.full(len(iu), np.nan)
    if len(ctl) < 4:
        return out
    ci, cj = np.triu_indices(len(ctl), 1)
    ci, cj = ctl[ci], ctl[cj]
    if len(ci) > 200_000:
        k = rng.choice(len(ci), 200_000, replace=False); ci, cj = ci[k], cj[k]

    def feats(i, j):
        a, b = np.abs(sel[i]), np.abs(sel[j])
        return np.c_[np.minimum(a, b), np.maximum(a, b), np.log(np.sqrt(rate[i] * rate[j]) + 1e-6)]

    def key(i, j):                       # 2 = both prefer side 1, 0 = both side 0, 1 = opposite sides
        return (sel[i] > 0).astype(int) + (sel[j] > 0).astype(int)

    fc, kc, rc = feats(ci, cj), key(ci, cj), R[ci, cj]
    ft, kt = feats(iu, ju), key(iu, ju)
    mu, sd = fc.mean(0), fc.std(0) + 1e-9
    for k in (0, 1, 2):
        mc, mt = (kc == k) & np.isfinite(rc), kt == k
        if mc.sum() < K_MATCH or not mt.any():
            continue
        tree = cKDTree((fc[mc] - mu) / sd)
        _, nn = tree.query((ft[mt] - mu) / sd, k=K_MATCH)
        out[mt] = rc[mc][nn].mean(1)
    return out


# ── one session: everything after the per-species loaders ───────────────────────────────────
def session_tables(unit, animal, species, W, task, cond, groups, side_sel, cls, cov_drift, cov_move, split, seed=0):
    """W: {window: (trials, neurons)}; task/cond per trial; groups: {(task, group_name): bool mask};
    side_sel: {task: d' per neuron (side 1 - side 0)}; cls per neuron ('TI'/'TD'/'Int'/'CTL')."""
    rng = np.random.default_rng(seed)
    n = len(cls)
    i, j = np.triu_indices(n, 1)
    pc = np.array([PAIR_CLASSES.get((a, b), '') for a, b in zip(cls[i], cls[j])], dtype=object)
    keep = pc != ''
    iu, ju, pcu = i[keep], j[keep], pc[keep]
    agg, pairs = [], None
    for wname, A in W.items():
        for var in VARIANTS:
            cov = None if var == 'plain' else (cov_drift if var == 'drift' else np.c_[cov_drift, cov_move])
            E = cond_residuals(A, cond, cov)
            for t in TASKS:
                sel = side_sel[t]
                rate = np.maximum(A[task == t].mean(0), 1e-6)
                for (tt, gname), g in groups.items():
                    if tt != t:
                        continue
                    R = group_corr(E, g)
                    if R is None:
                        continue
                    r = R[iu, ju]
                    rc = matched_control(R, cls, sel, rate, iu, ju, rng)
                    same = np.sign(sel[iu]) == np.sign(sel[ju])
                    side_i = (sel[iu] > 0).astype(int)
                    d = pd.DataFrame(dict(pair=pcu, same=same, side_i=side_i, side_j=(sel[ju] > 0).astype(int), r=r, r_ctl=rc))
                    d = d[np.isfinite(d.r)]
                    a = d.groupby(['pair', 'same', 'side_i', 'side_j']).agg(r=('r', 'mean'), r_ctl=('r_ctl', 'mean'), n_pairs=('r', 'size')).reset_index()
                    a['unit'], a['animal'], a['window'], a['variant'], a['task'], a['group'] = unit, animal, wname, var, t, gname
                    a['n_trials'] = int((g & np.isfinite(E[:, 0])).sum())
                    agg.append(a)
            if wname == PRIMARY[species] and var == 'plain':
                pairs = _pair_level(E, task, split, cls, side_sel, iu, ju, pcu, unit, animal)
    return pd.concat(agg, ignore_index=True), pairs


def _pair_level(E, task, split, cls, side_sel, iu, ju, pcu, unit, animal):
    """Correct trials of each task, all conditions pooled: r per task and per random half inside the task."""
    out = dict(unit=unit, animal=animal, i=iu, j=ju, pair=pcu)
    ok = np.isfinite(E[:, 0])
    for t in TASKS:
        for name, m in (('all', ok & (task == t) & (split >= 0)), ('h1', ok & (task == t) & (split == 0)), ('h2', ok & (task == t) & (split == 1))):
            R = _corr(E[m]) if m.sum() >= MIN_PER_GROUP else np.full((len(cls), len(cls)), np.nan)
            out[f'r_{name}_t{t}'] = R[iu, ju].astype(np.float32)
        out[f'sel_i_t{t}'], out[f'sel_j_t{t}'] = side_sel[t][iu], side_sel[t][ju]
    return pd.DataFrame(out)


def _halves(cond, ok, rng):
    """Random half (0 / 1) inside every condition; -1 = trial not used (errors / excluded)."""
    s = np.full(len(cond), -1)
    for c in np.unique(cond[ok]):
        k = np.where(ok & (cond == c))[0]
        k = rng.permutation(k)
        s[k[: len(k) // 2]], s[k[len(k) // 2:]] = 0, 1
    return s


# ── mouse ────────────────────────────────────────────────────────────────────
def _mouse_session(mouse, date, LAB):
    from core.session_pipeline import BASE_DATA_PATH, open_glm_stacked_data
    sid = f'{mouse}_{date}'
    lab = LAB[LAB.sid == sid].sort_values('neuron_idx')
    if max((lab.cls == 'TI').sum(), (lab.cls == 'TD').sum()) < 3:
        return None
    with contextlib.redirect_stdout(io.StringIO()):
        X, Y, meta, names = open_glm_stacked_data(mouse, date, print_summary=False)[:4]
    with open(os.path.join(BASE_DATA_PATH, mouse, date, 'GLM_uni_results', 'GLM_uni_full.pkl'), 'rb') as f:
        fde = np.asarray(pickle.load(f)['test_frac_dev'], float)
    pool = np.setdiff1d(np.where(fde > 0.10)[0], lab.neuron_idx.values)      # responsive, outside the choice class
    idx = np.r_[lab.neuron_idx.values.astype(int), pool]
    cls = np.r_[lab.cls.values, np.full(len(pool), 'CTL', dtype=object)].astype(object)

    m = np.isin(meta['context'], TASKS)
    tr = meta['trial_id'][m]; fit = meta['frame_in_trial'][m]; tf = meta['turn_frame_in_trial'][m]
    Yg = Y[m][:, idx].astype(np.float32); Xm = X[m]
    nm = list(names)
    vcol = {d: [nm.index(f'vel_{d}_pos{k}') for k in range(1, 6)] for d in ('forward', 'reverse', 'right', 'left')}
    lat = Xm[:, vcol['right']].sum(1) - Xm[:, vcol['left']].sum(1)
    fwd = Xm[:, vcol['forward']].sum(1) - Xm[:, vcol['reverse']].sum(1)
    del X, Y, Xm
    trials = np.unique(tr)
    first = pd.Series(np.arange(len(tr))).groupby(tr).first().reindex(trials).values
    info = pd.DataFrame(dict(ctx=meta['context'][m][first], stim=meta['trial_type'][m][first], choice=meta['choice'][m][first],
                             outcome=meta['outcome'][m][first]), index=trials)
    rel_turn = fit - tf

    def win(spec):
        anchor, a, b = spec
        x = fit if anchor == 'start' else rel_turn
        f = (x >= a) & (x < b)
        A = pd.DataFrame(Yg[f]).groupby(tr[f]).sum().reindex(trials).values
        V = pd.DataFrame(np.c_[lat[f], fwd[f]]).groupby(tr[f]).sum().reindex(trials).values
        return A, V

    W, MOV = {}, {}
    for k, spec in MOUSE_WINDOWS.items():
        W[k], MOV[k] = win(spec)
    S, _ = win(MOUSE_SIDE_WINDOW)
    good = np.isfinite(S).all(1) & np.isin(info.choice.values, [0, 1]) & np.all([np.isfinite(w).all(1) for w in W.values()], 0)
    info = info[good]; W = {k: v[good] for k, v in W.items()}; MOV = {k: v[good] for k, v in MOV.items()}; S = S[good]
    task, ch, oc = info.ctx.values.astype(int), info.choice.values.astype(int), info.outcome.values.astype(int)
    cond = task * 1000 + info.stim.values.astype(int) * 10 + ch
    side_sel = {t: dprime(S[(task == t) & (oc == 1) & (ch == 1)], S[(task == t) & (oc == 1) & (ch == 0)]) for t in TASKS}
    groups = {(t, f'{"LR"[c]}_{"err" if o == 0 else "cor"}'): (task == t) & (ch == c) & (oc == o) for t in TASKS for c in (0, 1) for o in (0, 1)}
    groups.update({(t, 'all_cor'): (task == t) & (oc == 1) for t in TASKS})
    drift = np.argsort(np.argsort(info.index.values))[:, None].astype(float)        # trial order inside the session
    split = _halves(cond, oc == 1, np.random.default_rng(1))
    aggs, pairs = [], None
    for wname in W:                                                                 # movement covariate is window-specific
        a, p = session_tables(sid, mouse, 'mouse', {wname: W[wname]}, task, cond, groups, side_sel, cls, drift, MOV[wname], split)
        aggs.append(a); pairs = p if p is not None else pairs
    if pairs is not None:
        pairs['cls_i'], pairs['cls_j'] = cls[pairs.i.values], cls[pairs.j.values]
        pairs['neuron_i'], pairs['neuron_j'] = idx[pairs.i.values], idx[pairs.j.values]
    ntr = info.groupby(['ctx', 'choice', 'outcome']).size().rename('n').reset_index().assign(unit=sid)
    return pd.concat(aggs, ignore_index=True), pairs, ntr


# ── FEF ──────────────────────────────────────────────────────────────────────
def _fef_probe(key, LAB, QC):
    from fef import config as C
    lab = LAB[LAB.probe == key].sort_values('neuron_idx')
    if max((lab.cls == 'TI').sum(), (lab.cls == 'TD').sum()) < 2:
        return None
    sess, hemi = key.rsplit('_', 1)
    name = sess if sess.startswith('Ya_') else f'kendra_scrappy_{sess}'
    z = np.load(os.path.join(C.RESULTS_DIR, 'epochs', f'{name}_{hemi}.npz'), allow_pickle=True)
    b = np.load(os.path.join(C.RESULTS_DIR, 'epochs_binned', f'{name}_{hemi}.npz'), allow_pickle=True)
    with open(os.path.join(C.RESULTS_DIR, 'fits', key, 'GLM_base_results', 'glm_base_full.pkl'), 'rb') as f:
        fde = np.asarray(pickle.load(f)['test_frac_dev'], float)
    pool = np.setdiff1d(np.intersect1d(np.where(fde > 0.05)[0], QC.get(key, np.array([], int))), lab.neuron_idx.values)
    idx = np.r_[lab.neuron_idx.values.astype(int), pool]
    cls = np.r_[lab.cls.values, np.full(len(pool), 'CTL', dtype=object)].astype(object)

    ctx, trunc = z['trial_context'].astype(int), z['trial_truncated'].astype(bool)
    ang, mdir = z['trial_angle'], z['trial_movement_direction']
    d_t = np.where(np.isfinite(ang), np.round(ang / 45.0) % 8, -1).astype(int)
    d_m = np.where(np.isfinite(mdir), np.round(mdir / 45.0) % 8, -1).astype(int)
    binned = b['counts_move_binned']
    valid = binned[:, 0, 0] >= 0
    ok = (~trunc) & np.isin(ctx, TASKS) & (d_t >= 0) & (d_t == d_m) & valid           # correct trials only
    cnt_move = np.where((ctx == int(C.CTX_SACCADE))[:, None], z['counts_saccade'], z['counts_pursuit'])
    W = {'baseline': z['counts_baseline'][ok][:, idx], 'visual': z['counts_visual'][ok][:, idx],
         'premove': binned[ok][:, idx, 8:16].sum(2), 'move': binned[ok][:, idx, 14:18].sum(2)}
    assert np.array_equal(W['move'], cnt_move[ok][:, idx]), 'binned movement window != epoch movement counts'
    W = {k: v.astype(float) for k, v in W.items()}
    task, dt = ctx[ok], d_t[ok]
    step = np.nan_to_num(z['trial_step_direction'][ok], nan=-1); spd = np.nan_to_num(z['trial_speed'][ok], nan=-1)
    cond = task * 100000 + dt * 10000 + (np.round(step / 45) % 8 + 1) * 100 + spd
    side = np.where(np.isin(dt, [7, 0, 1]), 1, np.where(np.isin(dt, [3, 4, 5]), 0, -1))
    side_sel = {t: dprime(W['move'][(task == t) & (side == 1)], W['move'][(task == t) & (side == 0)]) for t in TASKS}
    groups = {(t, f'dir{d}'): (task == t) & (dt == d) for t in TASKS for d in range(8)}
    groups.update({(t, 'all_cor'): task == t for t in TASKS})
    rt = z['trial_move_onset_ms'][ok] - np.where(task == int(C.CTX_SACCADE), z['trial_go_cue_ms'][ok], z['trial_target_on_ms'][ok])
    err = np.angle(np.exp(1j * np.deg2rad(mdir[ok] - ang[ok])))
    move = np.nan_to_num(np.c_[rt, z['trial_movement_amplitude'][ok], err])
    drift = z['trial_imec_sec'][ok][:, None].astype(float)
    split = _halves(cond, np.ones(len(cond), bool), np.random.default_rng(1))
    animal = 'Y' if key.startswith('Ya_') else 'S'
    agg, pairs = session_tables(key, animal, 'fef', W, task, cond, groups, side_sel, cls, drift, move, split)
    if pairs is not None:
        pairs['cls_i'], pairs['cls_j'] = cls[pairs.i.values], cls[pairs.j.values]
        pairs['neuron_i'], pairs['neuron_j'] = idx[pairs.i.values], idx[pairs.j.values]
    ntr = pd.DataFrame(dict(ctx=task, dir=dt)).groupby(['ctx', 'dir']).size().rename('n').reset_index().assign(unit=key)
    return agg, pairs, ntr


def build(species, n_jobs=4, force=False):
    os.makedirs(CACHE, exist_ok=True)
    f = {k: os.path.join(CACHE, f'{species}_{k}.pkl') for k in ('agg', 'pairs', 'ntrials')}
    if all(os.path.exists(v) for v in f.values()) and not force:
        return {k: pd.read_pickle(v) for k, v in f.items()}
    if species == 'mouse':
        from config.session_registry import PPC_AVC
        LAB = mouse_labels(TAIL)
        jobs = [delayed(_mouse_session)(m, d, LAB) for m, ds in PPC_AVC.items() for d in ds]
    else:
        import analysis.glm_classes as GC
        from fef import config as C
        LAB = fef_labels(TAIL)
        les = GC.load_fef_table(C.RESULTS_DIR, verbose=False)
        QC = {k: g.neuron_idx.values[g.pass_qc.values.astype(bool)].astype(int) for k, g in les.groupby('unit_key')}
        jobs = [delayed(_fef_probe)(k, LAB, QC) for k in sorted(LAB.probe.unique())]
    res = [o for o in Parallel(n_jobs=n_jobs, verbose=5)(jobs) if o is not None]
    out = dict(agg=pd.concat([r[0] for r in res], ignore_index=True),
               pairs=pd.concat([r[1] for r in res if r[1] is not None], ignore_index=True),
               ntrials=pd.concat([r[2] for r in res], ignore_index=True))
    for k, v in out.items():
        v.to_pickle(f[k])
    return out


if __name__ == '__main__':
    for sp in [a for a in sys.argv[1:] if not a.startswith('--')] or ['fef', 'mouse']:
        o = build(sp, n_jobs=4 if sp == 'mouse' else 8, force='--force' in sys.argv)
        print(f'{sp}: {o["agg"].unit.nunique()} sessions, {len(o["pairs"]):,} pair rows')
