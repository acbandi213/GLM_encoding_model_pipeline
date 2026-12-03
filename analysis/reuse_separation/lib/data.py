"""Session store for the reuse-vs-separation analysis.

Built ONCE from the paper's own setup (analysis/paper/setup_population.py, exec'd read-only through
analysis/nulls_labelfree/reuse.load_population, whose write guard redirects every write the setup script attempts).
Nothing here re-derives a loader: the decode-window matrix, the trial list, the choice / direction group and the GLM
class of every neuron are taken from that namespace and checked against it.

    ~/scratch/reuse_separation/sessions/<tag>/<sid>.npz
        X          (trials, n_cand) float32   decode-window response, the paper's matrix restricted to candidate columns
        y, ctx     (trials,)                  choice / hemifield (0 left, 1 right), task (1, 2)
        cand       original column ids; candidates = task-responsive (and, FEF, spike-sorting-QC) neurons
        group      positions in `cand` of the choice / direction class (the paper's group, same order)
        cls        GLM lesion class of every candidate
        block      block index of every trial (run of one task in time), tsec / trial_row = time order
        Xpre       (trials, n_cand) pre-stimulus response (mouse: trial start -> stimulus onset, raw dF/F;
                   FEF: -100..0 ms before target onset, spike counts);  pre_ok = trials with a valid pre-stimulus window
        mouse only: Xpre_1s (-1..0 s before stimulus onset), frames_to_stim, kin_pre (pre-stimulus kinematics)
    ~/scratch/reuse_separation/sessions/order.json      session order of the paper (RNG offsets depend on it)

Time-resolved arrays are built separately (timeres.py) because they need the raw windows.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from analysis.reuse_separation.lib import paths as P

SESS_DIR = os.path.join(P.SCRATCH, 'sessions')
MOUSE_CONTEXT_CLASSES = ('Visual', 'Audio')        # GLM lesion classes built from the visual / audio context + stimulus predictors
FEF_CONTEXT_CLASSES = ('Context',)
SL_PRE = 30                                        # frames before stimulus onset in stim_locked_windows.npz (t[SL_PRE] = 0)


def context_classes(tag):
    return MOUSE_CONTEXT_CLASSES if tag == 'mouse' else FEF_CONTEXT_CLASSES


def _runs(labels):
    """Index of the run each element belongs to (a new run starts whenever the label changes)."""
    labels = np.asarray(labels)
    return np.r_[0, np.cumsum(labels[1:] != labels[:-1])].astype(int)


# ═══ mouse ═══════════════════════════════════════════════════════════════════════════════════════════════════════════
def mouse_stim_locked(sid):
    """stim_locked_windows.npz + trial table of one session (prestim/build_stim_locked_cache.py; raw dF/F, 15 Hz,
    -2..+2 s around stimulus onset = the frame the animal reaches maze position 50, in both tasks)."""
    mouse, date = sid.split('_', 1)
    d = os.path.join(P.MOUSE_DATA, mouse, date)
    z = np.load(os.path.join(d, 'stim_locked_windows.npz'), allow_pickle=True)
    sl = pd.read_csv(os.path.join(d, 'stim_locked_trials.csv'))
    td = pd.read_csv(os.path.join(d, 'task_df_pruned.csv'))
    assert len(sl) == len(td) and np.array_equal(sl['Trial'].to_numpy(), td['Trial'].to_numpy()), f'{sid}: stim-locked rows != task_df rows'
    assert int(z['pre']) == SL_PRE and float(z['frame_rate']) == 15.0
    return z, sl


def _build_mouse(ns, sid, e):
    mdf, G0 = ns['mdf'], ns['G0']
    g = mdf[mdf.session_id == sid]
    assert np.array_equal(g.neuron_idx.to_numpy(), np.arange(len(g))) and e['X'].shape[1] == len(g)
    cand = np.flatnonzero(g.is_responsive.to_numpy())
    assert np.isin(e['group'], cand).all()
    t = G0[sid.replace('_', '/', 1)]['trials']
    assert len(t) == len(e['y']) and np.array_equal((t.ch.to_numpy() > 0).astype(int), e['y'])
    rows = t.trial_row.to_numpy().astype(int)
    z, sl = mouse_stim_locked(sid)
    assert np.array_equal(sl['context'].to_numpy()[rows].astype(int), e['ctx']), f'{sid}: context mismatch with stim-locked table'
    assert np.array_equal(sl['choice'].to_numpy()[rows].astype(int), e['y']), f'{sid}: choice mismatch with stim-locked table'
    dff = z['dff'][rows][:, :, cand]                                   # (trials, 61, n_cand) raw dF/F
    mov = z['movement'][rows]                                          # (trials, 61, 5)
    so = sl['sound_onset'].to_numpy()[rows].astype(int)                # frames from trial start to stimulus onset
    k = np.clip(so, 1, SL_PRE)
    fr = np.arange(SL_PRE)[None, :] >= (SL_PRE - k)[:, None]           # frames of [trial start, stimulus onset)
    with np.errstate(invalid='ignore'):
        w = np.where(fr[:, :, None], dff[:, :SL_PRE], np.nan)
        Xpre = np.nanmean(w, axis=1)
        Xpre_1s = np.nanmean(dff[:, SL_PRE - 15:SL_PRE], axis=1)
        kin = np.nanmean(np.where(fr[:, :, None], mov[:, :SL_PRE], np.nan), axis=1)
    pre_ok = np.isfinite(Xpre).all(1) & np.isfinite(Xpre_1s).all(1)
    return dict(X=np.asarray(e['X'][:, cand], np.float32), y=e['y'].astype(int), ctx=e['ctx'].astype(int), cand=cand,
                group=np.searchsorted(cand, e['group']).astype(int), cls=g.neuron_class.to_numpy()[cand].astype(str),
                animal=str(e['animal']), block=_runs(sl['block_id'].to_numpy()[rows]), tsec=rows.astype(float), trial_row=rows,
                oc=t.oc.to_numpy().astype(int), Xpre=np.nan_to_num(Xpre).astype(np.float32),
                Xpre_1s=np.nan_to_num(Xpre_1s).astype(np.float32), pre_ok=pre_ok, frames_to_stim=so,
                kin_pre=np.nan_to_num(kin).astype(np.float32), kin_names=np.asarray(z['movement_channels']).astype(str))


# ═══ FEF ═════════════════════════════════════════════════════════════════════════════════════════════════════════════
RIGHT, LEFT = {7, 0, 1}, {3, 4, 5}


def fef_trials(ns, sess_):
    """The paper's trial selection of one FEF session, re-derived from the epoch files exactly as setup_population does
    (and checked against its matrix). Returns the probes, the per-probe npz handles, the `ok` trial mask and labels."""
    CFG, epoch_path, fdf = ns['CFG'], ns['epoch_path'], ns['fdf']
    S_CTX, P_CTX = int(CFG.CTX_SACCADE), int(CFG.CTX_PURSUIT)
    probes = sorted(fdf[fdf.session == sess_].probe.unique())
    Z = [np.load(epoch_path(k), allow_pickle=True) for k in probes]
    ctx = Z[0]['trial_context'].astype(int); ang = Z[0]['trial_movement_direction']
    trunc = np.zeros(len(ctx), bool)
    for z in Z:
        trunc |= z['trial_truncated'].astype(bool)
    dirs = np.where(np.isfinite(ang), np.round(ang / 45.0) % 8, -1).astype(int)
    hemi = np.full(len(ctx), -1); hemi[np.isin(dirs, list(RIGHT))] = 1; hemi[np.isin(dirs, list(LEFT))] = 0
    ok = (~trunc) & np.isfinite(ang) & np.isin(ctx, [S_CTX, P_CTX]) & (hemi >= 0)
    return probes, Z, ok, ctx, hemi, dirs


def _build_fef(ns, sess_, e):
    CFG, COL, LES = ns['CFG'], ns['COL'], ns['LES']
    S_CTX = int(CFG.CTX_SACCADE)
    probes, Z, ok, ctx, hemi, dirs = fef_trials(ns, sess_)
    X = np.concatenate([np.where(ctx[:, None] == S_CTX, z['counts_saccade'], z['counts_pursuit']).astype(float) for z in Z], 1)
    assert np.array_equal(X[ok].astype(np.float32), e['X']) and np.array_equal(hemi[ok], e['y']) and np.array_equal(ctx[ok], e['ctx']), sess_
    L = LES[LES.unit_key.isin(probes)]
    col = np.array([COL[(p, u)] for p, u in zip(L.unit_key, L.neuron_idx)], int)
    keep = (L.pass_qc.astype(bool) & L.is_responsive.astype(bool)).to_numpy()
    order = np.argsort(col[keep]); cand = col[keep][order]; cls = L.neuron_class.to_numpy()[keep][order].astype(str)
    assert np.isin(e['group'], cand).all() and set(cand[cls == 'Direction']) == set(e['group'])
    base = np.concatenate([z['counts_baseline'].astype(float) for z in Z], 1)[ok][:, cand]
    assert (base >= 0).all(), f'{sess_}: missing baseline counts'
    z0 = Z[0]
    return dict(X=np.asarray(e['X'][:, cand], np.float32), y=e['y'].astype(int), ctx=e['ctx'].astype(int), cand=cand,
                group=np.searchsorted(cand, e['group']).astype(int), cls=cls, animal=str(e['animal']),
                block=_runs(z0['trial_block'][ok]), block_name=z0['trial_block'][ok].astype(str), tsec=z0['trial_imec_sec'][ok].astype(float),
                rows=np.flatnonzero(ok), dir8=dirs[ok], Xpre=base.astype(np.float32), pre_ok=np.ones(int(ok.sum()), bool),
                target_on_ms=z0['trial_target_on_ms'][ok].astype(float), move_onset_ms=z0['trial_move_onset_ms'][ok].astype(float),
                probes=np.asarray(probes).astype(str))


# ═══ build / load ════════════════════════════════════════════════════════════════════════════════════════════════════
def build_store(overwrite=False, verbose=True):
    """Exec the paper's setup once and write every session of both species. Returns the setup namespace."""
    from analysis.nulls_labelfree import reuse
    ns = reuse.load_population()
    order = {}
    for tag, name in P.SPECIES.items():
        d = os.path.join(SESS_DIR, tag); os.makedirs(d, exist_ok=True)
        SESS = ns['SESS_OF'][name]; order[tag] = list(SESS)
        for sid, e in SESS.items():
            f = os.path.join(d, f'{sid}.npz')
            if os.path.exists(f) and not overwrite:
                continue
            out = _build_mouse(ns, sid, e) if tag == 'mouse' else _build_fef(ns, sid, e)
            np.savez(f, **out)
            if verbose:
                print(f'  {tag} {sid}: {out["X"].shape[0]} trials, {len(out["cand"])} candidates, {len(out["group"])} group, '
                      f'{int(np.isin(out["cls"], context_classes(tag)).sum())} context-class, pre-stim ok {int(out["pre_ok"].sum())}', flush=True)
    with open(os.path.join(SESS_DIR, 'order.json'), 'w') as fh:
        json.dump(order, fh)
    cuts = {tag: {h: list(map(float, c)) for h, c in ns['RES'][name]['cuts'].items()} for tag, name in P.SPECIES.items()}
    with open(os.path.join(SESS_DIR, 'meta.json'), 'w') as fh:
        json.dump(dict(source_hash=ns['_SOURCE_HASH'], cuts=cuts, redirected=reuse.REDIRECTED), fh, indent=1)
    return ns


def sessions(tag):
    with open(os.path.join(SESS_DIR, 'order.json')) as fh:
        return json.load(fh)[tag]


def meta():
    with open(os.path.join(SESS_DIR, 'meta.json')) as fh:
        return json.load(fh)


_CACHE = {}


def load(tag, sid, cache=True):
    k = (tag, sid)
    if k in _CACHE:
        return _CACHE[k]
    z = np.load(os.path.join(SESS_DIR, tag, f'{sid}.npz'), allow_pickle=False)
    e = {n: z[n] for n in z.files}
    e['animal'] = str(e['animal']); e['sid'] = sid; e['tag'] = tag
    if cache:
        _CACHE[k] = e
    return e


def pools(e):
    """Positions (in the candidate matrix) of the neuron pools: choice / direction group, GLM context class,
    and every responsive neuron outside the choice / direction class."""
    n = e['X'].shape[1]
    g = np.asarray(e['group'], int)
    ctxp = np.flatnonzero(np.isin(e['cls'], context_classes(e['tag'])))
    non = np.setdiff1d(np.arange(n), g)
    return dict(group=g, context=ctxp, nonchoice=non)


def paper_sessions(tag, sids=None):
    """{sid: dict(X, y, ctx, group, animal)} in the paper's session order, X reduced to the GROUP columns (group -> 0..n-1,
    order kept), for the notebook's own functions (comp_labels, three_point_job). Every step of those is per column or
    draws by position, so the reduction is exact (checked row by row in the gate)."""
    out = {}
    for sid in sessions(tag):
        if sids is not None and sid not in sids:
            continue
        e = load(tag, sid, cache=False)
        out[sid] = dict(X=e['X'][:, e['group']], y=e['y'], ctx=e['ctx'], group=np.arange(len(e['group'])), animal=e['animal'])
    return out
