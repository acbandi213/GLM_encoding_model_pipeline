"""Population and per-neuron quantities of one session, on the decode half of every split (Phase 3.1, 4.1-4.2, P3).

One unit = one of the paper's 10 interleaved trial splits x one direction: classes, tuning strength and activity from
the label half, every decoder trained and tested on the other half. Neuron sets: lib/groups.py. Decoder: lib/decode.py
(the pipeline's coding-direction rule), features z-scored over all decode-half trials of the analysis (decoders.zpool).
Each neuron draw gets N_REP balanced trial subsamples.

Mouse rows (feat, trials)
    dec / fig3f / raw, correct    task x turn cells, correct trials: acc_task, acc_choice, acc_xor (5-fold), ccgp_task (P1 on
                                  feat = dec), ccgp_choice; with >= 2 blocks of each task also acc_task_blk, ccgp_task_blk
                                  (block-held-out, mean over held-out pairs)
    dec, all8                     task x cue side x turn cells, all trials: ccgp_task_cue, ccgp_task_outcome
    prestim / prestim_1s, prev    task x previous-turn cells: acc_task, ccgp_task (across previous turn), block-held-out
    fig3f, all                    code check only: ccgp_choice / acc_choice on all trials (the gate's configuration)
FEF rows
    move, all                     task x direction cells (16): acc_task, ccgp_task (P2, 70 splits), ccgp_task_lodo,
                                  ccgp_task_hemi, block-held-out versions; curves by angular distance
    prestim, prev                 task x previous-hemifield cells: acc_task, ccgp_task
Per neuron (group neurons): lib/neurons.py components, single-neuron CCGP(task) and 5-fold single-neuron task accuracy.

Checkpoints: ~/scratch/task_ccgp/<store>/<tag>/<sid>_{sets,curves,neurons}.parquet
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from analysis.task_ccgp.lib import paths as P, trials as TR, cache as CA, decode as DC, groups as GR, neurons as NE
from analysis.reuse_separation.lib import data as RSD, decoders as D, labels as RSL
from analysis.ti_td_profile.lib.taskdec import single_neuron

N_SN = 20                                      # balanced trial draws for the single-neuron accuracies
MAIN_SETS = ('TI', 'TD', 'random', 'matchTI', 'matchTD')
_ONE = {}


def _session(tag, sid):
    """The single session a worker holds: store entry, trial table, feature matrices (trials x candidates), pools."""
    if _ONE.get('key') != (tag, sid):
        _ONE.clear()
        e = RSD.load(tag, sid, cache=False); pools = RSD.pools(e)
        if tag == 'mouse':
            c = CA.load_mouse(sid)
            T = TR.mouse_table(e, TR.mouse_meta(sid)); d8 = None
            F = dict(dec=c['Xdec'], raw=c['Xdec_raw'], fig3f=e['X'], prestim=e['Xpre'], prestim_1s=e['Xpre_1s'])
            T['pre_ok'] = e['pre_ok'].astype(bool)
        else:
            d8 = TR.load_fef8(sid); T = TR.fef_table(d8)
            F = dict(move=d8['X'], prestim=d8['Xpre'])
        _ONE.update(key=(tag, sid), e=e, T=T, F=F, pools=pools, d8=d8)
    return _ONE


def activity(tag, S, labm):
    """Label-half activity of every group neuron: mean of the four task x turn (hemifield) cell means of raw dF/F in the
    decision window (mouse) or of the firing rate in the movement window (FEF, Hz)."""
    T, g = S['T'], S['pools']['group']
    if tag == 'mouse':
        X, side, ok = S['F']['raw'][:, g], T.turn.to_numpy(), labm
    else:
        X, side, ok = S['F']['move'][:, g] * 10.0, T.hemi.to_numpy(), labm & T['pipe'].to_numpy()
    task = T.task.to_numpy()
    return np.mean([X[ok & (task == c) & (side == k)].mean(0) for c in (1, 2) for k in (0, 1)], axis=0)


def get_labels(tag, sid, seed, n_group, labels='std'):
    if labels == 'std':
        return RSL.session_labels(tag, sid, 'interleaved', seed, n_group)
    raise ValueError(labels)


def _mean(q):
    with np.errstate(invalid='ignore'):
        return {k: float(np.nanmean(v)) for k, v in q.items()}


def _block(Z, cell, C, pairs, cr, rng, fn):
    """Mean over held-out block pairs of fn(training cell means, test tensor) -> {metric: (B,)}."""
    acc = {}
    for tr, te in pairs:
        mtr, mte = int(np.bincount(cell[tr], minlength=C).min()), int(np.bincount(cell[te], minlength=C).min())
        Xtr = DC.gather(Z[tr], DC.balanced(cell[tr], C, mtr, rng, len(cr)), cr)
        Xte = DC.gather(Z[te], DC.balanced(cell[te], C, mte, rng, len(cr)), cr)
        r = fn(Xtr.mean(-2), Xte); r = r[0] if isinstance(r, tuple) else r
        for k, v in r.items():
            acc.setdefault(k, []).append(v)
    return {k: np.mean(v, axis=0) for k, v in acc.items()}


def _z(X):
    return D.zpool(X).astype(np.float32)


def _mouse(S, dec, cr, rng, base):
    T, F, g = S['T'], S['F'], S['pools']['group']
    task, turn, cue, cor, blk, t, prev = (T[k].to_numpy() for k in ('task', 'turn', 'cue', 'correct', 'block', 't', 'prev_turn'))
    rows, neur = [], {}
    cell4 = 2 * (task - 1) + turn
    # ── correct trials, task x turn ──
    ki = np.flatnonzero(dec & cor); c4 = cell4[ki]; m = int(np.bincount(c4, minlength=4).min())
    if m >= P.MIN_PER:
        pairs = DC.heldout_pairs(c4, task[ki], blk[ki], t[ki], 4, P.MIN_BLOCK, P.MIN_PER)
        for feat in ('dec', 'fig3f', 'raw'):
            Z = _z(F[feat][ki])
            for name, c in cr.items():
                if feat != 'dec' and name not in MAIN_SETS:
                    continue
                Xb = DC.gather(Z, DC.balanced(c4, 4, m, rng, len(c)), c)
                w, cc = D.within_dichotomies(Xb), D.ccgp(Xb)
                q = dict(acc_task=w['task'], acc_choice=w['choice'], acc_xor=w['xor'], ccgp_task=cc['task'], ccgp_choice=cc['choice'])
                if pairs and feat != 'fig3f':
                    b = _block(Z, c4, 4, pairs, c, rng, DC.mouse_split)
                    q.update(ccgp_task_blk=b['ccgp_task'], acc_task_blk=b['task_heldout'])
                rows.append({**base, 'feat': feat, 'trials': 'correct', 'set': name, 'n': c.shape[1], 'm': m, 'n_pairs': len(pairs), **_mean(q)})
        Xg = F['dec'][ki][:, g]
        Xb = Xg[DC.balanced(c4, 4, m, rng, N_SN)]                              # (N_SN, 4, m, G)
        neur = NE.mouse_components(Xg, c4)
        with np.errstate(invalid='ignore'):
            neur.update(sn_ccgp_task=NE.sn_ccgp_task_mouse(Xb), sn_acc_task=np.nanmean(single_neuron(Xb, D.DICH['task']), 0),
                        sn_acc_choice=np.nanmean(single_neuron(Xb, D.DICH['choice']), 0))
    # ── all trials, task x cue side x turn (error-trial splits) ──
    cell8 = 4 * (task - 1) + 2 * cue + turn
    ki = np.flatnonzero(dec); c8 = cell8[ki]; m8 = int(np.bincount(c8, minlength=8).min())
    if m8 >= 5:
        Z = _z(F['dec'][ki])
        for name in MAIN_SETS:
            if name in cr:
                Xb = DC.gather(Z, DC.balanced(c8, 8, m8, rng, len(cr[name])), cr[name])
                rows.append({**base, 'feat': 'dec', 'trials': 'all8', 'set': name, 'n': cr[name].shape[1], 'm': m8, 'n_pairs': 0,
                             **_mean(DC.mouse_error_splits(Xb.mean(-2), Xb))})
    # ── pre-stimulus windows, task x previous turn ──
    for feat in ('prestim', 'prestim_1s'):
        ki = np.flatnonzero(dec & T.pre_ok.to_numpy() & (prev >= 0)); cp = 2 * (task[ki] - 1) + prev[ki]
        m = int(np.bincount(cp, minlength=4).min())
        if m < P.MIN_PER:
            continue
        Z = _z(F[feat][ki]); pairs = DC.heldout_pairs(cp, task[ki], blk[ki], t[ki], 4, P.MIN_BLOCK, P.MIN_PER)
        for name, c in cr.items():
            Xb = DC.gather(Z, DC.balanced(cp, 4, m, rng, len(c)), c)
            q = dict(acc_task=D.within_dichotomies(Xb, ('task',))['task'], ccgp_task=D.ccgp(Xb, ('task',))['task'])
            if pairs:
                b = _block(Z, cp, 4, pairs, c, rng, DC.mouse_split)
                q.update(ccgp_task_blk=b['ccgp_task'], acc_task_blk=b['task_heldout'])
            rows.append({**base, 'feat': feat, 'trials': 'prev', 'set': name, 'n': c.shape[1], 'm': m, 'n_pairs': len(pairs), **_mean(q)})
    # ── code check: the gate's configuration (all trials, fig3f window), choice only ──
    ki = np.flatnonzero(dec); c4 = cell4[ki]; m = int(np.bincount(c4, minlength=4).min())
    if m >= P.MIN_PER:
        Z = _z(F['fig3f'][ki])
        for name in ('TI', 'TD', 'random'):
            Xb = DC.gather(Z, DC.balanced(c4, 4, m, rng, len(cr[name])), cr[name])
            rows.append({**base, 'feat': 'fig3f', 'trials': 'all', 'set': name, 'n': cr[name].shape[1], 'm': m, 'n_pairs': 0,
                         **_mean(dict(ccgp_choice=D.ccgp(Xb, ('choice',))['choice'], acc_choice=D.within_dichotomies(Xb, ('choice',))['choice']))})
    return rows, [], neur


def _fef(S, dec, cr, rng, base):
    T, F, g = S['T'], S['F'], S['pools']['group']
    task, dir8, blk, t, prev = (T[k].to_numpy() for k in ('task', 'dir8', 'block', 't', 'prev_hemi'))
    rows, curves, neur = [], [], {}
    sac, pur = list(range(8)), list(range(8, 16))
    ki = np.flatnonzero(dec); c16 = (8 * (task - 1) + dir8)[ki]; m = int(np.bincount(c16, minlength=16).min())
    if m >= P.MIN_DIR:
        Z = _z(F['move'][ki]); pairs = DC.heldout_pairs(c16, task[ki], blk[ki], t[ki], 16, P.MIN_DIR, P.MIN_DIR)
        for name, c in cr.items():
            Xb = DC.gather(Z, DC.balanced(c16, 16, m, rng, len(c)), c)
            sc, cu = DC.fef_split(Xb.mean(-2), Xb); sc.pop('task_heldout')
            q = dict(acc_task=DC.within(Xb, sac, pur), **sc)
            if pairs:
                b = _block(Z, c16, 16, pairs, c, rng, DC.fef_split)
                q.update(ccgp_task_blk=b['ccgp_task'], acc_task_blk=b['task_heldout'], ccgp_task_lodo_blk=b['ccgp_task_lodo'], ccgp_task_hemi_blk=b['ccgp_task_hemi'])
            rows.append({**base, 'feat': 'move', 'trials': 'all', 'set': name, 'n': c.shape[1], 'm': m, 'n_pairs': len(pairs), **_mean(q)})
            curves += [{**base, 'set': name, 'kind': k, 'distance': d, 'ccgp_task': float(np.nanmean(v))} for (k, d), v in cu.items()]
        Xg = F['move'][ki][:, g]
        Xb = Xg[DC.balanced(c16, 16, m, rng, N_SN)]                           # (N_SN, 16, m, G)
        neur = NE.fef_components(Xg, c16)
        s16 = np.r_[-np.ones(8), np.ones(8)]
        with np.errstate(invalid='ignore'):
            neur.update(sn_ccgp_task=NE.sn_ccgp_task_fef(Xb), sn_acc_task=np.nanmean(single_neuron(Xb, s16), 0))
    ki = np.flatnonzero(dec & (prev >= 0)); cp = 2 * (task[ki] - 1) + prev[ki]; m = int(np.bincount(cp, minlength=4).min())
    if m >= P.MIN_PER:
        Z = _z(F['prestim'][ki]); pairs = DC.heldout_pairs(cp, task[ki], blk[ki], t[ki], 4, P.MIN_BLOCK, P.MIN_PER)
        for name, c in cr.items():
            Xb = DC.gather(Z, DC.balanced(cp, 4, m, rng, len(c)), c)
            q = dict(acc_task=D.within_dichotomies(Xb, ('task',))['task'], ccgp_task=D.ccgp(Xb, ('task',))['task'])
            if pairs:
                b = _block(Z, cp, 4, pairs, c, rng, DC.mouse_split)
                q.update(ccgp_task_blk=b['ccgp_task'], acc_task_blk=b['task_heldout'])
            rows.append({**base, 'feat': 'prestim', 'trials': 'prev', 'set': name, 'n': c.shape[1], 'm': m, 'n_pairs': len(pairs), **_mean(q)})
    return rows, curves, neur


def unit(tag, sid, sid_index, seed, di, n_draws=P.N_DRAWS, n_rep=P.N_REP, labels='std'):
    """One split x direction of one session. Returns (set rows, curve rows, per-neuron frame, n)."""
    S = _session(tag, sid); g = S['pools']['group']
    A, B = TR.halves(tag, S['e'], seed, S['d8'])
    lh, dh = P.COMP_DIRS[di]
    dec = A if dh == 'A' else B
    lab = get_labels(tag, sid, seed, len(g), labels)[lh]
    act = activity(tag, S, ~dec)
    rng = np.random.default_rng([P.SEED, P.TAG_CODE[tag], sid_index, seed, di])
    sets, qual = GR.draw_sets(rng, lab, g, S['pools'], act, n_draws)
    if not sets:
        return [], [], pd.DataFrame(), 0
    cr = {k: np.repeat(v, n_rep, axis=0) for k, v in sets.items()}             # every neuron draw x n_rep trial subsamples
    base = dict(tag=tag, sid=sid, animal=S['e']['animal'], seed=seed, dir=f'{lh}>{dh}', labels=labels)
    rows, curves, neur = (_mouse if tag == 'mouse' else _fef)(S, dec, cr, rng, base)
    for r in rows:
        r.update(qual.get(r['set'], {}))
    N = pd.DataFrame()
    if neur:
        N = pd.DataFrame(dict(sid=sid, pos=np.arange(len(g)), seed=seed, dir=f'{lh}>{dh}', labels=labels, snCCGP_label=lab['snCCGP'],
                              cls_label=lab['cls'], strength=lab['strength'], activity=act, **neur))
    return rows, curves, N, sets['TI'].shape[1]


def session_job(tag, sid, n_draws=P.N_DRAWS, n_rep=P.N_REP, n_jobs=P.N_JOBS, overwrite=False, store='main', labels='std', splits=None):
    """All 20 units of one session (parallel inside the session, never over sessions). Returns (sets, curves, neurons, seconds)."""
    f = [P.scratch(store, tag, f'{sid}_{k}.parquet') for k in ('sets', 'curves', 'neurons')]
    if all(os.path.exists(x) for x in f) and not overwrite:
        return (*[pd.read_parquet(x) for x in f], 0.0)
    from joblib import Parallel, delayed
    t0 = time.time()
    ix = RSD.sessions(tag).index(sid)
    jobs = [(seed, di) for _, seed in (P.SPLITS if splits is None else splits) for di in (0, 1)]
    if n_jobs == 1:
        out = [unit(tag, sid, ix, s, d, n_draws, n_rep, labels) for s, d in jobs]
    else:
        out = Parallel(n_jobs=n_jobs, backend='loky')(delayed(unit)(tag, sid, ix, s, d, n_draws, n_rep, labels) for s, d in jobs)
    S = pd.DataFrame([r for o in out for r in o[0]]); C = pd.DataFrame([r for o in out for r in o[1]])
    N = [o[2] for o in out if len(o[2])]
    N = pd.concat(N, ignore_index=True) if N else pd.DataFrame()
    if len(N):
        e = RSD.load(tag, sid, cache=False)
        N.insert(1, 'col', np.asarray(e['cand'])[np.asarray(e['group'], int)][N.pos.to_numpy()]); N.insert(0, 'tag', tag); N.insert(2, 'animal', e['animal'])
    dt = time.time() - t0
    for x, d in zip(f, (S, C, N)):
        d.to_parquet(x)
    return S, C, N, dt


def session_means(S, cols=None):
    """One row per (tag, sid, labels, feat, trials, set): mean over units."""
    key = ['tag', 'sid', 'animal', 'labels', 'feat', 'trials', 'set']
    num = [c for c in S.columns if c not in key + ['seed', 'dir'] and S[c].dtype.kind in 'fi'] if cols is None else cols
    M = S.groupby(key, as_index=False)[num].mean()
    return M.merge(S.groupby(key, as_index=False).size().rename(columns={'size': 'n_units'}), on=key)
