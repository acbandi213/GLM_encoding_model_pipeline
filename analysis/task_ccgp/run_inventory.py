"""Phase 0: block structure, trial counts per condition cell on the decode half, group sizes, inclusion flags.
Reads the local session store, the small trial tables / FEF epoch files on the server; computes no decoding.
    python -m analysis.task_ccgp.run_inventory"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from analysis.task_ccgp.lib import paths as P, trials as TR
from analysis.reuse_separation.lib import data as RSD, labels as RSL

LET = {'mouse': {1: 'V', 2: 'A'}, 'fef': {1: 'S', 2: 'P'}}


def block_string(tag, task, block, t):
    runs = sorted(np.unique(block), key=lambda b: t[block == b].min())
    return ' '.join(f'{LET[tag][int(task[block == b][0])]}{int((block == b).sum())}' for b in runs)


def group_sizes(tag, sid, n_group):
    n = []
    for _, seed in P.SPLITS:
        lab = RSL.session_labels(tag, sid, 'interleaved', seed, n_group)
        n += [min(len(lab[h]['ti']), len(lab[h]['td'])) for h in ('A', 'B')]
    return np.array(n)


def heldout_pairs(task, turn, block, t, min_block=P.MIN_BLOCK, min_train=P.MIN_PER):
    """Number of (task-1 block, task-2 block) pairs that can be held out: each held-out block has >= min_block trials per
    turn / hemifield, and the remaining blocks leave >= min_train per task x turn for training."""
    B = TR.time_ordered_blocks(task, block, t)
    if min(len(B[1]), len(B[2])) < 2:
        return 0
    cnt = lambda m: np.bincount(turn[m], minlength=2).min() if m.any() else 0
    k = 0
    for b1 in B[1]:
        for b2 in B[2]:
            te = min(cnt(block == b1), cnt(block == b2))
            tr = min(cnt((task == 1) & (block != b1)), cnt((task == 2) & (block != b2)))
            k += int(te >= min_block and tr >= min_train)
    return k


def mouse():
    S, C = [], []
    for sid in RSD.sessions('mouse'):
        e = RSD.load('mouse', sid, cache=False); T = TR.mouse_table(e, TR.mouse_meta(sid)); pools = RSD.pools(e)
        task, turn, cue, cor, blk, t = (T[k].to_numpy() for k in ('task', 'turn', 'cue', 'correct', 'block', 't'))
        cell8 = 4 * (task - 1) + 2 * cue + turn                        # task x cue side x turn
        cell4 = 2 * (task - 1) + turn
        pv = T.prev_turn.to_numpy(); cellp = np.where(pv >= 0, 2 * (task - 1) + pv, 4)
        d8, d4c, d4, dp, pairs = [], [], [], [], []
        for _, seed in P.SPLITS:
            for m in TR.halves('mouse', e, seed):
                d8.append(np.bincount(cell8[m], minlength=8)); d4.append(np.bincount(cell4[m], minlength=4))
                d4c.append(np.bincount(cell4[m & cor], minlength=4)); dp.append(np.bincount(cellp[m], minlength=5)[:4])
                k = m & cor
                pairs.append(heldout_pairs(task[k], turn[k], blk[k], t[k]))
        d8, d4c, d4, dp = map(np.array, (d8, d4c, d4, dp))
        n = group_sizes('mouse', sid, len(pools['group']))
        B = TR.time_ordered_blocks(task, blk, t)
        ok_unit = (n >= P.MIN_UNITS) & (d4c.min(1) >= P.MIN_PER)
        S.append(dict(sid=sid, animal=e['animal'], n_trials=len(T), n_correct=int(cor.sum()), block_order=block_string('mouse', task, blk, t),
                      n_blocks_visual=len(B[1]), n_blocks_audio=len(B[2]), repeated_blocks=min(len(B[1]), len(B[2])) >= 2,
                      n_group=len(pools['group']), n_context=len(pools['context']), n_nonchoice=len(pools['nonchoice']),
                      n_min_med=float(np.median(n)), n_min_lo=int(n.min()), units_n_ge6=int((n >= P.MIN_UNITS).sum()),
                      decode_cell4_all_min=int(d4.min()), decode_cell4_correct_min=int(d4c.min()), decode_cell4_correct_med=float(np.median(d4c.min(1))),
                      decode_cell8_min_med=float(np.median(d8.min(1))), decode_cell8_min_max=int(d8.min(1).max()),
                      decode_prev_cell_med=float(np.median(dp.min(1))),
                      n_prev_turn_valid=int((pv >= 0).sum()),
                      units_P1=int(ok_unit.sum()), enters_P1=bool(ok_unit.any()),
                      units_cue_split5=int(((n >= P.MIN_UNITS) & (d8.min(1) >= 5)).sum()),
                      units_cue_split=int(((n >= P.MIN_UNITS) & (d8.min(1) >= P.MIN_CELL_ERR)).sum()),
                      heldout_pairs_med=float(np.median(pairs)), units_blockCV=int(((np.array(pairs) > 0) & ok_unit).sum())))
        for c in range(8):
            C.append(dict(sid=sid, animal=e['animal'], task=P.TASK['mouse'][c // 4 + 1], cue='LR'[(c // 2) % 2], turn='LR'[c % 2],
                          outcome='correct' if (c // 2) % 2 == c % 2 else 'error', n_all=int((cell8 == c).sum()),
                          decode_min=int(d8[:, c].min()), decode_median=float(np.median(d8[:, c])), flag_lt10=bool(np.median(d8[:, c]) < P.MIN_CELL_ERR)))
    S = pd.DataFrame(S)
    S['enters_blockCV'] = S.units_blockCV > 0; S['enters_cue_split'] = S.units_cue_split > 0
    return S, pd.DataFrame(C)


def fef():
    S, C = [], []
    W = pd.read_csv(os.path.join(P.ROOT, 'NHP_FEF', 'FEF_v2', 'results', 'WP0_session_survey.csv')).drop_duplicates('session')
    W['sid'] = W.session.str.replace('kendra_scrappy_', '', regex=False); W = W.set_index('sid')
    for sid in RSD.sessions('fef'):
        e = RSD.load('fef', sid, cache=False); d = TR.load_fef8(sid); T = TR.fef_table(d); pools = RSD.pools(e)
        task, dir8, hemi, blk, t = (T[k].to_numpy() for k in ('task', 'dir8', 'hemi', 'block', 't'))
        cell16 = 8 * (task - 1) + dir8
        d16, pairs, d4 = [], [], []
        for _, seed in P.SPLITS:
            for m in TR.halves('fef', e, seed, d):
                d16.append(np.bincount(cell16[m], minlength=16))
                k = m & (hemi >= 0)
                d4.append(np.bincount(2 * (task[k] - 1) + hemi[k], minlength=4))
                pairs.append(heldout_pairs(task[k], hemi[k], blk[k], t[k]))
        d16, d4 = np.array(d16), np.array(d4)
        n = group_sizes('fef', sid, len(pools['group']))
        B = TR.time_ordered_blocks(task, blk, t)
        pur = task == 2
        ok_unit = (n >= P.MIN_UNITS) & (d16.min(1) >= P.MIN_DIR)
        w = W.loc[sid] if sid in W.index else None
        S.append(dict(sid=sid, animal=e['animal'], n_trials8=len(T), n_pipeline=int(d['pipe'].sum()), n_saccade=int((task == 1).sum()), n_pursuit=int(pur.sum()),
                      block_order=block_string('fef', task, blk, t), n_blocks_saccade=len(B[1]), n_blocks_pursuit=len(B[2]),
                      repeated_blocks=min(len(B[1]), len(B[2])) >= 2,
                      n_group=len(pools['group']), n_context=len(pools['context']), n_nonchoice=len(pools['nonchoice']),
                      n_min_med=float(np.median(n)), n_min_lo=int(n.min()), units_n_ge6=int((n >= P.MIN_UNITS).sum()),
                      cell16_all_min=int(np.bincount(cell16, minlength=16).min()), decode_cell16_min_med=float(np.median(d16.min(1))),
                      decode_cell16_min_lo=int(d16.min()), decode_cell4_min=int(d4.min()),
                      pursuit_step_backward=int((d['jump'][pur] < 0).sum()), pursuit_step_forward=int((d['jump'][pur] > 0).sum()),
                      pursuit_step_missing=int((~np.isfinite(d['jump'][pur])).sum()),
                      dir_measured_ne_commanded=int((d['dir8'] != d['dir8_commanded']).sum()),
                      sac_attempted=int(w.sac_trials) if w is not None else -1, sac_correct=int(w.sac_correct) if w is not None else -1,
                      pur_attempted=int(w.pur_trials) if w is not None else -1, pur_correct=int(w.pur_correct) if w is not None else -1,
                      units_P2=int(ok_unit.sum()), enters_P2=bool(ok_unit.any()),
                      heldout_pairs_med=float(np.median(pairs)), units_blockCV=int(((np.array(pairs) > 0) & (n >= P.MIN_UNITS)).sum())))
        for c in range(16):
            C.append(dict(sid=sid, animal=e['animal'], task=P.TASK['fef'][c // 8 + 1], direction_deg=45 * (c % 8), n_all=int((cell16 == c).sum()),
                          decode_min=int(d16[:, c].min()), decode_median=float(np.median(d16[:, c])),
                          step_forward=int(((cell16 == c) & (d['jump'] > 0)).sum()), step_backward=int(((cell16 == c) & (d['jump'] < 0)).sum())))
    S = pd.DataFrame(S); S['enters_blockCV'] = S.units_blockCV > 0
    return S, pd.DataFrame(C)


if __name__ == '__main__':
    os.makedirs(P.RESULTS, exist_ok=True); pd.set_option('display.width', 250); t0 = time.time()
    Sm, Cm = mouse(); Sm.to_csv(os.path.join(P.RESULTS, 'inventory_mouse_sessions.csv'), index=False); Cm.to_csv(os.path.join(P.RESULTS, 'inventory_mouse_cells.csv'), index=False)
    print(f'mouse: {len(Sm)} sessions, {Sm.animal.nunique()} mice ({time.time() - t0:.0f} s)')
    print(Sm[['sid', 'block_order', 'n_group', 'n_min_med', 'decode_cell4_correct_min', 'decode_cell8_min_med', 'units_P1', 'units_cue_split', 'units_blockCV']].to_string(index=False))
    print(Cm.groupby(['task', 'outcome'])[['n_all', 'decode_median']].median().round(1).to_string())
    print(f"enter P1: {int(Sm.enters_P1.sum())}; repeated blocks: {int(Sm.repeated_blocks.sum())}; block-held-out: {int(Sm.enters_blockCV.sum())}; cue-side split (>= {P.MIN_CELL_ERR} per cell): {int(Sm.enters_cue_split.sum())}")
    t1 = time.time()
    Sf, Cf = fef(); Sf.to_csv(os.path.join(P.RESULTS, 'inventory_fef_sessions.csv'), index=False); Cf.to_csv(os.path.join(P.RESULTS, 'inventory_fef_cells.csv'), index=False)
    print(f'\nFEF: {len(Sf)} sessions ({time.time() - t1:.0f} s)')
    print(Sf[['sid', 'animal', 'block_order', 'n_group', 'n_min_med', 'cell16_all_min', 'decode_cell16_min_med', 'decode_cell16_min_lo', 'pursuit_step_backward', 'pursuit_step_forward',
              'dir_measured_ne_commanded', 'units_P2', 'units_blockCV']].to_string(index=False))
    print(f"enter P2 (n >= {P.MIN_UNITS}, >= {P.MIN_DIR} per task x direction): {int(Sf.enters_P2.sum())}; repeated blocks: {int(Sf.repeated_blocks.sum())}; block-held-out: {int(Sf.enters_blockCV.sum())}")
