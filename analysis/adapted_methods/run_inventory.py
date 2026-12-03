"""Phase 0 — the numbers behind INVENTORY.md, computed from the shared cache (so they describe exactly the trials and
neurons the analyses will use).

    python -m analysis.adapted_methods.run_inventory

Writes results/inventory_{mouse,fef}_sessions.csv and results/inventory_summary.json, and asserts the pre-specified
T_min of lib/paths.py (10th percentile of the cue-to-anchor duration, pooled over pipeline trials, rounded down to 0.5 s).
"""
from __future__ import annotations

import json

from analysis.adapted_methods.lib import paths as P                         # first
import numpy as np                                                          # noqa: E402
import pandas as pd                                                         # noqa: E402

from analysis.adapted_methods.lib import cache as CA                        # noqa: E402


def _cells(y, ctx, m):
    return {f'n_T{c}_{P.SIDES[k]}': int((m & (ctx == c) & (y == k)).sum()) for c in (1, 2) for k in (0, 1)}


def mouse():
    rows, dur = [], []
    for sid in P.RSD.sessions('mouse'):
        c = CA.load('mouse', sid, memo=False); t = CA.trials(c); dec = t.decode.to_numpy()
        d_iti, d_ent = t.cue_to_iti.to_numpy(), t.cue_to_entry.to_numpy()
        dur.append(pd.DataFrame(dict(sid=sid, cue_to_iti=d_iti, cue_to_entry=d_ent, pre_cue=t.so.to_numpy(), entry_to_iti=t.iti.to_numpy() - t.entry.to_numpy())))
        _, _, ix_turn, _ = CA.aligned(c, 'iti'); _, _, ix_cue, _ = CA.aligned(c, 'cue'); _, _, ix_ent, _ = CA.aligned(c, 'entry')
        va = c['mov'][:, 4]; va = va[np.isfinite(va)]
        cls = c['n_cls']
        r = dict(sid=sid, animal=c['animal'], n_trials=len(t), n_visual=int((t.task == 1).sum()), n_auditory=int((t.task == 2).sum()),
                 n_correct=int(t.correct.sum()), n_error=int((1 - t.correct).sum()),
                 n_choice=len(cls), n_TI=int((cls == 'TI').sum()), n_Int=int((cls == 'Int').sum()), n_TD=int((cls == 'TD').sum()),
                 cue_to_iti_p10=float(np.percentile(d_iti, 10)), cue_to_iti_median=float(np.median(d_iti)),
                 cue_to_entry_p10=float(np.nanpercentile(d_ent, 10)), cue_to_entry_median=float(np.nanmedian(d_ent)),
                 entry_to_iti_median=float(np.nanmedian(t.iti - t.entry)), pre_cue_median=float(np.median(t.so)),
                 n_turn_aligned=len(ix_turn), n_cue_aligned=len(ix_cue), n_entry_aligned=len(ix_ent),
                 view_angle_constant=bool(va.std() < 1e-6), n_decode=int(dec.sum()),
                 **{f'dec_{k}': v for k, v in _cells(c['y'], c['ctx'], dec).items()})
        for task in (1, 2):
            m = dec & (c['ctx'] == task)
            r[f'dec_T{task}_correct'] = int((m & (c['oc'] == 1)).sum()); r[f'dec_T{task}_error'] = int((m & (c['oc'] == 0)).sum())
        r['dec_min_cell'] = min(r[f'dec_n_T{cc}_{s}'] for cc in (1, 2) for s in P.SIDES)
        # decode-half trials that survive the T_min requirement, smallest task x side cell
        for nm, ix in (('turn', ix_turn), ('cue', ix_cue)):
            keep = np.zeros(len(t), bool); keep[ix] = True
            r[f'dec_min_cell_{nm}'] = min(_cells(c['y'], c['ctx'], dec & keep).values())
        rows.append(r)
    return pd.DataFrame(rows), pd.concat(dur, ignore_index=True)


def fef():
    rows = []
    for sid in P.RSD.sessions('fef'):
        c = CA.load('fef', sid, memo=False); t = CA.trials(c); dec = t.decode.to_numpy()
        sac, pur = (t.task == 1).to_numpy(), (t.task == 2).to_numpy()
        cls = c['n_cls']
        lat = t.latency_ms.to_numpy()
        r = dict(sid=sid, animal=c['animal'], n_trials=len(t), n_saccade=int(sac.sum()), n_pursuit=int(pur.sum()),
                 n_choice=len(cls), n_TI=int((cls == 'TI').sum()), n_Int=int((cls == 'Int').sum()), n_TD=int((cls == 'TD').sum()),
                 n_blocks=int(len(np.unique(c['block']))), first_task=P.TASKS['fef'][int(t.task.iloc[int(np.argmin(c['tsec']))]) - 1],
                 targ_to_go_min=float(np.nanmin((t.go_cue_ms - t.target_on_ms)[sac])), targ_to_go_median=float(np.nanmedian((t.go_cue_ms - t.target_on_ms)[sac])),
                 sac_rt_median=float(np.nanmedian(lat[sac])), pur_latency_median=float(np.nanmedian(lat[pur])),
                 pur_latency_gt120=float(np.mean(lat[pur] > 120)), n_pur_gt120=int((lat[pur] > 120).sum()),
                 n_forward=int((pur & (t.jump > 0)).sum()), n_backward=int((pur & (t.jump < 0)).sum()),
                 n_decode=int(dec.sum()), **{f'dec_{k}': v for k, v in _cells(c['y'], c['ctx'], dec).items()})
        r['dec_min_cell'] = min(r[f'dec_n_T{cc}_{s}'] for cc in (1, 2) for s in P.SIDES)
        r['dec_pur_gt120_min_side'] = int(min(((dec & pur & (lat > 120)) & (c['y'] == k)).sum() for k in (0, 1)))
        r['dec_forward_min_side'] = int(min(((dec & pur & (t.jump > 0).to_numpy()) & (c['y'] == k)).sum() for k in (0, 1)))
        r['dec_backward_min_side'] = int(min(((dec & pur & (t.jump < 0).to_numpy()) & (c['y'] == k)).sum() for k in (0, 1)))
        r['eligible_am4'] = bool(r['n_TI'] >= 8 and r['n_TD'] >= 8)
        r['eye_finite_frac'] = float(np.isfinite(c['eye_pur_move']).mean()) if 'eye_pur_move' in c else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    M, D = mouse(); F = fef()
    M.to_csv(P.results('inventory_mouse_sessions.csv'), index=False); F.to_csv(P.results('inventory_fef_sessions.csv'), index=False)
    p10 = {k: float(np.nanpercentile(D[k], 10)) for k in ('cue_to_iti', 'cue_to_entry')}
    tmin = {k.replace('cue_to_', ''): float(np.floor(v / P.FS * 2) / 2) for k, v in p10.items()}
    assert tmin == P.T_MIN_S, f'pre-specified T_min {P.T_MIN_S} != data {tmin}'
    assert all(P.T_MIN_F[k] == int(np.floor(P.T_MIN_S[k] * P.FS)) for k in P.T_MIN_F)
    S = dict(
        mouse=dict(n_sessions=len(M), n_animals=int(M.animal.nunique()), n_choice=int(M.n_choice.sum()), n_trials=int(M.n_trials.sum()),
                   cue_to_anchor_p10_frames=p10, t_min_s=tmin, cue_to_iti_median_frames=float(D.cue_to_iti.median()),
                   cue_to_entry_median_frames=float(D.cue_to_entry.median()), entry_to_iti_median_frames=float(D.entry_to_iti.median()),
                   pre_cue_median_frames=float(D.pre_cue.median()), entry_never=int(D.cue_to_entry.isna().sum()),
                   trials_turn_aligned=int(M.n_turn_aligned.sum()), trials_cue_aligned=int(M.n_cue_aligned.sum()),
                   trials_entry_aligned=int(M.n_entry_aligned.sum()),
                   frac_dropped_turn=float(1 - M.n_turn_aligned.sum() / M.n_trials.sum()), frac_dropped_cue=float(1 - M.n_cue_aligned.sum() / M.n_trials.sum()),
                   sessions_decodable=int((M.dec_min_cell >= P.MIN_PER).sum()), sessions_decodable_turn=int((M.dec_min_cell_turn >= P.MIN_PER).sum()),
                   sessions_decodable_cue=int((M.dec_min_cell_cue >= P.MIN_PER).sum()),
                   sessions_three_point=int(((M[['n_TI', 'n_TD']].min(1) >= P.MIN_UNITS) & (M.dec_min_cell >= P.MIN_PER)).sum()),
                   sessions_view_angle_constant=int(M.view_angle_constant.sum()),
                   decode_half_correct=int(M.dec_T1_correct.sum() + M.dec_T2_correct.sum()), decode_half_error=int(M.dec_T1_error.sum() + M.dec_T2_error.sum())),
        fef=dict(n_sessions=len(F), n_choice=int(F.n_choice.sum()), n_trials=int(F.n_trials.sum()),
                 targ_to_go_min_ms=float(F.targ_to_go_min.min()), sessions_group_ge12=int((F.n_choice >= P.MIN_GROUP).sum()),
                 sessions_three_point=int((F[['n_TI', 'n_TD']].min(1) >= P.MIN_UNITS).sum()), sessions_am4=int(F.eligible_am4.sum()),
                 sessions_am4_ids=F[F.eligible_am4].sid.tolist(), sessions_lt8=F[~F.eligible_am4].sid.tolist(),
                 pur_latency_median_by_monkey={k: float(v) for k, v in F.groupby('animal').pur_latency_median.median().items()},
                 pur_gt120_frac_by_monkey={k: float(v) for k, v in (F.groupby('animal').n_pur_gt120.sum() / F.groupby('animal').n_pursuit.sum()).items()},
                 sessions_pursuit_first=F[F.first_task == 'pursuit'].sid.tolist(), sessions_multi_block=F[F.n_blocks > 2].sid.tolist()))
    with open(P.results('inventory_summary.json'), 'w') as fh:
        json.dump(S, fh, indent=1)
    pd.set_option('display.width', 250)
    print(json.dumps(S, indent=1))
    print(M[['sid', 'n_trials', 'n_choice', 'n_TI', 'n_TD', 'cue_to_iti_p10', 'cue_to_iti_median', 'n_turn_aligned', 'n_cue_aligned', 'dec_min_cell', 'dec_min_cell_turn', 'dec_min_cell_cue', 'dec_T1_error', 'dec_T2_error']].to_string(index=False))
    print(F[['sid', 'animal', 'n_saccade', 'n_pursuit', 'n_choice', 'n_TI', 'n_TD', 'eligible_am4', 'targ_to_go_min', 'pur_latency_median', 'pur_latency_gt120', 'n_forward', 'n_backward', 'dec_min_cell', 'dec_pur_gt120_min_side']].to_string(index=False))


if __name__ == '__main__':
    main()
