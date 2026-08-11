"""
WP0 step 4 — re-validate `kendra_scrappy_0136a` against v1's verified facts.

v1's numbers were all measured on export `171af6ac94149c62`; every file on disk
is now `044e61186379fd29` (docs/03_PORT_AUDIT.md). This script re-measures each
inherited fact and applies PLAN.md's four material-mismatch criteria:

  * any unit count differing by > 2%
  * ANY difference in a correct-trial count or a per-direction cell count
  * any event median shifted by more than one 40 ms bin
  * any mean rate differing by > 10%

Writes a JSON record next to the results doc. Read-only on the data.

    python scripts/wp0_validate_0136a.py
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fef import config as C                       # noqa: E402
from fef.io import open_session                   # noqa: E402
from fef.io.convert import NHPSessionConverter, _scalar_col   # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   'results', 'WP0_0136a_validation.json')

# ------------------------------------------------------------ v1's facts
V1 = {
    'probe_labels': ['lFEF', 'rFEF'],
    'probe_depths_mm': [7.2, 9.8],
    'n_units': {'lFEF': 374, 'rFEF': 430},
    'n_trials': {'mdir1': 432, 'purs1': 1467},
    'n_correct': {'mdir1': 400, 'purs1': 1330},
    # v1's prose disagrees with itself on the pursuit cell counts: PORT_AUDIT
    # says "82-84 per direction" while nhp/config.py says "82-85 trials per
    # angle x jump cell". The second is the well-defined one — 1330 correct
    # trials over 16 cells is 83.1 per cell, so "per direction" (angle only)
    # would be ~166. Check the cell range, and check the angle-only counts sum
    # to the correct-trial total.
    'per_direction_correct': {'mdir1': [50] * 8, 'purs1_cell_range': [82, 85]},
    'event_medians_ms': {
        'mdir1': {'FIX_ON': 158, 'FIXATE': 188, 'TARG_ON': 533, 'TARG_OFF': 650,
                  'FIX_OFF': 1360, 'saccadeOnset': 1562, 'ACQUIRE_TARG': 1588},
        'purs1': {'FIX_ON': 158, 'FIXATE': 297, 'FIX_OFF': 1028,
                  'PURSUIT_TARG_ON': 1028, 'pursuitOnset': 1142,
                  'PURSUIT_TARG_OFF': 2045, 'TARG3_ON': 2062},
    },
    # mean spikes/bin at 25 ms on lFEF, converted trials -> Hz
    'mean_rate_hz': {'saccade': 7.7, 'pursuit': 3.6},
    'saccade_amplitude_deg': {10.0: 10.45, 20.0: 19.51},
}
BIN_MS_GATE = 40.0        # "more than one 40 ms bin"


def _correct_mask(tbl):
    return np.array([r == C.RESULT_CORRECT for r in tbl['result']])


def main():
    path = sorted(glob.glob(os.path.join(C.SESSIONS_DIR,
                                         'kendra_scrappy_0136a*.mat')))[0]
    rec = {'file': os.path.basename(path), 'export_hash': C.EXPORT_HASH,
           'v1_export_hash': C.V1_EXPORT_HASH, 'checks': {}, 'mismatches': []}

    def check(name, got, want, material, note=''):
        rec['checks'][name] = {'v1': want, 'v2': got, 'material': bool(material),
                               'note': note}
        flag = 'MATERIAL' if material else 'ok'
        print(f'  [{flag:8s}] {name}: v1={want}  v2={got}  {note}')
        if material:
            rec['mismatches'].append(name)

    with open_session(path) as m:
        print('== metadata ==')
        check('sess_name', m.sess_name, 'kendra_scrappy_0136a',
              m.sess_name != 'kendra_scrappy_0136a')
        check('probe_labels', list(m.probe_labels), V1['probe_labels'],
              list(m.probe_labels) != V1['probe_labels'])
        depths = [round(float(d), 3) for d in m.probe_depths]
        check('probe_depths_mm', depths, V1['probe_depths_mm'],
              not np.allclose(depths, V1['probe_depths_mm']))
        rec['blocks'] = m.blocks()
        print(f'  blocks: {m.blocks()}')

        print('== unit counts (criterion: > 2% ) ==')
        rec['sorting'] = {}
        for i, lab in enumerate(m.probe_labels):
            n = m.n_units(i)
            want = V1['n_units'][lab]
            pct = 100.0 * (n - want) / want
            check(f'n_units_{lab}', n, want, abs(pct) > 2.0,
                  f'delta={n - want:+d} ({pct:+.2f}%)')
            # Total sorted spikes on the probe. v1 never recorded this, so it
            # cannot be compared — but it is what separates "the same sort with
            # some units rejected" (total falls with n_units) from "a different
            # sort" (total moves independently). Recorded for the next export.
            clu = np.asarray(m._deref(
                m._S['sorting']['spike_clusters'][0, i])).ravel()
            rec['sorting'][lab] = {'n_units': n, 'n_spikes_total': int(clu.size)}
            print(f'             {lab}: {clu.size:,} sorted spikes total '
                  f'({clu.size / n:,.0f} per unit)')

        print('== trial counts (criterion: ANY difference) ==')
        tabs = {}
        for blk in ('mdir1', 'purs1'):
            tbl = tabs[blk] = m.read_table(blk)
            n = m.n_trials(blk)
            check(f'n_trials_{blk}', n, V1['n_trials'][blk],
                  n != V1['n_trials'][blk])
            ok = _correct_mask(tbl)
            check(f'n_correct_{blk}', int(ok.sum()), V1['n_correct'][blk],
                  int(ok.sum()) != V1['n_correct'][blk])
            ang = np.asarray(tbl['angle'], float).ravel()[ok]
            u, cnt = np.unique(ang, return_counts=True)
            cnt = [int(x) for x in cnt]
            if blk == 'mdir1':
                check('per_direction_mdir1', cnt, V1['per_direction_correct']['mdir1'],
                      cnt != V1['per_direction_correct']['mdir1'],
                      f'angles={[int(x) for x in u]}')
            else:
                jmp = np.asarray(tbl['jump'], float).ravel()[ok]
                cells = [int(((ang == a) & (jmp == j)).sum())
                         for a in np.unique(ang) for j in np.unique(jmp)]
                lo, hi = V1['per_direction_correct']['purs1_cell_range']
                check('per_direction_purs1_cell_range', [min(cells), max(cells)],
                      [lo, hi], min(cells) < lo or max(cells) > hi,
                      f'{len(cells)} angle x jump cells, sum={sum(cells)}')
                check('per_direction_purs1_angle_sum', int(sum(cnt)),
                      V1['n_correct']['purs1'], sum(cnt) != V1['n_correct']['purs1'],
                      f'angle-only counts={cnt}')

        print('== event medians, correct trials (criterion: > 40 ms) ==')
        for blk, wants in V1['event_medians_ms'].items():
            tbl = tabs[blk]
            ok = _correct_mask(tbl)
            n = m.n_trials(blk)
            for ev, want in wants.items():
                if ev not in tbl:
                    check(f'{blk}.{ev}', None, want, True, 'COLUMN MISSING')
                    continue
                v = _scalar_col(tbl, ev, n)[ok]
                got = float(np.nanmedian(v))
                check(f'{blk}.{ev}', round(got, 1), want,
                      abs(got - want) > BIN_MS_GATE, f'delta={got - want:+.1f} ms')

        print('== saccade amplitude, correct mdir1 (commanded 10 / 20 deg) ==')
        tbl = tabs['mdir1']
        ok = _correct_mask(tbl)
        n = m.n_trials('mdir1')
        dist = _scalar_col(tbl, 'distance', n)
        on = _scalar_col(tbl, 'saccadeOnset', n)
        off = _scalar_col(tbl, 'saccadeOffset', n)
        amps = {}
        for tr in np.flatnonzero(ok):
            ep = np.asarray(tbl['eyePos'][tr], float)
            i, j = on[tr], off[tr]
            if not (np.isfinite(i) and np.isfinite(j)):
                continue
            i, j = int(round(i)), int(round(j))
            if not (0 <= i < ep.shape[0] and 0 <= j < ep.shape[0]):
                continue
            d = ep[j] - ep[i]
            amps.setdefault(float(dist[tr]), []).append(float(np.hypot(*d)))
        for d, want in V1['saccade_amplitude_deg'].items():
            got = float(np.median(amps.get(d, [np.nan])))
            check(f'saccade_amplitude_{int(d)}deg', round(got, 2), want,
                  abs(got - want) / want > 0.10, f'n={len(amps.get(d, []))}')

    print('== mean rate, lFEF, converted at 25 ms (criterion: > 10%) ==')
    # v1's number is "0.192 vs 0.090 spikes/bin at 25 ms; 7.7 vs 3.6 Hz"
    # (docs/01_TASKS_AND_VARIABLES.md §5). That is a PRE-GATE measurement: the
    # dead-trial gate removes the pursuit rundown tail, which is the very thing
    # that made pursuit look 2.1x slower. Measure on v1's footing (gate OFF) for
    # the comparison, and report the post-gate value alongside.
    orig_gate = C.DROP_DEAD_TRIALS
    rates = {}
    try:
        for gate in (False, True):
            C.DROP_DEAD_TRIALS = gate
            cv = NHPSessionConverter(path, bin_ms=25, verbose=False)
            glm = cv.build(0)
            for ctx, label in ((C.CTX_SACCADE, 'saccade'), (C.CTX_PURSUIT, 'pursuit')):
                sp = np.concatenate([t['neural']['spikes'] for t in glm.values()
                                     if t['context'] == ctx], axis=0)
                n_tr = sum(1 for t in glm.values() if t['context'] == ctx)
                rates[(gate, label)] = (float(sp.mean()), float(sp.mean()) / 0.025,
                                        n_tr)
            cv.close()
    finally:
        C.DROP_DEAD_TRIALS = orig_gate

    for label in ('saccade', 'pursuit'):
        per_bin, hz, n_tr = rates[(False, label)]
        want = V1['mean_rate_hz'][label]
        _, hz_on, n_on = rates[(True, label)]
        check(f'mean_rate_{label}_hz', round(hz, 2), want,
              abs(hz - want) / want > 0.10,
              f'PRE-gate {per_bin:.3f} spikes/bin n={n_tr}; post-gate '
              f'{hz_on:.2f} Hz n={n_on}')
    # The sac/pur ratio is the shape of the confound; it is what v1 actually
    # interpreted ("FEF fires ~2.1x less during pursuit").
    ratio = rates[(False, 'saccade')][1] / rates[(False, 'pursuit')][1]
    check('sac_pur_rate_ratio_pregate', round(ratio, 3), round(7.7 / 3.6, 3),
          abs(ratio - 7.7 / 3.6) / (7.7 / 3.6) > 0.10)
    rec['rates'] = {f'{"gated" if g else "raw"}_{l}': v
                    for (g, l), v in rates.items()}

    rec['material_mismatch'] = len(rec['mismatches']) > 0
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w') as fh:
        json.dump(rec, fh, indent=2)
    print(f'\nMATERIAL MISMATCH: {rec["material_mismatch"]}  '
          f'({len(rec["mismatches"])} of {len(rec["checks"])} checks)')
    if rec['mismatches']:
        print('  ' + ', '.join(rec['mismatches']))
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()
