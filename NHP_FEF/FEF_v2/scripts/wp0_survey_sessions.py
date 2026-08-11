"""
WP0 steps 5-6 — decode all 26 sessions and record what is in them.

Ten Monkey Y sessions have never been read by any code in this project, and the
five new Monkey S sessions have never been fit. This walks every file and
records, per session:

  * blocks present (and whether the repeated-block pairing resolved)
  * trial counts by task and by outcome label
  * unit count and total sorted spikes per probe, plus probe depth
  * condition levels: angle, distance, speed, jump, delay
  * the column-set difference from `kendra_scrappy_0136a`

Failures are caught per session and reported, never skipped silently (S8).

    python scripts/wp0_survey_sessions.py [--sessions NAME ...]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fef import config as C            # noqa: E402
from fef.io import open_session        # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: S6: results go to the server; only a CSV summary or an SVG lands in the git
#: tree. The full per-session record (~190 KB, every column name of every block)
#: is therefore written to RESULTS_DIR and only the flat summary to results/.
OUT_JSON = os.path.join(C.RESULTS_DIR, 'WP0', 'WP0_session_survey.json')
OUT_CSV = os.path.join(ROOT, 'results', 'WP0_session_survey.csv')

REFERENCE = 'kendra_scrappy_0136a'
COND_COLS = ('angle', 'distance', 'speed', 'jump', 'delay', 'targetOnsetDelay')


def sorting_field(m, field, probe):
    """
    A `sorting.<field>` array for one probe, tolerating BOTH storage layouts.

    Two-probe sessions store these as a (1, 2) cell of object references, one per
    probe. The four SINGLE-probe Monkey Y sessions store the array PLAINLY — no
    cell, no reference — because MATLAB does not wrap a scalar cell. Dereferencing
    the plain layout raises
    `TypeError: Accessing a group is done with bytes or str, not numpy.float64`,
    which is what this exists to prevent. `matio.unit_depths()` has the same
    unguarded deref and fails the same way on those four sessions (see
    results/WP0_data_validation.md).
    """
    d = m._S['sorting'][field]
    if d.dtype == object:
        return np.asarray(m._deref(d[0, probe]))
    if probe != 0:
        raise IndexError(f'sorting.{field} is single-probe but probe={probe}')
    return np.asarray(d)


def _levels(tbl, name, mask=None):
    """Sorted unique finite levels of a numeric column, on `mask` if given."""
    if name not in tbl:
        return None
    v = np.asarray(tbl[name], float).ravel()
    if mask is not None and v.size == mask.size:
        v = v[mask]
    v = v[np.isfinite(v)]
    if v.size == 0:
        return []
    u = np.unique(np.round(v, 3))
    return [float(x) for x in u]


def _level_counts(tbl, name):
    """
    Level -> trial count over ALL trials, not just correct ones.

    Levels must be counted unconditionally: a level that exists but is never
    performed correctly is a BALANCE problem, while a level that is never
    presented is a DESIGN difference, and only the second makes a predictor
    group degenerate. Monkey Y's `jump` is the case in point — it is -1 on
    2230 of 2230 trials, so backward-step-only is the design, not the outcome.
    """
    if name not in tbl:
        return None
    v = np.asarray(tbl[name], float).ravel()
    v = v[np.isfinite(v)]
    u, c = np.unique(np.round(v, 3), return_counts=True)
    return {str(float(a)): int(b) for a, b in zip(u, c)}


def survey_one(path):
    rec = {'file': os.path.basename(path), 'error': None}
    with open_session(path) as m:
        rec['sess_name'] = m.sess_name
        rec['monkey'] = m.monkey
        rec['blocks'] = m.blocks()
        rec['n_probes'] = len(m.probe_labels)
        rec['probes'] = []
        for i, lab in enumerate(m.probe_labels):
            clu = sorting_field(m, 'spike_clusters', i).ravel()
            rec['probes'].append({
                'label': lab,
                'depth_mm': float(m.probe_depths[i]),
                'n_units': int(m.n_units(i)),
                'n_unique_clusters': int(np.unique(clu).size),
                'n_spikes_total': int(clu.size),
            })

        rec['tasks'] = {}
        fingerprints = {}
        for blk in m.blocks():
            if blk.startswith('rfmp'):
                rec['tasks'][blk] = {'n_trials': int(m.n_trials(blk)),
                                     'note': 'RF mapping, deferred (PLAN WP14)'}
                continue
            tbl = m.read_table(blk)
            n = m.n_trials(blk)
            res = np.array([r if r else '' for r in tbl['result']])
            labels, counts = np.unique(res, return_counts=True)
            ok = res == C.RESULT_CORRECT
            entry = {
                'n_trials': int(n),
                'n_correct': int(ok.sum()),
                'outcomes': {str(a): int(b) for a, b in zip(labels, counts)},
                'n_columns': len(tbl),
                'conditions': {c: _levels(tbl, c, ok) for c in COND_COLS
                               if c in tbl},
                'condition_counts_all_trials': {c: _level_counts(tbl, c)
                                                for c in COND_COLS if c in tbl},
            }
            ang = np.asarray(tbl['angle'], float).ravel()[ok] if 'angle' in tbl else None
            if ang is not None and ang.size:
                u, cnt = np.unique(ang, return_counts=True)
                entry['per_direction_correct'] = {str(int(a)): int(c)
                                                  for a, c in zip(u, cnt)}
                entry['n_directions'] = int(u.size)
                fingerprints[blk] = (int(n), tuple(np.asarray(
                    tbl['angle'], float).ravel()[:25].tolist()))
            entry['columns'] = sorted(tbl.keys())
            rec['tasks'][blk] = entry

        # Repeated-block distinctness (WP0 step 6). Decoding the same MCOS table
        # twice under two block names is the silent failure the three witnesses
        # exist to prevent; distinct (n_trials, angle-prefix) fingerprints are
        # the evidence they worked.
        rec['repeated_blocks'] = {}
        for kind in ('mdir', 'purs'):
            reps = [b for b in fingerprints if b.startswith(kind)]
            if len(reps) > 1:
                distinct = len({fingerprints[b] for b in reps}) == len(reps)
                rec['repeated_blocks'][kind] = {
                    'blocks': sorted(reps), 'distinct': bool(distinct),
                    'n_trials': {b: fingerprints[b][0] for b in sorted(reps)}}
        rec['has_repeated_blocks'] = bool(rec['repeated_blocks'])
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sessions', nargs='*', default=None)
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(C.SESSIONS_DIR, C.SESSION_GLOB)))
    if args.sessions:
        paths = [p for p in paths
                 if any(s in os.path.basename(p) for s in args.sessions)]
    print(f'{len(paths)} session files in {C.SESSIONS_DIR}\n')

    recs, failures = [], []
    for k, p in enumerate(paths, 1):
        name = os.path.basename(p)
        t0 = time.time()
        try:
            rec = survey_one(p)
        except Exception as exc:                              # noqa: BLE001
            rec = {'file': name, 'error': f'{type(exc).__name__}: {exc}',
                   'traceback': traceback.format_exc()}
            failures.append(name)
            print(f'[{k:2d}/{len(paths)}] {name:48s} FAILED  {rec["error"]}')
        else:
            probes = ' '.join(f'{q["label"]}:{q["n_units"]}'
                              for q in rec['probes'])
            tasks = ' '.join(
                f'{b}:{v.get("n_correct", "-")}/{v["n_trials"]}'
                for b, v in rec['tasks'].items() if not b.startswith('rfmp'))
            print(f'[{k:2d}/{len(paths)}] {name[:46]:46s} '
                  f'{rec["monkey"]:8s} {probes:22s} {tasks:34s} '
                  f'({time.time() - t0:.0f}s)')
        recs.append(rec)

    # ---- column universality against the reference session
    ref = next((r for r in recs if r.get('sess_name') == REFERENCE), None)
    if ref is not None:
        for blk in ('mdir1', 'purs1'):
            ref_cols = set(ref['tasks'].get(blk, {}).get('columns', []))
            for r in recs:
                if r.get('error') or blk not in r.get('tasks', {}):
                    continue
                cols = set(r['tasks'][blk]['columns'])
                r['tasks'][blk]['missing_vs_0136a'] = sorted(ref_cols - cols)
                r['tasks'][blk]['extra_vs_0136a'] = sorted(cols - ref_cols)

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, 'w') as fh:
        json.dump({'export_hash': C.EXPORT_HASH, 'n_files': len(paths),
                   'failures': failures, 'sessions': recs}, fh, indent=2)

    # ---- flat CSV summary (S6: a CSV summary may live in the tree)
    import csv
    with open(OUT_CSV, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['session', 'monkey', 'n_probes', 'blocks', 'probe',
                    'depth_mm', 'n_units', 'n_spikes_total', 'sac_trials',
                    'sac_correct', 'pur_trials', 'pur_correct', 'n_directions',
                    'distance_levels', 'speed_levels', 'jump_levels',
                    'delay_levels', 'cols_missing_vs_0136a'])
        for r in recs:
            if r.get('error'):
                w.writerow([r['file'], 'ERROR', r['error']] + [''] * 14)
                continue
            sac = [v for b, v in r['tasks'].items() if b.startswith('mdir')]
            pur = [v for b, v in r['tasks'].items() if b.startswith('purs')]
            s_t = sum(v['n_trials'] for v in sac)
            s_c = sum(v['n_correct'] for v in sac)
            p_t = sum(v['n_trials'] for v in pur)
            p_c = sum(v['n_correct'] for v in pur)
            ndir = max([v.get('n_directions', 0) for v in sac + pur] or [0])
            dist = sac[0]['conditions'].get('distance') if sac else None
            spd = pur[0]['conditions'].get('speed') if pur else None
            jmp = pur[0]['conditions'].get('jump') if pur else None
            dly = sac[0]['conditions'].get('delay') if sac else None
            miss = sorted(set(sac[0].get('missing_vs_0136a', []) if sac else [])
                          | set(pur[0].get('missing_vs_0136a', []) if pur else []))
            for q in r['probes']:
                w.writerow([r['sess_name'], r['monkey'], r['n_probes'],
                            '+'.join(r['blocks']), q['label'], q['depth_mm'],
                            q['n_units'], q['n_spikes_total'],
                            s_t, s_c, p_t, p_c, ndir,
                            dist, spd, jmp, dly, ';'.join(miss)])

    print(f'\nwrote {OUT_JSON}\nwrote {OUT_CSV}')
    print(f'failures: {len(failures)}' + (f' -> {failures}' if failures else ''))

    ok = [r for r in recs if not r.get('error')]
    n_probes = sum(r['n_probes'] for r in ok)
    single = [r['sess_name'] for r in ok if r['n_probes'] == 1]
    reps = [r['sess_name'] for r in ok if r.get('has_repeated_blocks')]
    bad = [r['sess_name'] for r in ok
           for k, v in r['repeated_blocks'].items() if not v['distinct']]
    print(f'\n-- inventory ------------------------------------------------')
    print(f'sessions decoded : {len(ok)} / {len(paths)}')
    print(f'PROBES TOTAL     : {n_probes}   (PLAN.md assumes 52)')
    for mk in sorted({r['monkey'] for r in ok}):
        sub = [r for r in ok if r['monkey'] == mk]
        print(f'  monkey {mk:8s}: {len(sub):2d} sessions, '
              f'{sum(r["n_probes"] for r in sub):2d} probes, '
              f'{sum(q["n_units"] for r in sub for q in r["probes"]):5d} units')
    print(f'single-probe     : {len(single)} -> {single}')
    print(f'repeated blocks  : {len(reps)} -> {reps}')
    print(f'NON-DISTINCT rep : {len(bad)} -> {bad}'
          if bad else 'repeated blocks all decoded DISTINCTLY (witnesses OK)')
    missing = {r['sess_name']: r['tasks'][b]['missing_vs_0136a']
               for r in ok for b in ('mdir1', 'purs1')
               if b in r['tasks'] and r['tasks'][b].get('missing_vs_0136a')}
    print(f'column gaps vs 0136a: {len(missing)} session-blocks')
    for k, v in list(missing.items())[:30]:
        print(f'    {k}: missing {v}')


if __name__ == '__main__':
    main()
