"""
wp4_design_qc.py
================
WP4e sweep: build and QC the v2 design matrix for all 26 sessions in three
configurations (plan §3.2), with NO fits.

    (a) default            228 cols (S; Y drops `jump` -> 222)
    (b) all-optional-on    246 cols (+magnitude 12, +catchup_amplitude 6;
                           Y drops jump AND magnitude -> 228)
    (c) per_task           direction_sac/direction_pur variant, same widths

Conversions use `skip_spikes=True`: the artifact gates are provably no-ops on
zero rates, so the trial set is the full correct-trial set and — because the
population-rate gates are the ONLY probe-dependent step — the design is
IDENTICAL for every probe of a session. One conversion per session therefore
covers all its probes; the CSV records n_probes and this note rather than
duplicating rows. NEVER fit on a skip_spikes conversion.

.mat access is serialized (one SMB reader at a time; trap 8) and sessions are
resumable with --skip-existing.

Outputs (repo, small CSVs only per S6):
    results/WP4_design_qc.csv           one row per session x config
    results/WP4_degeneracy_report.csv   one row per session (A5/A6 artifact)

    cd FEF_v2 && python scripts/wp4_design_qc.py [--sessions 0136a ...]
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import traceback

import numpy as np

os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')

_V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _V2 not in sys.path:
    sys.path.insert(0, _V2)

from fef import config as C                              # noqa: E402
from fef.design.predictors import FEFPredictorBuilder    # noqa: E402
from fef.design import qc                                # noqa: E402
from fef.io import NHPSessionConverter                   # noqa: E402

CONFIGS = {
    'default': {},
    'all_optional_on': dict(include_magnitude=True,
                            include_catchup_amplitude=True),
    'per_task': dict(direction_param='per_task'),
}

QC_FIELDS = [
    'session', 'monkey', 'config', 'n_probes', 'n_trials', 'n_sac', 'n_pur',
    'n_bins', 'win_post_ms', 'n_cols', 'rank', 'full_rank', 'cond', 'cond_ok',
    'max_alias_r', 'worst_alias_col', 'alias_ok', 'alias_hard_ok',
    'n_alias_over_target', 'alias_top10', 'max_cross_group_r',
    'cross_group_top3', 'n_cross_group_flagged', 'liveness_failures',
    'task_specific_cols_sac', 'task_specific_cols_pur',
    'groups_dropped', 'feature_group_size_ok', 'error',
]

DEGEN_FIELDS = [
    'session', 'monkey', 'win_post_ms', 'n_trials', 'n_sac', 'n_pur',
    'blocks', 'n_blocks', 'is_repeated_block', 'jump_levels',
    'jump_forward_frac', 'ecc_levels_measured', 'ecc_levels_expected',
    'speed_levels_measured', 'speed_levels_expected',
    'magnitude_levels_match_config', 'groups_dropped', 'drop_reasons',
    'r_time_ctx',
]


def _slim_spikes(glm):
    """Replace the all-zero (n_bins, n_units) spike arrays with zero-width
    ones: stack_design_matrices only needs shape[0], and the full-width zeros
    of a 2500-unit probe are ~1 GB of dead weight."""
    for t in glm.values():
        t['neural'] = {'spikes': t['neural']['spikes'][:, :0]}


def _task_budget(liveness, pinfo):
    """(sac_only_cols, pur_only_cols) from the liveness classes."""
    n_sac = sum(pinfo[g]['end'] - pinfo[g]['start']
                for g, v in liveness.items() if v == 'sac_only')
    n_pur = sum(pinfo[g]['end'] - pinfo[g]['start']
                for g, v in liveness.items() if v == 'pur_only')
    return n_sac, n_pur


def _fmt(v):
    if isinstance(v, float):
        return f'{v:.6g}'
    return v


def run_session(sess, monkey, path, writer_qc, writer_deg):
    t0 = time.time()
    with NHPSessionConverter(path, verbose=False) as cv:
        n_probes = len(cv.probe_labels)
        glm = cv.build(0, skip_spikes=True)
        _slim_spikes(glm)
        n_bins = cv.n_bins
        win_post = cv.win_post

        deg_written = False
        for cfg_name, kw in CONFIGS.items():
            row = dict.fromkeys(QC_FIELDS, '')
            row.update(session=sess, monkey=monkey, config=cfg_name,
                       n_probes=n_probes, n_bins=n_bins, win_post_ms=win_post)
            try:
                b = FEFPredictorBuilder(verbose=False, **kw)
                st = qc.stage_design(glm, b, monkey=monkey)
                res = qc.design_qc(st['X'], st['names'], st['pinfo'],
                                   st['ctx_frames'], X_raw=st['X_raw'],
                                   feature_group_size=st['feature_group_size'])
                ns, np_ = _task_budget(res['liveness'], st['pinfo'])
                ctx = st['ctx_frames']
                row.update(
                    n_trials=len(glm),
                    n_sac=int((ctx == C.CTX_SACCADE).sum()) // n_bins,
                    n_pur=int((ctx == C.CTX_PURSUIT).sum()) // n_bins,
                    n_cols=res['n_cols'], rank=res['rank'],
                    full_rank=res['full_rank'],
                    cond=res['cond'], cond_ok=res['cond_ok'],
                    max_alias_r=res['max_alias_r'],
                    worst_alias_col=res['worst_alias_col'],
                    alias_ok=res['alias_ok'],
                    alias_hard_ok=res['alias_hard_ok'],
                    n_alias_over_target=res['n_alias_over_target'],
                    alias_top10=';'.join(f'{n}:{r:+.3f}'
                                         for n, r in res['alias_top']),
                    max_cross_group_r=res['max_cross_group_r'],
                    cross_group_top3=';'.join(
                        f'{a}~{c}:{r:+.3f}'
                        for a, c, r in res['cross_group_top'][:3]),
                    n_cross_group_flagged=res['n_cross_group_flagged'],
                    liveness_failures=';'.join(res['liveness_failures']),
                    task_specific_cols_sac=ns, task_specific_cols_pur=np_,
                    groups_dropped=';'.join(sorted(b.dropped_groups)),
                    feature_group_size_ok=res['feature_group_size_ok'],
                )
                if cfg_name == 'default' and not deg_written:
                    d = qc.degeneracy_report(sess, monkey, glm, builder=b,
                                             win_post=win_post)
                    writer_deg.writerow({k: _fmt(d[k]) for k in DEGEN_FIELDS})
                    deg_written = True
            except Exception:
                row['error'] = traceback.format_exc(limit=3).replace('\n', ' | ')
                print(f'  !! {sess} {cfg_name} FAILED:\n{row["error"]}')
            writer_qc.writerow({k: _fmt(row[k]) for k in QC_FIELDS})
    print(f'  {sess}: done in {time.time() - t0:.0f}s '
          f'({len(glm)} trials, {n_bins} bins, {n_probes} probe(s))')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sessions', nargs='*', default=None,
                    help='subset of session keys (default: all 26)')
    ap.add_argument('--skip-existing', action='store_true')
    a = ap.parse_args()

    res_dir = os.path.join(_V2, 'results')
    qc_path = os.path.join(res_dir, 'WP4_design_qc.csv')
    deg_path = os.path.join(res_dir, 'WP4_degeneracy_report.csv')

    done = set()
    if a.skip_existing and os.path.exists(qc_path):
        with open(qc_path) as f:
            done = {r['session'] for r in csv.DictReader(f)}

    inventory = ([(s, 'S') for s in C.MONKEY_S_SESSIONS]
                 + [(s, 'Y') for s in C.MONKEY_Y_SESSIONS])
    if a.sessions:
        inventory = [(s, m) for s, m in inventory if s in set(a.sessions)]

    mode = 'a' if (a.skip_existing and done) else 'w'
    with open(qc_path, mode, newline='') as fq, \
            open(deg_path, mode, newline='') as fd:
        wq = csv.DictWriter(fq, fieldnames=QC_FIELDS)
        wd = csv.DictWriter(fd, fieldnames=DEGEN_FIELDS)
        if mode == 'w':
            wq.writeheader()
            wd.writeheader()

        for sess, monkey in inventory:
            if sess in done:
                print(f'  {sess}: skip (existing)')
                continue
            name = sess if monkey == 'Y' else f'kendra_scrappy_{sess}'
            path = os.path.join(C.SESSIONS_DIR,
                                f'{name}_g0-{C.EXPORT_HASH}.mat')
            print(f'[{sess}] ({monkey}) {os.path.basename(path)}')
            try:
                run_session(sess, monkey, path, wq, wd)
            except Exception:
                err = traceback.format_exc(limit=3).replace('\n', ' | ')
                print(f'  !! {sess} conversion FAILED:\n{err}')
                row = dict.fromkeys(QC_FIELDS, '')
                row.update(session=sess, monkey=monkey, config='CONVERSION',
                           error=err)
                wq.writerow(row)
            fq.flush()
            fd.flush()

    print(f'\nwrote {qc_path}\nwrote {deg_path}')


if __name__ == '__main__':
    main()
