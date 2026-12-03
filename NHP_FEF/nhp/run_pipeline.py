"""
run_pipeline.py
===============
The FULL FEF model architecture, batched over many sessions.

For every session `.mat` it runs, per hemisphere:
  1. base behaviour-only GLM  -> per-context FDE, CPI table          (run_session)
  2. base + coupling GLM (×N seeds) -> per-neuron coupling ΔFDE / gain (run_coupling)
then pools all sessions into master tables and reports the session-level
statistics that make Figure 4 meaningful (|CPI|-vs-ΔFDE slope, CPI distribution).

    cd NHP_FEF
    python -m nhp.run_pipeline                        # all sessions in SESSIONS_DIR
    python -m nhp.run_pipeline --sessions a.mat b.mat # explicit files
    python -m nhp.run_pipeline --seeds 0 1 2 3 4 --skip-existing
    python -m nhp.run_pipeline --stages base          # base GLM only (skip coupling)
    python -m nhp.run_pipeline --aggregate-only       # re-pool existing outputs, no fitting

Design notes
------------
* One HDF5 load per session: a single `NHPGLMRunner` is shared by both stages.
* Resumable: `--skip-existing` reuses any completed stage/seed. Fully-done
  sessions are skipped WITHOUT loading the 2 GB .mat (filename → session id).
* Robust: a session that raises is logged and skipped; the batch continues and
  still aggregates whatever succeeded.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
import traceback

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from nhp import config as C                                    # noqa: E402
from nhp import aggregate as agg                               # noqa: E402
from nhp.run_session import run_session                        # noqa: E402
from nhp.run_coupling import run_coupling_session              # noqa: E402
from nhp.train import NHPGLMRunner, use_nhp_results_dir        # noqa: E402

BASE_MODEL_DIR = 'GLM_cpi_v2'
BASE_MODEL_PREFIX = 'glm_cpi_v2'


# ---------------------------------------------------------------------------
# Discovery / resume helpers
# ---------------------------------------------------------------------------
def find_sessions(sessions_dir=None, explicit=None):
    if explicit:
        out = []
        for f in explicit:
            out.append(os.path.abspath(f) if os.path.exists(f)
                       else os.path.join(C.SESSIONS_DIR, f))
        return out
    d = C.SESSIONS_DIR if sessions_dir is None else sessions_dir
    return sorted(glob.glob(os.path.join(d, C.SESSION_GLOB)))


def _candidate_sess(mat_path):
    """Session id parsed from the filename (kendra_scrappy_0136a_g0-… -> 0136a)."""
    stem = os.path.basename(mat_path).split('_g0')[0]
    return stem.split('_')[-1]


def _probe_dirs(sess):
    """Fitted probe directories for a session (those with a base cpi_units.csv)."""
    return [d for d in glob.glob(os.path.join(C.RESULTS_DIR, '*', f'{sess}_*'))
            if os.path.isdir(d) and os.path.exists(os.path.join(d, 'cpi_units.csv'))]


def _base_done(sess):
    # The session master is written only after every probe's base fit.
    return bool(glob.glob(os.path.join(C.RESULTS_DIR, '*', f'{sess}_cpi_units.csv')))


def _coupling_done(sess, seeds):
    # Every requested seed must be present in every fitted probe directory.
    dirs = _probe_dirs(sess)
    if not dirs:
        return False
    return all(os.path.exists(os.path.join(d, f'coupling_s{s}.csv'))
               for d in dirs for s in seeds)


# ---------------------------------------------------------------------------
# Per-session driver
# ---------------------------------------------------------------------------
def run_one(mat_path, seeds, stages, bin_ms, skip_existing, verbose=True):
    """Run the requested stages for one session, sharing a single runner."""
    sess = _candidate_sess(mat_path)
    want_base = 'base' in stages
    want_coup = 'coupling' in stages
    # Cheap full-skip: nothing to do and everything present -> don't even load.
    if skip_existing and (not want_base or _base_done(sess)) \
            and (not want_coup or _coupling_done(sess, seeds)):
        print(f'  [skip session] {sess}: all requested stages present')
        return 'skipped'

    runner = NHPGLMRunner(mat_path, bin_ms=bin_ms, verbose=verbose)
    monkey = runner.conv.monkey
    sess = runner.conv.sess_number
    try:
        if want_base:
            base_master = os.path.join(C.RESULTS_DIR, monkey, f'{sess}_cpi_units.csv')
            if skip_existing and os.path.exists(base_master):
                print(f'  [skip base] {sess} (exists)')
            else:
                print(f'\n{"=" * 70}\nBASE GLM — {monkey}/{sess}\n{"=" * 70}')
                run_session(runner=runner, model_dir=BASE_MODEL_DIR,
                            model_prefix=BASE_MODEL_PREFIX, verbose=verbose)
        if want_coup:
            print(f'\n{"=" * 70}\nCOUPLING — {monkey}/{sess}  seeds {list(seeds)}\n{"=" * 70}')
            run_coupling_session(runner=runner, seeds=seeds,
                                 skip_existing=skip_existing, report=verbose,
                                 verbose=verbose)
    finally:
        runner.close()
    return 'ok'


# ---------------------------------------------------------------------------
# Batch driver + aggregation
# ---------------------------------------------------------------------------
def run_pipeline(sessions_dir=None, sessions=None, seeds=(0,),
                 stages=('base', 'coupling'), bin_ms=None,
                 skip_existing=False, aggregate_only=False, make_fig=True):
    use_nhp_results_dir()
    if not aggregate_only:
        files = find_sessions(sessions_dir, sessions)
        if not files:
            raise FileNotFoundError(
                f'No sessions matching {C.SESSION_GLOB} in '
                f'{sessions_dir or C.SESSIONS_DIR}')
        print(f'Pipeline over {len(files)} session(s) | stages={list(stages)} | '
              f'seeds={list(seeds)} | skip_existing={skip_existing}')
        status = {}
        for f in files:
            t0 = time.time()
            name = os.path.basename(f)
            try:
                status[name] = run_one(f, seeds, stages, bin_ms, skip_existing)
                print(f'  [{status[name].upper()}] {name} '
                      f'({(time.time() - t0) / 60:.1f} min)')
            except Exception:
                print(f'\n  [FAILED] {name}')
                traceback.print_exc()
                status[name] = 'failed'
        print(f'\n{"=" * 70}\nBATCH DONE: '
              + ', '.join(f'{k}={sum(v == k for v in status.values())}'
                          for k in ('ok', 'skipped', 'failed'))
              + f'\n{"=" * 70}')

    # ── Aggregate everything present in the results tree ───────────────────
    cpi_master = agg.load_master_cpi()
    coup_master = agg.load_master_coupling()
    if not cpi_master.empty:
        dest = os.path.join(C.RESULTS_DIR, 'all_sessions_cpi_units.csv')
        cpi_master.to_csv(dest, index=False)
        print(f'\nmaster CPI  -> {dest}  ({len(cpi_master)} units)')
        agg.report_cpi(cpi_master)
    if not coup_master.empty:
        dest = os.path.join(C.RESULTS_DIR, 'all_sessions_coupling.csv')
        coup_master.to_csv(dest, index=False)
        print(f'\nmaster coupling -> {dest}  ({len(coup_master)} rows)')
        agg.report_coupling_slope(coup_master, seed=min(coup_master['seed']),
                                  make_fig=make_fig)
    return cpi_master, coup_master


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sessions-dir', default=None)
    ap.add_argument('--sessions', nargs='+', default=None,
                    help='explicit .mat files (overrides --sessions-dir)')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--stages', nargs='+', default=['base', 'coupling'],
                    choices=['base', 'coupling'])
    ap.add_argument('--bin-ms', type=float, default=None)
    ap.add_argument('--skip-existing', action='store_true')
    ap.add_argument('--aggregate-only', action='store_true',
                    help='re-pool existing outputs and report; run no fits')
    ap.add_argument('--no-fig', action='store_true')
    a = ap.parse_args(argv)
    run_pipeline(sessions_dir=a.sessions_dir, sessions=a.sessions,
                 seeds=tuple(a.seeds), stages=tuple(a.stages), bin_ms=a.bin_ms,
                 skip_existing=a.skip_existing, aggregate_only=a.aggregate_only,
                 make_fig=not a.no_fig)


if __name__ == '__main__':
    main()
