"""Command-line plumbing shared by run_q1.py ... run_q5.py."""
from __future__ import annotations

import argparse
import json
import os
import time

import pandas as pd

from analysis.reuse_separation.lib import paths as P


def parse(doc):
    ap = argparse.ArgumentParser(description=doc)
    ap.add_argument('--smoke', action='store_true', help='2 sessions per species; outputs under scratch/smoke and results/smoke')
    ap.add_argument('--n-jobs', type=int, default=P.N_JOBS)
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()
    if a.smoke:
        os.environ['RS_SMOKE'] = '1'            # before any worker is spawned
    return a


def sids(args):
    return dict(P.SMOKE) if args.smoke else None


def results_dir(args):
    d = os.path.join(P.RESULTS, 'smoke') if args.smoke else P.RESULTS
    os.makedirs(d, exist_ok=True)
    return d


def save(args, name, df):
    f = os.path.join(results_dir(args), name)
    df.to_csv(f, index=False)
    return f


def log_timing(args, key, wall, job_seconds=None, extra=None):
    """Append one entry to results[/smoke]/timing.json: wall seconds and per-session core seconds."""
    f = os.path.join(results_dir(args), 'timing.json')
    T = json.load(open(f)) if os.path.exists(f) else {}
    ent = dict(wall_s=round(float(wall), 1), n_jobs=args.n_jobs, date=time.strftime('%Y-%m-%d %H:%M'))
    if key in T and T[key].get('wall_s', 0) > ent['wall_s']:        # a re-run that only read checkpoints: keep the computing run's wall time
        ent['wall_s'], ent['date'] = T[key]['wall_s'], T[key]['date']
    if job_seconds is not None:
        ent['core_s_per_session'] = {k: round(float(v), 1) for k, v in job_seconds.items()}
    if extra:
        ent.update(extra)
    T[key] = ent
    json.dump(T, open(f, 'w'), indent=1)
    return ent


def job_seconds(T):
    """{tag/sid: seconds} from the job_seconds column a session job writes."""
    if not len(T) or 'job_seconds' not in T:
        return {}
    s = T.groupby(['tag', 'sid']).job_seconds.first()
    return {f'{t}/{i}': v for (t, i), v in s.items()}


def show(df, cols=None, n=60):
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 70)
    print((df if cols is None else df[cols]).head(n).round(4).to_string(index=False))
