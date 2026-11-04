"""Convert, round-trip check and inspect every paper session.

    python convert_all.py [--workers 3] [--only-failed]

Each session runs in its own process (convert_session.py, then roundtrip_check.py, then nwbinspector
with the DANDI config), so memory is released between sessions. Results go to DANDI/conversion_log.csv,
full output to DANDI/logs/<mouse>_<date>.txt.
"""
import argparse
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import sources

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.dirname(sys.executable)
LOG = os.path.join(sources.DANDI_DIR, 'conversion_log.csv')


def nwb_path(mouse, date):
    return os.path.join(sources.DANDI_DIR, f'sub-{mouse}', f"sub-{mouse}_ses-{date.replace('-', '')}_behavior+ophys.nwb")


def run(mouse, date):
    t0 = time.time()
    os.makedirs(os.path.join(sources.DANDI_DIR, 'logs'), exist_ok=True)
    log_path = os.path.join(sources.DANDI_DIR, 'logs', f'{mouse}_{date}.txt')
    row = dict(mouse=mouse, date=date)
    with open(log_path, 'w') as log:
        steps = [('converted', [sys.executable, 'convert_session.py', mouse, date]),
                 ('round_trip', [sys.executable, 'roundtrip_check.py', mouse, date]),
                 ('inspector', [os.path.join(BIN, 'nwbinspector'), nwb_path(mouse, date), '--config', 'dandi'])]
        for name, cmd in steps:
            p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
            log.write(f'==== {name}: {" ".join(cmd)}\n{p.stdout}\n{p.stderr}\n')
            if name == 'inspector':
                # report summary lines look like '       2 - BEST_PRACTICE_VIOLATION'
                counts = {lvl: int(n) for n, lvl in re.findall(r'^\s+(\d+) - ([A-Z_]+)\s*$', p.stdout, re.M)}
                row['inspector_critical'] = counts.get('CRITICAL', 0) + counts.get('PYNWB_VALIDATION', 0)
                row['inspector_violations'] = counts.get('BEST_PRACTICE_VIOLATION', 0)
                row['inspector_suggestions'] = counts.get('BEST_PRACTICE_SUGGESTION', 0)
                row[name] = row['inspector_critical'] == 0
            else:
                row[name] = p.returncode == 0
            if not row[name] and name != 'inspector':
                break
    row['gb'] = round(os.path.getsize(nwb_path(mouse, date)) / 1e9, 2) if os.path.exists(nwb_path(mouse, date)) else None
    row['minutes'] = round((time.time() - t0) / 60, 1)
    ok = row.get('converted') and row.get('round_trip')
    print(f"{mouse} {date}: {'ok ' if ok else 'FAILED'} {row.get('gb')} GB, {row['minutes']} min "
          f"(round trip {row.get('round_trip')}, inspector critical {row.get('inspector_critical', '-')})", flush=True)
    return row


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--only-failed', action='store_true')
    a = ap.parse_args()
    todo = sources.paper_sessions()
    if a.only_failed and os.path.exists(LOG):
        prev = pd.read_csv(LOG)
        good = set(zip(prev[prev.converted & prev.round_trip].mouse, prev[prev.converted & prev.round_trip].date))
        todo = [s for s in todo if s not in good]
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(lambda s: run(*s), todo))
    df = pd.DataFrame(rows)
    if a.only_failed and os.path.exists(LOG):
        df = pd.concat([prev[~prev.set_index(['mouse', 'date']).index.isin(df.set_index(['mouse', 'date']).index)], df])
    df.to_csv(LOG, index=False)
    n_ok = int((df.converted.fillna(False) & df.round_trip.fillna(False)).sum())
    print(f'\n{n_ok} / {len(df)} sessions converted with a bit-exact round trip; {df.gb.sum():.1f} GB -> {LOG}')
