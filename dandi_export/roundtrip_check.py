"""Does an NWB file reproduce the arrays the paper was built from?

    python roundtrip_check.py IS-2-1L 2025-03-10

Rebuilds from the NWB file alone (paper_windows.load_session) and compares with the stored
ProcessedData files: task_df_pruned.csv, neural_activity_windows_{dff,deconv}.npz, movement_windows.npz,
and normalized_activity (the paper normalisation applied to the stored dF/F windows).
"""
import os
import sys

import numpy as np
import pandas as pd

import paper_windows
import sources

WINDOWS = list(paper_windows.SIZES)


def compare(name, a, b):
    if a.shape != b.shape:
        print(f'  FAIL {name}: shape {a.shape} vs {b.shape}')
        return False
    both_nan = np.isnan(a) & np.isnan(b)
    diff = np.where(both_nan, 0, np.abs(a - b))
    worst = float(np.nanmax(diff)) if diff.size else 0.0
    ok = worst == 0 and not np.any(np.isnan(a) != np.isnan(b))
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: {a.shape}, max |diff| {worst:.3g}")
    return ok


def main(mouse, date):
    p = sources.session_paths(mouse, date)
    nwb_path = os.path.join(sources.DANDI_DIR, f'sub-{mouse}', f"sub-{mouse}_ses-{date.replace('-', '')}_behavior+ophys.nwb")
    s = paper_windows.load_session(nwb_path)
    ok = True

    ref = pd.read_csv(p['task_df'])
    got = s['task_df'][ref.columns]
    print('trial table')
    for c in ref.columns:
        ok &= compare(c, got[c].to_numpy(float), ref[c].to_numpy(float))

    print('dF/F windows')
    W = np.load(p['win_dff'])
    for k in WINDOWS:
        ok &= compare(k, s['dff_windows'][k], W[k])
    print('deconvolved windows')
    W = np.load(p['win_deconv'])
    for k in WINDOWS:
        ok &= compare(k, s['deconv_windows'][k], W[k])
    print('movement windows')
    W = np.load(p['win_movement'])
    for k in WINDOWS:
        ok &= compare(k, s['movement_windows'][k], W[k])

    print('normalized activity (paper input; reference = the original DataLoader on the stored windows)')
    sys.path.insert(0, os.path.join(sources.ROOT, 'analysis', 'notebooks'))
    from data_loading import DataLoader
    W = np.load(p['win_dff'])
    stored = DataLoader.normalize_activity_previous_trial(np.concatenate([W[k] for k in WINDOWS], axis=1))
    ok &= compare('normalized_activity', s['normalized_activity'], stored)
    print('ROUND TRIP', 'PASSED' if ok else 'FAILED')
    return ok


if __name__ == '__main__':
    sys.exit(0 if main(sys.argv[1], sys.argv[2]) else 1)
