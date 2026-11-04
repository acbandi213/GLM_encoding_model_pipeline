"""Read-only inventory of the 39 paper sessions: does every input exist, and do the counts agree?

    python inventory.py            -> prints a table, writes /Volumes/Akhil Data/Akhil/DANDI/inventory.csv

Checks per session: Bruker XMLs present and their frame total == suite2p frames == dF/F frames;
cells (celi) == dF/F rows == neurons in the paper's window arrays, and celi == iscell.npy;
trial-table rows == trials in the window arrays.
"""
import os
import zipfile

import numpy as np
import pandas as pd

import bruker
import sources


def npz_shape(path, key):
    with zipfile.ZipFile(path) as z, z.open(key + '.npy') as f:
        return sources.npy_header_shape(f)


def check(mouse, date):
    p = sources.session_paths(mouse, date)
    row = dict(mouse=mouse, date=date)
    for k in ['F', 'Fneu', 'iscell', 'stat', 'ops', 'activity', 'imaging_pkl', 'task_df', 'win_dff',
              'win_deconv', 'win_movement']:
        row[f'has_{k}'] = os.path.exists(p[k])
    xmls = sources.tseries_xmls(mouse, date)
    row['n_acquisitions'] = len(xmls)
    problems = [k[4:] for k, v in row.items() if k.startswith('has_') and not v]
    if not xmls:
        problems.append('bruker_xml')
    if problems:
        row['problems'] = ', '.join(problems)
        return row

    ft = bruker.session_frame_times(xmls)
    row['start_time'] = ft['start'].isoformat()
    row['xml_frames'] = len(ft['times'])
    row['frame_period_s'] = round(float(np.median(np.diff(ft['times']))), 6)
    row['duration_min'] = round(ft['times'][-1] / 60, 1)
    row['s2p_rois'], row['s2p_frames'] = sources.npy_shape(p['F'])
    iscell = np.load(p['iscell'])[:, 0].astype(bool)
    act = sources.read_activity(p['activity'])
    row['n_cells'] = len(act['celi'])
    row['n_iscell'] = int(iscell.sum())
    row['celi_matches_iscell'] = bool(np.array_equal(act['celi'], np.flatnonzero(iscell)))
    row['dff_cells'], row['dff_frames'] = act['dff'].shape
    row['deconv_cells'], row['deconv_frames'] = act['deconv'].shape
    del act
    row['win_trials'], _, row['win_neurons'] = npz_shape(p['win_dff'], 'baseline')
    row['task_df_trials'] = len(pd.read_csv(p['task_df']))
    row['gb_imaging_pkl'] = round(os.path.getsize(p['imaging_pkl']) / 1e9, 2)

    if not (row['xml_frames'] == row['dff_frames'] == row['deconv_frames']):
        problems.append('frame counts differ')
    # suite2p run over several same-day folders: fine if the paper's recording is the first one
    ops = np.load(p['ops'], allow_pickle=True).item()
    row['s2p_folders'] = len(ops['data_path'])
    if row['s2p_frames'] != row['xml_frames'] and not (
            row['s2p_frames'] > row['xml_frames'] and ops['data_path'][0].rstrip('/\\').endswith(date)):
        problems.append('suite2p frames differ')
    if not (row['n_cells'] == row['dff_cells'] == row['deconv_cells'] == row['win_neurons']):
        problems.append('cell counts differ')
    if not row['celi_matches_iscell']:
        problems.append('iscell.npy differs from celi')
    if row['task_df_trials'] != row['win_trials']:
        problems.append('trial counts differ')
    row['problems'] = ', '.join(problems)
    return row


if __name__ == '__main__':
    rows = []
    for mouse, date in sources.paper_sessions():
        r = check(mouse, date)
        print(f"{mouse} {date}: {r.get('n_cells', '?')} cells, {r.get('task_df_trials', '?')} trials, "
              f"{r.get('xml_frames', '?')} frames  {r['problems'] or 'ok'}", flush=True)
        rows.append(r)
    df = pd.DataFrame(rows)
    os.makedirs(sources.DANDI_DIR, exist_ok=True)
    out = os.path.join(sources.DANDI_DIR, 'inventory.csv')
    df.to_csv(out, index=False)
    print(f'\n{(df.problems == "").sum()} / {len(df)} sessions clean -> {out}')
