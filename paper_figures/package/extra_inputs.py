"""Data the cached trace cannot see: the deeper inputs behind the caches, for every session of the paper.

Shipping these lets the collaborator rebuild the data store (00_data_build), define new analysis windows, refit example
neurons and recompute every cache.
"""
import csv, glob, os, pickle, re
from . import layout as L

HERE = os.path.dirname(os.path.abspath(__file__))
LISTS = os.path.join(HERE, 'lists')
SESSION_FILES = ['neural_activity_windows_dff.npz', 'movement_windows.npz', 'task_df_pruned.csv', 'task_df_pruned.pkl',
                 'imaged_trials.pkl', 'stim_locked_trials.csv', 'glm_data_stacked.pkl']
WHOLE_CACHE_FOLDERS = ['_paper_data_store', '_paper_step_cache', '_paper_step_checks_cache',
                       '_ti_td_snccgp_conflict_cache']        # read by 00_data_build and the legacy window
_SESSION = re.compile(r'^mouse/processed/([^/_][^/]*)/(\d{4}-\d{2}-\d{2})/(?:([^/]+)/)?')
_SKIP = lambda f: f == '.DS_Store' or f.startswith('._')

def _walk(root):
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in ('__pycache__', '.ipynb_checkpoints')]
        for f in files:
            if not _SKIP(f):
                yield os.path.join(d, f)

def sessions(uni, pairs, drive_paths):
    """'mouse/date' for every session in the stores or touched by the trace, sorted."""
    out = set(uni)
    for v in pairs.values():
        out |= {f"{v['mouse']}/{v['prim_date']}", f"{v['mouse']}/{v['vac_date']}"}
    for p in drive_paths:
        m = _SESSION.match(p)
        if m:
            out.add(f'{m.group(1)}/{m.group(2)}')
    return sorted(out)

def result_folders(drive_paths):
    """Names of the per-session GLM_*_results folders the trace touched in any session."""
    return {m.group(3) for m in map(_SESSION.match, drive_paths) if m and m.group(3) and re.fullmatch(r'GLM_.*_results', m.group(3))}

def session_files(session_dir, folders):
    """(files to ship, named files that do not exist) for one session folder. Never the whole folder: only the named
    files and the listed GLM result folders."""
    found, missing = [], []
    for f in SESSION_FILES:
        p = os.path.join(session_dir, f)
        (found if os.path.isfile(p) else missing).append(p)
    for folder in sorted(folders):
        found += list(_walk(os.path.join(session_dir, folder)))
    return found, missing

def extra_files():
    """(source, drive path) for everything beyond the traced files. Writes lists/extra_missing.txt."""
    with open(os.path.join(LISTS, 'data_files.csv'), newline='') as f:
        traced = [r['drive_path'] for r in csv.DictReader(f)]
    store = os.path.join(L.SERVER_PROCESSED, '_paper_data_store')
    with open(sorted(glob.glob(os.path.join(store, 'mouse_uni_running_*.pkl')))[0], 'rb') as f:     # the smallest file with the session keys
        uni = pickle.load(f)
    with open(sorted(glob.glob(os.path.join(store, 'mouse_pairs_*.pkl')))[0], 'rb') as f:
        pairs = pickle.load(f)
    folders, out, missing = result_folders(traced), [], []
    for s in sessions(uni, pairs, traced):
        found, miss = session_files(os.path.join(L.SERVER_PROCESSED, s), folders)
        out += found; missing += miss
    roots = [L.SERVER_FEF_RESULTS, os.path.join(L.REPO, 'analysis', 'behavior_supp', 'cache'), os.path.join(L.REPO, 'multitask_ti_td', 'ed_cache')]
    roots += [os.path.join(L.SERVER_PROCESSED, c) for c in WHOLE_CACHE_FOLDERS]
    for root in roots:
        out += list(_walk(root))
    out += sorted(glob.glob(os.path.join(L.SERVER_FEF_SESSIONS, '*.mat')))
    # folders whose files are read by compiled libraries (parquet, HDF5), which the trace cannot see: ship every file
    # that sits next to a traced file in the network-results and cache trees
    dirs = {os.path.dirname(r['source']) for r in csv.DictReader(open(os.path.join(LISTS, 'data_files.csv'), newline=''))
            if r['drive_path'].startswith(('rnn/', 'cache/'))}
    for d in sorted(dirs):
        out += [os.path.join(d, f) for f in sorted(os.listdir(d)) if os.path.isfile(os.path.join(d, f)) and not _SKIP(f)]
    with open(os.path.join(LISTS, 'extra_missing.txt'), 'w') as f:
        f.write(''.join(m + '\n' for m in missing))
    pairs_out = {(p, L.drive_path(p)) for p in out}
    return sorted((p, d) for p, d in pairs_out if d is not None)
