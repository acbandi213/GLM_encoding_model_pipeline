"""Run the figure notebooks once in the working repo under the file-access trace.

The notebooks overwrite their own panel files and stats tables, so paper_figures/figures and paper_figures/tables are backed
up first and restored afterwards; the regenerated copies are kept in package/baseline/ and become the reference outputs.
Every other write into the repo, the lab server or the iCloud data folder is blocked by the trace hook's write guard, so a
notebook that would rebuild a cache or a data store fails instead of modifying it. 00_data_build rewrites the shared mouse
data store, so it is not run here (name it explicitly to try; the guard will stop it at its first write).

    python paper_figures/package/baseline.py [notebook ...]     # default: every notebook
    python paper_figures/package/baseline.py --report-only      # rebuild REPORT.md from what is already in baseline/
"""
import filecmp, glob, json, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PF = os.path.dirname(HERE)
REPO = os.path.dirname(PF)
sys.path.insert(0, REPO)
from paper_figures.package import figures, layout, trace

BASE = os.path.join(HERE, 'baseline')
BACKUP = os.path.join(BASE, '_backup')
# folders the notebooks rewrite on every run (backup name -> folder): backed up, allowed through the guard, restored
OUTPUTS = {'figures': os.path.join(PF, 'figures'), 'tables': os.path.join(PF, 'tables'),
           'figures_supplement': os.path.join(REPO, 'figures', 'supplement'),
           'sandbox_cache': os.path.join(REPO, 'analysis', 'sandbox', 'cache')}   # rewrites settings.json per run
GUARD = {'PAPER_TRACE_DENY_WRITES': os.pathsep.join([REPO, '/Volumes/Akhil Data', os.path.dirname(layout.ICLOUD_PKL)]),
         'PAPER_TRACE_ALLOW_WRITES': os.pathsep.join([*OUTPUTS.values(), HERE])}

def _rsync(src, dst):
    os.makedirs(dst, exist_ok=True)
    subprocess.run(['rsync', '-a', '--delete', src.rstrip('/') + '/', dst.rstrip('/') + '/'], check=True)

def _status():
    return subprocess.run(['git', 'status', '--short', '--', *OUTPUTS.values()],
                          cwd=REPO, capture_output=True, text=True, check=True).stdout

def _compare(ref, new):
    try:
        from paper_figures.package.compare_tables import compare
    except ImportError:
        same = filecmp.cmp(ref, new, shallow=False)
        return 'identical' if same else 'DIFFERS (bytes)'
    if filecmp.cmp(ref, new, shallow=False):
        return 'identical'
    r = compare(ref, new)
    if r['match']:
        return f"match within tolerance (max rel diff {r['max_rel']:.1e})"
    return f"DIFFERS ({len(r['diffs'])} values, {len(r['missing'])} missing, {len(r['extra'])} extra, max rel diff {r['max_rel']:.1e})"

def report():
    runs_f = os.path.join(BASE, 'runs.json')
    runs = json.load(open(runs_f)) if os.path.exists(runs_f) else {}
    lines = ['# Baseline run', '', '| notebook | return code | minutes | table vs committed | blocked writes |', '|---|---|---|---|---|']
    for nb in figures.NOTEBOOKS:
        r, t = runs.get(nb), figures.table_file(nb)
        if r is None:
            continue
        cmp_ = '-'
        if t:
            ref, new = os.path.join(BASE, 'committed_tables', t), os.path.join(BASE, 'tables', t)
            cmp_ = ('no regenerated table' if not os.path.exists(new) else 'no committed table' if not os.path.exists(ref)
                    else _compare(ref, new))
        blocked = sorted({e['path'] for e in trace.read_events(os.path.join(HERE, 'traces'), nb) if e['mode'] == 'blocked'})
        lines.append(f"| {nb} | {r['rc']} | {r['seconds'] / 60:.1f} | {cmp_} | {'<br>'.join(blocked) or '-'} |")
    with open(os.path.join(BASE, 'REPORT.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))

def main(argv):
    if '--report-only' in argv:
        return report()
    names = [a for a in argv if not a.startswith('-')] or [n for n in figures.NOTEBOOKS if n != '00_data_build']
    unknown = [n for n in names if n not in figures.NOTEBOOKS]
    if unknown:
        sys.exit(f'unknown notebook(s): {unknown}')
    os.makedirs(BASE, exist_ok=True)
    before = _status()
    if not os.path.exists(BACKUP):                       # no backup left over: the outputs on disk are the originals
        tmp = BACKUP + '.tmp'
        for d, src in OUTPUTS.items():
            _rsync(src, os.path.join(tmp, d))
        os.rename(tmp, BACKUP)
    else:                                                # a previous run died before restoring: put the originals back first
        for d, src in OUTPUTS.items():
            _rsync(os.path.join(BACKUP, d), src)
        before = _status()
    runs_f = os.path.join(BASE, 'runs.json')
    runs = json.load(open(runs_f)) if os.path.exists(runs_f) else {}
    failed = None
    try:
        for nb in [n for n in figures.NOTEBOOKS if n in names]:
            print(f'[{time.strftime("%H:%M:%S")}] {nb} ...', flush=True)
            for old in glob.glob(os.path.join(glob.escape(os.path.join(HERE, 'traces')), nb + '.*.jsonl')):
                os.remove(old)                           # a trace describes one run
            t0 = time.time()
            rc = trace.run_notebook(os.path.join(PF, nb + '.ipynb'), os.path.join(BASE, 'executed'), trace_dir=os.path.join(HERE, 'traces'),
                                    env=dict(os.environ, **GUARD))
            runs[nb] = {'rc': rc, 'seconds': time.time() - t0}
            json.dump(runs, open(runs_f, 'w'), indent=1)
            t = figures.table_file(nb)                   # keep this notebook's regenerated outputs (none if it failed)
            if t and os.path.exists(os.path.join(BASE, 'tables', t)):
                os.remove(os.path.join(BASE, 'tables', t))
            if rc == 0 and t and os.path.exists(os.path.join(PF, 'tables', t)):
                os.makedirs(os.path.join(BASE, 'tables'), exist_ok=True)
                shutil.copy2(os.path.join(PF, 'tables', t), os.path.join(BASE, 'tables', t))
            if rc == 0 and os.path.isdir(os.path.join(PF, 'figures', nb)):
                _rsync(os.path.join(PF, 'figures', nb), os.path.join(BASE, 'figures', nb))
            print(f'[{time.strftime("%H:%M:%S")}] {nb} rc={rc} {runs[nb]["seconds"] / 60:.1f} min', flush=True)
            if rc != 0:
                failed = (failed + ', ' if failed else '') + nb     # keep going: one run should show every problem
    finally:
        for d, src in OUTPUTS.items():
            _rsync(os.path.join(BACKUP, d), src)
        after = _status()
        if after != before:
            print('ERROR: paper_figures outputs differ from before the run:\n' + after, flush=True)
            sys.exit(2)
        _rsync(os.path.join(BACKUP, 'tables'), os.path.join(BASE, 'committed_tables'))
        shutil.rmtree(BACKUP)                            # restored and verified: a stale backup must never be restored later
    report()
    if failed:
        sys.exit(f'{failed} failed; see baseline/executed and the log')

if __name__ == '__main__':
    main(sys.argv[1:])
