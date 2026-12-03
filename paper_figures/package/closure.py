"""Turn the trace logs into the list of code files to export and the list of data files to copy.

    python -m paper_figures.package.closure        # writes package/lists/*
"""
import csv, os, re, sys
from . import figures, layout as L, trace

HERE = os.path.dirname(os.path.abspath(__file__))
LISTS = os.path.join(HERE, 'lists')
_PYC = re.compile(r'^(.*)/__pycache__/([^/]+?)\.[^./]+\.pyc$')
_OUTPUTS = ('paper_figures/figures/', 'paper_figures/tables/')
_NOT_CODE = _OUTPUTS + ('paper_figures/package/',)
# code the trace cannot show: the data-build notebook is not run in the working repo (it rewrites the shared data store),
# and a few files are for the reader, not imported
EXTRA_CODE = ['analysis/notebooks/data_loading.py', 'paper_figures/README.md', 'paper_figures/check_figures.py',
              'paper_figures/tables/build_supp_table.py', 'LICENSE', 'CITATION.cff']

def _source_of(rel):
    m = _PYC.match(rel)
    return f'{m.group(1)}/{m.group(2)}.py' if m else rel

def code_files(events):
    """Repo-relative tracked files the notebooks read (a compiled module counts as its source), plus the notebooks."""
    out = {f'paper_figures/{n}.ipynb' for n in figures.NOTEBOOKS}
    out |= {f for f in EXTRA_CODE if f in L.tracked()}
    for e in events:
        rel = L.repo_rel(e['path'])
        if rel is None or e['mode'] != 'r':
            continue
        rel = _source_of(rel)
        if rel in L.tracked() and not rel.startswith(_NOT_CODE):
            out.add(rel)
    return sorted(out)

def data_files(events):
    """(source, drive path) for every data file read. Folders and files that no longer exist are skipped."""
    out = set()
    for e in events:
        if e['mode'] != 'r' or os.path.isdir(e['path']):
            continue
        d = L.drive_path(e['path'])
        if d is not None:
            out.add((e['path'], d))
    return sorted(out)

def unmapped_writes(events):
    """Files written where the exported copy must not write: read-only data, or tracked source files."""
    out = set()
    for e in events:
        if e['mode'] != 'w':
            continue
        d, rel = L.drive_path(e['path']), L.repo_rel(e['path'])
        if d is not None and not d.startswith(('cache/', 'rnn/')):
            out.add(e['path'])
        elif d is None and rel is not None and rel in L.tracked() and not rel.startswith(_OUTPUTS):
            out.add(e['path'])
    return sorted(out)

def all_events(trace_dir=os.path.join(HERE, 'traces')):
    """{notebook: events} for every notebook that has a trace."""
    return {n: ev for n in figures.NOTEBOOKS if (ev := trace.read_events(trace_dir, n))}

def main():
    per_nb = all_events()
    missing = [n for n in figures.NOTEBOOKS if n not in per_nb]
    if missing:
        print('no trace yet for:', ', '.join(missing))
    events = [e for ev in per_nb.values() for e in ev]
    os.makedirs(LISTS, exist_ok=True)
    code, data, writes = code_files(events), data_files(events), unmapped_writes(events)
    readers = {}
    for n, ev in per_nb.items():
        for src, _ in data_files(ev):
            readers.setdefault(src, []).append(n)
    with open(os.path.join(LISTS, 'code_files.txt'), 'w') as f:
        f.write('\n'.join(code) + '\n')
    totals = {}
    with open(os.path.join(LISTS, 'data_files.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['source', 'drive_path', 'bytes', 'figures'])
        for src, d in data:
            n = os.path.getsize(src) if os.path.exists(src) else -1
            w.writerow([src, d, n, ';'.join(readers.get(src, []))])
            totals[d.split('/')[0]] = totals.get(d.split('/')[0], 0) + max(n, 0)
    with open(os.path.join(LISTS, 'unmapped_writes.txt'), 'w') as f:
        f.write('\n'.join(writes) + ('\n' if writes else ''))
    with open(os.path.join(LISTS, 'cache_repo.txt'), 'w') as f:
        f.write(''.join(f'{src}\n' for src, d in data if d.startswith('cache/repo/')))
    print(f'{len(code)} code files, {len(data)} data files, {len(writes)} unmapped writes')
    for k, v in sorted(totals.items()):
        print(f'  {k:10s} {v / 1e9:8.2f} GB')

if __name__ == '__main__':
    main()
