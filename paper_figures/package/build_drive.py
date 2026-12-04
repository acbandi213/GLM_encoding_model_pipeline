"""Build the paper_data folder: data, caches, reference outputs and the exported code. Copy only: sources are never modified.

    python -m paper_figures.package.build_drive "/Volumes/<drive>/paper_data" [--only code|data|reference]

Resumable: rerun the same command after an interruption; files already copied are skipped.
"""
import csv, os, re, shutil, subprocess, sys, tempfile, time
from . import copyfiles, export_code, layout

HERE = os.path.dirname(os.path.abspath(__file__))
LISTS = os.path.join(HERE, 'lists')
SHIPPED = ['__init__.py', 'figures.py', 'trace.py', 'compare_tables.py', 'copyfiles.py', 'check_reproduction.py']
FOLDERS = [('code', 'figure notebooks and every module they use (a git repository)'),
           ('mouse', 'mouse data: activity, trial tables, GLM design matrices and stored fits'),
           ('monkey', 'monkey data: epochs, GLM fits, result tables and the session files'),
           ('rnn', 'stored results of the trained networks'),
           ('cache', 'intermediate results the notebooks can rebuild'),
           ('reference', 'the panels, statistics tables and executed notebooks to compare against')]

def _free_bytes(path):
    while not os.path.exists(path):
        path = os.path.dirname(path)
    return shutil.disk_usage(path).free

def _git(repo, *args):
    r = subprocess.run(['git', *args], cwd=repo, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ''

def _du(path):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs if not os.path.islink(os.path.join(d, f)))

def _fill(template, dest, **kw):
    with open(os.path.join(HERE, 'templates', template)) as f:
        text = f.read()
    for k, v in kw.items():
        text = text.replace('{' + k + '}', v)
    with open(dest, 'w') as f:
        f.write(text)

def _memory_note():
    p = os.path.join(LISTS, 'memory_note.txt')
    return open(p).read().strip() if os.path.exists(p) else \
        '**Memory.** Figures 2, 3, S2 and S3 load a 26 GB data file whole; plan for 64 GB of RAM.'

def _rmtree(path):
    """Remove a folder. On exFAT, macOS deletes a file's '._' companion along with the file, so a missing entry is not an error."""
    def onerror(func, p, exc):
        if not issubclass(exc[0], FileNotFoundError):
            raise exc[1]
    shutil.rmtree(path, onerror=onerror)

def build_code(dest, code_files, replacements, repo, env_dir, commit):
    """Export into a temp folder next to dest/code, then swap it in, keeping an existing dest/code/.git."""
    final = os.path.join(dest, 'code')
    tmp = tempfile.mkdtemp(prefix='code.new.', dir=dest)
    try:
        export_code.export(tmp, code_files, replacements, repo=repo)
        pkg = os.path.join(tmp, 'package'); os.makedirs(pkg)
        for f in SHIPPED:
            shutil.copyfile(os.path.join(HERE, f), os.path.join(pkg, f))
        os.makedirs(os.path.join(pkg, 'tracehook'))         # plain copyfile: exFAT rejects the metadata shutil.copytree copies
        shutil.copyfile(os.path.join(HERE, 'tracehook', 'sitecustomize.py'), os.path.join(pkg, 'tracehook', 'sitecustomize.py'))
        for f in ('environment.yml', 'requirements.lock.txt'):
            shutil.copyfile(os.path.join(env_dir, f), os.path.join(tmp, f))
        shutil.copyfile(os.path.join(HERE, 'templates', 'gitignore'), os.path.join(tmp, '.gitignore'))
        _fill('README_code.md', os.path.join(tmp, 'README.md'), commit=commit, memory=_memory_note())
        if os.path.isdir(os.path.join(final, '.git')):
            os.rename(os.path.join(final, '.git'), os.path.join(tmp, '.git'))
        if os.path.isdir(os.path.join(final, '_check')):                 # results of earlier check runs
            os.rename(os.path.join(final, '_check'), os.path.join(tmp, '_check'))
        old = None
        if os.path.exists(final):
            old = tempfile.mkdtemp(prefix='code.old.', dir=dest); os.rmdir(old); os.rename(final, old)
        os.rename(tmp, final)
        if old:
            _rmtree(old)
    except BaseException:
        if os.path.isdir(os.path.join(tmp, '.git')) and not os.path.exists(os.path.join(final, '.git')):
            os.makedirs(final, exist_ok=True); os.rename(os.path.join(tmp, '.git'), os.path.join(final, '.git'))
        shutil.rmtree(tmp, ignore_errors=True)
        raise

def _reference_items(reference_dir, repo):
    items = []
    for sub, dst in (('tables', 'reference/tables'), ('figures', 'reference/figures'), ('executed', 'reference/notebooks')):
        for d, dirs, files in os.walk(os.path.join(reference_dir, sub)):
            dirs[:] = [x for x in dirs if x != '__pycache__']
            for f in files:
                if f != '.DS_Store' and not f.startswith('._'):
                    p = os.path.join(d, f)
                    items.append((p, f'{dst}/{os.path.relpath(p, os.path.join(reference_dir, sub))}'.replace(os.sep, '/'), ''))
    x = os.path.join(repo, 'paper_figures', 'tables', 'Supplementary_Table_1.xlsx')
    if os.path.exists(x):
        items.append((x, 'reference/tables/Supplementary_Table_1.xlsx', ''))
    return items

def _copy_all(dest, items, errors, recheck=False):
    """Copy (src, drive path, figures) items; returns manifest rows. Progress is journaled so an interrupted build resumes
    without re-reading files it already copied and checked. A file is skipped only if an earlier run recorded it with the
    same source, size and modification time; recheck=True skips nothing and compares every checksum again."""
    journal = os.path.join(dest, 'MANIFEST.progress.csv')
    done = {}
    for p in (os.path.join(dest, 'MANIFEST.csv'), journal):
        if os.path.exists(p) and not recheck:
            with open(p, newline='') as f:
                for r in csv.DictReader(f):
                    if (r.get('bytes') or '').isdigit() and re.fullmatch(r'[0-9a-f]{64}', r.get('sha256') or '') and r.get('mtime'):
                        done[r['path']] = r                # anything else is a line cut short by an interrupted run
    new_journal = not os.path.exists(journal) or os.path.getsize(journal) == 0
    if not new_journal:
        with open(journal, 'rb') as f:
            f.seek(-1, os.SEEK_END); cut = f.read(1) != b'\n'
        if cut:
            with open(journal, 'a') as f:
                f.write('\n')
    rows, t0, copied = [], time.time(), 0
    with open(journal, 'a', newline='') as jf:
        w = csv.DictWriter(jf, fieldnames=copyfiles.FIELDS)
        if new_journal:
            w.writeheader()
        for i, (src, rel, figs) in enumerate(items, 1):
            dst = os.path.join(dest, rel)
            try:
                st = os.stat(src); size, mtime, prev = st.st_size, str(st.st_mtime_ns), done.get(rel)
                if (prev and int(prev['bytes']) == size and prev['source'] == src and prev['mtime'] == mtime
                        and os.path.isfile(dst) and os.path.getsize(dst) == size):
                    sha = prev['sha256']                           # copied and checked by an earlier run
                else:
                    size, sha = copyfiles.copy_one(src, dst); copied += size
                    w.writerow({'path': rel, 'bytes': size, 'sha256': sha, 'source': src, 'figures': figs, 'mtime': mtime}); jf.flush()
                rows.append({'path': rel, 'bytes': size, 'sha256': sha, 'source': src, 'figures': figs, 'mtime': mtime})
            except OSError as e:
                errors.append(f'{src} -> {rel}: {e}')
            if i % 100 == 0:
                print(f'  {i} of {len(items)} files, {copied / 1e9:.1f} GB copied, {(time.time() - t0) / 60:.0f} min', flush=True)
    return rows

def build(dest, data, code_files, replacements, reference_dir, repo=layout.REPO, env_dir=LISTS, only=None, recheck=False):
    """data: (source, drive path[, figures]) tuples. Returns 0 if the drive verifies against its manifest."""
    dest = os.path.abspath(dest)
    if os.path.basename(dest) != 'paper_data':
        sys.exit(f'the destination folder must be named paper_data, got: {dest}')
    data = [(d[0], d[1], d[2] if len(d) > 2 else '') for d in data]
    items = (data if only in (None, 'data') else []) + (_reference_items(reference_dir, repo) if only in (None, 'reference') else [])
    need = sum(os.path.getsize(s) for s, rel, _ in items
               if os.path.exists(s) and not (os.path.isfile(os.path.join(dest, rel)) and os.path.getsize(os.path.join(dest, rel)) == os.path.getsize(s)))
    free = _free_bytes(dest)
    print(f'to copy: {need / 1e9:.2f} GB in {len(items)} files; free at destination: {free / 1e9:.2f} GB', flush=True)
    if need > free:
        sys.exit(f'not enough space at {dest}: need {need / 1e9:.1f} GB, {free / 1e9:.1f} GB free')
    os.makedirs(dest, exist_ok=True)
    commit = _git(repo, 'rev-parse', 'HEAD') or 'unknown'
    dirty = [l for l in _git(repo, 'status', '--short', '--', *code_files).splitlines() if l.strip()] if code_files else []
    version = (f"source commit: {commit}\nbranch: {_git(repo, 'rev-parse', '--abbrev-ref', 'HEAD') or 'unknown'}\n"
               f"dirty: {'yes' if dirty else 'no'}\n" + ''.join(f'  {l}\n' for l in dirty) + f"built: {time.strftime('%Y-%m-%d %H:%M')}\n")
    with open(os.path.join(dest, 'VERSION.txt'), 'w') as f:
        f.write(version)
    errors = []
    if only in (None, 'code'):
        build_code(dest, code_files, replacements, repo, env_dir, commit[:12])
    if items:
        rows = _copy_all(dest, items, errors, recheck)
        if only is not None and os.path.exists(os.path.join(dest, 'MANIFEST.csv')):     # keep rows of the parts not rebuilt now
            have = {r['path'] for r in rows}
            rows += [r for r in copyfiles.read_manifest(dest) if r['path'] not in have]
        copyfiles.write_manifest(dest, rows)
        os.remove(os.path.join(dest, 'MANIFEST.progress.csv'))
    err_file = os.path.join(dest, 'BUILD_ERRORS.txt')
    if errors:
        with open(err_file, 'w') as f:
            f.write('\n'.join(errors) + '\n')
    elif os.path.exists(err_file):
        os.remove(err_file)
    sizes = '\n'.join(f'| `{n}/` | {what} | {_du(os.path.join(dest, n)) / 1e9:.1f} GB |' for n, what in FOLDERS if os.path.isdir(os.path.join(dest, n)))
    _fill('README_drive.md', os.path.join(dest, 'README.md'), date=time.strftime('%Y-%m-%d'), commit=commit[:12], sizes=sizes, memory=_memory_note())
    if not os.path.exists(os.path.join(dest, 'MANIFEST.csv')):
        copyfiles.write_manifest(dest, [])
    problems = copyfiles.verify(dest, quick=only == 'code')
    print('\n'.join(problems[:50]))
    print(f'verify: {len(problems)} problems; copy errors: {len(errors)}', flush=True)
    return 1 if problems or errors else 0

def real_inputs():
    """The real file lists: traced data files plus the deep inputs the trace cannot see."""
    from . import extra_inputs
    data = {}
    with open(os.path.join(LISTS, 'data_files.csv'), newline='') as f:
        for r in csv.DictReader(f):
            data[r['drive_path']] = (r['source'], r['drive_path'], r['figures'])
    for src, rel in extra_inputs.extra_files():
        data.setdefault(rel, (src, rel, ''))
    files, reps = export_code.load_lists()
    # what the cached figure runs read goes first, so the figures can be checked while the deeper inputs are still copying
    return sorted(data.values(), key=lambda d: (d[2] == '', d[1])), files, reps

if __name__ == '__main__':
    args = sys.argv[1:]
    only = args[args.index('--only') + 1] if '--only' in args else None
    data, files, reps = real_inputs()
    sys.exit(build(args[0], data, files, reps, os.path.join(HERE, 'baseline'), only=only, recheck='--recheck' in args))
