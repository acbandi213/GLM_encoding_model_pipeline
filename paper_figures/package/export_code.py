"""Build the slim, relocatable copy of the paper code.

Copies the files in lists/code_files.txt with their relative paths unchanged, adds paper_paths.py, and applies the recorded
path-line replacements in replacements.json. Nothing in the working repo is modified.

    python -m paper_figures.package.export_code <dest>
"""
import json, os, shutil, sys
from . import layout

HERE = os.path.dirname(os.path.abspath(__file__))
FORBIDDEN = ('/Users/akhilbandi', '/Volumes/Akhil Data', 'Mobile Documents')
_TEXT = ('.py', '.ipynb', '.md', '.txt', '.json', '.yml', '.yaml', '.cfg', '.toml', '.sh', '.csv')

def _load_nb(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)

def _src(cell):
    return cell['source'] if isinstance(cell['source'], str) else ''.join(cell['source'])

def _strip_nb(nb):
    for c in nb['cells']:
        c['source'] = _src(c)
        if c['cell_type'] == 'code':
            c['outputs'], c['execution_count'] = [], None
    return nb

def _write_nb(nb, path):
    for c in nb['cells']:
        c['source'] = _src(c).splitlines(keepends=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False); f.write('\n')

def apply_replacements(root, replacements):
    """Apply each {'file', 'old', 'new'}; 'old' must occur exactly once in its file (for a notebook: in its cell sources)."""
    by_file = {}
    for r in replacements:
        by_file.setdefault(r['file'], []).append(r)
    for rel, reps in by_file.items():
        path = os.path.join(root, rel)
        if not os.path.exists(path):
            raise ValueError(f'replacement for a file that is not exported: {rel}')
        if rel.endswith('.ipynb'):
            nb = _strip_nb(_load_nb(path))
            for r in reps:
                hits = [c for c in nb['cells'] for _ in range(c['source'].count(r['old']))]
                if len(hits) != 1:
                    raise ValueError(f"{rel}: expected exactly one match, found {len(hits)}, for: {r['old']!r}")
                hits[0]['source'] = hits[0]['source'].replace(r['old'], r['new'])
            _write_nb(nb, path)
        else:
            with open(path, encoding='utf-8') as f:
                text = f.read()
            for r in reps:
                if text.count(r['old']) != 1:
                    raise ValueError(f"{rel}: expected exactly one match, found {text.count(r['old'])}, for: {r['old']!r}")
                text = text.replace(r['old'], r['new'])
            with open(path, 'w', encoding='utf-8') as f:
                f.write(text)

def leftovers(root):
    """'file:line: text' for every absolute path to the original machine still present in the exported text files."""
    out = []
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in ('.git', '__pycache__', '_check')]
        for name in files:
            if not name.endswith(_TEXT):
                continue
            p = os.path.join(d, name)
            try:
                with open(p, encoding='utf-8') as f:
                    lines = f.read().splitlines()
            except UnicodeDecodeError:
                continue
            out += [f'{os.path.relpath(p, root)}:{i}: {l.strip()[:160]}' for i, l in enumerate(lines, 1) if any(s in l for s in FORBIDDEN)]
    return out

def export(dest, files, replacements, repo=layout.REPO):
    if os.path.exists(dest) and os.listdir(dest):
        raise ValueError(f'destination is not empty: {dest}')
    for rel in files:
        dst = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(repo, rel), dst)
        if rel.endswith('.ipynb'):                       # notebooks ship without outputs
            _write_nb(_strip_nb(_load_nb(dst)), dst)
    shutil.copyfile(os.path.join(HERE, 'paper_paths.py'), os.path.join(dest, 'paper_paths.py'))
    apply_replacements(dest, replacements)
    left = leftovers(dest)
    if left:
        raise ValueError('absolute paths to the original machine remain in the export:\n' + '\n'.join(left))

def load_lists():
    with open(os.path.join(HERE, 'lists', 'code_files.txt')) as f:
        files = [l.strip() for l in f if l.strip()]
    with open(os.path.join(HERE, 'replacements.json')) as f:
        return files, json.load(f)

if __name__ == '__main__':
    files, reps = load_lists()
    export(sys.argv[1], files, reps)
    print(f'exported {len(files)} files to {sys.argv[1]} with {len(reps)} path replacements')
