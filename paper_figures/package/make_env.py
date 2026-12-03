"""Write the pinned environment for the exported code: lists/requirements.lock.txt and lists/environment.yml.

Pins every installed distribution that provides a module imported by the exported code, at the version installed in the
environment this script runs in (run it in the environment that produced the reference outputs).

    python -m paper_figures.package.make_env
"""
import ast, importlib.metadata as md, json, os, platform, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REQUIRED = ('numpy', 'pandas', 'scipy', 'scikit-learn', 'matplotlib', 'tensorflow', 'torch', 'joblib', 'h5py', 'pyarrow')
ALWAYS = ('jupyter', 'nbconvert', 'nbformat', 'ipykernel', 'notebook', 'pytest',
          'pyarrow', 'fastparquet', 'openpyxl')        # used through pandas (parquet, xlsx), never imported by name

def _imports(source):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name.split('.')[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.add(node.module.split('.')[0])
    return out

def imported_modules(files):
    """Top-level module names imported by the given .py files and notebooks (IPython magics are ignored)."""
    out = set()
    for f in files:
        if f.endswith('.ipynb'):
            with open(f, encoding='utf-8') as fh:
                nb = json.load(fh)
            for c in nb['cells']:
                if c['cell_type'] == 'code':
                    src = c['source'] if isinstance(c['source'], str) else ''.join(c['source'])
                    out |= _imports('\n'.join(l for l in src.splitlines() if not re.match(r'\s*[%!]', l)))
        elif f.endswith('.py'):
            with open(f, encoding='utf-8') as fh:
                out |= _imports(fh.read())
    return out

def pins(modules, always=()):
    """{distribution name: installed version} for the distributions providing these modules."""
    provides = md.packages_distributions()
    out = {}
    for m in modules:
        for dist in provides.get(m, []):
            out[dist] = md.version(dist)
    for dist in always:
        try:
            out[dist] = md.version(dist)
        except md.PackageNotFoundError:
            pass
    return out

def write(out_dir, pinned, required=REQUIRED):
    low = {k.lower().replace('_', '-') for k in pinned}
    missing = [r for r in required if r not in low]
    if missing:
        sys.exit(f'required packages are not imported by the exported code or not installed here: {", ".join(missing)}')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'requirements.lock.txt'), 'w') as f:
        f.write(''.join(f'{k}=={v}\n' for k, v in sorted(pinned.items(), key=lambda kv: kv[0].lower())))
    with open(os.path.join(out_dir, 'environment.yml'), 'w') as f:
        f.write('# Exact environment the reference figures were produced with (macOS, Apple silicon).\n'
                f'name: paper-figures\nchannels:\n  - conda-forge\ndependencies:\n  - python={platform.python_version()}\n  - pip\n'
                '  - pip:\n      - -r requirements.lock.txt\n')

if __name__ == '__main__':
    from . import layout
    with open(os.path.join(HERE, 'lists', 'code_files.txt')) as f:
        files = [os.path.join(layout.REPO, l.strip()) for l in f if l.strip()]
    p = pins(imported_modules(files), always=ALWAYS)
    write(os.path.join(HERE, 'lists'), p)
    print(f'{len(p)} packages pinned for Python {platform.python_version()}')
