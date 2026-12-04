"""Compare two stats tables written by paper_stats.StatsTable (paper_figures/tables/*.csv)."""
import math, re
import pandas as pd

KEYS = ['Panel', 'Dataset', 'Measure', 'Group / comparison']
NOT_COMPARED = ['Notebook location']
_NUM = re.compile(r'[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?')

def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None

def _rel(a, b):
    return 0.0 if a == b else abs(a - b) / max(abs(a), abs(b))

def _close(a, b, rtol, atol):
    """(equal?, relative difference). Whole numbers (counts) must be identical."""
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b), 0.0
    if float(a).is_integer() and float(b).is_integer():
        return a == b, _rel(a, b)
    return math.isclose(a, b, rel_tol=rtol, abs_tol=atol), _rel(a, b)

def _cell(a, b, rtol, atol):
    """Compare two cells: numbers numerically, text exactly except that numbers printed inside it are compared as
    numbers (a rounded decimal may differ by one unit in its last printed digit; whole numbers must be identical)."""
    fa, fb = _num(a), _num(b)
    if fa is not None and fb is not None:
        return _close(fa, fb, rtol, atol)
    if fa is not None or fb is not None:
        return False, math.inf
    na, nb = _NUM.findall(a), _NUM.findall(b)
    if _NUM.sub('#', a) != _NUM.sub('#', b) or len(na) != len(nb):
        return False, math.inf
    worst = 0.0
    for x, y in zip(na, nb):
        if x == y:
            continue
        dec = max(len(s.partition('.')[2]) for s in (x, y))
        if 'e' in (x + y).lower() or '.' not in x or '.' not in y or abs(float(x) - float(y)) > 10 ** -dec * 1.0001:
            return False, _rel(float(x), float(y))
        worst = max(worst, _rel(float(x), float(y)))
    return True, worst

def _load(path):
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    keys = [k for k in KEYS if k in d.columns]
    d['_k'] = list(zip(*[d[k] for k in keys])) if keys else [()] * len(d)
    d['_i'] = d.groupby('_k').cumcount()                 # rows with equal keys are matched in file order
    return d, keys

def compare(ref_csv, new_csv, rtol=1e-6, atol=1e-15):
    """dict(match, rows, missing, extra, diffs, max_rel). Rows are matched on KEYS, in any order."""
    ref, keys = _load(ref_csv)
    new, _ = _load(new_csv)
    ri, ni = ref.set_index(['_k', '_i']), new.set_index(['_k', '_i'])
    missing = [k for k, _ in ri.index.difference(ni.index)]
    extra = [k for k, _ in ni.index.difference(ri.index)]
    cols = [c for c in ref.columns if c not in keys + NOT_COMPARED + ['_k', '_i']]
    diffs, max_rel = [], 0.0
    for c in [c for c in cols if c not in new.columns]:
        diffs.append({'key': (), 'column': c, 'ref': 'column present', 'new': 'column missing', 'rel': math.inf})
    for idx in ri.index.intersection(ni.index):
        for c in cols:
            if c not in new.columns:
                continue
            a, b = ri.at[idx, c], ni.at[idx, c]
            if a == b:
                continue
            a_, b_ = ('nan' if a == '' else a), ('nan' if b == '' else b)
            ok, rel = _cell(a_, b_, rtol, atol)
            if ok:
                max_rel = max(max_rel, rel)
            else:
                diffs.append({'key': idx[0], 'column': c, 'ref': a, 'new': b, 'rel': rel})
    if diffs:
        max_rel = max([max_rel] + [d['rel'] for d in diffs])
    return {'match': not (missing or extra or diffs), 'rows': len(ref), 'missing': missing, 'extra': extra,
            'diffs': diffs, 'max_rel': max_rel}
