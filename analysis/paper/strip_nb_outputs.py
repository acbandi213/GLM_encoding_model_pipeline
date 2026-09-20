"""git clean filter: notebooks are committed without outputs, the executed copy stays on disk.

One-time, per clone:
    git config filter.nbstrip.clean "python3 analysis/paper/strip_nb_outputs.py"
    git config filter.nbstrip.smudge cat
(.gitattributes applies it to analysis/notebooks/Fig*.ipynb)
"""
import json, sys
nb = json.load(sys.stdin)
for c in nb.get('cells', []):
    if c.get('cell_type') == 'code':
        c['outputs'] = []; c['execution_count'] = None
    c.get('metadata', {}).pop('execution', None)
json.dump(nb, sys.stdout, indent=1, ensure_ascii=False); sys.stdout.write('\n')
