"""
_nbbuild.py — helper to author the validation notebooks from plain cell lists.
Run `python notebooks/build_notebooks.py` to (re)generate 01/02 .ipynb files.
"""
import nbformat as nbf


def make_notebook(cells, path):
    nb = nbf.v4.new_notebook()
    nb['cells'] = []
    for kind, src in cells:
        if kind == 'md':
            nb['cells'].append(nbf.v4.new_markdown_cell(src))
        else:
            nb['cells'].append(nbf.v4.new_code_cell(src))
    nb['metadata'] = {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'},
    }
    with open(path, 'w') as f:
        nbf.write(nb, f)
    print(f'wrote {path} ({len(cells)} cells)')
