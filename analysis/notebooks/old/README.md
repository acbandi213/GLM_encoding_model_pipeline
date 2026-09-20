# Archived working notebooks

Everything that lived in `analysis/notebooks/` before 2026-09-20. The paper figures are now reproduced by the
`Fig*.ipynb` notebooks one level up (see `analysis/paper/README.md` and `analysis/paper/PANEL_MANIFEST.csv` for which
cell of which notebook here each panel came from). Nothing was deleted; files were only moved.

Most of these notebooks are local-only (untracked, several GB of 800-dpi outputs). Only the ones that were already in
git are tracked here.

**Running an archived notebook.** They assume they sit in `analysis/notebooks/`. From this folder, two things change:

1. the repo root: `ROOT = os.path.abspath(os.path.join('..', '..'))` must become `os.path.join('..', '..', '..')`;
2. local helper imports (`data_loading`, `data_processing`, `avc_analysis`, `pseudopop_helpers`, `fig6b_helpers`,
   `example_neurons_cicd`, `plot_cell_cicd`) stayed in `analysis/notebooks/`: add
   `sys.path.insert(0, os.path.abspath('..'))` before importing them.

The simplest route is to copy the notebook back up one level, run it there, and move it back.
The `analysis/build_*_notebook.py` generators still write their notebook into `analysis/notebooks/`.

Backups made on 2026-09-20: `Updated_Figure_3_v1_backup` (before the QC'd population), `Updated_Figure_4_v3_backup`
(before the accounting guard / dial move), `*_oldgate_backup` (before the FEF tuning gate was retired).
