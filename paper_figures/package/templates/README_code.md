# Paper figure code

One notebook per figure in `paper_figures/`, plus every module the notebooks use, exported from the analysis repository at
commit `{commit}`. The data is not in this repository: it is in the `paper_data` folder this code was shipped with.

## Setup (Mac with Apple silicon)

    conda env create -f environment.yml
    conda activate paper-figures

If this folder is `paper_data/code` on the drive, nothing else is needed. Anywhere else, set

    export PAPER_DATA="/path/to/paper_data"

## Reproduce the figures

    python -m package.check_reproduction --verify-drive     # data files present and uncorrupted
    python -m package.check_reproduction                    # rerun every figure and compare the statistics
    python -m package.check_reproduction figure_2           # one figure

Or open a notebook in `paper_figures/` and run it from that folder. Panels are saved to `paper_figures/figures/<figure>/`,
the statistics table to `paper_figures/tables/`.

| notebook | panels | run time with caches |
|---|---|---|
| `00_data_build` | builds the aligned mouse data store (only needed with `--no-cache` or for a new analysis window) | ~5 min |
| `figure_1` | schematics only | - |
| `figure_2` | c-j | ~10 min |
| `figure_3` | c-g | ~15 min |
| `figure_4` | e-p | minutes |
| `figure_5` | b-g | ~15 s |
| `figure_s1` | a-g | ~1 min |
| `figure_s2` | a-h | ~15 min |
| `figure_s3` | a-j | ~15 min |
| `figure_s4` | a-l | minutes |
| `figure_s5` | b, c | minutes (about 30 min without caches) |
| `figure_s6` | b-e | ~2 min |
| `figure_s7`, `figure_s8` | a-h, a-f | ~1 min each |
| `extra_*` | four additional analyses that are not numbered figures | minutes to 1 h |

Run `figure_4` before `figure_s4`, `figure_s5` and `extra_cross_species_index`, and `figure_s7` before `figure_s8`; the
check script already does when it runs every notebook. To recompute a single notebook without the shipped caches, use
`--cache-dir DIR` with the same folder each time, so it finds what the earlier notebooks left there. `paper_figures/README.md` has the full notes on each figure.

{memory}

## Where things are

| folder | what |
|---|---|
| `paper_figures/` | figure notebooks, plot style, page layout, statistics tables |
| `analysis/paper/` | setup scripts the notebooks run (`setup_fig2.py`, `setup_glm.py`, `setup_population.py`, ...) |
| `analysis/sandbox/` | the TI / TD pipeline behind Figures 4, S4 and S5 |
| `core/`, `models/` | the mouse GLM code |
| `NHP_FEF/FEF_v2/fef/` | the monkey pipeline |
| `multitask_ti_td/`, `ti_td_network_model/` | the network analyses (Figures 5, S7, S8) |
| `paper_paths.py` | the one place that says where the data is |
| `package/` | the reproduction check |

## Changing an analysis

Settings live in three places: the settings dictionary in `analysis/sandbox/sandbox.py` (Figures 4, S4, S5), the window
definitions in `paper_figures/windows.py` (`PAPER_WINDOW`), and the configuration block at the top of each
`analysis/paper/setup_*.py`.

**Before you change any setting, point the cache at an empty folder:**

    export PAPER_CACHE="/path/to/an/empty/folder"

Only the Figure 4 / S4 / S5 cache is keyed by its settings. The other caches are plain files that are read if they exist,
so without this a changed analysis would silently return the shipped result. With `PAPER_CACHE` set, everything is
recomputed from the input data into your folder and the shipped caches stay as they are. A new analysis window needs
`00_data_build` to be run first.

**Expected small differences when recomputing.** With the shipped caches every table matches the reference exactly. Without
them (`--no-cache`, about 65 minutes on our machine) two tables differ slightly, because the underlying fits are not
bit-reproducible from run to run: the eight held-out fit values of the example neurons in `figure_3` panels d and f (by up
to 0.3 %), and two split-half correlations in `extra_analysis_windows` panel e (by 0.02 %). The check reports these as
`DIFFERS`; everything else matches.

Two exceptions. The per-session behavior tables, the conflict-block trial pairs and one monkey probe label table (`PREPARED` in
`paper_paths.py`) come from separate preparation steps, so they are copied into your folder unchanged. The network-model figures (`figure_s7`, `figure_s8`) read finished results from
`rnn/ed_cache/` whatever `PAPER_CACHE` is; changing a setting in `multitask_ti_td/ed_compute.py` does not recompute them,
because the trained networks are not on the drive.
