# paper_data

Everything needed to regenerate the figures of the paper: the data, the fitted models, the stored network results and the
code. Built on {date} from commit `{commit}` of the analysis repository.

## What is here

| folder | contents | size |
|---|---|---|
{sizes}

`mouse/`, `monkey/`, `rnn/` and `reference/` are inputs and are never written to. `cache/` holds intermediate results that
the notebooks can rebuild; the notebooks write there. `code/` is a git repository with the figure notebooks and every module
they use. `MANIFEST.csv` lists every data file with its size, its SHA-256 checksum and the figures that read it.

## Setup (Mac with Apple silicon)

    conda env create -f code/environment.yml
    conda activate paper-figures

## Check that the figures reproduce

    cd code
    python -m package.check_reproduction --verify-drive     # every file present and uncorrupted
    python -m package.check_reproduction                    # rerun every figure, compare the statistics

The second command prints one line per figure: `MATCH` when every number in the figure's statistics table equals the
reference in `reference/tables/`, or `DIFFERS` with a file listing the values that changed. The panels are written to
`code/paper_figures/figures/`; the originals are in `reference/figures/` for a side-by-side look.

`python -m package.check_reproduction --no-cache` ignores `cache/` and recomputes everything the notebooks compute from the
input data. It took about 65 minutes on our machine; `code/README.md` lists the two tables that differ slightly in that mode. Two things are always read as shipped, because separate preparation steps made them: the
per-session behavior tables, the conflict-block trial pairs and one monkey probe label table (listed as `PREPARED` in
`code/paper_paths.py`), and the network-model results in `rnn/ed_cache/`.

{memory}

## Running the code from somewhere else

`code/` finds the data by its position on the drive. If you copy or clone `code/` to another place, point it at this folder:

    export PAPER_DATA="/Volumes/<drive>/paper_data"

See `code/README.md` for the figure-by-figure guide and for how to change an analysis.
