# Run log — TI / TD profile

## Environment

Laptop, 8 cores, 16 GB RAM; data on `/Volumes/Akhil Data` (SMB, about 14 MB/s). `runyan_lab_alignment` conda env (the
notebooks' kernel): Python 3.11.7, numpy 1.26.4, pandas 2.1.4, scipy 1.11.4, scikit-learn 1.2.2, joblib 1.2.0,
statsmodels 0.14.0, matplotlib 3.8.0, pyarrow 14.0.2, psutil 5.9.0, nbconvert 7.10.0. Nothing installed.
BLAS threads pinned to 1 (`lib/paths.py`); joblib / loky with 4 workers, used only inside a session (Item 2: over the
20 split × direction units). Sessions always run one at a time. Branch `ti-td-profile`.

All checkpoints are under `~/scratch/ti_td_profile/` (107 MB). Nothing was written to the server or to any existing
file; the one write the paper's setup script attempts (neuron-accounting csv) was redirected to scratch.

## Seeds

| what | seed |
|---|---|
| label / decode halves | `make_halves`, the paper's 10 interleaved seeds 0–9 |
| Item 2 neuron and trial draws | `default_rng([20261003, species, session index, split seed, direction])` |
| gate | as in `analysis/reuse_separation` (`[20261002, ...]`, notebook draws `comp_rng`) |
| bootstraps | `default_rng(0)`; 10,000 resamples for tests, 1,000 for binned means, 2,000 for the two-segment fit |

## 2026-10-03

| step | wall | peak RSS | notes |
|---|---|---|---|
| store (`run_store`) | 10.2 min | 0.93 GB | setup script exec 226 s (reads the GLM pickles and `gate0_epoch_cache.pkl` from the server); FEF 15 s; mouse 371 s (6–17 s per session, one stim-locked array at a time; first session projected 11 min) |
| gate (`run_gate`) | 238 s | 0.60 GB | serial over sessions; first job projected 5.6 min for the 50-draw stage |
| Item 1 (`run_item1`) | 20 s | 0.28 GB | stored ΔFDE only |
| Item 2 (`run_item2`) | 64 s | 0.2 GB parent + 2.1 GB in the 4 workers | timing test on the largest session of each species: 0.3 s per unit → projected < 2 min, so **100 draws kept, no reduction**; first session 7.7 s including worker start, then 1–2 s per session |
| notebooks | about 1 min | — | built by `build_notebooks.py`, executed in place with nbconvert |

No reductions were needed for the laptop.

### Gate

| quantity | audited | notebook code | engine, notebook draws | engine, 50 draws |
|---|---|---|---|---|
| mouse across TD / random / TI | 0.548 / 0.808 / 0.908 | 0.5477 / 0.8081 / 0.9080 | identical | 0.5491 / 0.8076 / 0.9080 |
| mouse n sessions | 35 | 35 | 35 | 35 |
| FEF across TD / random / TI | 0.321 / 0.580 / 0.778 | 0.3213 / 0.5804 / 0.7781 | identical | 0.3224 / **0.5906** / 0.7776 |
| FEF n sessions | 17 | 17 | 17 | 17 |

With the notebook's own neuron draws the code path equals the notebook rows exactly (2,901 rows, max |Δ| = 0). With
50 independent draws FEF random is +0.0106 from the audited value; this is the Monte-Carlo noise of the paper's 5-draw
random population already traced in `analysis/reuse_separation/RUNLOG.md` (expectation 0.590), not a code difference.
All numbers equal the 2026-10-02 run on the M2 Ultra. Batched decoder vs `cd_decode`: across identical, within 0.9111
vs 0.9116 (mouse), 0.8563 vs 0.8561 (FEF). Single-neuron rule vs the population rule with one feature: max |Δ| = 0.

### Analysis choices

1. Item 1: all-trial snCCGP and classes; share = ΔFDE / FDE with each group clipped at 0 before summing (raw values in
   the CSV); within-session Spearman needs ≥ 10 neurons (mouse 39, FEF 21 sessions); TI-vs-TD session means need ≥ 3
   neurons per tail (mouse 37, FEF 19). Added check: the same correlations on the un-normalised ΔFDE and on FDE itself.
2. Item 2: 100 draws per group, size, split and direction; pooled z-score over decode-half trials; balanced task ×
   choice cells redrawn for every neuron draw; at least 8 trials per cell. Sessions: mouse 35; FEF 18 (n = 5: 15 S,
   3 Y) and 12 (n = 10: all S). Caliper-matched pairs (|Δd′| ≤ 0.1, 20 pairings per split) as the secondary control.
3. Drift control for blocked tasks: not run (pending); blocks recorded in `results/block_structure.csv`.

### Things that looked wrong or need care

- One Item 2 run stopped after all sessions were checkpointed because of a column-name collision in the test table
  (fixed; the rerun read the checkpoints, so `summary.json` carries the session timings from the log).
- Mouse pre-stimulus window: upcoming choice is decodable at 0.53–0.55 from 5–10 neurons (FEF: 0.50). The window is raw
  dF/F from trial start, so it holds carry-over from the previous trial.
- FEF task accuracy is high in every group before target onset (0.63–0.77), with one saccade block followed by one
  pursuit block in most sessions: this is the drift confound the pending control addresses.
