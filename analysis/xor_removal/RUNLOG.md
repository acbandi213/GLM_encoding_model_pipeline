# Run log — XOR removal

## Environment

M2 Ultra, 24 cores, 128 GB; `runyan_lab_alignment` conda env (Python 3.11.7, numpy 1.26.4, pandas 2.1.4, scipy 1.11.4,
scikit-learn 1.2.2, joblib 1.2.0). joblib / loky, 20 workers, BLAS threads 1. Server mounted at `/Volumes/Akhil Data`.
Session store and label tables read from `~/scratch/reuse_separation/` (built 2026-10-02, not modified).
Checkpoints in `~/scratch/xor_removal/` (26 MB). Paper code hashes (AST-extracted source): `setup_population`
22e11422e9af6c9a, Fig 4 functions 35a46a441e324ce1 — the same as when the store and labels were built.
`Fig4_composition.ipynb` was being edited outside this run (saved 07:55 and 08:11 on 2026-10-05: kernel version in the
metadata and two axis-label lines in plotting cells); the hash of the extracted functions was the same before the gate
and after the last run. This analysis never writes that notebook.

## Seeds

| what | seed |
|---|---|
| label / decode halves | `make_halves`, the paper's 10 interleaved seeds 0–9 |
| neuron and trial draws, main | `default_rng([20261005, species, session index, split seed, direction, trial set])` |
| draws, FEF confound | `default_rng([20261005, 1, session index, split seed, direction, 7])` |
| draws, mouse error trials | `default_rng([20261005, 0, session index, split seed, direction, 9])` |
| paper decoder folds | `cd_decode(seed=42 + draw)` |
| bootstraps | `default_rng(0)`, 10,000 resamples (2,000 in figures) |

## 2026-10-05

| step | wall | notes |
|---|---|---|
| inventory (plan mode, read only) | — | Q1 / Q3 of 2026-10-02 reported first; Akhil chose a fresh single pass, Fig. 4 trials primary, `fig3f` only |
| gate (`run_gate`) | 37 s | notebook rows reproduced exactly (2,901 rows, max \|Δ\| = 0); decoder validation across identical, within 0.0002 / −0.0005 |
| smoke test, 2 sessions per species | 39 s + 33 s | 18–36 core-seconds per session, the same as the 2026-10-02 engine |
| main, all trials (`run_main`) | 121 s | 27.9 core-minutes; 20 neuron sets × 50 draws × 20 split-directions |
| main, mouse correct trials | 51 s | 15.9 core-minutes |
| FEF confound (`run_confounds`) | 6 s read + 81 s | 96 files from the server; 6 trial variants × 12 sets, 10.2 core-minutes |
| mouse error trials | 9 s | 1.7 core-minutes |
| summary, notebook | about 1 min | |

Estimate given after the smoke test: about 3 min for the main run and 10 min in total. Actual: about 6 min of computing.

Sessions entering: subsets mouse 35 / FEF 17 (15 S, 2 Y); removal mouse 37 / FEF 21 (15 S, 6 Y); mouse correct-only
34 / 36; FEF step-direction analyses 15 (Monkey S); mouse error trials 3 (≥ 10 per cell) and 10 (≥ 5).

Three-point across with this run's own 50 draws: mouse 0.549 / 0.807 / 0.908, FEF 0.322 / 0.590 / 0.778. FEF random
is +0.010 above the audited 0.580, the known 5-draw effect.

Agreement with the 2026-10-02 run on the shared sets (same code path, different draws): means within 0.002 for the
TI / TD / random / matched / removal sets (0.005 for the caliper sets). Largest single-session difference 0.019 for
those sets and 0.12 for a caliper set, which exists in few split-directions in some sessions. The plan's session-level
criterion (< 0.01) is met by the means, not by every session.

Fixed during the run: `session_means` dropped the integer columns (group and class sizes) from the session table.

Not done: the −2..−1 s decision window (about 43 GB to read from the server; Akhil chose `fig3f` only).
