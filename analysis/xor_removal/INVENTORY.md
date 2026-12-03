# Inventory — XOR removal

Written 2026-10-05 on the M2 Ultra before any run. Paths are relative to `GLM_encoding_model/`.

## 1. What already existed

`analysis/reuse_separation/` (2026-10-02, branch `reuse-separation`, commit 54b38ca) holds Q1 and Q3 for all sessions:
XOR by subset, removal of TI / TD against random removal, CCGP against shattering dimensionality. Reported to Akhil
before anything was rerun:

| | mouse | FEF |
|---|---|---|
| Δ XOR, −TD / −TI vs random removal | −0.014 / +0.001 | −0.043 / +0.006 |
| Δ CCGP(choice), −TI / −TD | −0.096 / +0.024 | −0.204 / +0.112 |
| XOR, TD vs tuning-matched | 0.617 vs 0.571 | 0.779 vs 0.687 |
| XOR, TI / random | 0.591 / 0.597 | 0.701 / 0.707 |

Not in that run: tuning-matched removal, the two confound checks, a notebook, README or summary.json.
Decisions (Akhil, 2026-10-05): one fresh pass for everything; Fig. 4 trials primary; `fig3f` window only.

## 2. What is reused (by import, nothing copied)

| | from |
|---|---|
| session store (decode-window matrices, trials, group, blocks) and label tables | `~/scratch/reuse_separation/`, loaders `analysis/reuse_separation/lib/data.py`, `labels.py` |
| label / decode halves, per-task z-score, `cd_decode` (the Fig. 4 decoder) | `analysis/paper/setup_population.py` through `analysis/nulls_labelfree/reuse.py` (AST extraction) |
| snCCGP, TI / TD quartile rule, three-point rule | `Fig4_composition.ipynb` (`comp_labels`, `three_point_job`) through the same module |
| size-matched and tuning-matched draws, caliper pairs | `analysis/reuse_separation/lib/geometry.py:_draw_sets`, `analysis/nulls_labelfree/a0_tuning.py:nn_pairs` |
| four-condition decoder (Choice / Task / XOR), balanced draws | `analysis/reuse_separation/lib/decoders.py` |
| Wilcoxon, hierarchical bootstrap | `analysis/reuse_separation/lib/stats.py` |

New here: tuning-matched and caliper removal sets (`lib/engine.py`), the correct-only trial set, the FEF step-direction
and window variants (`lib/confound_fef.py`), the error-trial test of the XOR decoder (`lib/confound_mouse.py`).

## 3. FEF: step side and windows

- `trial_jump` in `model_results_v2/epochs/*.npz`: −1 = target steps opposite to its motion, +1 = forward; never
  missing on pursuit trials. Monkey S: 50% forward in 0136a–0141a, 25% from 0142a on. Monkey Y: backward only.
- φ between the XOR label and target side over the pipeline trials: 1.0 in all 10 Monkey Y sessions, 0.20–0.77 in
  Monkey S (0.0 or 0.5 within the pursuit trials). Per session: `results/fef_phi.csv`.
- Pursuit latency (target onset to movement onset): median 91–103 ms in Monkey S, 125–144 ms in Monkey Y; 5th
  percentile 49–75 ms. Saccade: about 1,020–1,130 ms (delay task). The decode window therefore covers about 45–145 ms
  after target onset in pursuit; 94–100% of pursuit trials have a latency of at least 50 ms.
- Movement-locked 25-ms bins exist for every probe (`model_results_v2/epochs_binned/`); the four bins spanning
  −50..+50 ms equal the stored decode-window counts for every trial and neuron (asserted). Target-locked bins exist
  locally for four probes only and were not needed.

## 4. Mouse: error trials

Outcome = (turn == cue side) on every pipeline trial, so on correct trials the turn × task XOR is the cue split
{visual-left, audio-right} vs {visual-right, audio-left}. Error trials per task × turn cell (all trials):
3 sessions have ≥ 10 in every cell (IS-2-1L_2025-11-20, KA-1-00_2025-12-16, KO-5-1L_2026-04-27), 6 have ≥ 8,
11 have ≥ 5. In a decode half, one session has ≥ 10. Error trials are therefore pooled over splits, as in
`analysis/error_trials/`. Per session: `results/mouse_error_cells.csv`.

## 5. Where the data differ from the prompt

See `README.md`.
