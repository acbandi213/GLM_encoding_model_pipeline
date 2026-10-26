# Reviewer checks · Stage 1 — frozen-preprocessing transfer (2026-10-22)

Notebook `stage1_frozen.ipynb` (executed). Tables `tables/stage1_*.csv` (full precision). Figures `figures/stage1_fig2_zctx_vs_frozen.{png,svg}` and `figures/stage1_three_point_norms.{png,svg}`.

**Mode: full** for every number. That means the paper's v5 data (mouse window −2 to −1 s before turn onset) and the sandbox at 10 splits × 2 directions, 5 draws and 50 random removals. Labels are the paper's (`066f0f72`) for every normalization; readout caches are `ed8664c1` (zctx, the paper), `11c13649` (zsrc) and `73b6c5d7` (raw). Session is the unit throughout; tests are two-sided Wilcoxon signed-rank with exact P.

**Question.** In every choice readout of the paper, the target task is z-scored with its own mean and s.d. Does transfer survive when the whole mapping from activity to prediction is frozen on the source task?

**How.** Two readout normalizations, each added as a new flag to an existing function:
- **`zsrc`:** each neuron's mean and s.d. come from the source task's training trials only. Within task, they are estimated inside each training fold. They are applied unchanged to the target task, with no recentring.
- **`raw`:** window means as stored, no scaling at all. The axis and threshold come from the source task.

The flags are `sandbox.cd_fit(scale='train')` and `setup_fig2.pg_rule(scale='train')`, plus `center='none'`.

**Defaults are unchanged.**
- The fast three-point table recomputed with the edited code is byte-identical to the cached `188d546b` file.
- The Fig. 2 pipeline reproduces the logged Fig. 2 values to the last digit: mouse within 0.9058496987439789 and across 0.8290700577999232; macaque 0.8459152664816602 and 0.6297072900323955.

## 1 · Figure 2 (all choice neurons; the Fig. 2 pipeline itself)

| species | norm | n | within | across | within vs across P | across vs 0.5 P | Δ across vs zctx (P) |
|---|---|---|---|---|---|---|---|
| Mouse | zctx (paper) | 39 | 0.906 | 0.829 | 3.64e-11 | 3.64e-12 | — |
| Mouse | zsrc | 39 | 0.898 | 0.813 | 1.12e-09 | 3.64e-12 | −0.017 (0.0624) |
| Mouse | raw | 39 | 0.892 | 0.792 | 1.63e-09 | 3.64e-12 | −0.037 (0.0057) |
| Macaque | zctx (paper) | 26 | 0.846 | 0.630 | 2.98e-08 | 8.94e-08 | — |
| Macaque | zsrc | 26 | 0.843 | 0.589 | 2.98e-08 | 2.09e-07 | −0.041 (8.16e-05) |
| Macaque | raw | 26 | 0.830 | 0.564 | 2.98e-08 | 4.41e-05 | −0.066 (2.98e-08) |

The sandbox readout of the same choice-neuron population gives the same picture. Across-task accuracy is 0.830 / 0.818 / 0.781 for the mouse (zctx / zsrc / raw) and 0.650 / 0.633 / 0.604 for the macaque (n = 24). In every case across > 0.5 has P ≤ 3.7e-4.

## 2 · Three-point (Fig. 4h, n): across-task accuracy

| species | norm | n | TD-only | random | TI-only | TI vs random P | TD vs random P | retained TD / random / TI |
|---|---|---|---|---|---|---|---|---|
| Mouse | zctx | 35 | 0.499 | 0.738 | 0.847 | 5.82e-11 | 1.16e-10 | 0.09 / 0.72 / 0.90 |
| Mouse | zsrc | 35 | 0.498 | 0.731 | 0.863 | 5.82e-11 | 5.82e-11 | 0.06 / 0.71 / 0.94 |
| Mouse | raw | 35 | 0.496 | 0.693 | 0.825 | 5.82e-11 | 5.82e-11 | 0.06 / 0.68 / 0.92 |
| Macaque | zctx | 15 | 0.318 | 0.597 | 0.803 | 6.10e-05 | 6.10e-05 | −0.53 / 0.33 / 0.84 |
| Macaque | zsrc | 15 | 0.341 | 0.586 | 0.784 | 6.10e-05 | 6.10e-05 | −0.46 / 0.30 / 0.79 |
| Macaque | raw | 15 | 0.382 | 0.575 | 0.744 | 6.10e-05 | 6.10e-05 | −0.35 / 0.28 / 0.70 |

## 3 · Removal (ED 5): Δ across-task accuracy minus its size-matched random removal

| species | norm | −TI (P) | −TD (P) | sessions |
|---|---|---|---|---|
| Mouse | zctx | −0.091 (1.46e-11) | +0.029 (1.46e-11) | 37 |
| Mouse | zsrc | −0.107 (1.46e-11) | +0.039 (1.46e-11) | 37 |
| Mouse | raw | −0.122 (1.46e-11) | +0.035 (1.46e-11) | 37 |
| Macaque | zctx | −0.186 (2.86e-06) | +0.104 (2.86e-06) | 21 |
| Macaque | zsrc | −0.155 (2.86e-06) | +0.086 (4.77e-06) | 21 |
| Macaque | raw | −0.120 (9.54e-06) | +0.053 (1.97e-04) | 21 |

Within-task removal effects keep their sign and significance in all three normalizations. The weakest is macaque −TD within, raw: −0.015, P = 0.0195. The full table is `tables/stage1_removal.csv`.

## 4 · The index on recentred activity

Every neuron is z-scored within each task, then run through the same one-neuron threshold readout with the same 20 % tails. Rows are the paper labels; columns are the recentred labels.

| | TD | Int | TI |
|---|---|---|---|
| **Mouse TD (1,638)** | 1,280 | 353 | 5 |
| Mouse Int | 357 | 4,224 | 330 |
| Mouse TI | 1 | 334 | 1,303 |
| **Macaque TD (225)** | 197 | 28 | 0 |
| Macaque Int | 28 | 610 | 35 |
| Macaque TI | 0 | 35 | 190 |

Once baseline shifts between tasks are removed, 22 % of mouse TD neurons and 12 % of macaque TD neurons move out of the TD tail, almost all into Int. That is 358 mouse TD neurons (5 became TI) and 28 macaque TD neurons (none became TI). The median shift of a TD neuron's index is +0.005 (mouse) and 0.000 (macaque). For most TD neurons the low index is not a baseline offset.

## What it means

**Partial transfer survives frozen preprocessing in both species, and the TI > random > TD ordering survives in every normalization, every session-level test and both transfer measures.** No significance call in Fig. 2, Fig. 4h,n or ED 5 changes. The sizes move as follows:
- **Mouse:** freezing costs little. All-neuron across-task accuracy drops by 0.017 under zsrc (P = 0.062) and 0.037 under raw. TD-only stays at chance and TI-only is unchanged or higher, so the TI − TD gap does not shrink.
- **Macaque:** freezing costs more. All-neuron across-task accuracy drops by 0.041 (zsrc) and 0.066 (raw), but stays above chance (0.589 and 0.564; P = 2.1e-7 and 4.4e-5).
- **Macaque TD reversal:** it shrinks under raw (0.318 → 0.382) but stays well below random and below 0.5. Some of the reversal is target recentring, but most is not.

This matches the expectation from ED 2e,f: the task axis is nearly orthogonal to the choice axes, so per-task recentring cannot be what creates the transfer.

**Stop.** Stage 2 (consistency vs signal strength) is next.
