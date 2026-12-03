# Updated Figure 2 — README

Notebook: `analysis/notebooks/Updated_Figure_2.ipynb` (previous version kept as
`Updated_Figure_2_v0_backup.ipynb`). Environment: the `runyan_lab_alignment` conda env; the FEF data
drive must be mounted (`fef.config.RESULTS_DIR`). Runs top to bottom in about 8 minutes.

## Primary convention (`CONVENTION` in the setup cell)

| switch | primary | alternatives (supplement) |
|---|---|---|
| `center` | `per_context`: per neuron and per context, z-score over that context's trials × time bins | `pooled` (both contexts pooled; keeps the between-context offset; the old mouse convention) |
| `axis` | `meandiff`: CD = mean(class 1) − mean(class 0), L1-normalised | `dprime`: (m1 − m0)/√(v0 + v1) (the old mouse axis) |
| `recenter` | `True`: window features recentred by their label-free per-neuron mean, per context | `False` |
| `rule` | `corrected`: threshold at the midpoint of the *train*-context class means, sign fixed by the train context, within-context accuracy by 5-fold stratified CV, across = frozen rule on all train trials scored on all test trials | `literal`: the original Figure-2 rule (test-side midpoint, best of both signs, no CV), mouse only |

Both species run through the same functions (`pg_axis`, `pg_rule`, `pg_score`, `pg_within`,
`pg_across`) with the same folds and seeds (mouse 42, FEF 0). The species configs (`PG_SPECIES`)
differ only in data, class names, time axis, windows and the session-level test (paired t-test for the
mouse, Wilcoxon for FEF, as before).

Decision windows are a config parameter: mouse `premove` = frames 60–75 (−2 to −1 s before turn onset,
primary) and `move` = frames 90–105; FEF `move` = ±50 ms around movement onset (primary) and `premove`
= −200 to 0 ms. The time-resolved panel (f) is the primary evidence.

Mouse time axis. The pickle's 179-frame array is four windows cut by the old `TaskDataProcessor`
(15 Hz): frames 0–14 trial start (15 frames), 15–59 sound onset + 3 s, 60–104 the 3 s before turn
onset, 105–178 ITI start (~0.3 s after the turn frame) + 74 frames. The notebook concatenates
`EPOCHS_MOUSE = [(0, 45), (60, 105), (105, 150)]`: trial start to +3 s, the full 3 s before turn onset,
turn onset to +3 s (135 frames). Ticks: "Trial start, +1, +2, //, −2, −1, Turn onset, +1, +2"; the break
line is at concatenated frame 45. The previous version sliced (0–60) + (75–105) + (105–150), which put
the seam under the "−2" tick; the −2 to −1 s decision window (frames 60–75) is the same data in both.
Two alignment details to state in the methods: the first segment is trial-start aligned for 1 s and
sound-onset aligned after that (sound onset is 0.5–1 s in), and the post-turn segment is aligned to ITI
start, a few frames after the turn.

The switch is verified: with `CONVENTION` set to the legacy settings (mouse: pooled + d′ + no
recentring; FEF: per-context + meandiff + recentring; and the literal mouse rule) the new pipeline
reproduces every accuracy of the old code to machine precision (appendix cell, asserted; max |Δ| = 0).

## Example selection rule

Per unit, the across-context accuracy and the generalization index are standardised by their IQR
across units; the example is the unit with the smallest Euclidean distance to the two medians. Chosen:
mouse session 15 (across 0.85, gen index 0.87; medians 0.83 / 0.87), FEF Ya_250429_s385 lFEF (across
0.61, gen index 0.36; medians 0.61 / 0.40). The previous mouse example (session 5) ranks 34/40 by this
distance (across 0.98, gen index 0.99).

## Animal-level statistics

Every per-session table carries `animal`. `stats_summary.csv` gives, for each headline comparison,
the session-level test, per-animal means with n sessions, and a linear mixed model with a random
intercept for animal (`statsmodels` `mixedlm`; paired comparisons add session as a variance component).
The FEF rows are flagged `unreliable: only 2 groups`. Strip plots colour mice by animal and mark
monkeys by shape.

## Headline numbers (primary convention, primary window; mean ± SEM over sessions)

| | Mouse PPC (40 sessions, 7 mice) | Macaque FEF (26 sessions / 48 probes, 2 monkeys) |
|---|---|---|
| within (CV) | 0.90 ± 0.01 | 0.85 ± 0.02 |
| across (frozen) | 0.83 ± 0.01 | 0.63 ± 0.02 |
| gen index, median [IQR] | 0.87 [0.70, 0.93] | 0.35 [0.18, 0.57] |
| cos within (split-half) / across | 0.62 / 0.40 | 0.71 / 0.14 |
| across frozen / threshold refit / full refit | 0.83 / 0.86 / 0.91 | 0.63 / 0.64 / 0.85 |
| neuron weight r across contexts (shuffle) | 0.49 (0.00) | 0.15 (0.00) |

What changed relative to the previous version (full table printed at the end of the notebook):
mouse across 0.81 → 0.83, gen index 0.82 → 0.87, loss recovered by threshold refit 0.40 → 0.26;
FEF numbers unchanged (its old convention was already the primary one). Panel g stays in the main
figure: the recovered fraction still differs between species under the primary convention
(Mann–Whitney p = 0.016).

Within-session drift is deliberately not analysed in this notebook (Akhil, 2026-09-12): the within
ceiling is the random-split CV ceiling throughout.

## File map (`figures/updated_figure_2/`; previous version in `v0/`)

| file | content |
|---|---|
| `fig2_a_schematic.svg` | schematic |
| `fig2_b_{mouse,fef,both}.svg` | example projections, train × test |
| `fig2_c_{mouse,fef,both}.svg` | accuracy bars (train→test) |
| `fig2_d_both.svg` | generalization index, both species |
| `fig2_e_{mouse,fef,both}.svg` | axis alignment |
| `fig2_f_{mouse,fef,both}.svg` | time-resolved within vs across |
| `fig2_g_{mouse,fef}.svg` | transfer-loss decomposition (kept in the main figure) |
| `fig2_h_{mouse,fef}.svg` | neuron weight correlation |
| `figS2_conv_{pooled,dprime,literal}_{c,g}_<species>.svg`, `convention_comparison.csv` | alternative conventions |
| `figS2_win_{move,premove}_{c,e}_<species>.svg`, `figS2_win_d_both.svg` | the other decision window |
| `figS2_outcome_c_mouse.svg`, `figS2_vertical_c_fef.svg`, `figS2_8dir_svm_fef.svg` | other variables |
| `figS2_shuffle_null_*.svg`, `figS2_projection_hist_{pooled,primary}_*.svg` | nulls, projection histograms |
| `figS2_cross_temporal_*.svg` | cross-temporal matrices |
| `figS2_population_size_*.svg`, `figS2_error_trials_mouse.svg`, `figS2_context_axis_*.svg` | controls |
| `fig2_per_session.csv` | one row per session × window × convention, all metrics, animal id |
| `fig2_per_animal.csv` | per-animal means, primary convention |
| `stats_summary.csv` | session test, per-animal means, mixed model for every comparison |
| `fig2_summary_numbers.csv` | the printed summary table |

Exclusions are printed where they happen: outcome decoding undefined within the visual context of mouse session 3 (no error
trials); FEF Ya_250429_s385 lFEF fails the 90° vs 270° gates; 10/48 FEF probes are not above the
shuffle null (listed in S4).
