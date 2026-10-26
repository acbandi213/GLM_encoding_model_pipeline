# Reviewer checks · Stage 0 — read-only verification (2026-10-22)

Notebook `stage0_verify.ipynb` (executed). Tables in `tables/stage0_*.csv`. The readouts come from the full setting: sandbox `447cc4c5`, labels `21d052f8` (10 interleaved splits × 2 halves plus all trials, 20 % tails). Nothing was recomputed, and nothing outside `analysis/reviewer_checks/` was written.

> **The mouse index window is not the decision window. It runs past turn onset.** `fig3f` averages 105 frames: 60 locked to trial start (0 to +3.8 s after trial start, median −7.1 to −3.3 s before turn onset), 30 just before turn onset (−1.92 to 0 s) and 15 after it (median 0 to +0.96 s). Only 15 of the 105 frames fall in the paper's 2–1 s window. About 33 of them come after the mouse enters the turn (maze y ≥ 500, median 1.15 s before turn onset). The Fig. 4–5 / ED 4–5 readouts use the same `fig3f` matrix. Fig. 2 alone uses −1.92 to −0.96 s. So "the index and the readouts use the same window, 2 to 1 s before turn onset" holds for neither part: the windows match only for Figs 4–5, and that shared window is not the decision window.

## 0a Windows
- **Epoch layout.** The 179-frame array is four pieces concatenated: trial frames 0–59; the 45 frames before ITI start; the **last 74 frames of the trial**, which are not locked to ITI start (`core/prepare_glm_data.py:276-305`). Turn onset in the paper's sense is ITI start, i.e. arrival at the end of the arm (`analysis/adapted_methods/nb_am1.py:93`).
- **`fig3f`.** It is array frames 0:60 + 75:120 (`analysis/sn_ccgp.py:51`). The cached matrix rebuilds exactly from the raw epochs (max diff 0).
- **ITI timing.** ITI length is 75 frames on 47 % of trials. It is shorter on 12 %, and on those trials the "post" piece starts up to 1.54 s *before* turn onset. On 25 % of trials the trial-start piece and the pre-turn piece overlap, so those frames are counted twice.
- **Readout windows.** The sandbox readouts use `fig3f` (`setup_population.py:105`, `sandbox.py:267`). Fig. 2 uses `premove`, concatenated frames 60:75 = −1.92 to −0.96 s (`setup_fig2.py:76, 88`).
- **Macaque.** Everything uses [−50, +50) ms around saccade or pursuit onset (`fef/config.py:188-189`, `setup_population.py:137`, `setup_fig2.py:97`).

## 0b Normalization of the population readouts

| readout | z-score | recentred per task | stats from | inside CV folds |
|---|---|---|---|---|
| Fig. 2 (`setup_fig2.py:253-277`) | per task, trials × time | yes | all trials of the task | no |
| Sandbox Figs 4–5, ED 4, ED 5 choice (`sandbox.py:33, 267, 474`) | per task | yes (via z-score) | all decode-half trials of the task | no |
| XOR / task, ED 5 XOR panels (`sandbox.py:419, 438, 474`) | pooled over tasks | no | all decode-half trials | no |
| ED 2e,f task identity (`setup_fig2.py:268, 277`; `figure_s2` cell 13) | pooled over tasks | no | all trials | no |
| ED 7 frozen SVM (`figure_s7` cell 8) | per recording (both tasks or rules pooled) | per recording only | all trials of the recording | n/a |
| ED 7 switch readouts (`setup_switch.py:40-55`) | `StandardScaler` in pipeline | via training mean | training trials | yes |

Every choice readout in Figs 2 and 4 normalizes the target task with that task's own mean and s.d.

## 0c Index normalization
The index is computed on the stored activity with no z-score or per-task recentring (`sandbox.py:164`; `setup_population.py:149, 162`). For the mouse that stored activity is already baseline-subtracted to the previous trial (`data_loading.py:103-114`); for the macaque it is spike counts.

The readout uses a midpoint threshold and plain accuracy (`sn_ccgp.py:207-225`). `sn_within` uses a within-task `StratifiedKFold(min(5, smaller class), shuffle, seed 42)` (`sn_ccgp.py:193-204`). The stored index matches a fresh computation to 5.6e-17.

## 0d Existing results
1. **Blocked split.** It exists only in the old **quartile-label** notebook (`analysis/notebooks/Fig4_composition.ipynb` cell 12, 2026-09-20; 1 blocked split × 2 directions, `zctx`). The 20 % full setting has no blocked run. **Also: `sandbox.make_halves` accepts `mode` but ignores it** (`sandbox.py:25-31`), so a blocked run through the sandbox today would silently come out interleaved.

   | across-task accuracy, TD / random / TI | interleaved | blocked |
   |---|---|---|
   | Mouse | 0.548 / 0.808 / 0.908 (n = 35) | **0.608 / 0.806 / 0.896** (n = 35, P = 5.82e-11 and 1.16e-10) |
   | Macaque | 0.321 / 0.580 / 0.778 (n = 17) | 0.343 / 0.603 / 0.787 (n = 16, P = 3.05e-5 for both) |

2. **Retained fraction** (session mean of (across − 0.5)/(within − 0.5)). The values-file numbers are from the **fast** run `188d546b`: mouse 0.94 / 0.84 / 0.29 (TI / random / TD), macaque 0.85 / 0.34 / −0.50 (n = 14). At the **full** setting: mouse 0.935 / 0.838 / 0.287 (n = 35), macaque 0.843 / 0.333 / −0.531 (n = 15). Computed from the session means instead, the TD values are mouse 0.184 and macaque −0.568.
3. **Within-monkey % TI vs across-task accuracy** (Fig. 4m design, full, 20 %): S r = 0.547, P = 0.0348 (n = 15); Y r = 0.742, P = 0.0913 (n = 6). I could not find where the quoted quartile values (0.49 / 0.82) came from: the fast quartile cache `0419f5e2` gives 0.546 / 0.801. **% TD runs in opposite directions in the two monkeys:** S r = −0.710 (P = 0.0030), Y r = +0.792 (P = 0.0603).
4. **ED 1a, raw mouse % correct.** Visual 71.61 ± 2.28, audio 67.79 ± 2.18 %, Wilcoxon P = 0.3502 (n = 39). With the 55 % floor applied: 72.21 / 68.77, P = 0.3422. 12 session × task values fall below 55 % (lowest 44.1 %).
5. **Index split-half reliability.** Gate 1 ran it (`analysis/reports/gate1_snccgp/V4_reliability_all39.csv`, 20 repeats) on **all mouse neurons**, not the choice group: Pearson r 0.412, Spearman–Brown 0.576. The paper's label table already holds the index on the two halves of each of the 10 splits. Spearman between halves: mouse 0.589 pooled / 0.543 per-session median (8,187 neurons, 39 sessions); macaque 0.601 / 0.606 (1,123 neurons, 24 sessions). No shuffle null exists yet; it goes in Stage 2.

## 0e Pursuit step feasibility
Monkey S: **all 16 sessions qualify** (≥ 47 trials per hemifield in each step direction; 938 direction units, 7–105 per session). Era 1 (0136a–0141a) is 50 % forward; era 2 is about 25 % forward. Forward-step trials are balanced between hemifields to within 3 trials in every session. Monkey Y: pursuit is all `jump = −1`, i.e. backward-only, confirmed. Saccade trials per hemifield: S 120–241. Table: `tables/stage0_pursuit_step_counts.csv`.

## 0f Step-direction predictor
Yes, there is one: the GLM `jump` group, step direction (±1) × target-onset kernels, pursuit only, in the Target class (`fef/design/predictors.py:516-520`). It is dropped for monkey Y. It is a **main effect of step direction, not a direction × step (target-side) term**, so it cannot test the target-position account directly. Unique ΔFDE in monkey S, mean (median):

| class | n | mean (median) |
|---|---|---|
| TI | 208 | 0.00054 (0.00019) |
| Int | 531 | 0.00067 (0.00028) |
| TD | 199 | 0.00072 (0.00030) |

Fewer than 1 % of units exceed 0.01. Monkey Y: NaN for every unit.

## Decisions for you before Stage 1
- **Window.** Should Stages 1–5 keep `fig3f`, so the numbers stay comparable with the paper's Figs 4–5? Or move both the index and the readouts to the 2–1 s window, which means new labels and a new hash?
- **Blocked split.** Stage 5's blocked split needs `mode` wired into `sandbox.make_halves`, with interleaved as the default.
