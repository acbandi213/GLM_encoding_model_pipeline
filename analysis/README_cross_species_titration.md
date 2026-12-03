# Cross-species titration — does ONE function relate ensemble composition to cross-task transfer?

Script: [`cross_species_titration.py`](cross_species_titration.py) · figures and every table below: [`../figures/paper/Fig4/`](../figures/paper/Fig4/) (`titration_*`) · groups: mouse PPC **Choice** class (8,187 neurons, 39 sessions, 7 mice) and macaque FEF **Direction** class (1,123 QC-passed neurons, 26 sessions, 2 monkeys), exactly as in `analysis/paper/setup_population.py`.

## Answer in seven lines

1. **What was done.** 1,000,822 random ensembles of N = 5/10/15/20 neurons were drawn inside each session; each ensemble's **x** is the mean single-neuron snCCGP of its members measured on one half of the trials, and its **y** is how well a population decoder built from it transfers across the two task contexts, measured on the *other* half (within accuracy, across accuracy, and gen_index = (across − .5)/(within − .5)).
2. **The relationship is monotone and has the same shape in both species** — bin-by-bin, the curves of one species track the other's with r = 0.98 / 0.99 (gen_index) and 0.95 / 0.97 (across accuracy).
3. **But it is not ONE function.** At equal ensemble x the FEF ensembles transfer less (gen_index -0.276 [-0.346, -0.206] at x = 0.55) and the FEF curve is steeper (x:species +2.94 [+2.50, +3.38]). A curve fitted on one species predicts the other species' bins with RMSE 0.50 (gen_index) and 0.11–0.12 (across accuracy), against 0.06 and 0.01–0.02 for a curve from the *same* species, in 100% of 300 random session splits. This holds at every N and on the blocked split.
4. **Much of the level offset is what regression to the mean predicts; the slope difference is not (exploratory, added after seeing the primary result).** x is a noisy index (within-session split-half r = 0.57 mouse, 0.61 FEF) and the two species have different mean snCCGP, so equal *measured* x does not mean equal *true* x. Shrinking x toward each session's mean by that reliability leaves no detectable across-accuracy offset (-0.006 [-0.020, +0.008], p = 0.389) and shrinks the gen_index offset to -0.129 [-0.200, -0.058] (≈ 0 at N = 15 and 20), but the FEF is still steeper (x*:species +1.22 [+1.02, +1.42] for across accuracy).
5. **Composition explains about half of the area difference, not all of it.** Full-group gen_index is 0.878 in the mouse and 0.382 in FEF (difference 0.497, 58 sessions). Passing each session's composition through the pooled curve accounts for 55% of it (46–67%, session bootstrap; 43–62%, animal bootstrap); 45% in the size-matched check (random N = 10 ensembles).
6. **One absolute TI cut for both species** (25.6% of mouse but only 10.4% of FEF neurons pass 0.644) brings the %TI sweeps much closer than the per-species quartile rule does (FEF − mouse at 100% TI: -0.021 vs -0.065), but the FEF curve is still lower at 0% TI (-0.114) and steeper (0.0356 vs 0.0219 per +10% TI); only 5 of 21 FEF sessions can fill the 100% level.
7. **Limits that matter:** the two species overlap on x only over ≈ 0.35–0.70 (FEF ensembles never exceed ≈ 0.73, mouse reach 0.90); 58 of 65 sessions can enter (two mouse sessions never satisfy the decoder's 8-trials-per-class rule; five FEF sessions have < 10 neurons); FEF is two monkeys; FEF has ≈ 5× more trials per half than the mouse.

## 1. The question in plain language

For every session, each neuron in the group (choice neurons in the mouse, direction neurons in FEF) was scored **on its own** for how well its left/right code carries across the two task contexts (its *snCCGP*, from half of the trials). If ensemble composition alone determined cross-task transfer, then a 10-neuron ensemble whose members average snCCGP = 0.6 should transfer equally well in a mouse session and in a monkey session. The test: build ensembles that span low to high mean snCCGP, decode them on the held-out half of trials, and ask whether one curve describes both species.

**Reading gen_index.** (across − .5)/(within − .5) is the share of the within-context decoding advantage that survives the switch of context: 1 = complete transfer, 0 = none, < 0 = the code *reverses*. It is a ratio, so it is set to NaN when within-context accuracy is below 0.55 (N = 10: mouse 3.9% / FEF 3.8% of all ensembles) and it is noisy near that boundary; every result is therefore also given for across-context accuracy, which is not a ratio.

## 2. What was run (choices fixed before any titration result was seen)

* **Reused helpers.** `setup_population.py` is exec'd exactly as the notebooks `%run -i` it (loaders, `make_halves`, `zctx`, `snccgp`, `cd_decode`). `comp_labels` and `comp_rng` (Fig4_composition.ipynb cell `a0d9f9f8`) exist only inside the notebook and are copied verbatim; `comp_setup` and `sweep_job` (cells `a0d9f9f8`, `70fbb4e6`) are re-expressed as `session_arrays` / `sweep_task` and shown to reproduce the notebook's cached outputs. Checks that run **every time** the script runs: all 44 cached label sets (species × 11 splits × 2 halves) cover exactly the current neuron groups; the seed-7 `RES['IDX']` equals the seed-7 labels; the full-group decoder reproduces cached `comp_ablation_zctx.csv` rows (max |Δ| 1e-16); a cached ensemble table is re-checked by re-running three (session, split) tasks and comparing bit for bit. In every sweep run the quartile-TI sweep is asserted to reproduce **all 6,711** cached `comp_sweep_zctx.csv` TI rows (max |Δ| 1e-16).
* **Note on `RES[name]['IDX']`.** It holds one split only (seed 7, halves `'0'`/`'1'`/`'all'`). The ten interleaved seeds and the blocked split come from `LABELS[(name, mode, seed)]` (halves `'A'`/`'B'`, the cached `comp_labels_*.csv`); for seed 7 the two are identical.
* **Splits.** 10 interleaved seeds and the blocked split; both directions each (index half A → decode half B, and reverse). x always comes from the index half, y always from the other half — disjoint trials.
* **Ensembles.** For every (session, split, direction, N ∈ {5, 10, 15, 20}): 100 uniform random draws + 100 draws stratified on snCCGP rank (a window of ⌈1.5 N⌉ neurons slid over the index-sorted group in 100 evenly spaced positions from the bottom to the top, N drawn from each window) = 200 ensembles (a session with exactly N neurons contributes its whole group once); 1,000,822 in total. The window width and the 100/100 mix were fixed in advance.
* **Decoder.** `cd_decode` on `zctx`-normalised decode-half data: difference of class means, unit norm, midpoint threshold; axis, threshold and sign frozen in the training context; within = 5-fold CV inside each context, across = train one context → test the other, averaged. A decode half with fewer than 8 trials per class in either context returns `None` (unchanged).
* **Aggregation.** x is binned in 0.05 steps. Everything is averaged **within a session first** (over splits, directions and the ensembles in the bin); a session-bin cell needs ≥ 10 ensembles, a bin needs ≥ 5 sessions. The unit of replication is the session.
* **Mixed model.** `y ~ x·species + mean_sn_within + (1 | session)` (REML, statsmodels) on session-bin cells inside the bins where both species have ≥ 5 sessions; x centred at 0.55, so the species term is the FEF − mouse difference at x = 0.55. 95% intervals are Wald; the primary configuration also gets cluster-bootstrap intervals resampling whole sessions or whole animals, and leave-one-animal-out fits.
* **Curve fits.** Isotonic regression (logistic 4-parameter as a check) on one species' session-bin cells; the other species' bin means (bins with ≥ 5 sessions in both species) are predicted. R² = 1 − SSE/SST over those bins.

## 3. Sessions entering each analysis

| analysis                                                                  | mouse sessions (mice)   | FEF sessions (monkeys)   | why fewer than 39 / 26                                                            |
|---------------------------------------------------------------------------|-------------------------|--------------------------|-----------------------------------------------------------------------------------|
| titration N = 5                                                           | 37 (7)                  | 24 (2)                   | FEF needs ≥ N group neurons                                                       |
| titration N = 10 (primary; mixed model, curve fits, per-animal, controls) | 37 (7)                  | 21 (2)                   | 5 FEF sessions have < 10 neurons (2, 3, 6, 7, 7); monkey Y keeps 6 of 10          |
| titration N = 15                                                          | 37 (7)                  | 20 (2)                   |                                                                                   |
| titration N = 20                                                          | 36 (7)                  | 19 (2)                   | one mouse session has only 15 neurons                                             |
| item 4, full-group decoder (cached all_group)                             | 37 (7)                  | 21 (2)                   | same 58 as the titration; the brief said 65                                       |
| item 5 sweeps, slopes (≥ 3 levels), one cut 0.644                         | 35 (7)                  | 14 (2)                   | a session needs ≥ 4 neurons above the cut for 3 levels; 5 FEF sessions reach 100% |

Why 58 and not 65: 2 mouse sessions (IS-2-1L_2025-04-02, KO-6-00_2026-03-23; 68, 42 trials per decode half) fail `cd_decode`'s 8-trials-per-class-per-context rule in **every** decode half; 4 more mouse sessions fail it in some halves (`KO-5-1L_2026-03-13` 95% of (split, direction, N) combinations usable; `KO-5-1L_2026-03-24` 95% of (split, direction, N) combinations usable; `KO-6-00_2026-03-25` 95% of (split, direction, N) combinations usable; `KO-6-00_2026-03-30` 50% of (split, direction, N) combinations usable); 5 FEF sessions have too few neurons. Median group size is 172 (mouse) vs 42 (FEF) neurons; median trials per decode half 108 vs 540.

## 4. Results

### 4.0 The raw ensembles (before any binning)

![raw gen_index](../figures/paper/Fig4/titration_raw_gen_index.svg)

Each dot is one 10-neuron ensemble (3,000 random dots per species out of 146,000 mouse / 84,000 FEF). Left to right = how well the ensemble's members transfer on the *other* half of the trials; up = how much of its within-context decoding survives the context switch. The FEF cloud is narrow in x (almost none of its ensembles reach 0.7) and rises steeply; the mouse cloud is wide and saturates near 1. Values beyond the y-limits are pinned to the edge.

### 4.1 The two species on one axis (item 2)

![gen_index](../figures/paper/Fig4/titration_gen_index.svg) ![across](../figures/paper/Fig4/titration_across_cd.svg)

Mean ± s.e.m. over sessions per 0.05 bin of ensemble x (N = 10, interleaved split; thin lines = single sessions; grey band = the bins where both species have ≥ 5 sessions). In plain terms: in both species, ensembles made of neurons whose code transfers better do transfer better, but for the same x the FEF ensembles sit lower and rise more steeply. For across accuracy the curves nearly touch above x ≈ 0.6 (bin 0.60–0.65: FEF 0.743 vs mouse 0.754; 0.65–0.70: 0.804 vs 0.803), whereas at low x the FEF goes **below chance** (0.40–0.45: 0.397, the code reverses) and the mouse stays near 0.540. Also written: `titration_within_cd.svg`, and one panel per N (`titration_by_N_*.svg`), the blocked split (`titration_blocked_by_N_*.svg`).

**gen_index** (mean ± s.e.m. over sessions; n = sessions)

| x bin (snCCGP)   | mouse                | FEF                   |
|------------------|----------------------|-----------------------|
| 0.35–0.40        | 0.161 ± 0.055 (n=26) | -0.605 ± 0.042 (n=9)  |
| 0.40–0.45        | 0.289 ± 0.050 (n=33) | -0.404 ± 0.046 (n=17) |
| 0.45–0.50        | 0.462 ± 0.040 (n=37) | -0.094 ± 0.043 (n=21) |
| 0.50–0.55        | 0.706 ± 0.026 (n=37) | 0.351 ± 0.031 (n=21)  |
| 0.55–0.60        | 0.812 ± 0.022 (n=37) | 0.603 ± 0.025 (n=20)  |
| 0.60–0.65        | 0.872 ± 0.020 (n=35) | 0.729 ± 0.030 (n=13)  |
| 0.65–0.70        | 0.900 ± 0.017 (n=35) | 0.847 ± 0.021 (n=8)   |
| 0.70–0.75        | 0.917 ± 0.016 (n=32) | —                     |
| 0.75–0.80        | 0.938 ± 0.020 (n=18) | —                     |
| 0.80–0.85        | 0.971 ± 0.012 (n=10) | —                     |
| 0.85–0.90        | 0.974 ± 0.016 (n=6)  | —                     |

**across accuracy**

| x bin (snCCGP)   | mouse                | FEF                  |
|------------------|----------------------|----------------------|
| 0.35–0.40        | 0.526 ± 0.010 (n=28) | 0.288 ± 0.021 (n=9)  |
| 0.40–0.45        | 0.540 ± 0.007 (n=34) | 0.397 ± 0.014 (n=17) |
| 0.45–0.50        | 0.560 ± 0.005 (n=37) | 0.482 ± 0.009 (n=21) |
| 0.50–0.55        | 0.635 ± 0.005 (n=37) | 0.583 ± 0.008 (n=21) |
| 0.55–0.60        | 0.702 ± 0.008 (n=37) | 0.666 ± 0.010 (n=20) |
| 0.60–0.65        | 0.754 ± 0.009 (n=35) | 0.743 ± 0.010 (n=13) |
| 0.65–0.70        | 0.803 ± 0.008 (n=35) | 0.804 ± 0.006 (n=8)  |
| 0.70–0.75        | 0.857 ± 0.009 (n=32) | —                    |
| 0.75–0.80        | 0.909 ± 0.011 (n=18) | —                    |
| 0.80–0.85        | 0.953 ± 0.008 (n=10) | —                    |
| 0.85–0.90        | 0.972 ± 0.008 (n=6)  | —                    |

### 4.2 Mixed model (item 3a)

Primary configuration: N = 10, interleaved split, bins where both species have ≥ 5 sessions (7 bins, x = 0.35–0.70); 349 session-bin cells, 58 sessions (37 mouse, 21 FEF).

| | gen_index | across accuracy |
|---|---|---|
| species main effect, FEF − mouse at x = 0.55 | **-0.276 [-0.346, -0.206]** (p < 1e-4) | **-0.052 [-0.067, -0.036]** (p < 1e-4) |
| x:species, FEF − mouse slope (per 1.0 snCCGP) | **+2.94 [+2.50, +3.38]** (p < 1e-4) | **+0.86 [+0.75, +0.97]** (p < 1e-4) |
| mouse slope (per 1.0 snCCGP) | 3.36 [3.06, 3.66] | 0.96 [0.89, 1.04] |
| implied FEF − mouse at the lower / upper edge of the overlap (x = 0.375 / 0.675) | -0.79 [-0.89, -0.70] / +0.09 [-0.00, +0.19] | -0.202 [-0.224, -0.180] / +0.056 [+0.033, +0.078] |
| species effect, cluster bootstrap resampling **sessions** (2,000) | [-0.320, -0.210] | [-0.066, -0.039] |
| species effect, cluster bootstrap resampling **animals** (7 mice, 2 monkeys) | [-0.336, -0.154] | [-0.060, -0.035] |
| x:species, animal bootstrap | [+2.49, +5.92] | [+0.53, +1.01] |
| leave-one-animal-out: species effect range · interaction range (9 fits) | -0.303 to -0.220 · +2.71 to +4.90 | -0.055 to -0.046 · +0.53 to +0.96 |
| within-session slope per +0.1 x (session fixed effects), mouse → FEF | 0.267 → 0.588 | 0.107 → 0.187 |

(The species effect is significant in all 9 leave-one-animal-out fits, including when either monkey is dropped.) **Every N and both splits** (species effect at x = 0.55 and interaction, overlap bins, 95% Wald CI):

| split       |   N | sessions mouse / FEF   |   overlap bins | gen_index: FEF−mouse @ x=.55   | gen_index: x:species   | across_cd: FEF−mouse @ x=.55   | across_cd: x:species   |
|-------------|-----|------------------------|----------------|--------------------------------|------------------------|--------------------------------|------------------------|
| interleaved |   5 | 37 / 24                |              9 | -0.25 [-0.33, -0.18]           | +2.00 [+1.65, +2.35]   | -0.043 [-0.057, -0.028]        | +0.58 [+0.51, +0.65]   |
| interleaved |  10 | 37 / 21                |              7 | -0.28 [-0.35, -0.21]           | +2.94 [+2.50, +3.38]   | -0.052 [-0.067, -0.036]        | +0.86 [+0.75, +0.97]   |
| interleaved |  15 | 37 / 20                |              5 | -0.24 [-0.32, -0.16]           | +3.60 [+2.98, +4.23]   | -0.050 [-0.067, -0.032]        | +1.07 [+0.90, +1.24]   |
| interleaved |  20 | 36 / 19                |              5 | -0.21 [-0.29, -0.12]           | +4.24 [+3.50, +4.98]   | -0.047 [-0.068, -0.026]        | +1.35 [+1.13, +1.58]   |
| blocked     |   5 | 37 / 24                |              6 | -0.28 [-0.36, -0.19]           | +3.26 [+2.67, +3.85]   | -0.041 [-0.059, -0.023]        | +0.71 [+0.61, +0.81]   |
| blocked     |  10 | 37 / 21                |              5 | -0.30 [-0.40, -0.20]           | +4.39 [+3.74, +5.04]   | -0.052 [-0.071, -0.032]        | +1.05 [+0.90, +1.20]   |
| blocked     |  15 | 36 / 20                |              5 | -0.29 [-0.40, -0.17]           | +4.93 [+4.20, +5.67]   | -0.058 [-0.083, -0.033]        | +1.31 [+1.12, +1.51]   |
| blocked     |  20 | 36 / 19                |              4 | -0.24 [-0.36, -0.11]           | +6.13 [+4.96, +7.29]   | -0.053 [-0.080, -0.026]        | +1.75 [+1.46, +2.04]   |

The species effect (−0.2 to −0.3 in gen_index, −0.04 to −0.06 in across accuracy) is stable across N and split; the FEF-steeper interaction grows with N. The x-range shrinks with N because FEF groups are small (N = 20 leaves 5 overlap bins).

### 4.3 Fit one species' curve, predict the other's bins (item 3b)

![cross-fit gen_index](../figures/paper/Fig4/titration_crossfit_gen_index.svg) ![cross-fit across](../figures/paper/Fig4/titration_crossfit_across_cd.svg)

Isotonic curve fitted on all session-bin cells of one species (line; dots = its cells); white squares = its prediction for the *other* species' bin means (coloured dots ± s.e.m.). N = 10, interleaved, 7 bins where both species have ≥ 5 sessions.

| outcome   | fit on → predict   |   bins |    R² |   RMSE |   bias (obs − pred) |   r (shape) |   same-species RMSE (half→half, median of 300) |   same-species R² | cross worse in   |
|-----------|--------------------|--------|-------|--------|---------------------|-------------|------------------------------------------------|-------------------|------------------|
| gen_index | mouse → FEF bins   |      7 |  0.13 |  0.497 |              -0.402 |       0.978 |                                          0.064 |             0.985 | 100% of splits   |
| gen_index | FEF → mouse bins   |      7 | -2.26 |  0.496 |               0.392 |       0.993 |                                          0.062 |             0.952 | 100% of splits   |
| across_cd | mouse → FEF bins   |      7 |  0.59 |  0.112 |              -0.065 |       0.947 |                                          0.02  |             0.986 | 100% of splits   |
| across_cd | FEF → mouse bins   |      7 | -0.37 |  0.119 |               0.078 |       0.971 |                                          0.013 |             0.984 | 100% of splits   |

*How to read it.* R² and RMSE are for the target species' bin means. "Same-species" is the fair reference: fit on a random half of the target species' sessions, score the other half's bin means (300 random splits); the other species' curve is scored on the **same** held-out bin means. Cross-species prediction is worse in 100% of splits, by a factor of about 8 (gen_index) and 5–9 (across accuracy). The shape correlation is high (r ≥ 0.92 everywhere) and the error is mostly a constant offset (bias). At the cell level (held-out session), the cross-species curve is worse than the target species' own leave-one-session-out curve for 95% (FEF) and 95% (mouse) of sessions in gen_index. Logistic instead of isotonic gives the same picture (`titration_crossfit.csv`, `kind = logit`: gen_index R² 0.21 / -2.02, across R² 0.61 / -0.23).

**All N and both splits** (mouse→FEF | FEF→mouse | same-species RMSE, FEF / mouse):

| split       |   N | outcome   | mouse→FEF R² / RMSE   | FEF→mouse R² / RMSE   | same-species RMSE (FEF / mouse)   |
|-------------|-----|-----------|-----------------------|-----------------------|-----------------------------------|
| interleaved |   5 | gen_index | 0.39 / 0.441          | -0.83 / 0.448         | 0.077 / 0.092                     |
| interleaved |   5 | across_cd | 0.66 / 0.100          | 0.00 / 0.105          | 0.022 / 0.017                     |
| interleaved |  10 | gen_index | 0.13 / 0.497          | -2.26 / 0.496         | 0.064 / 0.062                     |
| interleaved |  10 | across_cd | 0.59 / 0.112          | -0.37 / 0.119         | 0.020 / 0.013                     |
| interleaved |  15 | gen_index | -0.29 / 0.498         | -3.72 / 0.478         | 0.055 / 0.054                     |
| interleaved |  15 | across_cd | 0.54 / 0.099          | -0.40 / 0.108         | 0.020 / 0.012                     |
| interleaved |  20 | gen_index | -0.33 / 0.543         | -4.04 / 0.485         | 0.067 / 0.063                     |
| interleaved |  20 | across_cd | 0.46 / 0.124          | -0.46 / 0.118         | 0.024 / 0.014                     |
| blocked     |   5 | gen_index | -0.05 / 0.416         | -5.84 / 0.435         | 0.081 / 0.070                     |
| blocked     |   5 | across_cd | 0.54 / 0.088          | -0.68 / 0.092         | 0.022 / 0.015                     |
| blocked     |  10 | gen_index | -0.43 / 0.526         | -10.49 / 0.510        | 0.066 / 0.073                     |
| blocked     |  10 | across_cd | 0.46 / 0.095          | -1.13 / 0.099         | 0.017 / 0.014                     |
| blocked     |  15 | gen_index | -0.61 / 0.558         | -16.08 / 0.569        | 0.079 / 0.084                     |
| blocked     |  15 | across_cd | 0.34 / 0.119          | -1.95 / 0.125         | 0.026 / 0.016                     |
| blocked     |  20 | gen_index | -1.17 / 0.620         | -19.36 / 0.630        | 0.072 / 0.092                     |
| blocked     |  20 | across_cd | -0.07 / 0.148         | -4.08 / 0.153         | 0.023 / 0.016                     |

### 4.4 Per animal (item 3c)

![animals gen_index](../figures/paper/Fig4/titration_animals_gen_index.svg) ![animals across](../figures/paper/Fig4/titration_animals_across_cd.svg)

Animal-level curves (mean over the animal's sessions; bins with ≥ 2 sessions). *offset* = the animal's mean residual against the pooled (both-species) isotonic curve fitted **without** that animal, over the overlap bins; *slope* = within-session slope (session fixed effects, session-clustered s.e.).

gen_index:

| species   | animal   |   sessions | x range   | slope per +0.1 x   |   offset vs pooled curve |
|-----------|----------|------------|-----------|--------------------|--------------------------|
| FEF       | S        |         15 | 0.38–0.71 | 0.563 ± 0.027      |                   -0.358 |
| FEF       | Y        |          6 | 0.44–0.57 | 0.760 ± 0.113      |                   -0.27  |
| mouse     | IS-2-1L  |         13 | 0.33–0.87 | 0.223 ± 0.013      |                    0.049 |
| mouse     | IS-3-1R  |          2 | 0.38–0.72 | n/a (< 3 sessions) |                    0.162 |
| mouse     | JP-2-1L  |          6 | 0.38–0.81 | 0.252 ± 0.033      |                    0.046 |
| mouse     | KA-1-00  |          2 | 0.48–0.71 | n/a (< 3 sessions) |                    0.274 |
| mouse     | KA-2-00  |          3 | 0.43–0.71 | 0.161 ± 0.004      |                    0.198 |
| mouse     | KO-5-1L  |          8 | 0.38–0.86 | 0.113 ± 0.027      |                    0.262 |
| mouse     | KO-6-00  |          3 | 0.39–0.76 | 0.215 ± 0.028      |                    0.148 |

across accuracy:

| species   | animal   |   sessions | x range   | slope per +0.1 x   |   offset vs pooled curve |
|-----------|----------|------------|-----------|--------------------|--------------------------|
| FEF       | S        |         15 | 0.38–0.71 | 0.185 ± 0.009      |                   -0.056 |
| FEF       | Y        |          6 | 0.44–0.57 | 0.142 ± 0.011      |                   -0.04  |
| mouse     | IS-2-1L  |         13 | 0.33–0.87 | 0.108 ± 0.004      |                    0.033 |
| mouse     | IS-3-1R  |          2 | 0.38–0.72 | n/a (< 3 sessions) |                    0.023 |
| mouse     | JP-2-1L  |          6 | 0.38–0.81 | 0.103 ± 0.010      |                    0.002 |
| mouse     | KA-1-00  |          2 | 0.48–0.71 | n/a (< 3 sessions) |                    0.024 |
| mouse     | KA-2-00  |          3 | 0.43–0.71 | 0.085 ± 0.010      |                    0.001 |
| mouse     | KO-5-1L  |          8 | 0.38–0.86 | 0.096 ± 0.007      |                    0.033 |
| mouse     | KO-6-00  |          3 | 0.39–0.76 | 0.106 ± 0.010      |                    0.016 |

Mouse animals' gen_index offsets run +0.046 to +0.274 (mean +0.163, SD across animals 0.092); the two monkeys are at -0.270 and -0.358 — **each monkey lies outside the range of all 7 mice**, so the species offset is not carried by one animal. For across accuracy the two monkeys (-0.040, -0.056) are also below every mouse (+0.001 to +0.033), by a smaller margin. Both monkeys have steeper within-session slopes than every mouse animal that has ≥ 3 sessions. With two monkeys, "species" and "animal" cannot be separated statistically beyond this.

### 4.5 Blocked split and each N (item 3d)

Tables in 4.2 and 4.3 include the blocked split (first vs second half in time inside each context; one split × two directions, so ten times fewer replicates per session) and every N; figures `titration_by_N_*.svg`, `titration_blocked_by_N_*.svg`. Nothing changes qualitatively: species effect -0.298 gen_index / -0.052 across at N = 10, FEF still steeper, cross-species prediction still ≈ 8× worse than same-species.

### 4.6 Does composition explain the area difference? (item 4)

![area difference](../figures/paper/Fig4/titration_area_difference.svg)

Each dot = one session (circle = mouse and monkey S, square = monkey Y). **Left/middle:** the session's full-group gen_index (cached `all_group` decoder) against the prediction from the pooled curve (both species, refit without the session being predicted) applied to (left) the group's mean index-half snCCGP or (middle) the mean over 100 random N = 10 ensembles. **Right:** the size-matched version — observed gen_index of those same random N = 10 ensembles against the same prediction. 58 sessions (the brief's 65 cannot all enter, see §3).

| comparison                                          | r all (n=58)    | r mouse (n=37)   | r FEF (n=21)    |
|-----------------------------------------------------|-----------------|------------------|-----------------|
| full group vs curve at group-mean snCCGP (p1)       | 0.83 (p < 1e-4) | 0.31 (p 0.063)   | 0.84 (p < 1e-4) |
| full group vs mean over random N=10 draws (p2)      | 0.84 (p < 1e-4) | 0.48 (p 0.0024)  | 0.83 (p < 1e-4) |
| matched size: random N=10 ensembles, observed vs p2 | 0.87 (p < 1e-4) | 0.53 (p 0.0007)  | 0.84 (p < 1e-4) |

Pooling both species inflates r (two clouds); the within-species r is the honest number. Within FEF, composition predicts full-group transfer well (r ≈ 0.84); within the mouse it is weaker (r = 0.31–0.48) probably because mouse full-group gen_index is compressed near ceiling (0.878), leaving little variance to explain.

How much of the mouse − FEF difference does the prediction account for?

| comparison       |   mouse − FEF observed |   mouse − FEF predicted | share accounted for   | CI (resample sessions)   | CI (resample animals)   | regression-based share*   |
|------------------|------------------------|-------------------------|-----------------------|--------------------------|-------------------------|---------------------------|
| full group, p1   |                  0.497 |                   0.274 | 55%                   | 46–67%                   | 43–62%                  | 60% (40–90%)              |
| full group, p2   |                  0.497 |                   0.237 | 48%                   | 40–58%                   | 36–53%                  | 63% (41–91%)              |
| matched N=10, p2 |                  0.529 |                   0.237 | 45%                   | 38–52%                   | 33–54%                  | 50% (33–69%)              |

\* regression-based share: 1 − (species coefficient after adding the prediction as a covariate) / (species coefficient without it), which does not require the prediction to be on the same scale as the full-group values.

Caveats: (i) full-group decoders use 172 vs 42 neurons (median), the curve is calibrated at N = 10 — hence the matched-size row, which gives the same answer (45%); (ii) the pooled curve is a compromise between two curves that differ (§4.2), so by construction it cannot explain the whole difference; (iii) a logistic instead of an isotonic pooled curve gives 44% (p1) / 41% (p2).

### 4.7 The %TI sweep with ONE absolute TI cut (item 5)

![sweep across](../figures/paper/Fig4/titration_abs_sweep_across_cd.svg)

Same job as Fig 4c,d (N = 10; k neurons from the TI pool + N − k from the rest of the group; k = 0…10 in steps of 2; 5 random draws per level; mean ± s.e.m. over sessions, levels with ≥ 5 sessions) with three definitions of "TI": the per-species quartile (left = the existing figure, reproduced exactly), the mouse quartile cut 0.644 applied to both species (middle), and the pooled 75th percentile of all index-half values of both species = 0.639 (right; neuron-weighted, so it is dominated by the mouse — a species-balanced value would be 0.609). Within-accuracy version: `titration_abs_sweep_within_cd.svg`.

| TI definition                    | sessions mouse / FEF   |   FEF sessions reaching 100% TI | slope mouse (per +10% TI)   | slope FEF       | FEF − mouse (Mann–Whitney p)   |
|----------------------------------|------------------------|---------------------------------|-----------------------------|-----------------|--------------------------------|
| per-species quartile (Fig 4c,d)  | 35 / 20                |                              13 | 0.0218 ± 0.0008             | 0.0309 ± 0.0028 | +0.0091 (p 0.0009)             |
| one cut, TI ≥ 0.644              | 35 / 14                |                               5 | 0.0219 ± 0.0008             | 0.0356 ± 0.0022 | +0.0137 (p < 1e-4)             |
| one cut, pooled 75th pct = 0.639 | 36 / 15                |                               6 | 0.0222 ± 0.0009             | 0.0378 ± 0.0034 | +0.0156 (p < 1e-4)             |

Across accuracy by % TI (n = sessions that can fill the level):

|   % TI | quartile: mouse   | quartile: FEF   | one cut 0.644: mouse   | one cut 0.644: FEF   |
|--------|-------------------|-----------------|------------------------|----------------------|
|      0 | 0.625 (n=37)      | 0.462 (n=21)    | 0.622 (n=37)           | 0.508 (n=21)         |
|     20 | 0.712 (n=37)      | 0.559 (n=21)    | 0.711 (n=37)           | 0.633 (n=20)         |
|     40 | 0.774 (n=35)      | 0.633 (n=20)    | 0.771 (n=35)           | 0.728 (n=14)         |
|     60 | 0.815 (n=35)      | 0.688 (n=18)    | 0.812 (n=35)           | 0.780 (n=12)         |
|     80 | 0.836 (n=35)      | 0.749 (n=15)    | 0.835 (n=35)           | 0.805 (n=8)          |
|    100 | 0.854 (n=35)      | 0.789 (n=13)    | 0.854 (n=35)           | 0.833 (n=5)          |

What it shows: (i) the existing per-species quartile rule puts the TI threshold at 0.644 in the mouse but 0.570–0.575 in FEF, so its "TI" means different things in the two species; with one cut the FEF curve rises to meet the mouse curve at high %TI. (ii) The curves still do not coincide: the FEF is lower at 0% TI and has the larger slope (both Mann–Whitney p < 1e-4). (iii) **Selection caveat:** the high-%TI end of the FEF curve comes from a shrinking set of sessions (21 → 5 of 21) that are, by construction, the ones rich in neurons above the cut, so the apparent convergence at 100% is weaker evidence than it looks. (iv) Blocked split gives the same slopes (0.0401 FEF vs 0.0191 mouse).

## 5. Artifacts and controls

| # | what looks like an artifact | what was found |
|---|---|---|
| 1 | **x range does not overlap** | Ensembles reach x = 0.26–0.90 in the mouse but 0.32–0.73 in FEF (N = 10; 1st–99th percentile of window ensembles 0.38–0.80 vs 0.39–0.66); the 95th percentile of single-neuron snCCGP is 0.69 in FEF vs 0.77 in the mouse (medians 0.515 vs 0.570). All species comparisons are restricted to the overlap (0.35–0.70, shrinking to 0.40–0.65 at N = 20). Nothing can be said about x > 0.70 for FEF. |
| 2 | **Trial counts differ ≈ 5×** (540 vs 108 trials per decode half) | *Control (added before the full run):* FEF halves subsampled, stratified by context × choice, to the mouse median (107 trials/half; x recomputed on the subsample). Species effect at x = 0.55: gen_index -0.333 [-0.411, -0.256] (was -0.276), across -0.071 [-0.087, -0.056] (was -0.052); interaction +1.04 (was +2.94) and +0.20 (was +0.86). **The FEF's steeper *measured* slope shrinks by about two thirds when FEF has mouse-like trial counts (a noisier x is more attenuated — row 3), while the level offset does not shrink.** Figure: `titration_control_trial_matched_*.svg`. |
| 3 | **x is a noisy index and the species have different mean snCCGP** (regression to the mean) | Within-session split-half r of snCCGP: mouse 0.574, FEF 0.606 (pooled 0.632 / 0.669); session mean snCCGP 0.565 (mouse) vs 0.517 (FEF). *Exploratory, added after seeing the primary result:* x replaced by x* = μ_session + λ (x − μ_session), λ = the species' reliability (linear shrinkage; assumes noise independent of the true value and selection on the measured value only), everything re-run. N = 10: species effect gen_index -0.129 [-0.200, -0.058] (p 0.0004), across -0.006 [-0.020, +0.008] (p 0.389); N = 15 / 20: -0.007 / +0.014 (gen_index), +0.017 / +0.023 (across), none significant. The interaction is *not* removed: +4.19 [+3.38, +5.00] (gen_index), +1.22 [+1.02, +1.42] (across). With trial-matched FEF (λ_FEF = 0.38 instead of 0.61) the species effect is -0.056 (gen_index, p 0.244) and -0.002 (across, p 0.831) and the across-accuracy interaction stays +1.08 (gen_index +5.51). Consistency check: the FEF across-accuracy slope per unit *true* x is ≈ 3.0 with full trials and ≈ 3.1 trial-matched, i.e. the calibration is self-consistent and the underlying FEF slope does not depend on trial count; the mouse value is 1.7. After the correction the isotonic cross-fit improves but stays worse than same-species (N = 10, across: mouse→FEF R² 0.70, RMSE 0.097 vs 0.020 same-species; gen_index R² 0.59, RMSE 0.344 vs 0.058). Assumptions (not tested): additive noise independent of the true value, one λ per species, linearity. Figures `titration_rtm_*.svg`; tables `titration_rtm_*.csv`. |
| 4 | **Ensemble heterogeneity** (does the mean hide something?) | *Exploratory:* adding the SD of member snCCGP and the fraction of members below 0.5 to the mixed model does not reduce the species effect (gen_index -0.321 [-0.392, -0.250] vs -0.276 without; across -0.059 [-0.075, -0.043] vs -0.052); more spread helps (SD: +1.68 [+0.75, +2.60]) and reversed members hurt (-0.31 [-0.45, -0.17]) in gen_index, but neither explains the offset. |
| 5 | **gen_index is a ratio** | NaN share (all ensembles, interleaved): N = 10 3.9% mouse / 3.8% FEF; N = 5 10.4% / 9.3%; N = 20 0.8% / 0.4% (random draws only: 1.5% / 1.2% at N = 10). Heavy tails near within = 0.55. The conclusions are the same in across accuracy, which is not a ratio. |
| 6 | **Sessions dropped** | 2 mouse (too few trials) + 5 FEF (too few neurons); monkey Y keeps 6 of 10. |
| 7 | **Only two monkeys** | Species and animal-level variance are confounded; animal-cluster bootstrap and leave-one-animal-out are reported (species effect never crosses 0). Nothing here can separate "FEF" from "these two monkeys". |
| 8 | **Non-independence** | Ensembles inside a session share trials; 13 of the 37 usable mouse sessions come from one mouse. Cells are averaged within session first, the mixed model has a session random intercept, and animal-level resampling is reported; p-values from Wald tests are therefore best read as descriptive. |
| 9 | **Linear model on sigmoidal curves** | The mixed model's slope/interaction are averages over the overlap window; the isotonic cross-fit (§4.3) is the assumption-light check and agrees. |
| 10 | **Not an analysis artifact but limits the reading** | The species differ in signal (calcium ΔF/F vs spike counts), in what "context" means (visual/auditory vs saccade/pursuit) and in the decoded variable (choice vs hemifield). "One function" is tested in the strongest form; a failure does not say which of these differences is responsible. |

## 6. What supports and what fails the one-function claim

| | verdict | evidence |
|---|---|---|
| Monotone relation between ensemble mean snCCGP and transfer in both species | **supports** | bin-level shape r = 0.98–0.99 (gen_index), 0.95–0.97 (across); slopes positive in both species and in every animal with ≥ 3 sessions |
| Same level at equal measured x | **fails** | species effect -0.276 [-0.346, -0.206] (gen_index), -0.052 [-0.067, -0.036] (across); survives sessions-, animals- and leave-one-animal-out resampling; both monkeys below all mice |
| …at equal *expected true* x (exploratory) | **largely supports** for across accuracy (-0.006 [-0.020, +0.008]), **partly fails** for gen_index at N = 10 (-0.129 [-0.200, -0.058]; ≈ 0 at N = 15, 20) | depends on the shrinkage model; §5 row 3 |
| Same slope | **fails** | x:species +2.94 [+2.50, +3.38] / +0.86 [+0.75, +0.97]; persists after calibration and reduces (not vanishes) with trial-matching |
| One curve predicts both species | **fails** | cross-species RMSE 0.50 / 0.11–0.12 vs same-species 0.06 / 0.01–0.02 |
| Composition explains the mouse − FEF area difference | **partly** | 45–55% of a 0.50 gap |
| Curves coincide where both species have data | **only at the top of the overlap, in across accuracy** | bins 0.60–0.70: FEF − mouse -0.010, +0.001 |
| One absolute TI cut removes the species difference in the %TI sweep | **fails, but the gap shrinks** | FEF − mouse at 0 / 100% TI -0.114 / -0.021 vs -0.162 / -0.065 with per-species quartiles |

**Post hoc, disclosed:** the regression-to-the-mean calibration (§5 row 3) and the within-species *split-half* reference for R²/RMSE (it replaced a bin-level leave-one-session-out reference that was nearly in-sample) were added after the primary results were seen. The trial-matched control and the member-heterogeneity model were coded before the full run but after a small dry run had shown a species offset. No choice in §2 was changed after seeing results.

## 7. Reproducing

```bash
python analysis/cross_species_titration.py --stage all --jobs 16     # ~1 min ensembles, ~4 min statistics, ~1 min sweeps
python analysis/cross_species_titration.py --quick --stage all        # 2-seed smoke test into analysis/_titration_quick (never touches the real outputs)
```
Caches (under the existing `CACHE`, keyed by parameters and a hash of the neuron groups, so a changed group never silently reuses old rows): `titration_ens_*.parquet` + `titration_meta_*.csv` (the 1,000,822-row ensemble table), `titration_ctl_*.parquet` (trial-matched control), `titration_sweep_*.parquet`. Ensemble table columns: species, animal, sid, mode, seed, dir, N, kind (uniform/window), x, sw (mean sn_within), within_cd, across_cd, cos_cd, x_sd, x_rev, gen_index. `setup_population.py` and `Fig4_composition.ipynb` were read, not modified.

Result files: `titration_species_curves.csv`, `titration_cells.csv` (session-bin cells), `titration_lmm.csv`, `titration_bootstrap.csv`, `titration_loao.csv`, `titration_within_session_slopes.csv`, `titration_slope_diff.csv`, `titration_crossfit.csv`, `titration_crossfit_bins.csv`, `titration_animals.csv`, `titration_area_difference_{sessions,stats}.csv`, `titration_abs_sweep_*.csv`, `titration_control_trial_matched_*.csv`, `titration_rtm_*.csv`, `titration_lmm_exploratory.csv`, `titration_session_counts.csv`, `titration_session_table.csv`, `titration_ensemble_design.csv`, `titration_index_reliability.csv`.
