# Reviewer checks · Stage 5 — robustness additions (2026-10-23 / 2026-10-26)

Stage 5 is split in two notebooks:
- `stage5a_robustness_cached.ipynb` (executed) holds items 1, 2, 5 and 6. They are computed from the v5 full-setting sandbox tables (`ed8664c1`: Figure 4 three-point, composition, removal) and the behaviour cache.
- `stage5b_robustness_rerun.ipynb` (executed 2026-10-26, after the data drive was remounted) holds items 3 and 4 plus the default-path checks for the new flags, re-run on the session data.

Tables are in `tables/stage5_*.csv` and figures in `figures/stage5_*.{png,svg}`. Tests are two-sided Wilcoxon signed-rank with exact P; session is the unit.

New sandbox flags (both off by default, both left out of the cache hash at their defaults):
- **`halves='blocked'`.** Within each task, the first half of the trials in time is one half and the second half the other. This also fixes the Stage 0 trap where `make_halves` silently ignored `mode`.
- **`metric='balanced'`.** Accuracy is the mean of the two choices' recalls.

`setup_fig2.py` gets `conv['metric']`. Every existing cache hash is unchanged: `447cc4c5`, `188d546b`, `ed8664c1`, `11c13649`, `e97d8f16` were checked. The byte-identity rerun (first cells of 5b) passed; see below.

## 1 · Three-point per animal (Figure 4h, n; across-task accuracy, mean over sessions)

| animal | sessions | TD-only | random | TI-only | TI > random | TD < random | P (TI vs random / TD vs random) |
|---|---|---|---|---|---|---|---|
| Mouse IS-2-1L | 13 | 0.452 | 0.762 | 0.881 | 13/13 | 13/13 | 2.4e-04 / 2.4e-04 |
| Mouse IS-3-1R | 2 | 0.507 | 0.783 | 0.862 | 2/2 | 2/2 | — |
| Mouse JP-2-1L | 6 | 0.498 | 0.684 | 0.811 | 6/6 | 6/6 | 0.031 / 0.031 |
| Mouse KA-1-00 | 1 | 0.489 | 0.610 | 0.722 | 1/1 | 1/1 | — |
| Mouse KA-2-00 | 3 | 0.447 | 0.565 | 0.723 | 3/3 | 2/3 | — |
| Mouse KO-5-1L | 8 | 0.588 | 0.797 | 0.875 | 8/8 | 8/8 | 0.0078 / 0.0078 |
| Mouse KO-6-00 | 2 | 0.530 | 0.791 | 0.859 | 2/2 | 2/2 | — |
| Monkey S | 14 | 0.322 | 0.605 | 0.812 | 14/14 | 14/14 | 1.2e-04 / 1.2e-04 |
| Monkey Y | 1 | 0.265 | 0.491 | 0.671 | 1/1 | 1/1 | — |

The P values are each the smallest possible for that number of sessions. In all 9 animals the ordering is TI-only > random > TD-only. That holds in 35/35 mouse sessions for TI > random and 34/35 for TD < random. Monkey Y contributes only 1 session to the three-point, because the other Y sessions have < 6 TI or TD units. Figure: `stage5_per_animal_three_point`.

## 2 · Composition within each monkey (Figure 4l, m design; across-task accuracy vs % of one neuron half)

| class | monkey S (n = 15) | monkey Y (n = 6) | pooled (n = 21) | partial, monkey dummy (n = 21) |
|---|---|---|---|---|
| % TI | r = +0.55, P = 0.035, +0.083 / 10 % | r = +0.74, P = 0.091, +0.042 / 10 % | r = +0.66, P = 0.0010 | r = +0.54, P = 0.011 |
| % TD | r = −0.71, P = 0.0030, −0.082 / 10 % | r = +0.79, P = 0.060, +0.056 / 10 % | r = −0.32, P = 0.16 | r = −0.58, P = 0.0062 |

**% TI.** The relation holds within each monkey, with the same sign, and survives removing the monkey difference.

**% TD.** It is strong within monkey S. It runs the other way in monkey Y (6 sessions, P = 0.06). Pooling the two monkeys hides the S effect, and the partial correlation recovers it (r = −0.58). The Figure 4l pooled value (r = −0.32, n.s.) is therefore a mix of two opposite within-monkey trends. That is worth a sentence in the legend.

## 5 · Hierarchical bootstrap over mice (1,000 resamples: mice, then sessions within mouse)

| quantity | sessions / mice | mean | session-level 95 % (± 1.96 s.e.m.) | hierarchical 95 % | sessions with that sign | Wilcoxon P |
|---|---|---|---|---|---|---|
| three-point TI − random | 35 / 7 | +0.109 | [0.095, 0.123] | [0.082, 0.130] | 35/35 | 5.82e-11 |
| three-point TD − random | 35 / 7 | −0.239 | [−0.280, −0.197] | [−0.301, −0.174] | 34/35 | 1.16e-10 |
| removal −TI vs random, across | 37 / 7 | −0.091 | [−0.107, −0.074] | [−0.110, −0.063] | 37/37 | 1.46e-11 |
| removal −TD vs random, across | 37 / 7 | +0.029 | [0.020, 0.038] | [0.015, 0.045] | 37/37 | 1.46e-11 |
| removal −TI vs random, within | 37 / 7 | −0.041 | [−0.051, −0.031] | [−0.064, −0.027] | 37/37 | 1.46e-11 |
| removal −TD vs random, within | 37 / 7 | +0.009 | [0.005, 0.012] | [0.005, 0.015] | 33/37 | 2.78e-07 |

Resampling mice widens the intervals by roughly 1.2–2 times, and none comes near 0. In all 1,000 resamples every effect has the same sign as the session-level estimate.

## 6 · ED 1a without the display floor

Raw mouse % correct: visual 71.61 ± 2.28 %, audio 67.79 ± 2.18 %, Wilcoxon P = 0.3502, n = 39 sessions. The lowest sessions are 45.9 % (visual) and 44.1 % (audio). The panel is drawn with the paper's own function and the floor removed, in `figures/stage5_ed1a_mouse_accuracy_raw.svg`, ready to replace the floored panel; `figure_s1.ipynb` is unchanged. The floored panel gave 72.21 / 68.77 %, P = 0.3422. The conclusion (no difference between tasks) is unchanged.

## Default path unchanged (5b, first cells)

* The fast legacy three-point recomputed with the edited sandbox (new `halves`, `metric` flags at their defaults) is **byte-identical** to the
  cached table `188d546b`.
* The Figure 2 pipeline with the new `metric` option at its default reproduces the logged Figure 2 values exactly (mouse and macaque).
* Choice proportion per session and task: mouse 0.21–0.84 (mean 0.47, s.d. 0.12, 78 session × task cells); macaque 0.47–0.55 (s.d. 0.01) —
  so balanced and plain accuracy can only differ in the mouse.

## 3 · Blocked trial split (within each task: first half of the trials in time vs second half; both directions; full setting)

Labels `22950f91`, readouts `9fb20c81`. Three-point, across-task accuracy:

| species | split | n | TD-only | random | TI-only | TI vs random P | TD vs random P | TI vs TD P |
|---|---|---|---|---|---|---|---|---|
| Mouse | interleaved (paper) | 35 | 0.499 | 0.738 | 0.847 | 5.82e-11 | 1.16e-10 | 5.82e-11 |
| Mouse | blocked | 34 | 0.554 | 0.747 | 0.841 | 1.16e-10 | 2.33e-10 | 1.16e-10 |
| Macaque | interleaved (paper) | 15 | 0.318 | 0.597 | 0.803 | 6.10e-05 | 6.10e-05 | 6.10e-05 |
| Macaque | blocked | 13 | 0.326 | 0.597 | 0.806 | 2.44e-04 | 2.44e-04 | 2.44e-04 |

Within-task accuracy keeps the same pattern (mouse TD 0.761 / random 0.839 / TI 0.892, both P ≤ 2.9e-09; macaque TI vs random P = 2.4e-04,
TD vs random P = 0.027). Fewer sessions qualify (34 / 13) because blocked halves leave some sessions with < 6 TI or TD neurons in a half.

Composition (neuron split; % of one neuron half vs across-task accuracy of the other half):

| species | class | interleaved r (P) | blocked r (P) |
|---|---|---|---|
| Mouse (37) | % TI | +0.68 (4.2e-06), +0.081 / 10 % | +0.44 (0.0067), +0.056 / 10 % |
| Mouse (37) | % TD | −0.55 (4.3e-04), −0.111 / 10 % | −0.39 (0.018), −0.078 / 10 % |
| Macaque (21) | % TI | +0.66 (0.0010), +0.076 / 10 % | +0.60 (0.0043), +0.074 / 10 % |
| Macaque (21) | % TD | −0.32 (0.16) | −0.24 (0.29) |

Every three-point effect and every composition effect that is significant with interleaved halves stays significant with blocked halves.
The mouse TD-only population moves up (0.499 → 0.554) and the mouse composition correlations shrink (TI 0.68 → 0.44, TD −0.55 → −0.39):
some of the interleaved-split effect size comes from labels and readouts sharing slow drift across the session, but not the effects
themselves. The macaque is essentially unchanged.

## 4 · Balanced accuracy (mean of the two choices' recalls)

| readout | species | plain (paper) | balanced | balanced − plain (P) |
|---|---|---|---|---|
| Figure 2, all choice neurons, within | Mouse (39) | 0.906 | 0.899 | −0.0065 (1.1e-04) |
| Figure 2, across | Mouse (39) | 0.829 | 0.830 | +0.0014 (1.00) |
| Figure 2, within | Macaque (26) | 0.846 | 0.846 | −0.0002 (0.17) |
| Figure 2, across | Macaque (26) | 0.630 | 0.630 | +0.00003 (0.78) |
| Fig. 4h three-point TD / random / TI, across | Mouse (35) | 0.499 / 0.738 / 0.847 | 0.496 / 0.743 / 0.853 | TI vs random P = 5.82e-11, TD vs random P = 1.16e-10 in both |
| Fig. 4n three-point, across | Macaque (15) | 0.318 / 0.597 / 0.803 | 0.318 / 0.597 / 0.803 | P = 6.10e-05 in both |

Balanced and plain accuracy agree to within 0.007 everywhere; no comparison changes. In the macaque the choices are balanced by design
(proportions 0.47–0.55), in the mouse the readout thresholds are set at the class midpoint, so unequal choice proportions (0.21–0.84 in single
sessions) do not bias plain accuracy.

## Summary of Stage 5

* All 9 animals show TI-only > random > TD-only; the monkey Y contribution to the three-point is one session.
* The % TI composition effect holds within each monkey; the % TD effect is strong in monkey S and reversed in monkey Y, so the pooled Fig. 4l
  null is a mixture (partial r = −0.58, P = 0.0062 after removing the monkey difference).
* A hierarchical bootstrap over mice widens the intervals by about 1.2–2× and none approaches zero.
* Blocked halves keep every effect; the mouse effect sizes shrink by roughly a quarter to a third.
* Balanced accuracy changes nothing.
* ED 1a raw values: visual 71.6 %, audio 67.8 %, P = 0.35 (unchanged conclusion); unfloored panel saved.

**Stop.** That completes Stages 0–5 of the reviewer checks.
