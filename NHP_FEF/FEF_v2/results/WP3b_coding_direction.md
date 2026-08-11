# WP3b — Hemifield coding-direction analysis (the mouse Figure-2 port)

> **The population uses the same direction axis in both tasks — partially —
> and the CI/CD split cuts it in two.** The saccade-derived coding direction
> transfers to pursuit with noise-corrected axis alignment
> cos(CD_sac, CD_pur) = **+0.24** across the 32 Monkey S probes. Split by
> class, unit-count matched: **CI-only axes align at +0.67; CD-only axes are
> ANTI-aligned at −0.60** (13/13 probes cross zero, Wilcoxon p = 2.4e-4,
> corrected for measurement reliability on both sides). The remapped
> subpopulation doesn't merely fail to share the axis — it carries a
> *reversed* copy of it, the population-geometry restatement of WP2's 155°
> PD flips and WP3's below-chance CD-only decoding.
>
> **CD-projection decoding (corrected convention):** within-task 0.97 (sac) /
> 0.82 (pur); across-task 0.59 (sac→pur) / 0.77 (pur→sac), chance 0.5. The
> asymmetry (saccade axes transfer worse to pursuit than the reverse) mirrors
> the WP3 SVM asymmetry. Mouse PPC's numbers (0.93 / 0.73) sit next to our
> mouse-literal line in the notebook's method-matched panel.
>
> **An adversarial review of the first implementation found 4 bugs before any
> number was reported**, the worst being a task-baseline offset riding through
> the train-side decoding threshold that could manufacture spurious
> below-chance transfer (measured: up to 0.19 accuracy shift, 7/84 direction
> flips, one probe reading 0.43 whose true value is 0.52). All fixed:
> label-free per-task recentring; the alignment noise ceiling rebuilt on the
> DGI construction (half-split axes in numerator AND denominator, Fisher-z,
> floor 0.2); the mouse-literal line moved to the mouse's actual d′ axis; S8
> skip accounting added. Fix provenance in the script docstring.

2026-08-11 · 48/48 probes analyzed, 0 skipped · scripts: `wp1b_extract_binned.py`
(binned counts, −400…+400 ms, 25 ms, trial-alignment VERIFIED per probe at
write and re-verified at read), `wp3b_cd_analysis.py`, notebook sections 8–10
of `notebooks/WP3_cross_task_decoding_plots.ipynb`. Data:
`model_results_v2/epochs_binned/` (48), `results/WP3b_cd_summary.json`,
`WP3b_cd_timecourses.npz`; figures `figures/paper_style/cd_*.svg`.

## Method in brief

Hemifield axis w = mean(right {315°,0°,45°}) − mean(left {135°,180°,225°}) of
per-task z-scored rates in the ±50 ms movement window, L1-normalized, window
recentred by its label-free per-task grand mean (bug fix). Projections of
single-trial binned activity onto the train-task axis give the time-course
panels (train × test grid, Monkey S grand average). Decoding: threshold and
sign fixed on the training task, 5-fold CV within task — below-chance transfer
stays visible; the mouse-literal convention (d′ axis, test-side threshold, max
over both signs, no CV) is reported as a secondary line only, since it cannot
report below-chance by construction. Alignment: per split, hemifield-balanced
half-data axes for both tasks; reliability = same-task half cosines, cross =
the four opposite-half cross-task cosines; Fisher-z over 50 splits;
corrected = cross/√(rel_s·rel_p); usable = both reliabilities ≥ 0.2
(32/32 S probes usable, 13/16 Y). CI/CD subpopulations: secondary-arm
classes, ≥6 each, count-matched, the same corrected construction.

## Results

| quantity | Monkey S (32 probes) | Monkey Y (16) |
|---|---|---|
| CD accuracy within (sac / pur) | 0.974 / 0.815 | 0.864 / 0.661 |
| CD accuracy across (s→p / p→s) | **0.585 / 0.774** | 0.526 / 0.573 |
| axis alignment, corrected | **+0.236 ± 0.03** | +0.109 (13 usable) |
| CI-only vs CD-only alignment | **+0.673 vs −0.603** (13 probes, p = 2.4e-4) | — |

The projection time courses (notebook §8) show the within-task hemifield
separation peaking at movement onset and the cross-task separation surviving
with the *same sign ordering* at roughly an eighth of the amplitude — partial
transfer as a time course rather than a single number. Monkey Y again shows
minimal cross-task structure, consistent with WP2/WP3.

## Caveats

- The headline axis is a z-scored mean-difference variant, not the mouse's d′
  axis (cos between the two ≈ 0.92–0.99 per task); the d′ axis is used where
  mouse comparability is claimed. The notebook labels which is which.
- WP3b accuracies and WP3 SVM accuracies come from different normalization
  pipelines and are not numerically interchangeable; the notebook says so
  where they appear side by side.
- Alignment attenuation from task-dependent per-unit gain (sd_sac ≠ sd_pur)
  is not removable by the within-task ceiling — shared in kind with the
  mouse convention.
- Hemifield verticals (90°, 270°) are excluded throughout.
