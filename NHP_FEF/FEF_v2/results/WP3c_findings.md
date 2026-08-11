# WP3c — Time-resolved cross-task generalization: WHEN is the code shared?

> **The shared direction code is a movement-execution code, not a motor plan.**
> Within the saccade task, direction is decodable long before movement (0.77
> at −400 ms, from delay-period planning) — but **none of that pre-movement
> code transfers to pursuit**: cross-task accuracy sits at the null until
> movement onset, rises sharply at 0 ms, peaks ~50–100 ms after, and decays
> slowly. The cross-temporal matrices make it visual: the saccade planning
> epoch reads pursuit at chance (black upper-left block), while the
> peri/post-movement epochs form the shared block.
>
> **The steady-state check resolves the window question in the encouraging
> direction.** A saccade-trained decoder reads pursuit *steady-state* activity
> (100–400 ms, where the direction label was measured) at **0.70** — much
> better than the ±50 ms onset window (0.55). WP3's single-window transfer
> numbers were conservative; the shared code *strengthens* into the pursuit
> ramp. Steady-state-window DGI median: +0.31.
>
> **The CI/CD dissociation is movement-locked too.** CI-only axis alignment
> rises to ~+0.6 at movement onset and decays; CD-only alignment dips to
> **−0.6 at onset** (the anti-aligned, remapped code) and returns toward zero
> by ~+200 ms. Before movement, neither subpopulation carries a reliably
> aligned or anti-aligned axis (pursuit has no pre-movement direction signal,
> so pre-onset alignment is mostly below the reliability floor).
>
> **Monkey Y is no longer a flat zero here**: with the hemifield design's
> fuller trial usage (no 8-way per-direction balancing) and the steady-state
> window, Y shows weak but real transfer (steady-state 0.66; cross-temporal
> diagonal peak 0.62). WP3's "no transfer" verdict was partly a
> trial-budget/window effect, and this correction is stated here rather than
> buried: Y remains the much weaker arm, but it is not null.

2026-08-11 · 48/48 probes, 0 skipped · `scripts/wp3c_timeresolved.py`
(parallelized, 12 workers, ~7 min; read-time trial-alignment verification per
probe). Data: `results/WP3c_timeresolved.npz`, `WP3c_summary.json`. Notebook:
`notebooks/WP3c_time_resolved_generalization.ipynb` (5 figures, each
explained). Figures also in `figures/paper_style/`.

## Method in brief

Per probe: hemifield (and, where ≥10 trials/direction, 8-way) linear SVM at
each 25 ms bin (fixed C = 1e-3, the WP3 grid-diagnosis plateau), z-scored per
unit over each task's full −400…+400 ms trace, label-free per-bin recentring.
Within-task numbers use a stratified 50/50 split (tested only on the held-out
half); cross-task tests use all other-task trials. One fit per train bin
serves all 32 test bins → accuracy curves (diagonal) and cross-temporal
matrices. Axis alignment per bin via the DGI construction (half-split axes
both sides, Fisher-z, 25 splits, floor 0.2); CI/CD subpopulations
(secondary-arm classes, count-matched, 13 probes) same construction.
Empirical null: 20 label shuffles at the onset bin (chance is flat in time).

## Headline numbers (Monkey S, 32 probes)

| quantity | value |
|---|---|
| within-saccade accuracy at −400 / 0 ms | 0.77 / 0.95 |
| within-pursuit accuracy at −100 / +100 ms | ~0.50 / 0.83 |
| cross-task diagonal peak (s→p, mean of per-probe peaks) | 0.648 |
| cross-task at onset (s→p) | 0.560 |
| steady-state transfer (sac ±50 → pur 100–400 ms) | **0.702 ± 0.02** |
| onset-window transfer (same probes, WP3 window) | 0.55 |
| same-time axis alignment, post-onset plateau | ~+0.20 (corrected) |
| CI-only / CD-only alignment at onset | **+0.6 / −0.6** |

## Interpretation

FEF's saccade code has a long preparatory history (memory-guided task); the
pursuit code begins at target motion. The *shared* code exists only where the
two overlap: movement execution. This sharpens the WP2/WP3 conclusion — the
partial generalization is not a weak version of a shared plan; it is a
specifically *peri-movement* shared representation, with the remapped (CD)
subpopulation carrying its mirror image at exactly the same moments. For the
GLM arm, this predicts the direction-lesion effects (WP7) and coupling
structure (WP8–11) should concentrate in movement-locked kernels rather than
delay-period ones.

## Caveats (S8 included)

- Within-task curves use half the trials (train half); they are ceilings for
  the split design, not the full-data ceilings of WP3.
- The null band is 20 permutations at one bin, reused across bins (chance is
  flat in time); per-bin families are not corrected — the curves support the
  *shape* claim, and the single-window WP3 nulls remain the inferential
  anchor.
- Pre-onset alignment estimates are largely below the reliability floor on
  the pursuit side (no pre-movement pursuit signal) — the wide pre-onset
  error bands in figures 4–5 are that, not evidence of anything.
- One probe's corrected alignment exceeds 1 near the floor
  (`Ya_250721_s422 lFEF`, peak +1.05) — the known near-floor inflation;
  aggregate curves use means across probes, not peaks.
- The Monkey Y correction (weak transfer, not null) reflects design changes
  from WP3 (hemifield-only trial gates, steady-state window), not new data;
  both readings are reported and WP3's per-probe nulls stand for its design.
- 8-way time-resolved arrays exist for the 43 probes passing the ≥10/direction
  gate (`dir_ok` flag in the npz); the notebook plots hemifield.
