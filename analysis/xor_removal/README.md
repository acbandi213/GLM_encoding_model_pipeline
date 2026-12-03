# Does removing TD neurons lower task separation (XOR)?

Mouse PPC (39 sessions, 7 mice) and macaque FEF (26 sessions, 2 monkeys). Run 2026-10-05.
Notebook: `analysis/notebooks/TI_TD_XOR_removal.ipynb`. Inventory: `INVENTORY.md`. Runtimes and seeds: `RUNLOG.md`.
Tables: `results/` (headline rows in `results/results_table.csv`). Numbers: `summary.json`. Figures: `figures/` (PDF + PNG).

## Main-figure notebook (2026-10-09)

Panels c–f of the paper figure (all choice neurons, then the change after each lesion) are now drawn by
`analysis/notebooks/Fig7_choice_xor_task_lesions.ipynb`, which holds the decoding and lesion code itself (paper-notebook
style, `setup_population.py`, rows cached in the paper cache), adds task decoding with random / TI / Int / TD lesions, the
same lesions as raw accuracy, and a time-in-session control for task. It reproduces this run: the same 7,921 rows, choice
within / across identical for the whole population, − TI and − TD (max |Δ| 1e-16 on 3,429 rows), every other session mean
within 0.01 (independent random draws). Outputs in `figures/paper/Fig7/`. This package and `TI_TD_XOR_removal.ipynb`
remain the record of the subset analyses and the confound checks.

## Question

Fig. 4 shows that removing TI neurons lowers cross-task choice transfer and removing TD neurons raises it. Do TD
neurons carry the choice × task interaction (XOR), so that removing them lowers XOR while removing TI does not?

## Method

- Four conditions per session, {Task 1, Task 2} × {L, R}, balanced by subsampling. Dichotomies: Choice, Task, and
  XOR = {T1-L, T2-R} vs {T1-R, T2-L}. Accuracy = 5-fold cross-validation of the pipeline's linear decoder with all four
  conditions in train and test. CCGP(choice) = the Fig. 4 across-task number.
- TI / TD labels from the label half of each of the paper's 10 interleaved splits (both directions); all decoding on
  the other half. Subsets of n = min(n_TI, n_TD) neurons, 50 draws.
- Removal from the full choice / direction group: every TI or TD neuron, compared with removing the same number of
  random neurons and the same number of tuning-matched neurons.
- Session is the unit; paired Wilcoxon tests; hierarchical-bootstrap CIs; species never pooled.
- Gate: three-point across reproduced exactly with the notebook's draws (2,901 rows, max |Δ| = 0).

## Result

| Δ against random removal | mouse PPC (37 sessions) | macaque FEF (21 sessions) |
|---|---|---|
| Δ XOR, −TD | −0.013 [−0.022, −0.002], p = 3e-5, 26/37 lower | −0.043 [−0.058, −0.029], p = 3e-5, 19/21 lower |
| Δ XOR, −TI | +0.002 [−0.007, +0.010], p = 0.72 | +0.006 [−0.007, +0.021], p = 0.59 |
| Δ Task, −TD / −TI | −0.015 / +0.011 | +0.005 / +0.001 (n.s.) |
| Δ CCGP(choice), −TI | −0.096 [−0.113, −0.075], 37/37 lower | −0.204 [−0.243, −0.163], 21/21 lower |
| Δ CCGP(choice), −TD | +0.024 [+0.017, +0.036], 37/37 higher | +0.113 [+0.083, +0.143], 20/21 higher |
| **against tuning-matched removal** | | |
| Δ XOR, −TD | −0.021 [−0.030, −0.009], 32/37 lower | −0.059 [−0.077, −0.041], 20/21 lower |
| Δ XOR, −TI | +0.019 [+0.001, +0.035] | +0.043 [+0.018, +0.069] |
| Δ CCGP(choice), −TI / −TD | −0.100 / +0.012 | −0.286 / +0.172 |

| XOR accuracy of subsets | mouse (35) | FEF (17) |
|---|---|---|
| TD vs tuning-matched | 0.617 vs 0.571, p = 5e-7 | 0.778 vs 0.687, p = 2e-5, 17/17 |
| TI / random | 0.591 / 0.597 | 0.701 / 0.708 |
| TI vs caliper-matched partners | 0.569 vs 0.606 | 0.691 vs 0.758 |
| full group → without TD | 0.636 → 0.616 | 0.767 → 0.710 |

![b](figures/b_removal.png)
![c](figures/c_double_dissociation.png)

- **The removal asymmetry holds in both species**, against random and against tuning-matched removal, and on
  correct trials only in the mouse (Δ XOR −TD −0.013, −TI 0.000).
- **TD carry a small share of XOR.** Most of it remains without them; TI subsets are not at chance and equal random
  subsets. TD > random on XOR is partly expected by construction.
- **Mouse: XOR is cue identity.** A decoder trained on correct trials scores 0.33 on error trials against the
  turn-defined label (full group; 0.67 on held-out correct trials) in the 3 sessions with ≥ 10 error trials per cell,
  below 0.5 in each and for every subset; 0.42 (p = 0.19) in the 10 sessions with ≥ 5.
- **FEF: XOR may reflect target position.** Monkey Y has backward steps only (XOR = target side on every trial). In
  Monkey S the XOR rule learned with backward-step trials follows target side on forward-step trials (0.31, 15/15
  sessions below 0.5). With forward-step trials only, where target side = movement side, XOR is still 0.84, and
  removing TD lowers it (−0.041) and raises transfer (+0.065).
- **Limits.** The FEF asymmetry is Monkey S (Monkey Y: −TI −0.041, −TD −0.019). In FEF Δ XOR and Δ CCGP are one axis
  across sessions (Spearman −0.77). The mouse effect is present in three of seven mice. Removing TI lowers overall
  separability (mean of the three dichotomies) more than removing TD (−0.019 vs −0.004 / −0.008).

## Paper-style panels

`figures/removal_{choice,xor,task}_{mouse,fef}` (SVG, PDF, PNG) are drawn in the style of the Fig. 4 removal panel: one
point per session, Δ against random removal, mean ± SEM, Wilcoxon stars. The y-axis is set once (`YLIM`, `YTICKS`) at the
top of the notebook cell "Paper-style removal panels" and applies to every panel; the same cell is in
`build_notebook.py`. With the Fig. 4 axis (−0.36 to 0.35) three FEF sessions of the −TI across-task column are off-axis.

![xor mouse](figures/removal_xor_mouse.png) ![task mouse](figures/removal_task_mouse.png)
![xor fef](figures/removal_xor_fef.png) ![task fef](figures/removal_task_fef.png)

## Supplement panels: raw accuracy

`figures/supp_removal_raw_{choice_across,choice_within,xor}_{mouse,fef}`: the same sessions without the subtraction —
accuracy of the full group, without TI, without TD and without the same number of random neurons (the average of the two
size-matched random removals; `SPLIT_RANDOM = True` in the notebook cell draws them separately). Stars test each class
removal against its own size-matched random removal. One y-axis for all panels (`YLIM_RAW`, `YTICKS_RAW`).

![raw across mouse](figures/supp_removal_raw_choice_across_mouse.png) ![raw within mouse](figures/supp_removal_raw_choice_within_mouse.png) ![raw xor mouse](figures/supp_removal_raw_xor_mouse.png)
![raw across fef](figures/supp_removal_raw_choice_across_fef.png) ![raw within fef](figures/supp_removal_raw_choice_within_fef.png) ![raw xor fef](figures/supp_removal_raw_xor_fef.png)

## Cosyne Fig 3 panels

`figures/cosyne_fig3_choice_xor` (PDF, SVG with editable text, PNG; 3.2 in wide): for each species, the accuracy of the whole
population (choice within, choice across, XOR) and, next to it, three panels with the change in each after removing random, TI or
TD neurons.
Stars test each class removal against its size-matched random removal. The change panels share one y-axis (−0.25 to 0.25) in both
species; sessions outside it are cut off (macaque across − TI: 10 of 21; one each in mouse across − TI and macaque across − TD).
Numbers in `figures/cosyne_fig3_numbers.csv`.
Drawn by `cosyne_fig3.py` (also the last figure cell of the notebook) from `results/sessions.csv`; no decoder is run.
Run alone: `python -m analysis.xor_removal.cosyne_fig3`. The first design (slope plot, absolute-XOR alternative) is in commit 691fdd8.

![cosyne](figures/cosyne_fig3_choice_xor.png)

## Cosyne Fig 3 with intermediate-snCCGP removals (2026-10-08)

Int = group neurons between the TD and TI quartile cuts (half of the group). `run_int.py` computes the removals with its own
random draws and checkpoints (`~/scratch/xor_removal/int/`, table `results/sessions_int.csv`); nothing of the main run is
recomputed, and the shared deterministic sets reproduce it exactly (3,429 rows, max |Δ| = 0).

- `figures/cosyne_fig3_int`: a fourth column, − Int = the same number of random Int neurons as the session has TI (TD) neurons.
- `figures/cosyne_fig3_ladder`: every neuron of each snCCGP quartile removed in turn (TD, Int low, Int high, TI).

Change against the size-matched random removal (`figures/cosyne_fig3_int_numbers.csv`):

| | mouse within / across / XOR | macaque within / across / XOR |
|---|---|---|
| − TD | +0.016 / +0.024 / −0.013 | −0.012 / +0.113 / −0.043 |
| − Int low | +0.013 / +0.017 / +0.004 | +0.018 / +0.024 / +0.014 |
| − Int high | +0.003 / +0.000 / +0.004 | +0.010 / −0.008 / +0.010 |
| − TI | −0.058 / −0.096 / +0.002 | −0.034 / −0.204 / +0.007 |
| − Int, size-matched | +0.007 / +0.008 / +0.004 | +0.013 / +0.009 (n.s.) / +0.010 |

Removing Int neurons leaves every accuracy within 0.01 of the whole population. It differs from random removal mostly in the
positive direction, because a random removal also takes out TI neurons. Across-task choice is graded with snCCGP quartile in
both species (per-session rank correlation −0.85 mouse, −0.87 macaque); the XOR loss is confined to the TD quartile.

![int](figures/cosyne_fig3_int.png)
![ladder](figures/cosyne_fig3_ladder.png)

![d fef](figures/d_confound_fef.png)
![d mouse](figures/d_confound_mouse.png)

## Where this differs from the prompt

1. Mouse decode window = `fig3f` (the window of the labels and the gate), not −2..−1 s before the turn (Akhil, 2026-10-05).
2. Mouse trials = the pipeline's trials, errors included (Fig. 4); correct-only is a sensitivity row (Akhil, 2026-10-05).
3. Subset size = min(n_TI, n_TD), not the TI count.
4. Cuts = per-split label-half quartile cuts; the all-trial cuts equal the quoted 0.644 / 0.500 and 0.570 / 0.464.
5. With 50 independent draws FEF random is 0.590, not the audited 0.580 (a 5-draw realisation).
6. Nearest-neighbour matching fails for TI (standardised difference 2.7 / 1.5); caliper pairs reported alongside.
7. Mouse error-trial check: 3 sessions meet ≥ 10 error trials per cell; ≥ 5 is reported as well.

## Reproduce

```
python -m analysis.xor_removal.run_gate          # 40 s
python -m analysis.xor_removal.run_main          # 3 min at 20 workers
python -m analysis.xor_removal.run_confounds     # 2 min
python -m analysis.xor_removal.summarize
python -m analysis.xor_removal.run_int          # 30 s; intermediate-snCCGP removals
python -m analysis.xor_removal.build_notebook    # then execute the notebook in place
```

Inputs: the session store and label tables in `~/scratch/reuse_separation/` (built 2026-10-02); the FEF epoch files on
the server for the confound check. Checkpoints: `~/scratch/xor_removal/`.
