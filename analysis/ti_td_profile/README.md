# What else do TI and TD neurons encode?

Items 1 and 2 of the TI / TD profile task, run 2026-10-03. Items 3 (ePAIRS) and 4 (catch-up saccades) are not started.
TI and TD are the top and bottom quartiles of the continuous snCCGP distribution of the choice-class (mouse PPC) and
direction-class (macaque FEF) neurons; species are analysed separately. See `INVENTORY.md` for the data and
`RUNLOG.md` for runtimes, seeds and the gate.

Notebooks: `analysis/notebooks/TI_TD_lesion_profile.ipynb`, `analysis/notebooks/TI_TD_task_decoding.ipynb`.
Code: `lib/`, `run_store.py`, `run_gate.py`, `run_item1.py`, `run_item2.py`, `build_notebooks.py`. Tables: `results/`.

## Item 1 — lesion profile along the snCCGP continuum

**Question.** Which other task variables account for a choice neuron's activity in the encoding model, and does cue
drive or context rise as invariance falls? **Method.** Stored ΔFDE per predictor group divided by the stored full-model
FDE (lesion share), against the all-trial snCCGP; within-session Spearman correlations summarised across sessions;
TI vs TD session means. Mouse 8,187 neurons / 39 sessions / 7 mice; FEF 1,123 / 26 / 2.

| | mouse PPC | macaque FEF |
|---|---|---|
| stimulus share vs snCCGP, ρ | −0.06 [−0.10, −0.01], p = 7e-4 | −0.05 [−0.12, +0.03], p = 0.12 (target onset; no location) |
| stimulus share, TD vs TI | 0.031 vs 0.025, Δ +0.007 [−0.002, +0.012], p = 9e-4 | 0.012 vs 0.010, p = 0.11 |
| stimulus, un-normalised ΔFDE, ρ | −0.01 [−0.05, +0.03] | −0.02 [−0.09, +0.06] |
| context share vs snCCGP, ρ | −0.13 [−0.17, −0.08], p = 2e-7, 36/39 sessions | −0.07 [−0.13, +0.00], p = 0.04 |
| context share, TD vs TI | 0.039 vs 0.024, Δ +0.016 [+0.011, +0.022], p = 2.5e-8 | 0.050 vs 0.045 (intermediate 0.062), p = 0.24 |
| context, un-normalised ΔFDE, ρ | −0.07 [−0.12, −0.02], p = 6e-4 | +0.01 [−0.06, +0.09] |
| outcome / kinematics share, TD vs TI | 0.074 vs 0.090 / 0.081 vs 0.088 | 0.008 vs 0.009 / 0.039 vs 0.033 |
| choice / direction share, TD vs TI | 0.28 vs 0.35 | 0.21 vs 0.21 |
| full-model FDE vs snCCGP, ρ | +0.26 [+0.16, +0.33] | +0.13 [+0.07, +0.20] |

![stimulus share](figures/item1_stimulus_share_vs_snccgp.png)
![all shares](figures/item1_share_vs_snccgp.png)
![TI vs TD](figures/item1_ti_td_bars.png)

In the mouse the context share rises smoothly as snCCGP falls and flattens at chance; it is carried mostly by the
auditory context predictor. The stimulus share rises only as a fraction of a smaller FDE. In FEF both shares peak near
snCCGP = 0.5 and fall towards both tails. The stimulus share is a lower bound: variance shared between stimulus and
choice on correct trials is assigned to neither.

## Item 2 — task identity from small groups of neurons

**Question.** Do small TD groups carry more task information than tuning-matched neurons, and do TI groups carry any?
**Method.** n = 5 and 10 neurons, 100 draws, from TI, TD, random and tuning-matched random; labels from the label half,
linear decoder on the decode half, trials balanced across task × choice; decode window and pre-stimulus window.

Task accuracy, n = 10 (session means; chance 0.5):

| | TI | matched to TI | random | matched to TD | TD | TD − matched | TI − TD |
|---|---|---|---|---|---|---|---|
| mouse, pre-stimulus (35 sessions) | 0.562 | 0.579 | 0.572 | 0.572 | 0.578 | +0.006 [−0.002, +0.017], p = 0.14 | −0.016 [−0.029, −0.001], p = 0.003 |
| mouse, decode window, cue on | 0.612 | 0.702 | 0.651 | 0.641 | 0.674 | +0.033 [+0.017, +0.047], p < 1e-6 | −0.063 [−0.085, −0.041], p < 1e-6 |
| FEF, pre-stimulus (12 sessions, Monkey S) | 0.717 | 0.769 | 0.726 | 0.725 | 0.742 | +0.017 [−0.005, +0.041], p = 0.23 | −0.026 [−0.055, +0.002], p = 0.15 |
| FEF, decode window | 0.842 | 0.888 | 0.848 | 0.867 | 0.820 | −0.047 [−0.086, −0.011], p = 0.05 | +0.022 [−0.016, +0.060], p = 0.34 |

Single-neuron task accuracy vs snCCGP (within-session ρ): mouse −0.07 [−0.09, −0.03] decode, −0.04 [−0.06, −0.01]
pre-stimulus; FEF +0.06 [+0.00, +0.11] decode (0 after partialling out tuning strength), 0.00 pre-stimulus.

![n = 10, pre-stimulus](figures/item2_task_n10_prestim.png)
![all groups](figures/item2_task_by_group.png)
![single neurons](figures/item2_single_neuron_task_vs_snccgp.png)

**The drift control for blocked tasks is pending.** Task is blocked in time, so pre-stimulus task decoding (and the
high FEF accuracies in general) cannot yet be separated from slow change over the session.

## What this means

- **TD neurons carry cue drive:** not shown directly. The mouse stimulus share does not survive the un-normalised
  check, and it is a conservative measure. The indirect evidence is Item 2: mouse TD groups carry more task (= cue
  modality) information than tuning-matched neurons when the cue is on (+0.033) and little before it (+0.006, n.s.),
  which is consistent with a modality-specific cue response. FEF offers no test (target predictor has no location).
- **TD neurons carry context:** supported in the mouse by the encoding model (context share and un-normalised context
  ΔFDE both rise as snCCGP falls, all seven mice), with the caveat that the mouse context predictors are active only
  while a cue of that modality is on, so "context" and "cue of this modality present" are one term. Before the cue,
  TD groups are not distinguishable from matched neurons. Not supported in FEF.
- **TI neurons carry context additively:** TI groups carry task information above chance in both species and windows,
  but less than tuning-matched neurons; whether it is additive to choice was not tested here (Item 2 measures the task
  main effect only), and the drift control is pending.
- **Clustered or continuous:** not tested (Item 3). What Item 1 shows is that the mouse context share changes gradually
  along snCCGP with no step at the TD cut.
