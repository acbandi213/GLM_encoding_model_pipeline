# Adapted methods: four analyses after Tafazoli et al. 2025 and Osako et al. 2026

Run on 2026-10-11 on all sessions (mouse parietal cortex: 39 sessions, 7 mice, 8,187 choice neurons; macaque FEF:
26 sessions, 2 monkeys, 1,123 choice neurons). Species are analysed separately.

**Terms used below.**
- *Generalisation index (snCCGP)*: for one neuron, how well a threshold on its activity that separates left from right
  choices in one task still separates them in the other task. 0.5 = no carry-over; below 0.5 = the preferred side flips.
- *TI and TD*: the quarter of choice neurons with the highest index (task-independent) and the quarter with the lowest
  (task-dependent). They are the two ends of one continuous distribution.
- *Readout*: a linear readout of the animal's choice from a group of neurons. *Within-task accuracy*: trained and
  tested in the same task. *Across-task accuracy (transfer)*: trained in one task, applied unchanged to the other.
- *Label half / decode half*: the index and the TI / TD labels come from one half of the trials; every readout is
  trained and tested on the other half.
- *Mouse turn onset*: the frame the animal arrives at the end of the arm (the paper's convention). The animal enters
  the turn about 1 s earlier. The mouse *choice epoch* is 2 to 1 s before turn onset.
- *Macaque caveat*: each session has one block per task (24 of 26 sessions), so task is confounded with time in session.

## Where things are

| what | where |
|---|---|
| notebooks (executed) | `analysis/notebooks/AM1_continuum_labelfree.ipynb`, `AM2_crosstemporal_crosstask.ipynb`, `AM3_readout_weights.ipynb`, `AM4_td_ti_leadlag.ipynb` |
| key figures (1–3 per analysis) | `analysis/adapted_methods/figures/key/` |
| full figures (4–5 per analysis) | `analysis/adapted_methods/figures/am{1..4}/` |
| tables (tests, verdicts, per-session values) | `analysis/adapted_methods/results/am{1..4}/` |
| inventory, run log, deviations | `INVENTORY.md`, `RUNLOG.md` |
| code | `lib/` (shared cache, readout, statistics), `lib/am{k}.py`, `run_am{k}.py`, `nb_am{k}.py`, `build_notebooks.py` |

To rerun: `python -m analysis.adapted_methods.run_am1` (… `run_am4`), then
`python -m analysis.adapted_methods.build_notebooks --execute`. All four read only the shared cache
(`~/scratch/adapted_methods/cache/`, built by `run_cache.py`). The full run takes about 25 minutes at 20 workers.

## Methods, one paragraph per analysis

**AM1, the continuum without labels (after Osako et al., Fig. 4).** Three questions were asked of all choice neurons
of a species pooled, and again per animal and per session. (i) Does the index have one peak? Hartigan's dip test, with
a simulation of how often the test would detect two groups given the measurement noise of the index (estimated from the
correlation between the two trial halves). (ii) Are neurons more similar to their neighbours than expected? Each neuron
was described by 16 numbers (2 tasks × 2 choice sides × 4 epochs of the trial, decode half), and the angle to its three
nearest neighbours was compared with populations drawn without clusters (the Gaussian null of the source paper, and a
null that keeps each feature's own distribution, which unlike the source null does not flag unstructured populations).
The same was done with neighbours restricted to other sessions and inside each session. (iii) Do clusters of these
response profiles separate TI from TD? Gaussian mixtures with 1 to 15 clusters, compared by BIC, and the share of the
index's reliable variance that lies between clusters.

**AM2, which time in one task shares a choice code with which time in the other (after Tafazoli et al., Fig. 2).** A
choice readout was trained at every time bin of one task and tested at every time bin of the other, and inside each
task with cross-validation, for all choice neurons and for equal-sized sets of TI, TD and random neurons. Each neuron's
activity was standardised within its task at every time bin, as in the paper's pipeline. Significance is a cluster-mass
test across sessions. In the macaque, three readouts trained in fixed windows of saccade trials were applied to pursuit
trials: the visual response to the target (applied before the eye moves; a target-position test), the delay period
(applied at pursuit onset; a movement-plan test) and saccade onset (the existing transfer, over time). Monkey S has
pursuit trials in which the target first steps toward the movement side as well as away from it, so the two could be
compared. In the mouse, transfer in the first second after cue onset was compared with transfer in the choice epoch.

**AM3, how readouts weight neurons along the index (after Osako et al., Fig. 5).** Four readouts were trained on all
choice neurons of a session in the choice epoch (mouse) or at movement onset (macaque): choice within each task, one
choice readout for both tasks, and a readout of the task × choice interaction. The paper's readout has no multivariate
weights, so an L2-regularised logistic readout was used, with the paper's readout and activation patterns reported
beside it. Each neuron's absolute weight (relative to the session mean) was then related to its index: rank correlation
per session, binned curves, and the share of weight held by the TD, middle and TI parts relative to their share of
neurons. TD neurons were also compared with neurons outside the TD tail matched for tuning strength and mean activity.

**AM4, order of signals and single-trial lead–lag (after Tafazoli et al., Figs 2g and 3c–e).** Part A: accuracy over
time after cue (mouse) or target onset (macaque) was computed within task and across tasks, and for TD and TI sets of
equal size; the onset of each curve is the half-rise time of a fitted sigmoid, accepted only if the curve exceeds a
label-shuffle null. Part B: in sessions with at least 8 TI and 8 TD neurons, a choice axis was defined for each set on
the label half. On single decode-half trials, each set's projection (with condition means and running or eye-movement
covariates removed) was correlated with the other set's projection at earlier and later times. The asymmetry index is
the correlation when TD is the earlier signal minus the correlation when TI is the earlier one. Controls: the same TD
neurons read along the other task's axis, tuning-matched neurons from the middle of the index, two halves of TI, and
shuffled trials. A second test asked whether the past of one signal improves prediction of the other beyond that
signal's own past.

## Verdicts of the pre-specified tests

Verdict words: supports, partly, against, not decided (nothing significant in either direction), not testable.

| test | prediction | mouse | macaque | verdict |
|---|---|---|---|---|
| AM1 P1: one peak | dip test does not reject, with adequate power | p = 0.99, n = 8,187; power 0.84 only against the most extreme two-group case | p = 0.98, n = 1,123; no power | supports (mouse, weak); not testable (macaque) |
| AM1 P2: organised beyond a matched population | neighbours closer than the null; control before cue / target shows no choice structure | 3.6° closer (expected 24.0°); 4.7° inside sessions, n = 39; control also departs (1.0°) | 2.7° closer (expected 30.7°); not inside sessions (+0.5°, n = 21); control departs as much | partly |
| AM1 P3: no discrete groups along the index | BIC picks one cluster, or clusters cut across the index | no preferred number of clusters (BIC still improving at 15, the largest tried); clusters hold 19% of the index's reliable variance | 8 clusters (7–10 fit equally); 2% | supports (mouse on its threshold) |
| AM2 P4: macaque target position | visual-response readout below 0.5 before the eye moves, more so in TD | — | all 0.471 (n = 17); TD 0.456, TI − TD +0.004 (n = 9) | not decided (low power) |
| AM2 P5: macaque movement plan | delay-period readout above 0.5 at pursuit onset, more so in TI | — | all 0.548 (n = 21, p = 0.009); TI 0.579, TD 0.486, difference +0.094 (n = 13, p = 0.02) | supports (small; see below) |
| AM2 P6: mouse, early vs choice epoch | across-task accuracy lower in the first second after the cue | 0.587 vs 0.827 (n = 35, p < 0.001); within-task 0.633 vs 0.877 | — | supports |
| AM3 P7: weights follow the index | both-task readout: positive correlation; interaction readout: negative | +0.21 (n = 37); interaction −0.01 | +0.28 (n = 21); interaction −0.05 | partly (2 of 4 parts) |
| AM3 P8: macaque TD signed weight ≤ 0 | — | — | +0.46 (n = 16) | not testable: positive by construction |
| AM3 P8b (replaces P8): TD get less weight than tuning-matched neurons | difference below 0 | −0.06 (n = 36, not decided) | −0.20, 95% CI −0.31 to −0.09 (13 of 16 sessions) | supports |
| AM4 P9a: TD onset earlier than TI | negative difference | +0.19 s (n = 19, p = 0.52) | +3 ms (n = 13, p = 0.89) | not decided |
| AM4 P9b: across-task onset later than within-task | positive difference | +0.82 s (n = 22, p < 0.001) | +47 ms (n = 13, p < 0.001) | supports |
| AM4 P10: TD signal precedes TI signal on single trials, more than controls | asymmetry above 0 and above both controls | +0.023 (n = 36, p = 0.005; interval over mice includes 0); not above either control | −0.002 (n = 13) | partly (mouse); not decided (macaque) |
| AM4 P11: TD's past predicts TI beyond TI's own past, more than the reverse | positive difference | +0.0013 (n = 36, p = 0.06) | −0.0002 (n = 13) | not decided |

Full tables with confidence intervals and per-animal values: `results/am{k}/tests.csv`, `verdicts.csv`.

## What this means for the claims

**1. Is the continuum continuous, and is the population organised?**
The index has one peak in both species and in every session and animal, and clusters of response profiles do not
separate TI from TD: every cluster spans the whole range of the index. "Continuous" is supported by the absence of
grouping in three tests, not by a positive proof; two strongly overlapping groups hidden in the noise of the index
cannot be excluded (split-half correlation of the index 0.64 and 0.65). The population is organised in the sense that
neurons resemble their neighbours more than a matched population without structure. This is firm in the mouse (7 of 7
mice, inside sessions) and less secure in the macaque (pooled only, not inside sessions, not in Monkey Y alone).
Organised is not the same as discrete. Suggested wording: *TI and TD are the upper and lower quarters of a
single-peaked, continuous distribution; unsupervised clusters of response profiles do not separate them.*

**2. Is the macaque TD reversal consistent with a target-position code?**
The pre-specified test is not decided: the readout of the saccade visual response, applied to pursuit trials before the
eye moves, is 0.471 for all choice neurons and 0.456 for TD, neither different from 0.5, on few trials per session.
A comparison that was not pre-specified is more informative (Monkey S, 13 sessions with both step types). At pursuit
onset, transfer of the saccade-onset readout is 0.20 lower when the target steps away from the movement than when it
steps toward it, for TI (0.61 vs 0.81) and TD (0.29 vs 0.50) alike. So where the target appears matters for the whole
population, and TD accuracy is below 0.5 only when the target is on the side opposite to the movement; with the target
on the movement side TD are at chance. The difference between TI and TD is the same for both step types (0.32 and
0.31). Target position therefore accounts for part of the below-chance value but not for the difference between the
two tails. "TD neurons reverse" holds as stated only for backward-step trials.

**3. What is the shared macaque code?**
A readout of the saccade delay period, before any movement, transfers weakly to pursuit onset (0.548) and TI neurons
carry it (0.579 vs 0.486 for TD). This is consistent with a shared direction plan. It is small, comes mostly from
Monkey S, and is larger when the pursuit target appears on the movement side (0.64) than on the opposite side (0.52,
not significant), so it cannot be told apart from a memory of where the target was.

**4. Does readout weighting follow the index?**
Yes for a readout that has to work in both tasks: its weights rise with the index in a graded way (rank correlation
+0.21 in the mouse, +0.28 in the macaque), also among the middle neurons alone, which fits a continuum. This is partly
expected by construction. In the macaque the both-task readout gives TD neurons less weight than equally tuned neurons
(0.89 vs 1.08 of the average weight). The prediction that a task × choice interaction readout relies on low-index
neurons failed in both species (correlation about 0). In the macaque both ends of the index carry more weight than the
middle, because both ends are the strongly tuned neurons.

**5. Do task-specific signals precede and predict the shared choice signal?**
Not as stated. Across-task accuracy becomes readable later than within-task accuracy in both species (mouse +0.82 s,
macaque +47 ms). But TD neurons do not carry the choice earlier than TI neurons (mouse +0.19 s, macaque +3 ms, neither
significant), so this is not an order between the two ends of the index. On single trials the TD signal is slightly
more correlated with the later than with the earlier TI signal in the mouse, but no more than control neuron sets and
not when tested with the own-history test; nothing is seen in the macaque. The mouse timing result is absent on
deconvolved activity (+0.01 s), so slow calcium kinetics may contribute. Suggested wording: *shared choice information
becomes readable later than task-specific choice information*; do not write that TD neurons lead TI neurons.

## Method points that matter beyond these analyses

- **Chance level with unequal sides.** With unequal numbers of left and right trials, the paper's readout scored by
  plain accuracy sits above 0.5 by chance within a task (0.64 under label shuffle in one mouse session with 24%
  right-choice trials). Anything tested against 0.5 here uses the mean of the two per-side accuracies. The paper's
  within-task numbers in the mouse are plain accuracy.
- **The source paper's clustering null** flags populations without clusters (2.7–2.8° below the null with no structure).
- **Mouse turn onset** is not stored; all "turn onset" axes are arrival at the arm end.
- **Tail stability.** Only 44% of mouse TD neurons are in the TD quarter again on the other trial half (TI 69%;
  macaque 62% and 76%); a neuron tuned in one task only gets an index whose side is set by noise in the other task.
- **Macaque subsets** (TI vs TD) come from 13 sessions of Monkey S only.

## Decisions taken with Akhil (2026-10-11) and deviations

See `RUNLOG.md`: 14 choices fixed before any result, the deviations logged after the 2-session smoke test, the
decisions at the first stop (mouse anchor, choice epoch as the AM3 window, the replacement of P8, direction × step-type
residuals in AM4, backward-step trials for P4, one trial split), and what changed after the full run.
