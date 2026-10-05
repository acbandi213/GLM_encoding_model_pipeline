# Pre-registration — task identity and CCGP(task) in TI vs TD neurons

Committed 2026-10-04, after Phase 0 (inventory: counts only) and Phase 1 (gate: choice transfer only), before any
task-decoding or CCGP(task) number of this analysis was computed. Sections 1–4 are the task prompt verbatim. Sections
5–9 fix how each item is computed, who enters, what the data force us to change, and what was already known. Any later
change is appended to section 10 with the date and the reason, and both versions are reported.

Species are analysed separately and never pooled. TI = task-invariant, TD = task-dependent: the top and bottom
quartiles of a continuous index (snCCGP), not cell types.

## 1. Primary tests (verbatim)

- P1 (mouse): CCGP(task) across turn, correct trials, decision window (−2 to −1 s before turn). TD vs TI, and TD vs tuning+activity-matched-to-TD.
- P2 (FEF): CCGP(task) averaged over all 70 splits of the 8 directions into 4 train / 4 test, window ±50 ms around movement onset. TD vs TI, and TD vs tuning+activity-matched-to-TD.
- P3 (drift): P1 and P2 repeated with block-held-out cross-validation; the effect must survive.
- P4 (mechanism): which per-neuron component (baseline shift, gain change, sign flip) accounts for single-neuron CCGP(task).
- P5 (definition): P1 and P2 repeated with offset-invariant TI′/TD′ labels.

## 2. Predictions (verbatim)

- Mouse: TD > TI on CCGP(task) across turn if TD task effects keep their sign across turns (baseline shift or multiplicative gain); TD ≈ TI if they do not.
- FEF: TD ≥ TI on the 70-split average and on leave-one-direction-out; on the hemifield split (train one hemifield, test the other) TD at or below chance, mirroring the TD-only 0.32 for direction.
- Task decoding (not CCGP): TD > TI in cue/decision epochs; TD ≈ TI in pre-stimulus and ITI unless TD neurons carry an additive context signal.
- Any TD advantage on CCGP(task) is expected to come mainly from baseline shifts (P4) and to shrink with offset-invariant labels (P5). How much it shrinks is the result.

## 3. Definitions (verbatim)

- **Groups** (per session, within the choice/direction population, size n = min(n_TI, n_TD), 50 draws for random sets): TI, TD, random, tuning+activity-matched to TI, tuning+activity-matched to TD (nearest neighbor without replacement on label-half within-task |d′| and on mean activity; report match quality). Reference pools at the same n: GLM context class; non-choice neurons at random.
- **Decoder:** the pipeline's linear decoder, same regularization for all groups. For CCGP the intercept is fixed from training (Bernardi 2020).
- **Balancing:** subsample to equal trials per condition within each train and test set; 20 subsampling repeats, averaged.
- **CV for within-condition task decoding:** (a) 5-fold stratified on trials; (b) block-held-out: train on all blocks but one pair (one block of each task), test on the held-out pair, rotate. (b) is primary for anything involving task.
- **Task decoding:** within-dichotomy accuracy for task with all conditions in both train and test, balanced.
- **CCGP(task):** train the task decoder on a subset of non-task conditions, test on held-out conditions, average over directions/splits. Also report normalized CCGP = (CCGP − 0.5) / (task decoding − 0.5).
- **XOR (mouse, correct trials):** {V-L, A-R} vs {V-R, A-L}; reported alongside task.

## 4. CCGP(task) splits (verbatim)

| Species | Split | Train → test | Status |
|---|---|---|---|
| Mouse | across turn (correct) | turn-L → turn-R and reverse | primary (P1) |
| Mouse | across cue side (with errors) | cue-L (correct L + error R) → cue-R | secondary; sessions with ≥ 10 trials per cell |
| Mouse | across outcome | correct → error, turns balanced | secondary; same rule |
| FEF | 70 splits 4 vs 4 | 4 directions → other 4 | primary (P2) |
| FEF | leave-one-direction-out | 7 → 1, averaged over 8 | secondary |
| FEF | hemifield | left 3 (135/180/225) → right 3 (315/0/45) and reverse | secondary |
| FEF | by angular distance | CCGP(task) vs mean angle between train and test directions (from the 70 splits) | secondary panel |
| FEF | across outcome | correct → incorrect | only if counts allow |
| Both | ITI / pre-stimulus | across previous choice (mouse turn; FEF hemifield) | secondary |

## 5. How each item is computed (fixed now)

**Unit of computation.** The paper's 10 interleaved label / decode splits × both directions = 20 units per session
(`make_halves`, seeds 0–9). TI / TD classes, tuning strength and activity come from the label half; every decoder is
trained and tested on the decode half. A session's value is the mean over its units that pass the floors of section 6.
The session is the unit of every test.

**Classes.** The paper's rule: pooled quartiles of snCCGP over all sessions of the species, per split and half
(`comp_labels`, reused). The cuts quoted in the prompt (mouse 0.644 / 0.500, FEF 0.570 / 0.464) are the all-trial cuts;
the label-half cuts are 0.646 / 0.490 and 0.573 / 0.461 on average.

**Neuron sets**, each of size n = min(n_TI, n_TD) of that label half, 50 draws:
- TI, TD: n neurons of the class (the whole class when it has n neurons).
- random: n neurons of the choice / direction group.
- matchTI, matchTD: for each drawn class neuron one group neuron outside the class, nearest neighbour without
  replacement (targets in random order, as `a0_tuning.nn_pairs`) in two dimensions: label-half tuning strength (mean
  over the two tasks of |d′| for turn / hemifield) and label-half activity, each z-scored over the group neurons of the
  session. Activity: mouse, mean raw ΔF/F in the decision window; FEF, mean firing rate in the movement window; both as
  the mean of the four task × turn (hemifield) cell means. Match quality = standardised mean difference of each
  feature and the mean snCCGP of the matched set, per session.
- context: n neurons of the GLM context class outside the group (mouse: Visual and Audio classes; FEF: Context class).
  non-choice: n responsive neurons outside the group. A session without n such neurons is skipped for that pool.

**Responses.** Mouse: the pipeline response (ΔF/F minus the mean of the previous trial's last 15 frames, × 100,
smoothed; the signal snCCGP is defined on), averaged over trial frames 75:90 = −2..−1 s before ITI start (the Fig. 2
decision window; ITI start is about 0.3 s after the turn, and no turn-onset frame is stored). FEF: spike counts −50..+50
ms around movement onset. Every neuron is z-scored over all decode-half trials that enter the analysis, without labels
(`decoders.zpool`); a per-task z-score is never used because it removes the task effect.

**Decoder.** The pipeline's coding-direction rule (`decoders.cd_rule`, the rule of `cd_decode`): weights = difference
of the two class means, unit norm; threshold = midpoint of the two class-mean projections on the training trials. No
regularisation for any group. The threshold is never re-estimated on test conditions.

**Balancing.** For each neuron draw, 20 trial subsamples without replacement with the same number of trials in every
condition cell (the smallest cell), within the training set and within the test set. Accuracies are balanced over the
two classes and averaged over the 20 subsamples and the 50 draws.

**Task decoding.** (a) 5-fold: the balanced tensor, fold = position mod 5 after random ordering
(`decoders.within_dichotomies`). (b) block-held-out: a block is a run of one task in time. For every pair (one block
of each task) the decoder is trained on the balanced trials of all other blocks and tested on the balanced trials of
the pair; the value is the mean over pairs. Cells: mouse task × turn; FEF task × direction.

**CCGP(task).**
- P1, mouse: train task 1 vs task 2 on turn-L correct trials, test on turn-R correct trials, and the reverse; mean.
- P2, FEF: for each of the 70 splits of the 8 directions into 4 + 4, train saccade vs pursuit on the 4 training
  directions, test on the other 4 (each split's complement is another of the 70); mean over the 70.
- Leave-one-direction-out: train on 7, test on 1, mean over the 8. Hemifield: train on 135 / 180 / 225°, test on
  315 / 0 / 45°, and the reverse.
- Angular distance: for each of the 70 splits, the mean circular distance between every training and every test
  direction (90°–124°); CCGP(task) is averaged over the splits at each distance. Because that range is narrow, a
  one-direction → one-direction version (56 ordered pairs, 45°–180°) is shown next to it and marked exploratory.
- Block-held-out CCGP(task) (P3): the training conditions are taken from the training blocks and the test conditions
  from the held-out pair; mean over pairs.
- Normalised CCGP = (CCGP − 0.5) / (5-fold task decoding on the same trials − 0.5), per session after averaging;
  undefined when the denominator is below 0.02.
- XOR (mouse, correct trials): 5-fold accuracy of {V-L, A-R} vs {V-R, A-L} on the same tensors.

**Secondary versions of P1** (same sets, same trials): the pipeline's `fig3f` label window; raw ΔF/F in the decision
window (keeps tonic offsets and slow drift).

**P3, drift.** Mouse: P1 with block-held-out CV on the eligible sessions, next to the trial-shuffled P1 on the same
sessions. The effect survives if TD − TI (and TD − matchTD) keeps its sign and its 95% CI excludes 0. FEF: only two
sessions alternate (section 7); their block-held-out values are listed per session without a test, and the FEF verdict
rests on the two nulls below, which run in every session.
- Pseudo-task null: the task-label sequence is shifted circularly in time by about half a block (100 shifts, drawn
  uniformly between 0.4 and 0.6 of the session's mean block length, both directions), which gives block-structured
  labels unrelated to the task. Task decoding and CCGP(task) are recomputed for TI and TD. Reported: observed minus
  pseudo-task per set, and TD − TI under pseudo-task labels.
- Within-block null: early vs late half of every block, same decoder, balanced over turn / direction, next to task
  decoding in the same sessions.
- Alternation test (sessions with ≥ 2 blocks of each task), per neuron, decode half: response in the primary window
  regressed on task, trial time (linear trend), running speed (mouse) and turn / hemifield, on trials (block means leave
  0–2 residual degrees of freedom with 4–6 blocks). Newey–West errors (10 trials). Reported: fraction of TI and TD
  neurons with a task coefficient significant at FDR 0.05 within session, with and without the trend term.
- Covariates: running speed in the window (mouse); fixation eye position and microsaccade rate (FEF) regressed out of
  the responses before decoding; both versions reported. The FEF covariates need the raw-file extraction of section 7.

**P4, per neuron** (decode half; classes and snCCGP from the label half; one value per neuron and unit).
- Mouse, correct trials: tuning_t = R_t − L_t, mean_t = (R_t + L_t) / 2; baseline shift = (mean_V − mean_A) / pooled SD;
  gain = |tuning_A| / |tuning_V|; sign agreement = sign(tuning_V · tuning_A).
- FEF: per task r(θ) = b + a·cos(θ − θ_pref) by least squares on the 8 direction means (von Mises as a check);
  baseline shift = (b_sac − b_pur) / pooled SD; gain = a_pur / a_sac; rotation = Δθ_pref.
- Single-neuron CCGP(task): the fixed-threshold rule of snCCGP applied to task (mouse: threshold and sign from V vs A on
  turn-L trials, tested on turn-R, and the reverse; FEF: mean over the 70 direction splits), balanced accuracy.
- Task-sign consistency: mouse, whether the sign of the task effect agrees across turns; FEF, the fraction of the 28
  direction pairs in which it agrees.
- Each quantity against snCCGP: 20 quantile bins with 95% CIs, LOWESS, cuts marked; within-session Spearman with a
  hierarchical-bootstrap CI.
- Regression: single-neuron CCGP(task) on |baseline shift|, |log gain| and sign agreement (FEF: |rotation| in place of
  sign agreement), z-scored, random intercept per session, for TI, intermediate and TD separately. Absolute values are
  used because a shift or a gain change in either direction has the same consequence for a fixed threshold. Reported:
  each coefficient with its CI and the drop in marginal R² when it is removed.

**P5, offset-invariant labels.** Each neuron's label-half responses are z-scored within task (`zctx`), snCCGP is
recomputed with the same fixed-threshold function, and TI′ / TD′ are the same pooled quartiles. Reported: the fraction of
TD that stay TD′ and of TI that stay TI′; the same with centring only (no rescaling), to separate offset from gain; the
fraction of original TD that are baseline-shift neurons, defined on the label half as same-sign tuning in the two tasks
and |mean_V − mean_A| larger than half the mean of |tuning_V| and |tuning_A| (the condition under which a fixed
threshold fails although the preference is the same). P1 and P2 are then repeated with TI′ / TD′ and sets matched to them.

**Fig. 4 intercept check.** The Fig. 4 decoder is already fed per-task z-scored responses (inventory, item 6), so the
three-point across (TD / random / TI) is reported three ways on the same neuron draws: per-task z-score as published;
pooled z-score with the Task 1 intercept fixed; pooled z-score with the intercept moved to the projection of the Task 2
grand mean (label-free). The first two already exist (section 8).

**Time-resolved (secondary).** Mouse: raw ΔF/F (the previous-trial subtraction of the pipeline response would remove a
tonic task signal), 5-frame windows stepped by 3 frames, locked to trial start, stimulus onset and ITI start, through
the first 4.9 s of the ITI. FEF: 100-ms windows stepped by 25 ms, locked to target and movement onset; fixation onset
and ITI once extracted. Sets TI, TD, both matched sets, context class; 10 neuron draws × 5 trial subsamples per window
(reduced for runtime; fixed here). Task decoding with 5-fold CV in every session and block-held-out CV in the eligible
ones. CCGP(task) across the upcoming turn / hemifield from stimulus / target onset on, and across the previous choice
before it and in the ITI (pre-stimulus windows: the previous trial's turn / hemifield, same block; ITI windows: the
turn just made). Cross-temporal task decoding (train at t, test at t′; TI, TD, context; 5-fold; every second window).

**Statistics.** Paired Wilcoxon signed-rank across sessions; hierarchical bootstrap (animals, then sessions; with two
monkeys, sessions within monkey), 10,000 resamples, for 95% CIs; per-animal means for every primary comparison. Primary
contrasts: TD − TI and TD − matchTD on P1 and on P2, two-sided, α = 0.05, no correction across the two. Everything else
is reported with the same statistics and labelled secondary or exploratory. All sets appear in every panel; negative
results are reported.

**Runtime rule (from the prompt).** If the projected laptop runtime exceeds 2 h: neuron draws 50 → 25, then the 70
splits → a fixed random 35 (seeded). Any such cut is logged in section 10 before the full run.

## 6. Session inclusion rules (from the Phase 0 counts)

| analysis | rule, applied per unit; a session enters with ≥ 1 passing unit | sessions |
|---|---|---|
| P1, mouse | n ≥ 6; ≥ 8 correct trials in each task × turn cell of the decode half | 34 of 39 (7 mice) |
| P2, FEF | n ≥ 6; ≥ 4 trials in each task × direction cell of the decode half | 17 of 26 (15 S, 2 Y) |
| block-held-out, mouse | P1 rule; ≥ 2 blocks of each task; a pair can be held out when each of its blocks has ≥ 4 correct trials per turn in the decode half and the other blocks leave ≥ 8 per task × turn | 15 (4 mice) |
| block-held-out, FEF | P2 rule; ≥ 2 blocks of each task; ≥ 4 trials per direction in each held-out block (decode half: 0145a ≥ 12, 0146a ≥ 6) | 2 (0145a, 0146a) |
| across cue side, across outcome (mouse) | ≥ 10 trials in each of the 8 task × cue × turn cells of the decode half | 1 |
| previous-choice split | ≥ 8 trials per task × previous-choice cell of the decode half; mouse: previous trial in the same task block; FEF: hemifield of the previous stored (correct) trial of the same block | 36 mouse; all FEF sessions that pass the P2 size rule |

Excluded from P1: IS-2-1L_2025-03-20, IS-2-1L_2025-04-02, KO-6-00_2026-03-23 (fewer than 8 correct trials in a cell);
KA-1-00_2026-01-08, KO-6-00_2026-03-12 (n < 6). Reference pools need n neurons in the pool (context class: 26 mouse
sessions). No session is removed for any reason other than these counts.

## 7. Changes forced by the data (decided before any result)

1. **Decision window.** "−2 to −1 s before turn" = trial frames 75:90, −2..−1 s before ITI start (no turn-onset frame).
2. **Error-trial splits, mouse.** One session meets the ≥ 10-per-cell rule, so the across-cue-side and across-outcome
   splits cannot be tested as written. They are run (i) under the written rule, reported for that one session, and
   (ii) with a floor of 5 per cell (9 sessions, 5 mice), labelled exploratory.
3. **Block-held-out CV, FEF.** 24 of 26 sessions have one block of each task; task and time are confounded there. P3
   for FEF is two sessions listed individually plus the pseudo-task and within-block nulls.
4. **Alternation test** on trials rather than block means (section 5).
5. **FEF 90° / 270° trials** were never in a label or decode half. They are assigned to halves at random within
   task × direction (seeded) and used for decoding only.
6. **FEF across outcome** is not run: incorrect trials are aborted attempts and are not stored.
7. **FEF ITI, fixation onset, eye position and microsaccades** exist only in the raw session files and need a new
   extraction. They enter the time-resolved panel and the covariate control; nothing primary depends on them.
8. **Matched sets** are two-dimensional (tuning strength and activity), which is new; earlier analyses matched on
   tuning strength only.

## 8. What was already known when this was written

- CCGP(task) across turn / hemifield and 5-fold task decoding for TI, TD and random sets, in the `fig3f` / movement
  window, all trials, trial-shuffled balancing (`analysis/reuse_separation`, 2026-10-02): mouse CCGP(task) TI 0.551 vs
  TD 0.662 (n = 35, p = 1.8e-8), task decoding 0.675 vs 0.761; FEF CCGP(task) 0.540 vs 0.548 (n = 17, n.s.), task
  decoding 0.857 vs 0.834. **The direction of P1 for TD vs TI was therefore known**, under a different window, with
  error trials included and without matched sets. P2 on eight directions had not been computed.
- Task decoding from size-matched sets and single neurons (`analysis/ti_td_profile`, 2026-10-03): mouse TD above
  tuning-matched by +0.037; FEF pre-target task accuracy 0.69–0.77 in every set.
- Choice transfer with and without per-task centring (gate engine): mouse TD / random / TI 0.549 / 0.795 / 0.917 pooled
  vs 0.549 / 0.808 / 0.908 per task; FEF 0.377 / 0.568 / 0.731 vs 0.322 / 0.591 / 0.778.
- Not known: anything on matched sets for CCGP(task), block-held-out CV, the nulls, the decision window, correct trials
  only, the 8-direction splits, the per-neuron decomposition, TI′ / TD′.

## 9. Smoke test

After this file is committed the engine is run on two sessions per species (mouse IS-2-1L_2025-03-10 and
KO-5-1L_2026-03-05; FEF 0136a and 0145a) to check the code and to project the runtime. Those sessions stay in the
analysis. Nothing in sections 1–7 is changed on the basis of the smoke-test numbers; only the runtime rule may be applied.

## 10. Amendments

**2026-10-04, after the smoke test.** Akhil set this design aside: the goal is narrower (do TD neurons hold more than
choice information?) and is addressed by task-type decoding in the sensory period, TD against size-matched TI and against
random neurons of the whole population. P1–P5 were not run. The only numbers computed under this pre-registration are the
smoke-test values for four sessions (`results/smoke/`), which are not results. The replacement analysis is in
`SENSORY_TASK_DECODING.md`; it was not pre-registered, and the direction of its mouse TD-vs-TI comparison was already
known from 2026-10-03 (section 8).
