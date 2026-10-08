# Predictions — networks with built-in TI / TD / mixed units (Stage 1)

Written and committed before any network was trained (2026-10-07). Nothing below is changed after training;
`SUMMARY.md` reports each item as met or not met.

## Definitions taken from the paper notebooks (the notebooks win)

All decoding and labelling uses the paper's own functions, imported (not copied) through
`analysis.nulls_labelfree.reuse.function_namespace()` (setup_population.py + Fig4_composition.ipynb, source hashes
recorded in every result file), `analysis.sn_ccgp` and `analysis.reuse_separation.lib.decoders`.

- **snCCGP per unit** (`sn_ccgp._decode_matrix`, method `fast`): for each unit, a nearest-centroid threshold decoder
  (threshold = midpoint of the two class means on the training trials, sign = sign of the class-mean difference).
  `sn_within` = mean over the two tasks of the 5-fold stratified within-task accuracy; `snCCGP` = mean of
  (train task 1 -> test task 2) and (train task 2 -> test task 1) with the training task's threshold applied unchanged to
  the test task. Signed, never folded around 0.5. All trials of the half, labelled by the network's own choice (errors included).
- **TI / TD labels** (`comp_labels`): snCCGP computed on the label half of a split; cuts = pooled quartiles of snCCGP
  (`PROP_TI = PROP_TD = 0.25`) over all finite-snCCGP group units, per split half; TI = top quartile, TD = bottom
  quartile. Pooling is over the "sessions" of one species; here the analogue of a species is one condition
  (task pair x composition x lambda x loss variant), so cuts are pooled over its 10 seeds.
- **Splits** (`make_halves`, `SPLITS`): 10 interleaved label / decode halves (seeds 0-9), balanced within every
  (task x choice) cell; labels from one half, every decoder trained and tested on the other half; both directions.
- **Within / across choice decoding** (`cd_decode`, `COMP_NORM = 'zctx'`): per-task z-score; weights = difference of
  class means, unit norm; threshold = midpoint of the class-mean projections on the training trials; within = 5-fold
  `StratifiedKFold(shuffle, random_state=42)` inside each task, averaged over tasks; across = train on all trials of one
  task, test on the other, both directions averaged (= CCGP(choice), the Fig. 4 across number).
- **XOR / task / choice decoding** (`decoders.within_dichotomies`): pooled z-score; balanced four-condition tensor
  (m = smallest condition count per decode half); conditions 0 = T1-L, 1 = T1-R, 2 = T2-L, 3 = T2-R;
  choice = {T1-L, T2-L} vs {T1-R, T2-R}; task = {T1-L, T1-R} vs {T2-L, T2-R}; **XOR = {T1-L, T2-R} vs {T1-R, T2-L}**;
  5-fold with all four conditions in train and test; 50 balanced draws.
- **Removal** (`ablation_job` and the XOR-removal engine): from the whole group, remove every TI (or TD) unit; compare with
  removing the same number of random group units (10 draws); report class removal minus random removal for within,
  across (cd_decode) and XOR (within_dichotomies). Subsets (three-point) use n = min(n_TI, n_TD) >= 6.
- **Group.** In the data the group is the GLM lesion "choice" / "direction" class. The network has no GLM; the group is
  every unit with `sn_within >= 0.55` on the full test session (choice-tuned in the decision window) and non-zero
  activity. This is the one definition that has no notebook counterpart.

### Where the prompt differs from the notebooks

1. The prompt lists an `sn_within >= 0.55` filter among the TI / TD labelling rules. In `Fig4_composition.ipynb` the
   TI / TD labels are pooled quartiles over all finite-snCCGP group neurons with **no** `sn_within` gate. The 0.55 value
   appears only as `DEC_MIN_WITHIN` / `MIN_WITHIN` (Fig. 2, Fig. 3: the generalisation index is undefined below it) and as
   the histogram gate of the lesion-class notebook. Here 0.55 is used to define the group (above), and the quartile cuts
   inside the group follow the notebook (no second gate).
2. Data values for the comparison figure come from the notebooks' own pipeline (`analysis/xor_removal/results/sessions.csv`,
   full group, all trials, session means), not from the slides: mouse within 0.922 / across 0.873 / XOR 0.636 / task 0.828;
   macaque within 0.878 / across 0.647 / XOR 0.767 / task 0.955. Removal minus random removal: mouse -TI across -0.096,
   within -0.058, XOR +0.002; -TD across +0.024, within +0.016, XOR -0.013; macaque -TI across -0.204, within -0.034,
   XOR +0.006; -TD across +0.113, within -0.012, XOR -0.043. snCCGP fraction below 0.5 (interleaved split 0, both halves):
   mouse 0.279 (0.182 at sn_within >= 0.55), macaque 0.428 (0.376).

## Model and tasks (fixed before training)

- Rate RNN, N = 200, tau = 100 ms, dt = 20 ms (alpha = 0.2), ReLU rates, private Gaussian noise on every unit's input
  current, linear readout; Adam, BPTT, L2 on rates and weights; 10 seeds per condition; the network is the unit of replication.
- Pools: every unit is TI or TD at initialisation, fraction `f_TI` in {1.0, 0.5, 0.0}; plus an unconstrained network.
  Constraint on the decision-window choice selectivity s_t = mean rate(right) - mean rate(left) in task t (labels = the
  correct side of the trial): TI penalty (s1 - s2)^2 / (s1^2 + s2^2 + eps); TD penalty relu(s1 s2) / (|s1||s2| + eps);
  loss = task MSE + lambda * mean constraint over constrained units. Three lambda values, set by a 2-seed pilot so that the
  smallest is expected to fail the manipulation check and the largest to pass it; all three are reported.
- Input noise (per task pair, one value per task) is set by a pilot of the unconstrained network so that it reaches about
  90 % correct; the predictions below do not depend on the exact value.
- Mouse-like (amended by Akhil on 2026-10-07 before any mouse-like network was kept; the first version, pre-cue 300 ms /
  cue 500 ms / delay 500 ms / decision window = last 300 ms of the delay, was discarded together with its pilot runs):
  pre-cue 200 ms, cue on for 1000 ms until turn onset, response 300 ms; one L/R output; decision window = 600 to 300 ms
  before turn onset, while the cue is still on (the analogue of the data's window at a shorter trial).
- Monkey-like: fixation 300 ms; saccade task: target at +1 / -1 for a 500 ms delay, fixation off, movement onset 100 ms
  later, saccade head steps to the target side; pursuit task: at fixation off the target steps to the side opposite the
  motion and ramps at constant velocity, pursuit head follows the motion direction. Decision window = 100 ms centred on
  movement onset. Default loss: the head not used in the current task must stay at zero; variant: masked loss.

## Pre-registered criteria

- **Criterion** for "trials to criterion": choice accuracy >= 0.85 (the noise is tuned for ~0.90) on three consecutive
  evaluations of a fixed 512-trial validation set (evaluated every 50 iterations), both task pairs. For the monkey-like
  pair accuracy is scored on the head used by the current task.
- **Manipulation check** (every constrained network; a failure is reported, never dropped): among group units, the median
  snCCGP of TI-pool units must be >= 0.60 and the median snCCGP of TD-pool units must be <= 0.52, each pool with >= 10
  group units (only the pools present in that network are tested).
- **"Learns faster"** is only claimed after comparing learning curves at matched lambda and against the unconstrained
  network, because the constraint loss itself slows learning.
- **Capacity control**: TD-only is rerun at N = 400.
- TI and TD are imposed pools, not cell types or classes; no output uses those words.

## Predictions

1. **TI-only**: high across-task decoding, XOR at chance (<= 0.55). Solves the mouse-like task as well as any network.
   In the monkey-like task with the unused head held at zero it performs worse than the mix; with the masked loss it does fine.
2. **TD-only**: XOR high, across-task decoding at or below chance. Solves both task pairs but learns more slowly than
   TI-only on the mouse-like pair (at matched lambda).
3. **Mix (f_TI = 0.5)**: across-task and XOR both above chance. Removal reproduces the data pattern: remove TI -> across
   falls, XOR unchanged; remove TD -> XOR falls, across rises.
4. **TD units lose tuning in the mouse-like pair** (snCCGP near 0.5, sn_within in the other task near 0.5) **and reverse
   it in the monkey-like pair** (snCCGP below 0.5), because target position reverses sign between saccade and step-ramp pursuit.
5. **Unconstrained**: a continuum of snCCGP; lower across-task and higher XOR decoding in the monkey-like pair than in
   the mouse-like pair.
6. **Expected null**: on the base mouse-like task the mix has no advantage over TI-only in learning speed or final
   accuracy. The advantage of the mix is expected only in Stage 2 (conflict).

## Amendment v2 (2026-10-07, before any v2 network was trained)

Akhil's requirement after v1: a network type must give the same snCCGP distribution in both species; TI-only and TD-only pure; mix = two
equal pools; lambda fixed for every network and never tuned on results. Decisions: TD = reversal; monkey-like decision window = 300 ms
centred on movement onset (15 steps, like the mouse-like window); the constraint pins sign and magnitude.

Constraint v2 ("pinned", `constraint_mode: pinned`): per unit and task, d'_t = (mean_R − mean_L) / sqrt(0.5 (var_R + var_L) + 1e-4) on the
decision-window mean rates, labels = correct side. Each unit has a fixed preferred side pref ∈ {+1, −1} (balanced within each pool).
Targets: TI (pref d*, pref d*); TD (pref d*, −pref d*); d* = 1.5. Penalty per unit [(d1 − t1)² + (d2 − t2)²] / (2 d*²), averaged over
constrained units, lambda = 1.0 for every constrained network. Grid v2 = unconstrained, TI-only, mix (100 / 100), TD-only, 10 seeds, both pairs.

Acceptance criteria (each reported met / not met; nothing is tuned after the fact):
1. Species equality: for TI-only and TD-only, pooled snCCGP of group units over the 10 networks: |Δ median| ≤ 0.03 and two-sample KS
   statistic ≤ 0.10 between the pairs; the same for the TI and TD pools of the mix.
2. TI-only: XOR ≤ 0.55 and across ≥ within − 0.03, both pairs.
3. TD-only: across ≤ 0.35 and XOR ≥ 0.75, both pairs.
4. Mix: across ≥ 0.75 and XOR ≥ 0.75, both pairs; pools 100 / 100; removal pattern as in v1.
5. Manipulation check per network: median snCCGP of TI-pool units ≥ 0.60 and of TD-pool units ≤ 0.40.
6. Task accuracy of each constrained type within 0.03 of the unconstrained network in the same pair.
The convergence pilot (seeds 0-2 of TI-only and TD-only, both pairs) only checks that the penalty has converged by 3000 iterations; if
not, the remedy is more iterations or a constraint ramp, never lambda.

### Amendment v2.1 (2026-10-07, after the v2 convergence pilot, before the full v2 run)

The pilot (TI-only and TD-only, 3 seeds, both pairs) converged (d' 1.3-1.4 of 1.5, manipulation check 12 / 12) but the two species'
distributions differed (TI median 0.78 vs 0.73, TD 0.23 vs 0.28; KS 0.30-0.43) although per-unit d' and within-task accuracy were equal.
Cause: the pipeline applies the training task's midpoint threshold to the test task, so a task main effect (mean-rate shift between the
two tasks in the window) lowers cross-task accuracy without changing tuning; the monkey-like inputs produce such shifts, the mouse-like
cues do not. Fix: the pinned constraint also drives the task main effect b = (mean task 1 − mean task 2) / pooled within-side SD to 0
for every constrained unit (penalty term b² / (2 d*²)); lambda unchanged at 1.0. TI and TD definitions unchanged. The acceptance criteria
of amendment v2 stand. The pilot networks were discarded with the run they belonged to.

### Amendment v2.2 (2026-10-07, monkey-like task made closer to the real task; before the monkey-like rerun)

v2.1 result that prompted it: the unconstrained monkey-like network is reversed (across 0.43; 55 % of units below 0.5) where FEF is at
0.65, because the two-head task gives no reason for a shared movement-direction code and every pursuit trial has a backward step.
Changes (config flags; p_forward = 0, shared_readout = False reproduce the earlier task):
1. Shared eye-direction output: a third head that must carry the movement direction (+-1 after onset) in BOTH tasks, next to the
   saccade and pursuit heads (unused task head still held at zero). Choice = sign of the shared head.
2. Pursuit steps forward or backward with equal probability (Monkey S has both; Monkey Y backward only); recorded per trial.
Input noise re-calibrated so the unconstrained network is near 0.90 (value in configs/base_monkey_like.yaml).
Predictions: the unconstrained monkey-like network's across-task decoding rises above chance toward the data (0.65) and its snCCGP
distribution becomes a mixture with a smaller fraction below 0.5 (data 38 %); its saccade code transfers to pursuit better on
forward-step than on backward-step trials (data 0.75 vs 0.52). The constrained types are predicted unchanged (criteria of amendment v2).
Mouse-like networks are untouched. The v2.1 monkey-like networks are kept in results_v2/_monkey_like_v2.1_twohead for the record.

### Amendment v3 (2026-10-07, before the run)

v2.2 showed the 50 / 50 mix at chance on across-task decoding in both pairs (exact cancellation of two equal-strength pools). Two mixes
are added, identical in both species, everything else fixed (lambda 1, pinned constraint, v2.2 tasks): **mix 75/25** (150 TI / 50 TD) and
**graded** (each unit's task-2 target = gmul × task-1 target with gmul = 2 Beta(2,1) − 1, i.e. a continuum from full reversal to full
invariance with 25 % of units negative; pool = sign of gmul, manipulation check reported but not required).
Predictions: (a) mix 75/25 has across clearly above chance (≥ 0.65) in both pairs with XOR still ≥ 0.75; (b) graded has across above chance
and an snCCGP distribution that is a continuum rather than two spikes, closer in shape to the data than any two-pool mix; (c) in both,
removing the snCCGP-labelled TI units lowers across and removing the TD units lowers XOR, as in the data; (d) task accuracy unchanged.

## Stage 2 — pre-registration (2026-10-07, before any Stage 2 training)

Hypothesis (Akhil): networks trained without a constraint learn a new, more demanding task better than TI-only or TD-only networks.
Networks: every Stage 1 v2 type (unconstrained, TI-only, mix 50/50, mix 75/25, graded, TD-only), both pairs, 10 seeds each, loaded unchanged
(the one new input column, the pro / anti rule, starts at zero so iteration 0 of Stage 2 equals the end of Stage 1).

Task (`tasks_stage2.py`): pro / anti remapping. Same trials, noise and windows as Stage 1 plus a rule input (+1 pro: respond toward the
relevant cue, as in Stage 1; −1 anti: respond away from it). 8 cells = task x cue side x rule. Held-out design: anti trials of task 1
(auditory / pursuit) are never trained (cells 5, 7); the anti operation learned on task 0 must transfer to task 1.
Zero-shot check (done, mix seed 0-1): pro 0.84 / 0.85, anti 0.09 / 0.17 — the networks apply the pro mapping to anti trials, as expected.
A conflict task (both cues present, rule selects one) was built first and found to be solved zero-shot by every type (incongruent trials
0.88-0.93 mouse-like, 0.81-0.82 monkey-like): Stage 1 with noise on every channel already installs rule-based gating, so conflict is
not a new demand. It is kept as a reported result, not a Stage 2 test.

Protocols: frozen (recurrent weights fixed, input and readout weights trained; tests whether the Stage 1 representation already supports
the remap), constrained (continued training, each type keeps its Stage 1 constraint; the biological case), released (continued training,
no constraint for anyone; separates format from freedom). 2000 iterations, batch 128 over the training cells, Adam 1e-3, lambda 1.
Measures: accuracy on trained cells vs training trials (trials to criterion 0.85), final accuracy on trained, pro, anti and held-out cells,
and after Stage 2 the Stage 1 decoding panels on pro trials and on anti trials separately.

Predictions:
P1 (hypothesis as stated): under continued training (constrained and released) the unconstrained network reaches criterion on the anti
   mapping in fewer trials and with a higher asymptote than TI-only and TD-only; the mixes lie between.
P2 Under the frozen protocol TI-only is the worst on anti trials: pinned same-sign tuning in the window leaves no reversed choice
   direction for the readout to use. TD-only and the mixes are better than TI-only; unconstrained is at least as good as the mixes.
P3 Held-out transfer (anti learned on task 0, tested on task 1) is above chance only for networks whose choice code is shared across tasks
   (TI-only, mixes, unconstrained in the mouse-like pair); TD-only fails it in both pairs; the monkey-like unconstrained network is weaker
   than the mouse-like one because its across-task code is weaker (0.65 vs 0.84).
P4 Released TI-only and TD-only improve over their constrained versions but remain slower than the unconstrained network over 2000
   iterations; if they catch up fully, the Stage 1 constraint, not the representation, was the handicap, and P1 is not supported as a
   claim about format.
P5 Expected null: pro-trial accuracy stays at the Stage 1 level (~0.88) for every type and protocol.

## Stage 2b — shattering dimensionality (2026-10-07, before the run)

Goal (Akhil): a test on which the unconstrained network is expected to win, for a stated reason. The reason: its units have mixed selectivity
on a continuum and carry task identity in the window, whereas every constrained unit is pinned to one of two tuning profiles with the task
main effect forced to 0. A richer representation supports more arbitrary new readouts (Rigotti et al. 2013; Bernardi et al. 2020).

Test 1 (no training; existing Stage 1 sessions): shattering dimensionality over the four Stage 1 conditions (task x cue side) = mean
5-fold accuracy of the 3 balanced dichotomies (choice, task, XOR), already in the decode tables.
Test 2 (readouts only): the Stage 2 frozen-protocol networks (recurrent weights never changed; input and readout weights learned the pro /
anti rule) run on all 8 cells of the pro / anti task (task x cue x rule), 100 trials per cell; decision-window mean rates, pooled z-score,
balanced tensor; every one of the 35 balanced dichotomies of the 8 cells decoded with the paper's coding-direction rule in 5 folds.
Shattering dimensionality = mean accuracy over the 35; also the fraction of dichotomies above 0.75. Same for the released networks.
Predictions: unconstrained > graded ≥ mix 75/25 ≥ mix 50/50 > TD-only > TI-only on both tests and in both species; the unconstrained
network's advantage is largest on dichotomies that need task identity (the constrained task-main-effect pin is a known contributor and is
reported separately: SD restricted to dichotomies orthogonal to task identity).
Falsifier: if the mixes shatter as well as the free network, the free network's continuum confers no extra representational richness.

### Stage 2b companion: task-bound conjunctive mapping (pre-registered 2026-10-07, before the run)
Task `*_taskanti`: respond toward the cue in task 0 and away from it in task 1, no rule input (cells 0, 2, 5, 7 of the pro / anti design;
the response is XOR(task, cue side)). Protocols frozen / constrained / released, 2000 iterations, all six types, both pairs.
Predictions: TI-only is the worst under every protocol (its window representation has no task x cue conjunction; under the constrained
protocol it cannot acquire one); TD-only and the mixes learn it (their reversed tuning is this conjunction); the unconstrained network is
at least as good as the mixes and better than TI-only. This test separates "has a conjunctive code" from "does not"; it is not expected
to single out the unconstrained network from the mixes.

## Stage 3 — rule inferred from feedback (pre-registered 2026-10-08, before the run)

Task (`tasks_stage3.py`): episodes of 32 trials with the hidden state carried across trials; the rule switches in blocks of 12-20 trials with
no rule input; a feedback channel (+1 correct / -1 error for the network's own previous response, 200 ms at trial start) is the only rule
information. Mouse-like: both cues present, rule = which modality to follow, context channel 0. Monkey-like: saccade / pursuit cued as in
Stage 1, rule = pro / anti. Protocols: constrained (Stage 1 constraint kept; task = rule for the mouse-like pair, movement for the monkey-like
pair) and released. 250 iterations x 16 episodes x 32 trials, truncated BPTT every 8 trials, Adam 1e-3. All six types, both pairs, 10 seeds.
Measures: accuracy by trials since switch (lag 0 = first trial of a new block), within-block asymptote (lags 6-11), overall accuracy,
learning curves; afterwards the paper's analyses on the trained networks (choice decoding across rules, rule decoding).
Predictions (Akhil's hypothesis: the unconstrained network is the most flexible):
P1 Under the constrained protocol the unconstrained network has the highest overall accuracy and the fastest recovery after a switch
   (highest accuracy at lags 1-2); TI-only is the slowest to recover, because a rule memory that changes the choice mapping requires
   rule-dependent choice tuning, which its constraint forbids; TD-only and the mixes lie between.
P2 Under release the differences shrink but, unlike Stage 2, do not vanish within 250 iterations: rule inference needs new recurrent
   dynamics, which the constrained types must build from a poorer starting point.
P3 Within-block asymptote (lags 6-11) is equal across types under release (expected null).
P4 After training, choice decoding across rules is highest in TI-only and lowest in TD-only (the paper's Fig. 5 ordering), in every protocol.
