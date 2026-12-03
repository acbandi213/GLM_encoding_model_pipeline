# Do higher task demands recruit more TD neurons? — definitions and pre-registered predictions

Written 2026-10-21, before any Q1–Q3 analysis was run. Brief: `prompts/PROMPT_td_task_demand.md`.
Already known when this was written (so not blind): the RNN pilot table in the brief (DM 1 vs DM 2: 21 % TI / 21 % TD;
Ctx DM 1 vs Ctx DM 2: 24 / 14), reproduced exactly from `multitask_ti_td/ed_compute.py` `unit_table` before writing.

## Fixed for every test below (not to be changed later)

- Index: `analysis/sn_ccgp.py` fast single-unit estimator (threshold fit in one task, scored in the other, both directions).
- RNN: run `q1_relu_shared`, 10 networks, window = the pair's primary window ('pre', last 300 ms before go, for every
  DM-family pair), choice = hemifield of the network's own response (errors included), choice units = q1 `group`
  (within-task accuracy ≥ 0.55 in either task, on the standard analysis trials), 0.90 network-task exclusion (all 10 networks
  pass every DM-family task). TI / TD cuts = the pooled main-figure cuts, snCCGP ≥ 0.634 / ≤ 0.481. The cuts are never moved.
- Mouse: Figure S5 classes and cuts (`analysis/paper/setup_switch.py`, imported, not edited).
- Unit of analysis: the network (RNN) or the session pair (mouse). Two-sided Wilcoxon, exact p.
- Any comparison of % TD between conditions is made at matched trial counts per (task × choice) cell, because fewer trials
  widen the index distribution and push more units past fixed cuts. The index is never tested against 0.5.
- "TD" means "does not transfer"; "reversed" is said only when the choice preference sign flips between the tasks.

## The confound that runs through every definition

A neuron that codes the side of one cue (a stimulus-side coder) is TD whenever the relevant cue's side and the choice come
apart between the two tasks, and TI whenever they agree. Demand manipulations that change which cue is relevant, or how
often cues disagree, change % TD through this route with no "demand" mechanism at all. So every definition below carries
a second test: are the extra TD units stimulus-side coders (stimulus AUC > choice AUC, as in RNN supplement panel k)?
A rise in TD that is entirely made of stimulus-side coders is a "TD = stimulus coding" result, not a "demand" result.

## Definitions

### D1 · Distractor load across task pairs (RNN, Q1 step 1)
- **Demand:** number of tasks in the pair that carry a distractor (the irrelevant modality is on: Ctx DM) — 0, 1 or 2.
- **Held fixed:** the relevant modality differs between the two tasks (DM 1 vs DM 2 → DM 1 vs Ctx DM 2 / DM 2 vs Ctx DM 1 →
  Ctx DM 1 vs Ctx DM 2); same for the delayed versions. Same networks, same window.
- **Not held fixed (the confound):** input overlap rises in lockstep with distractor load (inputs shared: none → half → all).
  This definition cannot separate the two; it only says which way the joint effect goes.
- **Prediction (demand):** % TD rises 0 → 1 → 2. **Prediction (input overlap):** % TD falls. The pilot already shows the fall
  (21 → 14). Failure of the demand prediction: % TD at 2 distractors ≤ at 0, paired over networks.

### D2 · Cue conflict within one task pair (RNN Q1 step 2; mouse Q2 step 3)
- **Demand:** incongruent trials (the two modalities favour opposite sides) vs congruent trials, index across the two rules
  (Ctx DM 1 vs Ctx DM 2; mouse visual rule vs audio rule) within each trial type.
- **Held fixed:** the task pair, the inputs present (both modalities on every trial), the units, trial counts per
  (rule × choice) cell.
- **Mechanical confound, stated in advance:** on congruent trials both cues and the choice are on the same side under both
  rules, so a stimulus-side coder of either modality looks TI; on incongruent trials the relevant cue swaps between rules, so a
  single-modality stimulus-side coder is mechanically *reversed*. Pure stimulus coding therefore predicts more TD on
  incongruent trials, made of stimulus-side coders with a reversed preference sign.
- **Prediction (demand):** more TD on incongruent than congruent trials **and** the excess survives among choice-side coders
  (choice AUC ≥ stimulus AUC). **Failure:** incongruent % TD ≤ congruent, or the excess disappears once stimulus-side coders
  are set aside.

### D2b · Distractor on vs off with the rule held fixed (RNN Q1 step 2, added)
- **Manipulation:** Ctx DM 1 vs Ctx DM 2 as trained (both modalities on) vs the same two tasks with the irrelevant modality
  switched off on every test trial (only the relevant cue is shown; rule input unchanged).
- **Why:** this is the one RNN manipulation where demand and input overlap point in opposite directions. Switching the
  distractor off lowers demand (nothing to ignore) but makes the inputs differ between the rules.
- **Prediction (demand):** % TD falls when the distractor is switched off. **Prediction (input overlap):** % TD rises.
  Failure of the demand prediction: % TD with the distractor off ≥ on, paired over networks.

### D3 · Stimulus difficulty with the tasks fixed (RNN Q1 step 3)
- **Demand:** relevant-stimulus coherence, swept on re-simulated test trials with the trained weights (below and inside the
  training range); the irrelevant modality in Ctx DM keeps its training distribution.
- **Held fixed:** task identity, task pair, inputs present, the units (the pair's choice units on the standard trials).
- **Confound:** weaker evidence weakens choice coding, which compresses the index toward 0.5 and changes how many units
  cross fixed cuts; lower accuracy also adds error trials, where the choice and the stimulus dissociate.
- **Control:** compare levels after reweighting units to a common within-task accuracy distribution (bins of single-unit
  within-task accuracy), and report the normalised transfer (mean index − 0.5) / (mean within − 0.5) per network.
- **Prediction (demand):** % TD (within-accuracy matched) and 1 − normalised transfer rise as coherence falls, in both pairs.
  **Failure:** flat or falling, paired over networks between the hardest level with network accuracy ≥ 0.7 and the
  training-range reference level.

### D4 · Paradigm, same neurons (mouse Q2)
- **Demand:** conflict rule pair (visual rule vs audio rule, both cues on) vs uni pair (visual task vs auditory task).
- **Held fixed:** neurons, day.
- **Not held fixed:** input overlap (none in uni, full in conflict), trial counts (uni blocks are tiny), task relationship.
- **Prediction (demand, Akhil):** more TD in the conflict pair. **Prediction from the RNN pilot (input overlap):** fewer.
  **Failure of the demand prediction:** conflict % TD ≤ uni % TD at matched counts over the 9 pairs, or the conflict TD class
  is made of stimulus-side coders.

### D5 · Learning state after a covert rule switch (mouse Q3) — the cleanest data test
- **Demand:** the first N trials after a switch (rule uncertain, performance below the 65 % criterion) vs the last N trials
  before the next switch.
- **Held fixed:** rule pair, inputs, neurons, N; congruent / incongruent balanced or stratified.
- **Confound:** early trials have lower accuracy (more error trials, choice and relevant cue dissociate) and weaker coding.
- **Prediction (demand):** index lower (more TD) early than late. **Failure:** early ≥ late at matched N, or a difference
  within the label-shuffle null. **Power caveat stated in advance:** if a pair has too few switches for matched N ≥ ~15 per
  rule × choice cell, the test is reported as underpowered rather than run.

### D6 · Behavioural difficulty across pairs and rules (mouse Q3 step 3) — correlational only
- **Demand:** conflict accuracy per session pair and rule (and the rule that follows the animal's non-dominant modality).
- **Prediction (demand):** lower accuracy goes with more TD / a lower median index. Mixed model with mouse as the random
  effect; 9 pairs, 3 mice — reported as a trend, never as a test of the hypothesis on its own.

---

# Q2 addendum — mouse: uni pair vs ICG conflict pair, same neurons (written 2026-10-21, before any Q2 analysis)

Scope set by Akhil (2026-10-21): demand = the conflict paradigm, ICG (incongruent) trials, vs the uni block; headline = uni pair
(visual task vs audio task) vs ICG pair (visual rule vs audio rule); ICG trials where the mouse follows the wrong cue are KEPT;
labels both ways (neurons keep their uni class / each pair its own class). Congruent conflict-block trials (CG pair: visual rule vs
audio rule, cues agree) are the control.

Known before writing (feasibility counts only, no neural index computed): 9 usable session pairs (IS-2-1L 4, KO-5-1L 4, KO-6-00 1);
uni cells 5–21 trials per task x choice; on ICG trials the mouse clearly switches the cue it follows between rules in only 2–3
IS-2-1L sessions, and in most KO sessions follows neither cue (P(choice = visual side) 0.4–0.6 under both rules, ICG accuracy ~0.4).

Fixed: neurons = Figure S5 dual-task choice neurons (`setup_switch.py` `E`, 698); Figure S5 cuts (20 % tails of the whole-mouse
Figure 4 index); all three pairs scored at ONE matched count per (task x choice) cell per session pair (the smallest cell over the
three), averaged over subsamples; label-shuffle floor at the same count (shuffled labels held fixed across the subsample average);
session pair = unit, two-sided Wilcoxon exact p, plus a mixed model with mouse as random effect (3 mice: reported, not relied on).

- **P1 (demand, Akhil).** ICG pair has more TD (fixed cuts) and a lower median index than the uni pair. Failure: ICG % TD ≤ uni % TD
  or ICG median ≥ uni median over the 9 pairs.
- **P2 (demand, conflict-specific).** ICG pair has more TD / lower median than the CG pair (same block, same rules, cues agree).
  Failure: ICG ≥ CG. If ICG < uni but ICG ≈ CG, the change belongs to the conflict block / rule pair, not to cue conflict.
- **P3 (mechanical, from the networks).** Any ICG excess over CG is carried by cue-side coders (cue coding with the choice held fixed >
  choice coding with the cue held fixed), and is larger in sessions where the mouse switches the cue it follows between rules
  (strategy switch = P(choice = visual side | visual rule) − P(choice = visual side | audio rule)). In sessions without a switch,
  cue coders are expected to look TI across rules, so ICG can show FEWER TD than uni there.
- **P4 (labels kept from uni).** Demand predicts uni-TI neurons lose transfer in ICG relative to CG. The CG pair is the
  regression-to-the-mean baseline for labels drawn from uni (both CG and ICG are out of sample for the uni labels).

---

# Q3 outcome against D5 / D6 (2026-10-21, recorded after the trial-count check; no prediction changed)

- **D5 (early vs late after a covert switch): STOPPED by the pre-registered power rule.**
  - Only 5 of the 9 session pairs have switches into both rules, which an across-rule index early and late needs. Matched counts would
    be 6–15 trials per rule × choice cell, and only one pair reaches 15. With n = 5 a two-sided Wilcoxon cannot go below p = 0.0625.
  - "Early" is also not reliably the harder state: early ICG accuracy ≥ late in 2 of the 5 pairs.
  - The fallback split by running accuracy (rule uncertain vs rule in use) fails too: low-accuracy stretches fall almost entirely under
    one rule, so most pairs have empty cells.
- **D6 (behaviour link, correlational): run on the 9 pairs from the Q2 cache.** The pre-registered demand direction was: lower
  accuracy → more TD. Observed: the opposite. Higher ICG accuracy goes with more ICG TD.
