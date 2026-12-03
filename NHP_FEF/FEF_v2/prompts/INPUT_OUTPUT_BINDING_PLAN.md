# Plan: what sets a neuron's position on the generalization continuum — input-bound or output-bound?

Written 2026-09-10 after the unified TI/TD dial (`analysis/notebooks/TI_TD_snCCGP_dial.ipynb`,
results doc `analysis/reports/results_2026-09-10_ti_td_snccgp_dial.md`). Planning only; no
code run. Self-contained for a fresh session: read this, then the dial notebook's results
doc, then `prompts/STANDING_RULES.md`.

## 0. Why this is the highest-leverage addition

The dial (across-context accuracy rises with the share of TI neurons, at fixed N, on
held-out trials, in both species) is what a linear readout has to produce once the
neurons are scored individually. It is a clean accounting, not a mechanism. The paper
becomes a mechanism paper the moment it can say *why* a neuron generalizes or not. Both
datasets contain a built-in dissociation between the **input** (where the target appeared;
which stimulus instructed the choice) and the **output** (where the eye moved; which way
the mouse turned), and both are free: no fits, no new experiments.

- FEF: on step-ramp pursuit the target appears in the hemifield it will move toward
  (**forward step**) or in the opposite hemifield and crosses fixation (**backward
  step**). The eye moves toward `angle` in both (verified, WP1: median eye − angle 2.0° /
  1.4°). Pursuit latency ≈ 100 ms, so in the movement-locked ±50 ms window the target is
  still in its step hemifield. Input and output agree on forward trials and disagree on
  backward trials. Monkey S has both step directions in all 16 sessions (era 1, six
  sessions, ≈ 50% forward; era 2, ten sessions, ≈ 25% forward). Monkey Y is backward-only
  and is therefore a replication arm for the backward-only predictions, not a test arm.
  `trial_jump` / `trial_step_direction` are per trial in the epoch tables
  (`{RESULTS_DIR}/epochs/*.npz`), alongside `counts_visual` (target-onset window) and
  `counts_saccade` / `counts_pursuit` (movement window).
- Mouse: on error trials (31% of trials) the instructing stimulus and the choice
  disagree. The per-neuron correct→error transfer (`sn_transfer` in `analysis/sn_ccgp.py`,
  validated in gate 1: train the choice readout on correct trials, test on error trials
  labelled by choice; above the null = follows the choice, below = follows the stimulus)
  is the counterpart of the step-direction split. All trials are in
  `gate0_epoch_cache.pkl`.

Everything below is expressed in the paper's single currency, the per-neuron
generalization index (snCCGP), computed with the same machinery as the dial notebook,
including the split-half replication used for the tail calibration.

## 1. The question and the two hypotheses

**Question.** Is a neuron's generalization score set by what its response is bound to:
the output, which is the same act in both contexts, or the input, whose mapping onto the
output differs between contexts?

| | FEF prediction (TD = reversed units) | Mouse prediction (TD = no transferable choice signal) |
|---|---|---|
| **H_output** (genuine remapping between motor programs / a context × choice code) | TD units reverse relative to saccade on forward *and* backward trials; within pursuit, a readout learned on forward trials transfers to backward trials (purF↔purB > 0.5); TD fractions equal on the two step directions; population transfer equal on forward and backward test trials | TI neurons follow the choice on error trials in both contexts (sn_transfer > null); TD neurons are weak choice neurons (sn_transfer ≈ their within accuracy, low) |
| **H_input** (reversal inherited from the input mapping) | TD units are *aligned* with saccade on forward trials and reversed on backward trials; purF↔purB < 0.5; TD fraction on backward-only ≫ forward-only; Monkey Y's TD fraction ≈ Monkey S's backward-only fraction; population saccade→pursuit transfer higher on forward than on backward test trials | TD neurons are stimulus-bound in their selective context (sn_transfer < null there); TI neurons still choice-bound |
| **Mixed** | report the fractions; the continuum has two sources | same |

Each hypothesis makes a population-level prediction as well as a single-neuron one; the
population test is the one to headline because it does not depend on any classification.

## 2. FEF analyses (Monkey S is the test arm; Y the replication arm)

Group: the same 1,785 direction neurons as the dial notebook (S 1,531). Labels: hemifield
of the movement direction (90°/270° excluded). Decoder: the snCCGP threshold readout, all
indices with the split-half construction (index on half A replicated on half B; both
assignments averaged; classification only where the sign replicates).

**F1. Three per-unit indices in the movement window.**
1. `sac↔purF`: hemifield snCCGP between saccade trials and forward-step pursuit trials.
2. `sac↔purB`: the same with backward-step pursuit trials.
3. `purF↔purB`: within pursuit, readout learned on forward-step trials tested on
   backward-step trials and vice versa, movement-hemifield labels. Output-bound units
   score above 0.5; input-bound units below 0.5 (the target hemifield is opposite on
   backward trials).
Matched trial counts: subsample the backward set to the forward count within session
(era 2 has ≈ 130 forward trials, ≈ 60 per hemifield — ample for the threshold readout).

**F2. Classify, then split the TD class.** TI / TD from the all-trials index, exactly as
in the dial notebook (pooled quartiles). Within each class: *input-bound* if purF↔purB
< 0.5 on both halves, *output-bound* if > 0.5 on both halves, undetermined otherwise.
Register these rules in `THRESHOLDS.json` before the cell that consumes them runs. Report
fractions per class, per era, per session (jackknife max-p, S1.2).

**F3. The population test (headline candidate).** Per session: the saccade-trained
hemifield decoder (all direction neurons; and the fixed-N version) tested separately on
forward-step and backward-step pursuit trials; the pursuit-trained decoder trained on
forward trials and tested on backward trials. Paired across the 16 Monkey S sessions.
Under H_input, transfer is higher on forward test trials; under H_output the two are
equal. Then the dial recomputed with % TI defined on forward-only and on backward-only
pursuit trials.

**F4. Where in time the reversal arises.** Repeat F1 with `counts_visual` (the
target-onset window). Under H_input the visual-epoch hemifield tuning in pursuit flips
with step direction for the same units that are TD in the movement window; under
H_output the visual epoch carries the target location for all units and the reversal
appears only at movement.

**F5. Monkey Y.** Compute the all-trials index and TD fraction (backward-only by
protocol) and compare with Monkey S's backward-only TD fraction from F2. Agreement
supports H_input; a lower Y fraction does not refute it (Y is a different protocol:
single speed and eccentricity, fewer trials).

**Controls.** (i) Trial-count matching between step directions. (ii) Era as a factor:
report era 1 and era 2 separately; the forward fraction and other protocol details differ.
(iii) Catch-up saccades on backward trials: check the converter / WP1 outputs for a
per-trial saccade flag inside the movement window; if none exists, exclude trials whose
movement amplitude in the window exceeds the pursuit-only range, and report how many.
(iv) Eye position at the window: already verified to be toward `angle` for both step
directions; report the per-session medians. (v) Rate: the S4 battery on any index vs
rate relation. (vi) Everything per monkey and per session; leave-one-session-out.

## 3. Mouse analyses

Group: the same 8,187 choice neurons. Trials: all. Labels: choice; on error trials the
stimulus predicts the opposite choice.

**M1. Per-neuron indices.** snCCGP (have); within-context accuracy per context (have);
`sn_transfer` per context (correct→error, choice labels, balanced accuracy, the
stimulus-preserving permutation null of gate 1 — never nominal 0.5). Split-half
replication as above. Minimum six error trials per class per context; sessions failing
it are dropped and counted.

**M2. The 2-D map.** snCCGP against sn_transfer for every choice neuron; fractions of TI
and TD neurons that follow the choice (both contexts), follow the stimulus (in at least
one context), or are undetermined. Registered rule: choice-bound if sn_transfer > null on
both halves in every context where within accuracy > null; stimulus-bound if < null on
both halves in such a context.

**M3. The population test.** Per session: the across-context choice decoder (TI
population, TD population, the fixed-N population) trained on all trials of one context
and tested on the other context's correct trials and error trials separately (balanced
accuracy; inverse-probability weighting for the side bias of errors). A choice-bound code
transfers equally to correct and error trials; a stimulus-bound component makes error
trials worse.

**M4. Link back to the GLM.** Cross the binding classes with the lesion encoding profile
(share of FDE carried by the visual / audio stimulus groups vs the choice groups) to say
what kind of neuron a stimulus-bound "choice" neuron is.

## 4. What the paper says in each outcome

1. FEF input-bound, mouse output-bound: a neuron's position is set by what it is bound
   to; FEF's reversed tail is target-locked and appears only when the step puts the
   target opposite the movement. **Consequence:** the FEF partial generalization is in
   part a property of the step design; the "different motor programs" interpretation is
   replaced by "visually bound direction neurons", and the forward/backward population
   difference (F3) becomes a main-figure panel.
2. Both output-bound: reversal is a genuine remapping between motor programs and the
   mouse TD class is weak choice coding; the separability framing stands and
   strengthens.
3. FEF mixed: two sources of reversal, quantified; the continuum is the sum of both.
4. Mouse stimulus-bound TD: the mouse's non-generalizing choice neurons are sensory
   neurons that the lesion rule filed under choice; the class contrast is then partly a
   GLM-labelling effect and the group definition needs the within-context choice gate.

Each outcome is a result; none is a failure. Write the outcome table into the results doc
before running (S12: refuted predictions stay in the doc).

## 5. Deliverables, order, cost

- One notebook in the mouse repo, both species, same style and figure convention as the
  dial notebook: `analysis/notebooks/TI_TD_input_output_binding.ipynb` from
  `analysis/build_ti_td_input_output_notebook.py`; figures →
  `figures/ti_td_input_output/`; intermediates →
  `{BASE_DATA_PATH}/_ti_td_input_output_cache/`; results doc
  `analysis/reports/results_<date>_input_output_binding.md`.
- Figures: (1) the step-direction schematic (target position vs eye movement, forward
  and backward) and its mouse counterpart (correct vs error trial); (2) example units:
  one TD unit with saccade / forward / backward tuning that reverses only on backward
  trials, one that reverses on both; (3) per-unit scatter sac↔purF vs sac↔purB coloured
  by class; (4) purF↔purB distributions for TI and TD with split-half replication;
  (5) input-/output-bound fractions per class, per era, plus Monkey Y; (6) the
  population test: forward vs backward test-trial transfer per session; (7) the visual-
  epoch version; (8) mouse: the snCCGP × sn_transfer map, fractions per class, and the
  correct- vs error-trial population transfer.
- Order: F3 first (cheapest, classification-free, decides the framing), then F1–F2,
  F5, F4, then the mouse M1–M4.
- Cost: no model fits. Index computations seconds; population decoding minutes per
  variant; about two working days including the doc and the figure pass.

## 6. Decisions needed before the code session

1. Confirm the snCCGP as the currency for these tests (rather than the model DGI).
2. Catch-up saccade handling on backward trials: exclude flagged trials, or amplitude
   rule, or report both.
3. Include the visual-epoch analysis (F4) now or as a follow-up.
4. Treat Monkey Y as the replication arm only (recommended), or attempt the split on Y
   (not possible: backward-only).
5. The mouse within-context choice gate (M2's "where within accuracy > null"): apply it
   only for the binding call (recommended) or also redefine the group.
