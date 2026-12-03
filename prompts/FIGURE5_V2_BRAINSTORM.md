# Figure 5 v2 — the same neurons across two task types: TI neurons keep their role, TD neurons get scrambled

Brainstorm 2026-09-15, after Akhil's re-orientation. Mouse only, built on the 12 priming /
conflict pairs (3 mice; priming = the unisensory session recorded before the conflict
session, same field of view, neurons matched by ROI index). Nothing run yet. Supersedes the
layout in `FIGURE5_PLAN.md`; the machinery and caches of `Updated_Figure_5.ipynb` are reused.

## The claim

A neuron's generalization is a property of the neuron, not of the session or the task. Defined
in a session where only the cue modality changes, task-invariant (TI) choice neurons carry the
choice across a covert rule switch in a different session, on the first trial, before the animal
has adopted the rule, and their share predicts the population's generalization in both task
types. Task-dependent (TD) neurons, defined the same way, have no stable role once both cues are
present: their conflict-session index is unreliable, centred on chance, and they follow neither
the choice nor a cue consistently.

## Why this framing is stronger than v1

* **No split-half circularity.** Classes come from the whole priming session; every test runs on
  the whole conflict session. Different days, different trials, nothing to hold out.
* **Two task types, same neurons.** The unisensory session is an overt cue switch; the conflict
  session is a covert rule switch with both cues on every trial. A neuron that generalizes in
  both is generalizing over something abstract, not over a stimulus feature.
* **Behaviour lags, code does not.** The covert switch is the one place where the animal is
  demonstrably wrong for tens of trials while the choice code is already in place.

## Panels

### a. Design
Priming session (visual / audio blocks, cue switch) → conflict session (visual-rule / audio-rule
blocks, covert switch, both cues on every trial; incongruent = cues disagree). Same neurons.
Trial types: ICG (incongruent) and CG (congruent).

### b. Behaviour at the covert switch (Akhil's point 1)
P(correct on incongruent trials) vs incongruent trials since the rule switch, to 80 trials.
Three honest ways to show the recovery past 65%, choose one or stack two:
1. **Forward + backward alignment.** Same axis, curve from the switch forward (trials 0 … 80)
   and from the next switch backward (−80 … 0). The backward curve must exceed 65% in its last
   30 trials, because that is the criterion that ends a block. Show the number of blocks
   contributing per bin as a thin line or bar underneath, so the reader sees why the forward
   curve flattens.
2. **The running criterion.** For every block, the 30-trial running accuracy the task uses,
   vs trials since switch, one thin line per block, mean in bold, the 65% line drawn. Add
   the survival curve: fraction of blocks that have crossed the criterion by trial *t*
   (P(rule adopted)). Median crossing time is the behavioural latency.
3. **Normalized block time.** Accuracy vs position in block (0 → 100%), which removes the
   length selection entirely; every block contributes to every bin.
Check first: the criterion window in the task code — 30 trials of all trials or of incongruent
trials only, and whether CG trials count. It sets which trials the x-axis should count.

### c. Classes from the priming session, tested in the conflict session (point 2)
* snCCGP across visual/audio in priming → TI / TD / Int by the Figure 4 cuts (quartiles pooled
  over the 12 priming sessions, or the global Figure 4 cuts; decide).
* The same neurons' across-rule snCCGP in conflict, as paired distributions by priming class:
  TI stays high and tight; TD spreads around 0.5. The scatter (already built: ρ = 0.53, 698
  neurons) is the supplementary version.
* **Decoding choice across rule blocks** from priming-TI vs priming-TD neurons, unit-count
  matched, plus within-rule accuracy for both (TD neurons are still choice-informative within a
  rule; they just do not transfer). Train ICG trials of one rule, test the other; both
  directions.
* **Carried-over code across the covert switch**, trial by trial (the A2 machinery): the
  decoder trained on the previous rule block scored on every trial of the new block, TI vs
  TD from priming. TI at its full level from the first trials while behaviour (panel b) is
  below chance; TD flat at chance.
* **Errors.** On incongruent trials being wrong means following the wrong cue, so the TI
  decoder's decision value on error trials separates "follows the choice" from "follows the
  rule-relevant cue" cleanly (v1: 0.91 of errors follow the choice).

Neuron set to decide: choice neurons in priming (GLM class), matched to conflict, with or
without requiring responsiveness in conflict. Priming-only is the cleaner definition and
gives more neurons than the 698 that are choice neurons in both sessions.

### d. The dial in both task types (point 3)
Same x for both: % TI of the session's choice neurons, **defined in priming**.
* y1 = across-cue-context accuracy in the priming session (N = 15, Figure 4's recipe; this is
  Figure 4's dial restricted to the 12 priming sessions, so also show the 39-session version
  as grey background).
* y2 = across-rule accuracy in the conflict session (N = 15 of the same neurons).
Two panels, same axes, same slope units. Reference: conflict-defined dial r = 0.78, n = 12.
With 12 points the honest statement is the slope with its CI and per-mouse colouring, not a
p-value contest. Also worth one line: the correlation between y1 and y2 across the 12 pairs
(does a session that generalizes across cues generalize across rules).

### e. What happens to TD neurons under conflict ("scrambled", point 4)
Candidate operationalizations, ranked:
1. **No stable role.** Split-half reliability of the conflict-session index within priming-TD
   vs priming-TI neurons (odd/even ICG trials, Spearman–Brown). TI: reliable; TD: near zero.
   This is the cleanest meaning of scrambled: their conflict index is not a property, it is
   noise.
2. **Centred on chance, both sides.** Conflict-index distribution by priming class (from c):
   TD symmetric around 0.5 with mass below (reversals) and above.
3. **Binding decomposition.** On incongruent trials choice, visual-cue side and audio-cue side
   are all dissociable across the two rules: a choice-bound neuron transfers across rules, a
   visual-cue-bound neuron transfers under the visual rule and reverses under the audio rule,
   and vice versa. For each neuron: readout learned under rule 1, applied to rule 2, with
   labels = choice / visual side / audio side → the label under which it transfers is what it
   is bound to. Cross-tab priming class × conflict binding (choice / visual cue / audio cue /
   none). Prediction: TI → choice-bound; TD → mostly none, the remainder cue-bound in the
   modality they were selective for in priming (priming `sn_within_1` vs `sn_within_2` gives
   the modality). That last link is the "what happens to them" answer: a visual-context TD
   neuron becomes a visual-cue follower or drops out.
4. **Selectivity itself.** Within-rule choice AUC in conflict vs within-context AUC in priming
   (in the neuron's preferred context), by class. If TD neurons lose selectivity outright
   under conflict the AUC drops; if they are cue-bound it stays but the transfer fails.
5. **Do they take on the rule?** Decode the rule block from priming-TD vs priming-TI neurons
   (pre-stimulus or choice window, ICG trials). Earlier work found rule coding weak in PPC
   (not abstract, 0/12), so a low prior; run it, report it, do not build the panel on it.

Suggested panel set for e: (1) reliability bars TI vs TD, (2) index distributions, (3)
the binding cross-tab as a stacked bar. (4) and (5) as text or ED.

### f. Example neurons (standing rule: intuitive figures first)
One priming-TI neuron and two priming-TD neurons (one that becomes cue-bound, one that drops
out), each shown as: priming visual block vs audio block by choice; conflict visual-rule vs
audio-rule by choice on ICG trials; and, for the TD ones, by visual-cue side. Trial-by-trial
raster of activity around one covert switch for the TI neuron.

## What leaves the figure
* FEF entirely. The reversed-subpopulation result (v1 Part B) supports Figure 4's species
  difference and belongs in an Extended Data figure attached to Figure 4, not here.
* The unisensory cue-switch dynamics (v1 A2 mouse column). Keep as ED "overt switch" control:
  same result, no behavioural cost.
* The mechanism plane. ED or drop.

## Data and machinery
* `_ti_td_snccgp_conflict_cache/pairs_epochs.pkl`: 12 pairs with priming X / choice / context
  and conflict X / choice / outcome / rule / is_conflict / block_id / trial_in_block /
  vis_side / aud_side / followed_rule. Neurons matched by index. Priming choice class from
  `glm_priming_uni` lesion fits (already in the cache: `choice_prim`, `choice_conf`).
* Priming index: `sn._decode_matrix` on priming trials (visual vs audio contexts), all trials.
* Conflict tests: the v1 notebook's `switch_job`, `decode_two_context`, `fit_predict`,
  `auc_signed` with classes taken from the priming index instead of the half-split.
* Behaviour: `fig6b_helpers.trial_table` (block_id, trial_in_block, followed_rule); the
  criterion definition is in the task code, to be checked.
* Compute: minutes. Everything is 12 sessions.

## Decisions for Akhil before the build
1. Neuron set: priming choice neurons matched into conflict (recommended) vs choice in both.
2. TI/TD cuts: quartiles within the 12 priming sessions, or Figure 4's global cuts (0.644 /
   0.487, recommended so the classes are literally Figure 4's).
3. Behaviour panel: which of b1–b3 (recommendation: b1 forward + backward, with block counts).
4. Which "scrambled" panels (recommendation: e1 + e2 + e3).
5. FEF and the unisensory switch dynamics to Extended Data, or dropped.

---

## Addendum 2026-09-15 — built (see `analysis/reports/results_2026-09-15_updated_figure5_v2.md`)

Decisions taken: priming choice neurons matched into conflict; Figure 4's global cuts; forward + backward
behaviour; reliability + distribution + binding for "scrambled"; FEF and the unisensory switch dynamics →
`ED_Figure_5_switch_mechanism.ipynb`. Found while building: the priming sessions are ~25 trials per
context (a TD label there is weak evidence: null rate 0.5); 3 of 12 pairs unusable; the switch criterion
is not recoverable from the data and only 43% of blocks ever cross 65%, so the climb is shown by
backward alignment, not by inflating the forward curve; the binding plane has to condition choice on cue
and cue on choice because the animals follow one cue under both rules.
