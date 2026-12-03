# Figure 5 plan — generalization as a stable single-neuron property: what happens at the switch, and the two ways a neuron can be task-dependent

Written 2026-09-15. Outline for discussion, nothing run. Companion to
`ICG_SNCCGP_PLAN.md` and `NHP_FEF/FEF_v2/prompts/INPUT_OUTPUT_BINDING_PLAN.md`.
Read first: `analysis/reports/results_2026-09-10_ti_td_snccgp_dial.md` (the recipe
and the current TI/TD numbers), `results_2026-09-10_input_output_binding.md`,
`results_2026-09-10_ti_td_snccgp_conflict.md`.

## 0. What the figure has to do for the paper

Figures 1–4 are static: one session, one composition, one transfer number. The
reference point for a non-causal Nature paper (Tafazoli … Buschman, Nature 2025) got
there with three things we do not yet show: **dynamics** around a task switch, a
**named mechanism** for how task-irrelevant information is removed, and a link to
behaviour at the **trial** scale rather than the session scale. Figure 5 supplies
those on data already in hand.

**One-sentence claim for the figure.** The task-invariant (TI) choice code is
carried across task switches by the same neurons, trial by trial and even when the
rule itself is in conflict; task dependence is implemented by gain loss in mouse PPC
and by tuning reversal in macaque FEF, and that difference is why FEF generalizes
less.

Three parts, in the order the reader needs them:

| part | question | answers reviewer objection |
|---|---|---|
| A. Switch dynamics | Does the TI code cross the switch intact, and does the TD code drop out and re-engage? Does behaviour track it, trial by trial? | "static, correlational at the session level" |
| B. Two mechanisms | What does a TD neuron do in the other context: go silent, or flip? Does that differ by species and explain the FEF deficit? | "descriptive, no mechanism" |
| C. Stability under conflict | Is a neuron's generalization a property of the neuron (same neurons, same class, when the rule changes and when the cues conflict)? | "session state / arousal / SNR" |

Everything uses the dial machinery (`analysis/sn_ccgp.py`, GLM + lesion classes from
`analysis/glm_classes.py`, disjoint trial halves, `StandardScaler + LinearSVC`,
unit-count matching), so that the TI/TD labels in Figure 5 are the ones in Figure 4.

---

## Part A — the switch

### A0. What a "switch" is in each dataset (verified 2026-09-15)

| | mouse PPC | macaque FEF | mouse ICG (conflict) |
|---|---|---|---|
| what changes | sensory modality of the instructing cue (visual ↔ audio); rule is cued by the modality itself | task block (saccade ↔ step-ramp pursuit); cued | the **rule** (visual-rule ↔ audio-rule) on incongruent trials; **covert**, switches at > 65% accuracy in a 30-trial window; accuracy rises from near chance within a block |
| switches available | **104** across 39 sessions (1–10 per session, median 3; block lengths 15–149 trials, typically 50–100) — from `gate0_epoch_cache.pkl`, trial order preserved (`row`) | 1 transition per session (26) + 4 repeated-block sessions (`0145a`, `0146a`, `0147a`, `Ya_250522_s399`) with 2–3 transitions; block/trial index in the epoch `.npz` (`trial_block`, `trial_trial`) | several rule blocks per session, 12 pairs, 3 mice; block id in `task_df_pruned.pkl` (`fig6b_helpers.trial_table`) |
| behavioural cost at the switch | to be measured (Fig 1e says accuracy is equal across contexts, so the cost is probably small and short) | to be measured | large (Fig 6b of the old manuscript: within-block accuracy climbs from chance) |

Two honest notes before we build. (i) The mouse switch is overt (the modality
changes), so it is not Tafazoli's uncued belief update; the closest analogue we have
is the ICG rule switch, which is covert. Part A therefore runs on the unisensory
switches for the TI-carries-over result and on the ICG blocks for the
belief-dynamics result. (ii) The conflict notebook already found **no within-block
change in across-rule transfer** (early 0.769 vs late 0.757, n = 11) and weak
rule-following early in blocks. So the pre-registered expectation is that the TI code
is present from the first post-switch trial and behaviour catches up to it, not that
neural transfer grows with belief. That is a result in its own right (the TI pool is
what makes the switch cheap), and the figure is designed so that either outcome is
reportable.

### A1. Behaviour at the switch (one panel per dataset)

P(correct) vs trials since switch, aligned at the first trial of the new block,
pooled over switches within session then averaged over sessions (mean ± SEM; per-mouse
lines faint). Same for reaction/turn time if available. This is the x-axis everything
else in Part A is plotted against.

- Mouse: −20 … +60 trials around each of the 104 switches.
- FEF: −40 … +80 trials around the block transition; report Monkey S and Y separately.
- ICG: −20 … +60 trials around each covert rule switch; also plot the
  rule-following fraction (choice = side of the rule-relevant cue) since accuracy
  alone conflates rule and luck.

### A2. Carried-over vs re-learned population code (the core panel)

For each session, with TI/TD classes fixed from the **index half** (see A6):

1. **Carried-over decoder.** Train a choice decoder on the TI neurons using only
   the *pre-switch* context (all its trials except the 15 before the switch), test it
   on every post-switch trial, and plot single-trial correctness (and signed decision
   value) vs trials since switch. Same for TD neurons. Prediction: TI ≈ 0.9 from
   trial 1; TD at chance throughout.
2. **Re-learned decoder.** Train a decoder on the *post-switch* context using only
   trials ≥ 40 after the switch, test on the early post-switch trials (1 … 39). This
   asks whether the new context's own code, including TD neurons, is present
   immediately or emerges. Prediction: TI immediate; TD emerges over the first
   10–30 trials if there is any belief dynamics, else immediate.
3. **Crossover plot.** Overlay (1) and (2) on the same x-axis for TI and for TD.
   The trial at which the re-learned TD decoder overtakes chance is the "re-engagement
   latency"; report its distribution over switches and its correlation with the
   behavioural recovery latency from A1.

Run identically on mouse, FEF (pooled over the 26 single transitions; the 4
repeated-block sessions shown separately as the only within-session replication),
and ICG rule switches (labels = choice; contexts = rule blocks).

### A3. Single-neuron trial-resolved selectivity

For each neuron: signed choice selectivity (AUC − 0.5, sign fixed by the pre-switch
context) in a sliding window of 20 trials, stepped by 5, aligned to the switch.
Average within class. Prediction: TI flat across the switch; TD drops at the switch
and either (mouse) stays near zero or (FEF) crosses to the opposite sign. This is the
single-neuron picture of A2 and feeds Part B directly. Show 2–3 example neurons per
class per species first (standing rule: intuitive figures before indices), then the
class averages.

### A4. Trial-level link to behaviour

This is the panel Figure 4g/h lacks.

1. **Error trials.** Score the carried-over TI decoder on post-switch trials split by
   outcome. The decoder should follow the **choice** on error trials (binding notebook:
   0.870 on errors vs 0.935 on correct, n = 32, p = 4e-4; both far above chance), so
   the TI code is a choice code, not a stimulus or motor-efference echo. Plot the
   decoder's decision value distribution for correct and error trials, coloured by
   choice.
2. **Single-trial prediction of behaviour.** Logistic mixed model per dataset:
   `correct ~ TI_margin + TD_margin + trials_since_switch + (1 | session)`, where the
   margins are the absolute decision values of the TI and TD decoders on that trial.
   Report the odds ratio per SD of margin. Prediction: TI margin predicts accuracy in
   both species; TD margin does not, or only within the block that defines it.
3. **Switch-locked**: the same model restricted to the first 20 post-switch trials,
   to ask whether early errors are trials on which the TI code was weak (the TI pool
   as the carrier of the cheap switch).

### A5. Controls

- **Time ≠ trials since switch.** Trials since switch is confounded with time in
  session for the first block only; use switch number as a covariate, and repeat A2
  on second-and-later switches only. Shuffle control: re-align to random "switch"
  times within the same context and repeat A2/A3 (should be flat).
- **Unit-count matching** TI vs TD as in the dial notebook (≥ 6, five draws).
- **Fixed N** version of A2 (N = 15) so sessions with more neurons do not dominate.
- **Class definition excludes switch-adjacent trials** (the 20 trials after each
  switch are held out of the index half) so a TD label cannot be manufactured by the
  transient itself.

### A6. Circularity

Same as the dial: index, classes and any percentages from one random half of trials
(stratified by context × choice × outcome), all decoding and all trial-resolved
statistics on the other half, both assignments averaged. The A5 hold-out of
switch-adjacent trials applies to the index half only.

---

## Part B — two mechanisms of task dependence

### B0. What we already know (from the dial and binding notebooks)

| | mouse PPC | macaque FEF |
|---|---|---|
| TD across-context accuracy (disjoint trials, n-matched) | 0.545 ± 0.009 (at/just above chance) | 0.372 ± 0.022 (**below** chance, p = 3e-5) |
| low tail of the index on independent trials | mean 0.502, 50% below 0.5 → **no transferable signal** | mean 0.444, 77% below 0.5 → **reversed tuning** |
| TD neurons selective in 0 / 1 / 2 contexts (within ≥ 0.55) | 16.8 / 35.4 / 47.8 % (all choice neurons) | — (to compute) |
| what the reversal is bound to | — | target side: forward vs backward step dissociates it (Monkey S: output-bound 54–60% era 1, ~37% era 2) |

So the species difference in Figure 4 (FEF TD panel weak, FEF transfers less) has a
mechanistic reading we have not yet drawn as a figure: **mouse TD neurons lose their
choice tuning in the other context (gain loss); FEF TD neurons keep it and reverse it
(sign flip).** Gain loss removes a neuron from the shared code; a flip actively pulls
the shared readout the wrong way. This is the paper's analogue of Tafazoli's
"amplitude modulation" mechanism, with the addition that a second mechanism exists
in a second species.

### B1. Example neurons (first)

Per species, three TD neurons and one TI neuron: trial-averaged activity by choice
in context 1 and context 2 side by side (mouse: choice-window traces; FEF:
movement-locked PSTHs for the two hemifields). Pick by rule, not by eye: highest
within-context selectivity in both contexts among replicated-sign flippers (FEF) and
among one-context-only neurons (mouse); one mouse flipper and one FEF dropout as
the counter-examples so the reader sees both types exist in both species.

### B2. The tuning-preservation plane

For every TD neuron (and TI for reference), a scatter of signed choice selectivity
in context 1 (x) vs context 2 (y), sign fixed by context 1 on the index half and
measured on the other half. Three regions:

- **preserved**: y > 0 (same sign, TI-like);
- **lost**: |y| below the within-context selectivity threshold (gain loss);
- **reversed**: y < 0 beyond threshold, replicated on both halves (flip).

Report fractions per species with bootstrap CIs, and the same for the whole choice
group, so "TD = lost" (mouse) and "TD = reversed" (FEF) are stated as numbers. Also
plot the marginal histogram of y for TD neurons: mouse centred on 0, FEF centred
below 0.

### B3. The consequence for the population (a virtual lesion)

Two manipulations of the across-context decoder built from **all** choice /
direction neurons:

1. **Remove the reversed units**: recompute across-context accuracy without the
   replicated flippers. Prediction: FEF rises toward the mouse value; mouse barely
   moves (there are few flippers).
2. **Sign-correct the reversed units**: multiply each flipper's feature by −1 in
   the test context and recompute. Prediction: FEF transfer rises further than in
   (1), which shows that the flipped units carry information that a fixed readout
   cannot use, i.e. it is a genuine reversal and not noise.
3. Same two manipulations for the **lost** units: removing them should change
   nothing in either species (they carry no cross-context signal), which is the
   control that the effect in (1) is specific to reversal.

Plot per session (paired points, Wilcoxon), with the mouse and FEF panels on the
same axis so the closing of the species gap is visible.

### B4. What the flip is bound to (FEF only, one small panel or ED)

The binding result: the reversal is bound to where the target appeared, not to the
eye movement (forward vs backward step). One panel: `sac↔purF` vs `sac↔purB` per
TD unit, or the population version (saccade decoder scored on forward vs backward
pursuit trials: 0.75 vs 0.52). This is what makes "reversal" mean something: FEF TD
neurons encode target side, which the saccade task and the pursuit task map onto
opposite hemifields on backward steps.

### B5. Mouse counterpart (from the binding notebook)

Error trials dissociate stimulus from choice in the mouse. The binding notebook found
TD neurons are not stimulus-bound (only 2% called), so the mouse TD neuron is neither
a flipper nor a stimulus neuron; it is a choice neuron whose choice tuning is present
in one context only. State that explicitly; it is the definition of gain loss.

---

## Part C — the same neurons under conflict (robustness, two panels)

The unisensory switch changes the cue; the ICG sessions change the **rule** while
both cues are present and disagree. If generalization were a session state (arousal,
SNR, drift), the same neuron's class would not survive that. From
`TI_TD_snCCGP_conflict.ipynb`:

- **C1. Class stability.** Same neurons followed from the priming session into the
  conflict session: snCCGP correlation 0.51 across the two sessions (CPI: 0.01);
  TI → TI 0.68, TD → TI 0.12. Show the priming-vs-conflict index scatter and the
  transition matrix.
- **C2. The dial holds under conflict.** TI across-rule transfer 0.92 vs TD 0.63
  (12 sessions, p = 0.001); % TI vs across-rule accuracy slope +0.051 per 10 points,
  r = 0.78. Show the decoding bars and the dial with the unisensory dial overlaid.
- **C3 (folded into A1/A2 rather than a separate panel).** ICG switches supply the
  covert-switch version of Part A. Given the earlier null on early-vs-late transfer,
  the expected picture is: TI code present from the first trial of a rule block,
  behaviour lags. Report both the neural and the behavioural latency; a neural
  latency of zero with a behavioural latency of tens of trials is the strongest form
  of "the code is there before the animal uses it".
- **Optional, low prior (ED only if positive).** Decode the rule from the
  pre-stimulus window trial by trial within ICG blocks (Tafazoli's task-belief
  panel). Earlier work found rule coding in PPC not abstract (0/12 sessions), so do
  not build the figure around it.

---

## Proposed layout (12 panels, three rows)

| row | panels | content |
|---|---|---|
| A | a–d | a: switch schematic (mouse cue switch, FEF block switch, ICG covert rule switch). b: behaviour vs trials since switch (mouse, FEF, ICG). c: carried-over vs re-learned decoders, TI and TD, mouse + FEF (A2). d: single-trial TI margin predicts accuracy (A4), error-trial decision values. |
| B | e–h | e: example TD neurons, mouse (dropout) and FEF (flip) (B1). f: tuning-preservation plane per species with fractions (B2). g: virtual lesion — remove / sign-correct flippers, mouse vs FEF (B3). h: FEF flip is target-side bound (B4). |
| C | i–l | i: trial-resolved class selectivity across the switch, TI vs TD, both species (A3). j: priming → conflict index scatter + transition matrix (C1). k: TI/TD across-rule decoding + the conflict dial (C2). l: ICG neural vs behavioural switch latency (C3). |

Row order for the text: A (dynamics), B (mechanism), C (stability). If the figure
needs to shrink, h and l go to Extended Data first.

---

## Pre-registered predictions and what a null means

| analysis | predicted | if null |
|---|---|---|
| A2 carried-over TI decoder | ≥ 0.85 from the first post-switch trial in mouse; ≥ 0.7 in FEF | if TI transfer ramps over trials, generalization is learned within block → report the ramp; still a result |
| A2 re-learned TD decoder | at chance for the first 10–30 trials in ICG; near-immediate in unisensory mouse | if TD is immediate everywhere: no belief dynamics in PPC (consistent with the conflict null); the figure keeps c and drops the latency panel |
| A4 TI margin → accuracy | OR > 1 in both species, TD margin n.s. | if TD margin also predicts: TD neurons contribute to within-context behaviour; still fine, changes the wording |
| B2 fractions | mouse TD mostly "lost"; FEF TD mostly "reversed" | if FEF is also mostly "lost": the below-chance FEF TD accuracy is driven by a minority of strong flippers → B3 will show it; keep the mechanism claim but soften "species difference" to "FEF has flippers, mouse does not" |
| B3 remove flippers | FEF across-context rises by ≥ 0.05; mouse < 0.02 | if removal does nothing: the FEF deficit is not the flippers → the mechanism section reduces to B2 and the species difference is in TD prevalence, not type |
| C1 | index r ≈ 0.5 across sessions | already measured |

---

## Implementation sketch (for the next step — a builder script, same pattern as the dial notebook)

- **Builder** `analysis/build_ed_figure5_switch_mechanism_notebook.py` →
  `analysis/notebooks/ED_Figure_5_switch_mechanism.ipynb`; figures →
  `figures/ed_figure_5_switch_mechanism/` (SVG, `plt.savefig(fig_dir + 'name.svg', bbox_inches='tight', facecolor='white', edgecolor='none')`, rcParams block as in
  `Figure_3_analysis_plots`); intermediates → `{BASE_DATA_PATH}/_updated_figure5_cache/`; results doc `analysis/reports/results_<date>_updated_figure5.md` (question → method → result, one figure per result).
- **Inputs, all existing.**
  - Mouse: `gate0_epoch_cache.pkl` via `sn.prepare_session(G0[k], 'fig3f')` (columns `context, ch, oc, stim, row`; **verify `row` is chronological against `task_df_pruned` `Trial` before trusting the switch alignment**); choice classes via `build_neuron_df` as in the dial builder; TI/TD cuts and index halves from `_ti_td_snccgp_dial_cache` (reuse, do not recompute, so Figure 5 classes = Figure 4 classes).
  - FEF: epoch `.npz` per probe (`counts_saccade/pursuit`, `trial_context`, `trial_block`, `trial_trial`, `trial_truncated`); direction neurons and classes from the dial cache; step direction from the binding cache.
  - ICG: `fig6b_helpers.trial_table` (block id, `block_rule`, `is_conflict`) + the per-trial choice-window features and classes from `_ti_td_snccgp_conflict_cache`.
- **New derived columns (step 0):** `switch_id`, `trials_since_switch`, `block_number` for each trial in each dataset; for ICG additionally `rule_following`.
- **Sections in order:** 0 data + switch table (prints the 104/26+4/ICG counts) → A1 → A2 (with A5 controls printed) → A3 → A4 (statsmodels `MixedLM`/`BinomialBayesMixedGLM` or `Logit` with cluster-robust SE by session) → B1 → B2 → B3 → B4/B5 (pull from binding cache) → C1/C2 (pull from conflict cache) → summary table + predictions table with the observed values filled in.
- **Compute:** A2/A3 are per-switch decoders on ≤ 500 neurons; expect minutes per dataset with the joblib pattern from the dial builder. B3 is 2 extra decoders per session. Nothing heavier than the dial notebook.
- **Tests before plotting:** switch alignment on one session by hand (block lengths from the `context` run-length print above); shuffle-aligned A2 flat; A2 at trials ≥ 40 reproduces the dial's across-context numbers within SEM.

## Decisions for Akhil

1. Part A on the unisensory switches, ICG switches, or both? (Recommendation: both; unisensory for the TI carry-over, ICG for the covert dynamics.)
2. Is a small or absent behavioural cost at the mouse cue switch acceptable as the headline of A1 ("the switch is cheap because the TI code carries over"), or do we want to look for a cost in reaction/turn time first?
3. B3 uses the whole choice/direction group; should it also be shown at the Figure 2 level (all responsive neurons, the CD_choice axis) so it connects to Fig 2g directly?
4. Which of h (FEF binding) and l (ICG latency) goes to Extended Data if the figure is over-full?
5. Does the rule-belief decode (C, optional) get run at all given the earlier null?

---

## Addendum 2026-09-15 — what the build found (see `analysis/reports/results_2026-09-15_ed_figure5_switch_mechanism.md`)

Built and run: `analysis/build_ed_figure5_switch_mechanism_notebook.py` → `analysis/notebooks/ED_Figure_5_switch_mechanism.ipynb`,
figures `figures/ed_figure_5_switch_mechanism/`. Corrections to the plan above:

1. **Mouse block order is fixed** (visual → audio → congruent → …), so every direct switch is
   visual → audio and every via-congruent switch is congruent → visual; the two splits are the
   same. 115 switches / 39 sessions.
2. **FEF is one saccade block then one pursuit block** per session (26 switches + 5 from the
   repeated-block sessions); the epochs keep only correct trials; class-level dynamics are
   Monkey S only (14 sessions with ≥ 6 TI and ≥ 6 TD units).
3. **Mouse behaviour shows no switch cost** once blocks are length-matched (the raw drop is the
   block-termination rule). The ICG covert rule switch has a large, persistent cost (0.73 → 0.42).
4. **No belief dynamics in PPC**: the new context's code, TD included, is at its late level from
   the first post-switch trials (mouse and ICG). FEF alone has a ~50–100-trial transient.
5. **Mechanism wording corrected**: both species' TD neurons are mostly gain loss; FEF has a
   genuine reversed subpopulation (~26% of TD; held-out sign 88%, snCCGP 0.41) that the mouse
   lacks (~6%; 59%, 0.49). Removing / sign-correcting FEF's reversed units recovers +0.05 /
   +0.075 of its 0.27 gap; nothing moves the mouse.
6. **Part B's first rule was flawed** (mirrored half-assignments; lesion units chosen on the
   scored trials) and was replaced before any number was reported — see `THRESHOLDS.json`
   changelog and §4 of the results doc.
7. Decisions still open: which of h (FEF binding) / l (ICG latency) go to Extended Data; whether
   to keep a mouse behaviour panel at all (recommendation: ICG only); the optional rule-belief
   decode was not run.
