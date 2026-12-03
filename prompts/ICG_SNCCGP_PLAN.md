# Plan: the snCCGP framework in the conflict (ICG) sessions — does the dial move?

Written 2026-09-10. Planning only; nothing run. For a later session, after the
input/output-binding notebook (`NHP_FEF/FEF_v2/prompts/INPUT_OUTPUT_BINDING_PLAN.md`)
is in. Read first: `analysis/reports/results_2026-09-10_ti_td_snccgp_dial.md` (the
recipe), the Figure 6 legend in the manuscript folder (what the ICG data are), and
`analysis/notebooks/fig6b_helpers.py` (how the conflict sessions are loaded).

## 0. Why

The dial notebook shows that a session's share of task-invariant (TI) choice neurons
sets how far its choice code generalizes. That is static: one composition, one
transfer. The conflict sessions are the only data in hand where the task's rule changes
*within* a session and the same neurons are followed from a unisensory session into it.
They let us ask whether the composition changes when the rule changes and whether the
population's transfer follows the composition — the "show the dial moving" item of the
assessment, and the second-highest-leverage addition after the binding test.

They also contain a second free input/output dissociation. On every incongruent (ICG)
trial the visual and auditory cues point to opposite sides, and only the block's rule
says which one is rewarded. So a choice readout learned under the visual rule and
applied under the audio rule transfers if the neuron follows the **choice**, and
**reverses** if it follows either stimulus (under the visual rule a visual-bound neuron
tracks the choice; under the audio rule the same neuron tracks the opposite of the
choice; the same holds for an audio-bound neuron with the roles swapped). The rule-block
snCCGP is therefore a binding call in exactly the sense of the FEF forward/backward
test, made on the same trials the animal is performing.

## 1. Data (all on the server; names from `fig6b_helpers.py` and the Figure 6 notebooks)

- Registries: `config/session_registry_multisensory.py` — `PPC_VACANT` (conflict
  sessions: congruent CG + incongruent ICG trials), `PPC_AVC_PRIMING` (the unisensory
  session preceding each), `CROSS_TASK_PAIRS` (12 pairs with a priming fit; the paper
  reports 3 mice, 11 pairs, 14,802 matched neuron-day pairs, 2,459 responsive in both).
- Trial tables: `{BASE_DATA_PATH}/{mouse}/{date}/task_df_pruned.pkl` via
  `fig6b_helpers.trial_table(mouse, date)`: `context` (0 = CG), `is_conflict`,
  `block_rule` (1 visual rule, 2 audio rule), `vis` / `aud` (+1 right, −1 left),
  `conflict = vis·aud` (−1 on ICG), choice, outcome, block id. The rule switches
  covertly at > 65% accuracy in a 30-trial window; within a block accuracy rises from
  near chance (Fig 6b).
- Neural data: the stacked GLM frames (`open_glm_stacked_data`; `SessionScorer.frames`)
  carry the frame-by-frame responses with trial masks. **There is no gate-0-style
  per-trial epoch cache for the VACANT or priming sessions** — building one (mean
  activity per trial in the same choice window, all trials, all neurons, with the trial
  table aligned) is step 0 and the only data-prep cost.
- GLM classes: choice neurons from the lesion fits in the priming session
  (`GLM_priming_uni_results/glm_priming_uni_lesion_all.pkl`) and in the conflict session
  (`GLM_vacant_conflict_only_results/…_lesion_all.pkl`), loaded with the same
  `build_neuron_df` rule as the dial notebook. Neuron matching across the pair from
  `fig6b_helpers.matched_pairs_table()`.

## 2. Analyses

**A. The rule blocks as two contexts (within the conflict session).** Contexts =
ICG trials under the visual rule vs ICG trials under the audio rule; labels = the
animal's choice, all trials. Per choice neuron: the rule-block snCCGP, with split halves
stratified by rule × choice × outcome and the same replicated-sign rule as the binding
notebook. Calls: choice-bound (> 0.5 on both halves), stimulus-bound (< 0.5 on both
halves), undetermined. CG trials (both cues agree) are a positive control: a readout
learned under either rule should transfer to CG trials for choice-bound *and*
stimulus-bound neurons alike. Population version: the choice decoder trained on
visual-rule ICG trials scored on audio-rule ICG trials and on CG trials (and the
reverse), per session, all choice neurons and fixed N.

**B. Is a neuron's generalization conserved across regimes?** For tracked neurons
that are choice neurons in both sessions: the unisensory snCCGP (visual ↔ audio
context, from the priming session) against the conflict snCCGP (visual rule ↔ audio
rule). The paper's Fig 6i found the fit-quality index (CPI) uncorrelated between
regimes (r = 0.011). The prediction on the generalization axis is the opposite: a
neuron that transfers choice across sensory contexts should transfer it across rules,
because both tests ask whether it follows the choice. Report the correlation, the
class-transition matrix (TI / Int / TD in priming vs in conflict), and the split-half
ceiling. Also the cross-regime index: readout learned in the priming visual context
applied to the ICG visual-rule block (and audio → audio rule), which is the
population's Fig 6c logic (`Vis → ICG-V`, `Aud → ICG-A`) at the single-neuron level.

**C. The dial, moving.** Per session pair: % TI among choice neurons in priming and in
conflict (pooled cuts fixed from the unisensory dial so the two are on one scale), and
the fixed-N across-context transfer in priming versus the fixed-N across-rule transfer
in conflict. Two questions: does the composition change under conflict (the paper's
Fig 6e–h says conflict sheds CD and recruits CI neurons on the CPI axis; here the same
question on the generalization axis), and does the change in transfer follow the
change in composition across the 11–12 pairs? Within-block version: early vs late
trials of each rule block (the animal is adopting the rule; Fig 6b): does the
population's across-rule transfer, and the choice-bound fraction, rise from early to
late trials? That is the closest thing in hand to watching the dial turn.

**D. Link to the GLM.** Cross the binding calls with the lesion profile in each
regime (stimulus share vs choice share), and with the Figure 6c tuning types
(modality / rule-dependent / pure-rule / conflict).

## 3. Predictions, written before running

- A: choice neurons split into choice-bound (transfer across rules) and stimulus-bound
  (reverse across rules); TI neurons of the unisensory dial are mostly choice-bound;
  the population transfers across rules well above chance, and transfers to CG trials
  better than across rules.
- B: unisensory snCCGP and conflict snCCGP are positively correlated at the neuron
  level (against the CPI's r = 0.01), with TI neurons staying TI.
- C: if the paper's CPI result maps onto this axis, conflict raises % TI (sheds the
  non-generalizing neurons, recruits generalizing ones) and the across-rule transfer is
  correspondingly high; within a block, the choice-bound fraction and the transfer
  rise from early to late trials as the rule is adopted. A null here is informative:
  it would say the composition is fixed and only the readout changes.

## 4. Controls

Rule-block balance (both rules present with ≥ 8 trials per choice; sessions failing
it are dropped and counted); the animal's rule adoption (report all trials and
late-block trials separately; the early-block trials are near chance and the choice
labels are still the animal's choice); balanced accuracy and the side bias of errors;
split-half replication for every per-neuron sign; three mice, so per-mouse values
always alongside pooled; session pairs as the unit (n = 11–12) with neuron-level
statistics reported with session as a random effect; the matching of neurons across
days (use the registered pairs only).

## 5. Deliverables, order, cost

- Step 0: a per-trial choice-window epoch cache for the priming and VACANT sessions
  (all trials, all neurons, trial table aligned), one-time, about half a day.
- One standalone notebook, `analysis/notebooks/TI_TD_snCCGP_conflict.ipynb` from
  `analysis/build_ti_td_snccgp_conflict_notebook.py`, the dial notebook's style and
  figure convention; figures → `figures/ti_td_snccgp_conflict/`; results doc.
- Order: A (cheapest, self-contained) → B → C → D. About two working days after
  step 0.

## 6. Decisions for Akhil before coding

1. Treat CG trials as the positive-control third context (recommended).
2. Which session's choice class defines the group: priming, conflict, or the
   intersection for B and the union for A (recommended: intersection for B, each
   session's own class for A and C).
3. Whether the rule contexts use all ICG trials or only late-block trials once the
   animal follows the rule (recommended: both, all trials as headline).
4. The choice window in VACANT sessions: the same frames as the unisensory cache.
