# Claude Code prompt: do higher task demands recruit more task-dependent (TD) neurons?

Paste everything below the line into Claude Code and run it from the `GLM_encoding_model` repo root.

---

## Context

The paper finds that, in mouse PPC (visual vs auditory task) and macaque FEF (saccade vs pursuit), choice neurons range from
task-independent (TI) to task-dependent (TD). TI neurons support transfer of a choice readout across tasks, and TD neurons work
against it.

- **Index:** single-neuron cross-task generalization index, snCCGP (`analysis/sn_ccgp.py`).
- **Classes:** TI / TD = top / bottom 20 % of the index, pooled within a species.

**What the multitask RNNs showed** (`paper_figures/figure_rnn.ipynb`, supplement `figure_s_rnn_multitask.ipynb`):
- The relationship between two tasks sets the TI / TD mix. Pairs whose response mapping changes (spatial vs abstract,
  reversed) have more TD than TI.
- The TD units in those pairs code the stimulus side rather than the response side.

**The hypothesis to test now (Akhil):** tasks with higher demands require more TD neurons. The natural data test is the
multisensory conflict task, currently shown in supplementary Figure S5 (`paper_figures/figure_s5.ipynb`).

### What the conflict data are

`analysis/paper/setup_switch.py` builds everything; read it, but do not edit it.
- **Session pairs `E`:** 9 usable same-day pairs from 3 mice. Each pairs a short unisensory block (visual vs auditory task, the
  "priming" block, 38–59 trials) with a conflict block.
- **The conflict block:** visual and auditory cues are presented together and a covert rule (visual rule vs audio rule) says
  which one to follow. Rules switch when performance passes 65 % over 30 trials.
- **Neurons:** the dual-task choice neurons `BOTH` (698), labelled TI / Int / TD from the unisensory index (Figure S5 redefines
  the classes as the 20 % tails). There is also a priming-only robustness set of 1,361 neurons.
- **Indices already computed:** `BOTH.prim_snCCGP` (uni, visual vs auditory task) and `BOTH.conf_snCCGP` (conflict, visual rule
  vs audio rule). Figure S5c plots one against the other.

Earlier notes record facts that constrain any design here; check each in the code:
1. Uni and conflict blocks are recorded the same day, so the comparison is cross-paradigm, not cross-day. Uni blocks are tiny
   (about 5–20 trials per task × choice cell), so uni-side numbers need cross-fitting, and in-sample uni TD values are
   selection artefacts.
2. On incongruent conflict trials, the auditory side = 1 − the visual side; on congruent trials the two sides agree. Within one
   rule, choice is collinear with the relevant cue. The full rule × cue × choice table has ≥ 5 trials in every cell in only 4 of
   9 pairs, so analyses that need the whole cube can never reach significance.
3. Conflict "XOR" is the stimulus configuration, not rule × choice (`analysis/xor_conflict/`).
4. Mouse TD neurons are largely single-cue (own modality 0.71 vs other 0.61), and about half reverse between the uni blocks
   (`Uni_to_CG_transition.ipynb`).
5. Never test snCCGP against 0.5: the stimulus-preserving null sits at 0.507 / 0.518 (`analysis/sn_ccgp.py`, Gate 1 notes).
   Use label-shuffle or stimulus-preserving nulls.

## The core difficulty: "demand" is confounded with what changes between the two tasks

Before any analysis, write down how each candidate comparison could produce more TD neurons without demand having anything to
do with it. The main confounds:

- **Input overlap.**
  - The uni pair changes the input (visual cue vs auditory cue). The conflict rule pair keeps the input fixed (both cues on
    every trial) and changes only the rule.
  - A modality-specific neuron is TD in the uni pair.
  - In the conflict pair it is TD only on incongruent trials, and there only because the relevant cue swaps sides between the
    rules. That makes it a stimulus-side coder, exactly like the RNN's reversed-mapping TD units.
- **Stimulus vs choice structure.** On incongruent trials across the two rules, choice follows the visual cue under one rule and
  the auditory cue (the opposite side) under the other. So a pure cue-side neuron is mechanically reversed. On congruent trials
  it is not.
- **Noise and trial counts.**
  - Fewer trials or weaker tuning compress the index toward 0.5, which changes how many neurons cross fixed cuts.
  - Harder conditions usually come with lower behavioural accuracy and weaker choice coding.
  - Match trial counts and within-task selectivity, or show the result survives that matching.
- **Error trials.** Choice labels include errors. In demanding conditions errors are more common, and on error trials choice
  and the relevant cue dissociate.

**A pilot from the RNN that cuts against the hypothesis** (ReLU networks, 0.90 exclusion, `multitask_ti_td/ed_compute.py`
`unit_table`):

| pair | % TI | % TD |
|---|---|---|
| DM 1 vs DM 2 (each task uses one modality: the uni analog) | 21 | 21 |
| Ctx DM 1 vs Ctx DM 2 (both modalities, a rule picks one: the conflict analog) | 24 | 14 |
| Dly DM 1 vs Dly DM 2 | 19 | 15 |
| Ctx Dly DM 1 vs Ctx Dly DM 2 | 18 | 13 |
| DM 1 vs MultSen DM (redundant cues) | 27 | 8 |

So the network's conflict analog has *fewer* TD units than its uni analog. That contradicts the hypothesis as stated, unless
input overlap explains it, since the Ctx DM pair shares its inputs. The first job is to separate demand from input overlap.

## Questions, in order (stop and report after each)

### Q0 · Define "demand" and pre-register predictions

Propose 3–5 operational definitions of demand that the data or the networks can vary. For each, state:
- what is held fixed;
- the predicted direction (more TD under higher demand);
- what would count as a failure.

Candidates to consider (add your own):
- **Paradigm:** conflict rule pair vs uni pair (same day, same neurons). Confounded by input overlap.
- **Trial type within the conflict block:** incongruent (cue conflict, high demand) vs congruent (low demand), with the index
  computed across rules within each trial type. Confounded by the stimulus–choice structure; say how.
- **Learning state:** trials just after a covert rule switch (uncertain rule, behaviour below criterion) vs late in a block.
  The rule pair is the same, so this is the cleanest demand manipulation in the data. Trial counts after each switch are small.
- **Behavioural difficulty across sessions or rules:** for example, the rule that follows the animal's non-dominant modality
  (TD neurons follow the behaviourally dominant modality; see notes 4 and 5). Few sessions, so treat it as correlational.
- **Networks:** within a fixed task relationship, vary only difficulty:
  - stimulus coherence in DM / Ctx DM;
  - noise level;
  - adding a distractor (DM 1 vs Ctx DM 1 with the irrelevant modality turned on or off);
  - the proportion of incongruent trials in Ctx DM.

  The networks allow true manipulations (new test trials, or retraining on a harder curriculum), which the data do not.

Write the predictions to `analysis/td_demand/PREDICTIONS.md` before running anything, with the date.

### Q1 · RNN: does demand change the TI / TD mix once the task relationship is held fixed?

Cheapest test first, on the trained networks (no retraining):
1. Repeat the pilot table properly: % TI / % TD for every DM-family pair, with the network as the unit of analysis (10
   networks, paired Wilcoxon).
2. Inside Ctx DM 1 vs Ctx DM 2, split test trials into congruent (both modalities favour the same side) and incongruent. Compute
   the index across the two rules within each trial type, with matched trial counts.
3. Difficulty sweep: re-simulate DM 1 / DM 2 / Ctx DM 1 / Ctx DM 2 test trials at several coherence levels with the trained
   weights. Recompute the index at each level, matched for within-task accuracy where possible.
4. Report whether TD rises with demand once input overlap is fixed (step 2), and once task identity is fixed (step 3).

Reuse `multitask_ti_td/` (features, `q1.py` index code, `ed_compute.py` helpers, `train.run_trials`). Only if steps 1–3 are
ambiguous, propose (do not run) a retraining experiment, for example a conflict-heavy curriculum.

### Q2 · Mouse: conflict rule pair vs uni pair, same neurons

1. Recompute both indices with matched trial counts: subsample the conflict block to the uni block's per-cell counts, many
   draws. Use held-out halves or cross-fitting, as in Figure S5.
2. Compare the distributions with fixed cuts (the Figure S5 cuts) and with tails pooled within each paradigm. Report:
   - % TD and % TI per session pair;
   - the median index;
   - the paired Wilcoxon over the 9 pairs, and a mixed model with mouse as the random effect.
3. Separate input overlap from demand:
   - compute the conflict index on congruent trials only and on incongruent trials only;
   - classify each neuron as cue-side vs choice-side coding, as in the RNN supplement panel l (stimulus vs response AUC on
     trials pooled over rules).

   Does the conflict TD class consist of cue-side coders?
4. Nulls: label shuffle within rule, and the stimulus-preserving null.

### Q3 · Mouse: demand within the conflict block (the cleanest test)

1. Index across rules early after a switch (first N trials, below the 65 % criterion) vs late in the block (last N trials
   before the next switch). Use the same neurons, matched N, and congruent/incongruent balanced or stratified.
2. Per-neuron change in the index: early − late. Do the unisensory TI / TD labels predict who changes?
3. Behaviour link: across session pairs and rules, % TD (or the median index) vs conflict accuracy. Use a mixed model with mouse
   as the random effect. Report it as correlational.

Check trial counts first: 30-trial criterion windows and few switches per session may make this underpowered. If so, say so
plainly and stop.

### Q4 · Synthesis

One plain-language page:
- the question;
- what "demand" turned out to mean operationally;
- the result for each definition;
- whether the data and the networks agree;
- what the paper can and cannot say.

Pay special attention to any case where more TD units come with higher demand only through input overlap or cue-side
coding. That would be a "TD = stimulus coding" result, not a "demand" result.

## Ground rules

- Work in `analysis/td_demand/` (new). One notebook per question (`analysis/notebooks/TD_demand_Q*.ipynb`), with figure code in
  the notebook cells, one cell per panel, in the paper style (`paper_figures/paper_style.py`).
- Do not edit:
  - `analysis/paper/setup_switch.py`;
  - `paper_figures/*.ipynb`;
  - `multitask_ti_td/*.py`;
  - any existing cache.

  Import from them. New caches go under `{BASE_DATA_PATH}/_td_demand_cache/` and `multitask_ti_td/ed_cache/td_demand/`.
- Lead every analysis with intuitive plots: example neurons' choice tuning in each condition and raw preference scatters,
  before any derived index. Explain every plot in plain language: question → how → result → what it means, with at most 3
  simple plots per analysis.
- The unit of analysis is the session pair (mouse) or the network (RNN). Two-sided Wilcoxon, exact p. No pooled-neuron p-values
  presented as independent.
- Do not change thresholds, windows or class definitions to rescue the hypothesis. If it fails, report the failure plainly.
- Use "TD" for "does not transfer" (not "flips") unless reversal is shown.
- The M2 and human data are out of scope.
- Commit nothing. Stop and report after each question with a short summary and the decisions you need from Akhil.
