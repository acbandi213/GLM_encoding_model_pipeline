---
name: rnn-encoding-classifier-spec
description: "The paper's encoding-group classifier ALREADY EXISTS (build_neuron_df in the paper-figures notebook, mixed_margin=0.9) — port it, don't invent. The handoff's group→type map is WRONG ('choice' is not a real group; turn_onset omitted)."
metadata: 
  node_type: memory
  type: project
  originSessionId: 932babde-f700-4fba-b258-49664bbf7944
---

For the Fig i / Fig j / gate-3 encoding classifier in [[rnn-phase5-twopop]]. Verified by reading the
source (adversarial multi-agent map+verify pass, 2026-07-14).

**1. THE CLASSIFIER ALREADY EXISTS — port it, do not invent a Mixed rule.**
`analysis/notebooks/GLM_analyses_paper_figures.ipynb`, cell 3:
`build_neuron_df(sessions, resp_threshold=0.1, mixed_margin=0.9)`. This is the rule that produced the
paper's Fig i composition. Any new Mixed criterion must reproduce it, not compete with it.

**2. THE HANDOFF'S GROUP→TYPE MAP IS WRONG.** `CLAUDE_CODE_PHASE5_TWOAXIS_HANDOFF.md` says
"choice→Choice, outcome→Outcome, velocity(+position_only)→Kinematics, audio_stim(+audio_context)→Audio,
visual_stim(+visual_context)→Visual". Coding that literally silently mis-scores every neuron:
- **There is no `choice` group.** The canonical name is **`choice_spatial`**. A bare `'choice'` group only
  exists under `include_combined_choice=True`, which defaults False (`core/predictor_builder.py:146`) and is
  never set by `generate_predictors`. Keying on `'choice'` KeyErrors or silently scores zero.
- **`turn_onset` also merges into Choice** — the handoff omits it. Omitting it under-counts Choice and
  inflates Mixed.
- **`velocity` is conditional** on `cfg.include_velocity=True` → RNN behavioral runs have **9** behavioral
  groups; latent/enriched runs have 8. **Derive the group list at runtime from `lesion['groups']`**, never hardcode.
- `pre_turn` does not exist in the base model (`include_pre_turn` defaults False).

Correct merge (matches the notebook + `config/session_registry.py:35-43 BASE_LESION_GROUPS`):
`Kinematics: [position_only, velocity]` · `Audio: [audio_context, audio_stim]` ·
`Visual: [visual_context, visual_stim]` · `Choice: [choice_spatial, turn_onset]` · `Outcome: [outcome]`.
Add an unmapped-group guard that RAISES — future flags (`include_context_choice`, `include_combined_stimulus`)
would otherwise be silently dropped from every neuron's score.

**3. LESION THE BASE MODEL, NOT THE COUPLING MODEL.** `GLMReadout.fit(run_lesion=True)` lesions the
*coupling* design (`X_cpl`/`cpl_res`) and harvests only `network_pc*`. Encoding deltas from that design are
CONTAMINATED — each behavioral group's unique contribution is measured against a model that still contains 5
population-PC groups able to absorb the lesioned signal. Lesion the base model instead (no
`add_coupling_predictor` step needed); it writes to a non-colliding namespace
(`GLM_uni_lesion_*` vs the coupling model's `glm_uni_cpl`).

**4. INDEX/PINFO BUG TRAP.** `self._load_filtered()` returns the **UNSPLIT** builder pinfo as its 4th element
(compound `sound`/`visual`, 6 groups). Passing it to `run_lesion_models` mis-indexes columns. Use
**`base['predictor_info']`** from the saved `GLM_uni_full.pkl` — that is the SPLIT pinfo (8/9 names) and the
pkl already carries every key `run_lesion_models` needs (`combined_train_mask`, `combined_test_mask`,
`test_masks`, `feature_group_size`, `test_frac_dev`). Do NOT re-run `prepare_features_for_glm`.
Ordering: `encoding_types()` needs `GLM_uni_full.pkl` → must run AFTER `rd.fit(...)`.

Full spec (placement, signatures, edge cases) in the workflow transcript:
`subagents/workflows/wf_6a443240-c91/`.
