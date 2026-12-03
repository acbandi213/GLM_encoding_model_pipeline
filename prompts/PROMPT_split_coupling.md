# Claude Code prompt — context-split coupling model (`GLM_uni_coupling_split`)

Paste everything below the line into Claude Code, run from the `GLM_encoding_model` repo root.

---

## Context

You are working in `GLM_encoding_model/`, the Poisson group-lasso encoding pipeline behind the paper *Dissociable parietal subnetworks support adaptive multimodal decisions* (mouse PPC, 2P imaging, ~60,495 L2/3 neurons).

Fig. 4's central claim is that **context-invariant (CI) neurons couple more strongly to the population than context-dependent (CD) neurons** — coupling gain declines with |CPI| (Pearson r = −0.27, n = 25,114 responsive neurons). CI-from-CI gain 0.087, CD-from-CD gain 0.063.

**There is a serious threat to that claim, and this task tests it.**

`models/unisensory/GLM_uni_coupling.py` sets `CONTEXTS = [1, 2]` (visual **and** audio pooled), and `core/session_pipeline.py::add_coupling_predictor` fits **one PCA basis** and — via `fit_glm_single_session` — **one coupling weight vector per neuron across both contexts**. Per-context FDE is only an *evaluation* split of a jointly-fit model.

Now consider a neuron that **remaps** across contexts (active in both, different/inverted relationship to the population in each). It has +w in visual and −w in audio. A single shared weight averages them toward zero. **Group lasso makes this much worse than ridge would**, because it is retain-or-discard per group: a coupling group with near-zero *net* benefit is zeroed outright, so the measured gain isn't merely small, it's ~0.

And a remapping neuron is a **CD neuron by construction** — the same non-stationarity that makes the behavioural GLM fail in one context (→ high |CPI| → labeled CD) also makes the coupling model fail. So *"CD neurons couple less"* may reduce to *"neurons that remap are poorly fit by stationary models, and we measured both axes with stationary models."*

This objection survives every SNR/fit-quality control, because a remapping neuron can be high-SNR and beautifully fit *within* each context and still land at |CPI| ≈ 1 with zero coupling gain.

**The test:** keep the pooled PCA basis, but let each neuron have **separate coupling weights per context**. This is a nested model — shared coupling is the special case `w_vis = w_aud` — so a held-out FDE comparison is clean.

Two possible outcomes, both publishable:
- Gap survives under split weights → Fig. 4 is real and now bulletproof against this objection.
- CD gain rises to CI levels → the claim was stationarity, and the finding transforms into something arguably better: *CD neurons don't couple **less**, they couple **differently in each context**, and a context-blind model reads that as no coupling.* CI = stable coupling, CD = switching coupling.

Do not optimise for either outcome.

---

## Deliverable

A new model variant `GLM_uni_coupling_split` that reuses the existing pipeline, plus the analysis comparing it to the existing shared-coupling and base models.

### Design

Same as `GLM_uni_coupling` (unisensory trials, contexts 1 & 2, pooled PCA, `n_pcs=5, n_lag_bases=4, lag_frames=8`), with one change:

Each of the 20 coupling columns is duplicated into a **visual-masked** and an **audio-masked** copy, using `metadata['context']` (1 = visual, 2 = audio), yielding **10 predictor groups** — `network_pc{1..5}_vis` and `network_pc{1..5}_aud` — of 4 columns each, in place of the current 5 groups.

This is the same masking idiom the design matrix already uses for the sum-coded `audio_context` / `visual_context` groups. Follow that convention.

---

## Hard constraints

1. **Import the pipeline, never fork it.** Add the new predictor builder to `core/session_pipeline.py` (e.g. `add_split_coupling_predictor`, or a `split_by_context=` argument on `add_coupling_predictor` — your call, but do not copy-paste the function). The runner goes in `models/unisensory/GLM_uni_coupling_split.py` and must follow the `GLM_uni_coupling.py` template exactly: `MODEL_NAME` / `MODEL_TAG` / `MODEL_DIR` / `MODEL_PREFIX` block, `_filter_contexts`, `check_session_results`, `MasterLog`, `run_all_sessions`, same CLI flags (`--no-skip`, `--metric`).

2. **Save where every other model saves.** `{BASE_DATA_PATH}/{mouse_ID}/{date}/GLM_uni_coupling_split_results/` with `glm_uni_cpl_split_full.pkl`, `glm_uni_cpl_split_lesion_{group}.pkl`, `glm_uni_cpl_split_lesion_all.pkl`. `BASE_DATA_PATH` is `/Volumes/Akhil Data/Akhil/ProcessedData` — an external drive. **Check it is mounted and fail loudly if not.** Never write results anywhere else.

3. **Sessions come from `config/session_registry.py::PPC_AVC`.** Do not hardcode a session list. ⚠️ **The registry currently contains 40 sessions** (IS-2-1L 14, IS-3-1R 2, JP-2-1L 6, KA-1-00 2, KA-2-00 3, KO-5-1L 8, KO-6-00 5) but the manuscript reports **39**. This discrepancy is known and unresolved. **Report the exact count you process and which sessions succeed/skip/fail. Do not silently reconcile it.**

4. **The train/test split MUST be identical to the existing runs.** The entire analysis is a within-neuron difference of FDEs across three models. If the 70/30 trial split or the 3-fold CV grouping differs between the split model and the existing `GLM_uni` / `GLM_uni_coupling` results, the difference is contaminated by split noise and the result is meaningless. **Audit this first** (Phase 0): determine whether `fit_glm_single_session` is deterministic given the same session, whether a seed is set, and whether the split is recoverable from the stored pkl. If it is not reproducible, stop and report — do not proceed with a mismatched split.

5. **Scale and orthogonality of the masked columns — get this right or the result is confounded.** `add_coupling_predictor` currently z-scores each coupling column across *all* frames and then appends. If you mask *after* that z-scoring, each masked column has ~half zeros, reduced variance, and a **non-zero mean that correlates with the context indicator** — so the split coupling groups will (a) sit on a different regularisation scale than the shared groups and (b) steal variance from the sum-coded `visual_context` / `audio_context` groups, inflating apparent coupling gain.
   **Required:** center and scale each masked column **using only the frames where its mask is active**, so that within its own support it is zero-mean and unit-variance, and therefore orthogonal to that context's main-effect indicator. Document this choice in the docstring. A scale difference alone will move ΔFDE, so this is not cosmetic.

6. **Don't change the λ path, optimizer, CV procedure, basis functions, responsiveness threshold (FDE > 0.1), or CI/CD cutoffs** (CI |CPI| < 0.1, CD |CPI| ≥ 0.8). The only difference from `GLM_uni_coupling` is the coupling group split.

7. **Reuse the existing coupling-gain definition; do not invent one.** Read how gain is computed downstream (start with `analysis/notebooks/GLM_analyses_paper_figures.ipynb`, and `get_ci_cd_masks` / `subpop_coupling_gain_loo` in `core/session_pipeline.py`) and match it exactly. Note there are two routes in this repo — nested ΔFDE vs the canonical `network_pc` lesion — and prior work validated they agree (r = 0.972). State which you use and why.

---

## Phases — stop at each gate and report

### Phase 0 — Audit (no code changes)
Report before writing anything:
- Is the train/test split reproducible across runs? Where is it set? Is there a seed? (Constraint 4.)
- How is coupling gain computed downstream? Which pkl fields does it read?
- What does `glm_uni_cpl_lesion_all.pkl` actually lesion — all groups, or all coupling groups?
- Is `add_coupling_predictor`'s PCA fit on train+test (the docstring says yes, leakage accepted)? Confirm the split version inherits this identically — **do not "fix" it**, that would break comparability with the published numbers.
- Confirm `metadata['context']` is a per-frame array with values 1 (visual) and 2 (audio).
- Rough per-session wall-clock for the existing `GLM_uni_coupling` run, so we can estimate the full sweep.

**Then stop and report.**

### Phase 1 — Implement + synthetic ground-truth validation ← the most important gate
Implement the predictor builder and runner. Then **before touching real data**, validate on a synthetic session (see `testing/synthetic_session.py` and `code testing/Simulated_neurons_for_testing.ipynb` for the existing idiom).

Build a synthetic session containing, at minimum:
- **(a) stationary-coupling neurons** — same coupling weights in both contexts;
- **(b) sign-flipped-coupling neurons** — coupling weights inverted between contexts (the remapping case);
- **(c) uncoupled neurons** — behaviour only, no population drive;
- **(d) context-gated-but-stationary-coupling neurons** — driven in one context only, but with the same coupling sign in both.

Required outcomes:
- Shared-weight model recovers gain for (a), ~0 for (b), ~0 for (c).
- **Split-weight model recovers gain for both (a) and (b)**, ~0 for (c).
- The split model does **not** manufacture gain for (c) — this is the false-positive check and it is the one that matters most.
- Group (d) separates the "gating" from the "remapping" explanation — report what each model gives.
- Degenerate check: set both masks to all-ones → the two groups become perfectly collinear duplicates → confirm the model behaves sanely (and note that this is *not* a valid comparison, just a plumbing test).

**If the split model can't recover (b) in synthetic data, the whole test is worthless. Stop and report.**

### Phase 2 — Single-session pilot
Run one real session (pick a large one from `IS-2-1L`). Report, per context and for CI vs CD separately:
- `FDE_base` (existing `GLM_uni`), `FDE_shared` (existing `GLM_uni_coupling`), `FDE_split` (new)
- `gain_shared = FDE_shared − FDE_base`, `gain_split = FDE_split − FDE_base`
- `context_specific_coupling = FDE_split − FDE_shared` ← the new per-neuron index
- Sanity: on **training** data `FDE_split ≥ FDE_shared` (nested, more parameters). On held-out it may go either way. If `FDE_split < FDE_shared` on *train*, something is wrong — likely the scale/centering in constraint 5.
- Wall-clock, extrapolated to the full registry.

**Then stop and ask before the full run.**

### Phase 3 — Full run
Only after I approve. All registry sessions, `skip_existing=True`, MasterLog on. Monitor and report failures.

### Phase 4 — Analysis
Produce, across all sessions:
1. **The decisive panel** — coupling gain **in each neuron's preferred context** vs |CPI|, from the split model. (CD neuron at CPI = −1 → its audio-fit gain; CI neurons → mean of both contexts.) Pearson r with CI. **If this is still ≈ −0.27, Fig. 4 survives. If it goes to ~0, the claim was stationarity.**
2. `context_specific_coupling` vs |CPI| — is coupling remapping concentrated in CD neurons?
3. CI vs CD gain under shared vs split weights, side by side, with the paper's current numbers (0.087 / 0.063) as reference.
4. The same broken out by lesion-defined encoding class — **port the classifier from `analysis/notebooks/GLM_analyses_paper_figures.ipynb` cell 3 (`build_neuron_df`), do not reinvent it.**

**Interpretation guardrails:**
- Absolute FDE/gain values from the split model are **not** comparable to the published 0.087 / 0.063 — the split model has 40 coupling columns vs 20 and a different penalty budget. **Only the CI-vs-CD contrast within a single fitting regime is interpretable.** Say this explicitly in the report.
- Report n per group and use the paper's stats convention: Wilcoxon signed-rank for paired session-level, Mann–Whitney U unpaired, Pearson r for correlations, mean ± s.e.m.

Write an **HTML results doc** (I validate by reading these — follow the convention in `RNN_modeling/report/`), plus the per-neuron dataframe as CSV.

---

## Known traps in this codebase

- **A knob that silently does nothing looks exactly like a knob that doesn't help.** Two prior bugs in the sibling RNN project made entire sweeps no-ops (a buffer overwritten by a checkpoint; dead code behind a `NameError`). **Before trusting any result, prove the split is live** — e.g. assert the vis and aud coupling weight vectors are actually different for at least some neurons, and that the masked columns have the expected sparsity pattern.
- **Self-prediction leakage.** `add_coupling_predictor` defaults to `exclude_col=None` (the target's own activity is in the PCA; ~1/n, deemed negligible for the full population). This exact leakage previously fabricated a 5× backbone/periphery effect in a 128-unit RNN and had to be killed with LOO. For the full population, **keep the existing behaviour for comparability** — but flag it in the report.
- Don't compare across fitting regimes (see guardrails above).
- The external drive must be mounted.

## Style

- Match the surrounding code style exactly. No new dependencies.
- Ask before any run longer than ~30 min.
- If something contradicts this prompt, **tell me rather than working around it**. Report anything that looks like it invalidates the test design.
</content>
