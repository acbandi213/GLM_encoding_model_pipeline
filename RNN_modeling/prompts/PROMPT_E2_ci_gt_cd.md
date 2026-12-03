# Claude Code prompt — E2: make the network reproduce CI > CD coupling

Run from `GLM_encoding_model/RNN_modeling/`. Read `context/memory/MEMORY.md` first, then `rnn-fde-residual-confound.md`.

---

## The situation, stated honestly

This project has been trying to reproduce the paper's Fig. 4 finding — **context-invariant (CI) units couple to the population more than context-dependent (CD) units** — for five phases. It has never succeeded.

**I audited `report/seed_loo.csv` (39 runs, enriched model) before writing this prompt. The numbers are the most important thing in this document:**

```
slope_loo:    mean +0.091   median +0.079   range −0.315 … +0.527   26% negative
ci_gain_loo:  mean 0.245
cd_gain_loo:  mean 0.246     ← identical to CI
n_resp:       60–69 units
```

**Mean CI gain equals mean CD gain.** The slope distribution is centered slightly *positive* and swings ±0.4 across seeds. **Every single-seed "success" in this project's history — including `slope_loo = −0.3151` at row 0 — sits inside this noise distribution.** The `twopop` N=96 pass (−0.077) is the same story. The model has never produced a reliable CI > CD; it has produced *noise around zero*, occasionally sampled on the correct side.

Treat that as the null hypothesis to beat. Any new config must be shown to differ from **this measured distribution**, not from zero.

**Do not repeat the project's core mistake: reporting a single seed.**

---

## What we now know mechanistically

Three facts constrain the search. They come from the project's own history and from the real data.

**1. The failure mode is CD synchronization.** The Phase-4 meta-conclusion: *a broadcast signal couples everyone; context-gated CD units intrinsically co-vary → couple more.* Phase 5 sharpened it: `twopop` passed at N=96 and failed at N=256 (+0.753), because **CD-block self-coupling scales with CD population size**. The N=96 pass was a small-CD artifact. When CD units share a gate, they synchronize, own the top PCs, and take the coupling gain that should go to CI.

**2. ⚠️ A belief-driven gate may not fix this — it is still a shared signal.** The standing recommendation (from the previous handoff and my own earlier advice) was to replace the ground-truth context gate (`export_behav.py:55` → `model.set_context(meta['context'])`) with the network's noisy, lagging belief. **But every CD unit would still read the same belief.** A shared noisy signal synchronizes CD units almost as well as a shared clean one. This mechanism is *plausible but not obviously sufficient*, and it should be tested as one candidate among several — not adopted as the plan.

**3. The real data says CD neurons are numerous but do not dominate.** 3,456 CD neurons (13.8% of 25,114 responsive) — a large population that nonetheless does *not* own the population PCs. So real CD neurons are **context-dependent without being mutually synchronized**. The mechanism the data supports is **remapping**: each CD neuron has private tuning that changes with context, rather than a shared multiplicative gate. This is why `cd_remap` was the first mechanism ever to move CI (0.015 → 0.036 → 0.084).

**The working hypothesis for this phase:** CD units must be **context-dependent AND mutually decorrelated**. `cd_remap` is directionally right; CD gain 0.147 means they still share too much.

---

## Phase 0 — Re-baseline and establish the null (hours, no model runs)

**0a. Settle which quantity we are targeting.** Read `readout/glm_readout.py` and the analysis drivers. Determine whether `ci_gain_loo` / `cd_gain_loo` come from `global_coupling_loo` or `block_coupling_loo`.

The paper has **two different quantities** and they are not interchangeable (established 2026-07-16 by the split-coupling run):

| quantity | CI | CD | source model |
|---|---|---|---|
| Global coupling gain — **the r = −0.27 route** | **0.094** | **0.037** | `GLM_uni_coupling` |
| Subpop-LOO diagonals (Fig. 4j/k) | **0.087** | **0.063** | `GLM_all_ctx_cpl_subpop_results` |

The project has been tuning to **0.087 / 0.063 while targeting slope −0.27** — a subpop-LOO target paired with a global-model slope. If the readout computes global coupling, **the real targets are 0.094 / 0.037** and the CD defect is ~4× not ~2.3×.

**Output: a target table with the source model named for every number.** Then reconcile: `ci_on_ci` / `cd_on_cd` in `twopop_seed_metrics.csv` are block quantities → compare to 0.087/0.063. `ci_gain_loo` / `cd_gain_loo` → compare to whichever 0a establishes.

**0b. Formalize the null.** From `seed_loo.csv` and every other `*_seed_metrics.csv`: report the across-seed distribution of `slope_loo`, `ci_gain_loo`, `cd_gain_loo`, `ci_gain − cd_gain`. Compute the SE of the slope as a function of `n_resp`. **State explicitly how many seeds are needed to detect a true slope of −0.27 given the measured across-seed SD.** (Prior measurement: gain SD 0.086 → configs must differ by ≳0.26 single-seed. The slope SD looks like ~0.19 — verify.)

**0c. The N question.** All runs are N=96 or N=256, giving `n_resp` ≈ 60–100. A real session has ~1,500 neurons and ~600 responsive. Report the wall-clock scaling and whether N ∈ {512, 1024} is affordable. **More units cut the SE and change the CD-scaling regime — this may matter more than any mechanism.**

**Stop and report.**

---

## Phase 1 — Diagnosis before treatment (the part that has been skipped)

The project's pattern is: propose mechanism → run → fail → propose next mechanism. **Six mechanisms are on the refuted list.** Diagnose first.

**1a. Where does CD coupling gain actually come from?** Decompose the top-5 coupling PCs:
- For each PC, compute the loading mass on CI vs CD units, normalized by group size.
- Correlate each PC's time course against: the context label, the CD gate signal, the stimulus features, choice, the motor/running variables, and the CI shared drive.
- **Define `pc_ownership_CI` = the fraction of top-5 (behaviour-residual) PC variance attributable to CI units.**

**Predicted diagnosis (state whether it holds):** the model's PCs are CD-owned because CD units synchronize; the real data's PCs are CI-owned. If so, `pc_ownership_CI` is the **direct upstream cause** of the slope, and it is what mechanisms must move.

**1b. Measure `pc_ownership_CI` in the real data.** Same computation on real sessions (use the fitted `GLM_uni` base model for the behaviour residual). **This becomes a new target — signature 9 — and it is far more diagnostic than the coupling gain**, because it has no penalty confound and no GLM fit.

**1c. Build and validate a fast proxy.** Coupling gain requires a full Poisson group-lasso fit. Instead: regress out the design matrix linearly, take the top-5 PCs of the residual population, and compute each unit's linear R² from those PCs.
- **Validate against ~60 existing checkpoints in `results/`** — free validation data, no retraining. Correlate proxy vs true `ΔFDE_coupling` per unit and per config.
- **If r > 0.7, use the proxy as the inner loop.** Seconds instead of hours. Confirm all winners with the real metric. If r < 0.7, say so and abandon the proxy rather than trusting it.

**1d. Is the context signal leaking?** The behavioural GLM has sum-coded `audio_context` / `visual_context` groups. A multiplicative context gate on the rate is an **additive main effect in the Poisson log link**, so it should be *fully absorbed* by those groups and contribute **zero** coupling gain.
- Confirm those groups exist in the RNN's design matrix and are non-degenerate.
- If context is *not* being absorbed, CD's coupling gain is a **modelling bug, not a mechanism failure** — and that would explain the entire history. Check this before anything else in Phase 1.

**1e. CD synchronization, measured.** Mean pairwise correlation among CD units (behaviour-residualized), model vs real data. Same for CI units. **This is the hypothesis in one number.** Prediction: model CD ≫ real CD; model CI ≈ or < real CI.

**1f. Structural vs functional CD.** Prior finding: **31 of 45 functional-CD units were structurally CI**. Recompute all gains on `model.cd_mask_structural()` alongside the functional labels. If the two disagree this badly, "CD gain 0.147" may not be measuring CD units at all.

**Stop and report the diagnosis before proposing mechanisms.**

---

## Phase 2 — The N-scaling law

`twopop` passed at N=96 and failed at N=256 because CD-block self-coupling scales with CD population size. **Characterize this rather than working around it.**

Run the current best config at N ∈ {96, 256, 512, 1024}, ≥3 seeds each. Report `slope_loo`, `ci_gain_loo`, `cd_gain_loo`, `pc_ownership_CI`, `n_resp`, and mean CD–CD correlation vs N.

**The interpretive question:** real data has 3,456 CD neurons that do *not* own the PCs. If the model's CD ownership grows with N while the real one doesn't, the model's CD units are synchronized in a way real ones are not — which localizes the defect precisely and tells you the mechanism must act on **CD–CD decorrelation**, not on CI.

---

## Phase 3 — Mechanisms

**Declare the predicted effect on `pc_ownership_CI` and on CD–CD correlation BEFORE running each.** A mechanism that moves neither is refuted regardless of what the slope does.

Candidates, in priority order:

1. **Orthogonal private remap targets.** If each CD unit's off-context drive is an independent random projection, at N=256 with ~35 CD units those projections will be **correlated by chance** in a low-dimensional input space. Explicitly orthogonalizing them should decorrelate CD units. *This follows directly from the diagnosis and is not on the refuted list.*
2. **`cd_remap` → 1.0** (full remap, no residual shared gate). The dose-response was 0.015 → 0.036 → 0.084 on CI; check whether the residual gate is what keeps CD at 0.147.
3. **Belief-driven gate with PRIVATE per-unit read-out weights/thresholds.** Not the shared belief — the shared version is subject to the objection in fact 2 above. Private weights are what decorrelate.
4. **Increase CI shared variance** (`ci_shared_gain` / `ci_shared_drive`) — but note the orthogonalized-CI-drive route is **already refuted** (motor projection cut 3.75M×, CI gain unmoved). Only pursue if 1a shows CI units are *under*-loaded on the PCs.

**⚠️ Do NOT re-propose (refuted, documented):** fragment-CD-across-types · `nuisance_gain` as unmodelled variance (CI FDE went *up*) · `gain ≈ f(1−FDE)` (per-unit R² = 0.033, refuted 4×) · orthogonalized CI drive · coupling ∝ firing rate (the paper explicitly refutes Okun choristers) · `motor_readout_frac`.

---

## Phase 4 — Confirmation

Only for configs that pass the proxy and move `pc_ownership_CI` in the right direction.

- **8–10 seeds. Report mean ± SD and compare against the Phase-0b null distribution**, not against zero.
- **Report CI and CD gain together, always.** They are anti-correlated by construction — the PCs are a zero-sum resource, which is why every prior config had *offsetting* errors (base-nuisance: CD right/CI wrong; remap: CI right/CD wrong). A single-metric report hides exactly this.
- Full signature table, one parameter set, simultaneously:

| # | signature | target | source |
|---|---|---|---|
| 1 | responsive fraction | 0.406 | base |
| 2 | CD fraction | 0.138 | base |
| 3 | CI coupling gain | **per 0a** | name it |
| 4 | CD coupling gain | **per 0a** | name it |
| 5 | coupling–\|CPI\| slope | **−0.27** | `GLM_uni_coupling` |
| 6 | context-specific coupling, CD-concentrated | **+0.0032; CD +0.0065, CI +0.0016** | split run, sham-corrected |
| 9 | `pc_ownership_CI` | **per 1b** | new |

Signature 6 is new (split-coupling run, 2026-07-16) and is a **constraint on `cd_remap` strength**: real CD neurons remap their coupling *slightly*. It cuts toward the known failure mode — useful as a brake on over-correcting.

---

## Non-negotiables

- **Prove every knob is live.** Two prior bugs made entire sweeps silent no-ops: `cd_gate` was a persistent buffer overwritten by the checkpoint, and `g_ci` was dead code behind a `NameError`. *A knob that silently does nothing looks exactly like a knob that doesn't help.* Assert the parameter changes the forward pass before trusting any sweep.
- **LOO always.** `block_coupling_loo`, never naive — naive block coupling includes the target in its own class PCA and previously fabricated a 5× backbone/periphery effect. That same leakage recurred in the split-coupling synthetic validation. It is this codebase's most persistent failure mode.
- **Group-lasso sham for any structure-differing comparison.** Nested reasoning fails under group lasso: a model with more groups pays more penalty, declines, under-fits, and loses FDE on train *and* test. On real data the null for `split − shared` was **≈ −0.015, not 0**. If you compare variants with different group counts, add a structure-matched sham with meaningless labels and report the *difference*.
- **Import the GLM pipeline, never fork it.**
- **Ask before any run over ~30 min or any multi-seed sweep.**
- **Report negative results as results.** "Mechanism X does not move `pc_ownership_CI`" is worth as much as a pass and belongs in the memory file.

## Stopping rule

The slope has gone +0.527 → +0.031 across the project and **has never reliably gone negative**. If, after Phase 3, no mechanism moves `pc_ownership_CI` toward the real value AND the 8–10-seed slope does not separate from the Phase-0b null toward −0.27, **stop and report that the constructive route has failed.** Do not start a sixth phase. E7 (multi-mechanism), E6 (in-silico holographic) and E5 (ablation) all inherit this architecture and are not worth starting until this lands.

## Output

HTML report in `report/` following the existing convention (`results_2026-07-14_remap_breakthrough.html`), plus updated `context/memory/`. Lead with the Phase-0b null and the Phase-1 diagnosis — not with the best seed.
</content>
