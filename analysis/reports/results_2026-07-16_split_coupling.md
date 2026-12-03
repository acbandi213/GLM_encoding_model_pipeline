# CD neurons couple less — and it is not a stationarity artifact

**Split-coupling test of Fig. 4** · 2026-07-16 · 40 sessions × 3 masks (120 fits) · 25,406 responsive neurons · 7 mice

*Context for a reader with no history: this is the Poisson group-lasso encoding pipeline behind the paper "Dissociable parietal subnetworks support adaptive multimodal decisions" (mouse PPC, 2P imaging, ~60,495 L2/3 neurons). Repo: `GLM_encoding_model/`. Task structure: mice do a visual-context block and an audio-context block ("unisensory", contexts 1 and 2).*

---

## TL;DR

**Fig. 4 survives.** The CI>CD coupling gap is present under **every** model variant. Giving each neuron **separate coupling weights per context** does not rescue CD coupling to CI levels. The objection — that remapping neurons are scored as uncoupled by a context-blind model, so CD only *looks* less coupled — is **refuted at the magnitude that would matter**.

**The sham control was essential and nearly changed the answer.** Raw `split − shared` is **negative** (−0.018 CI / −0.004 CD), which reads naively as "the split model loses coupling." But the **sham** (meaningless labels, identical 10-group structure) gives −0.019 / −0.011: almost the entire apparent loss is a **group-lasso penalty handicap**, not biology. The test as originally specified had **no way to detect this** and was biased toward confirming Fig. 4.

**The objection had a small kernel of truth.** There *is* a genuine, CD-concentrated, context-specific coupling: **+0.0032** sham-corrected (CD +0.0065), rising with |CPI|, and it **survives the drift control** in sessions where context ⊥ time. But it closes only **~8.7%** of the CI>CD gap — roughly an order of magnitude too small to be the story.

---

## The threat being tested

Fig. 4 claims context-invariant (CI) neurons couple to the population more strongly than context-dependent (CD) neurons (Pearson r = −0.27 vs |CPI|; CI |CPI| < 0.1, CD |CPI| ≥ 0.8).

But `GLM_uni_coupling` fits **one coupling weight vector per neuron across both contexts**. A neuron that **remaps** — active in both contexts, inverted relation to the population in each — has +w in visual and −w in audio. A single shared weight averages them toward zero, and group lasso, being retain-or-discard per group, then drops the group outright.

Such a neuron is **CD by construction**: the same non-stationarity that makes the behavioural GLM fail in one context (→ high |CPI| → CD) also makes the coupling model fail. So *"CD neurons couple less"* could reduce to *"neurons that remap are poorly fit by stationary models, and we measured both axes with stationary models."*

This objection survives every SNR/fit-quality control, because a remapping neuron can be high-SNR and beautifully fit *within* each context and still land at |CPI| ≈ 1 with zero coupling gain.

**The test:** keep the pooled PCA basis, give each neuron **separate coupling weights per context** (`network_pc{1..5}_vis` / `_aud`, 10 groups × 4 columns = 40 coupling columns vs the shared model's 5 × 4 = 20). Shared coupling is the nested special case `w_vis = w_aud`, so a held-out FDE comparison is clean.

**Gain definition** (matches Fig. 4 exactly — `GLM_analyses_paper_figures.ipynb` cell 43):

```
gain = ((FDE_cpl_vis − FDE_base_vis) + (FDE_cpl_aud − FDE_base_aud)) / 2
```

with |CPI| and responsiveness (FDE > 0.1) taken from the **base** model. Reads only `_full.pkl['test_frac_dev_per_ctx']` — no lesion files needed.

---

## Q0. Audit — four things settled before writing any code

| question | answer |
|---|---|
| Is the train/test split reproducible? | **Yes**, verified empirically, not just from the seed. The split is a pure function of `metadata` (seeded `default_rng(42)` + `train_test_split(random_state=0)`) and **never sees X**, so coupling columns cannot move it. Stored masks in the existing `GLM_uni` and `GLM_uni_coupling` pkls (fit weeks apart) are **bit-identical**. Asserted at fit time for all 120 fits. |
| How is coupling gain computed? | The nested per-context ΔFDE (cell 43, above). Reproduced the paper exactly: **r = −0.2681 at n = 25,114**. |
| The 40-vs-39 session discrepancy | **Resolved.** The notebooks comment out `KO-6-00/2026-04-06`. That 39-session set reproduces the paper's n = **25,114 exactly** — not a coincidence. All 40 have complete results on disk; this is an analysis-side exclusion, not missing data. |
| ⚠️ The "0.087 / 0.063" reference | **Wrong attribution.** Those are **not** this quantity — they are diagonal blocks of the **subpopulation-LOO** matrix (`GLM_all_ctx_cpl_subpop_results`), a different model. The route that yields r = −0.27 gives **CI 0.094 / CD 0.037**. Comparing split gains to 0.087/0.063 would be a cross-regime error. |
| `lesion_all.pkl` semantics | A **combined file of per-group lesions**, NOT a joint lesion. The name is a trap. |

---

## Q1. Synthetic ground truth — can the split model detect remapping at all?

**Method.** Five ground-truth neuron types on a synthetic session laid out in **ABAB context blocks** mirroring the real structure: **(a)** stationary coupling, **(b)** sign-flipped (the remapping case), **(c)** uncoupled, **(d)** gated (one context only), **(e)** time-flipped (coupling inverts with *time*, ignoring context). `testing/validate_split_coupling.py`.

**Result — GATE PASSED, 13/13.**

| ground truth | gain_shared | gain_split | split − shared |
|---|---|---|---|
| (a) stationary | 0.6012 | 0.6010 | −0.0001 |
| **(b) sign-flipped (remapping)** | **0.0575** | **0.5626** | **+0.5051** |
| (c) uncoupled *(false-positive check)* | −0.0002 | −0.0003 | −0.0001 |
| (d) gated | 0.0708 | 0.2863 | +0.2155 |
| (e) time-flipped *(confound check)* | 0.0202 | 0.0178 | −0.0024 |

The shared model recovers stationary coupling at 0.60 but the *same model* gets 0.058 on remapping — a **10× drop**. The split model recovers it at 0.56, costs nothing on (a), **manufactures nothing for (c)**, and does **not** credit a purely time-varying neuron as context-specific.

A **power check at the real effect size** (target SNR tuned so FDE_base = 0.194 ≈ the real 0.197) confirmed the test is not underpowered where it counts: true remapping gives **+0.0395** vs **−0.0003** for none.

### ⚠️ Three bugs in the synthetic itself — the first version "PASSED" while measuring nothing

Reported because each would have produced a confident wrong answer:

1. **PCA of `exp(drive)` does not recover linear latents.** With drive sd ≈ 1.3 the lognormal skew dominates the covariance → R²(latent | top-5 PCs) = **0.43**, and *adding more source neurons made it worse* (the tell). Fixed by keeping the drive near-linear → R² = **0.98**.
2. **Context ≡ time.** `generate_synthetic_session` emits all-visual-then-all-audio, so even pure-latent neurons looked context-asymmetric (FDE 0.166 vis vs 0.073 aud).
3. **Group-level self-prediction leakage.** 14 clone targets per type formed their *own* principal component, so the coupling PCs literally contained `cpl×(vis−aud)` (R² = **0.83** in full Y vs **0.01** in sources alone). The shared model "recovered" remapping at 0.49 by reading its own targets back.

The gate now **refuses to report a verdict** unless the PCs recover the latents and carry no remap leakage. *(Honest caveat: the leakage precondition now passes trivially given sources-only PCA — it is a regression guard, not an active test. It did fire and catch bug 3 before that change.)*

---

## Q2. ⚠️ The pilot — the finding that reframed the whole test

**Method.** One real session (IS-2-1L/2025-03-10, 2,115 neurons). Also refit `GLM_uni_coupling` in-process to measure the run-to-run noise floor, since neither the TF weight init nor the coupling PCA (`svd_solver='randomized'`, `random_state=None`) is seeded.

### Result A — the reproducibility threat is dead

| quantity | value |
|---|---|
| per-neuron FDE diff (refit − stored) | mean −0.00001, **sd 0.00018** |
| corr(refit, stored) | 0.999999 |
| effect / noise-floor sd | **325×** |

The stored `FDE_shared` from the earlier run is usable as-is — no need to refit the shared model alongside the split one (saved ~29 h).

### Result B — the nested train check FAILS, and the cause is structural

`FDE_split < FDE_shared` on **training** data (0.2985 vs 0.3067) in **77%** of neurons — impossible for a true nested superset. The original task spec flagged this as meaning "something is wrong, likely the scale/centering."

It is **not** the scaling (verified exact: within-support mean ≈ 0, std = 1.000000, zero support overlap). It is the **penalty**:

> The group-lasso penalty is **per group**: `Σ_g ||w_g||·√|g|` (`core/glm_class.py:127`). To express the **identical** function, the split model needs `w_vis ≈ w·σ_vis` and `w_aud ≈ w·σ_aud`, so it pays **(σ_vis + σ_aud)×** the penalty. Measured: σ_vis = 1.013, σ_aud = 0.989 → **exactly 2.002×**.
>
> It **declines to pay**: observed penalty ratio **1.49×**, with each context's weights shrunk to **~0.7×**. Under-fitting the coupling lowers **train AND test** FDE.
>
> **⇒ The null for `split − shared` is ≈ −0.015, not 0**, and it scales with the CV-selected λ.

The nesting sanity check is valid for unpenalised MLE but **cannot be satisfied here** — its failure is expected, not diagnostic.

*(Within-support centering does break exact nesting — it leaves a per-context offset; adding a context indicator restores R² = 0.999999. But that costs ~0.000057 FDE, **below the noise floor** and 0.4% of the observed effect. Not the cause.)*

**This means the test as originally specified was biased toward confirming Fig. 4.** A null result would have been indistinguishable from the model being penalised into silence. And the handicap is **data-dependent**, so it cannot be calibrated from synthetic data — where the clean signal selects a weak λ and the handicap vanishes entirely (csc ≈ 0, nesting holds 100%). **Only a real-data sham can measure it.**

---

## Q3. The three-mask design

**Method.** Three models with **identical structure** — 10 coupling groups, 40 columns, same penalty budget. Only the meaning of the 1/2 labelling changes. Same code path, different mask array.

| mask | labelling | measures |
|---|---|---|
| `context` | visual vs audio | the real test |
| `sham` | random trials **within** each context | the penalty handicap alone |
| `time` | early vs late **within** each context | session drift alone |

```
context_effect = csc_context − csc_sham
time_effect    = csc_time    − csc_sham
    where csc_v = gain_v − gain_shared
```

The `time` mask exists because **these sessions are context-BLOCKED** (ABAB, only 1–5 switches, runs of 60–100 trials), so context is partly confounded with time and a positive `context_effect` would otherwise be ambiguous between remapping and drift. Splitting *within* context (not session-half) is what keeps it orthogonal to context and defined for all 40 sessions.

**Mask validation across all 40 sessions:**

| check | result | reading |
|---|---|---|
| sham ~ context | max 0.028 | carries no context information |
| sham ~ time | max 0.175, mean 0.054 | small; any residual makes the handicap estimate *conservative* |
| **time ~ context** | **max 0.077**, mean 0.019 | orthogonal to context by construction |
| time ~ time | min 0.402, mean 0.751 | strongly tracks drift |
| context ~ time *(the confound itself)* | 0.01 – 0.87 | **9/40 sessions above 0.5** → free robustness split |

---

## Q4. Result — does the CI>CD gap survive?

**YES, under every variant.**

| model | CI gain | CD gain | gap (neuron) | MWU p | gap (session, n=40) | Wilcoxon p |
|---|---|---|---|---|---|---|
| **shared** *(published)* | +0.0941 | +0.0385 | **+0.0557** | <1e−300 | +0.0535 ± 0.0038 | 2.6e−11 |
| **split** *(per-context w)* | +0.0765 | +0.0342 | **+0.0423** | <1e−300 | +0.0411 ± 0.0031 | 3.5e−11 |
| sham *(penalty only)* | +0.0749 | +0.0277 | +0.0472 | <1e−300 | +0.0454 ± 0.0033 | 4.6e−11 |
| time *(drift only)* | +0.0787 | +0.0304 | +0.0483 | <1e−300 | +0.0463 ± 0.0034 | 2.6e−11 |

The correlation with |CPI| likewise persists:

| model | mean-of-contexts r | preferred-context r |
|---|---|---|
| shared | −0.2575 | −0.2174 |
| split | −0.2205 | −0.1631 |
| sham | −0.2456 | −0.2117 |
| time | −0.2510 | −0.2103 |

Giving CD neurons their own per-context coupling weights **does not rescue them**.

*Figures: `figures/figure_4_extra/extra_coupling_gain_vs_invariance_3way.svg` (the decisive panel — gain vs |CPI|, shared vs split overlaid), `extra_ci_cd_gain_shared_vs_split.svg`.*

---

## Q5. The controlled contrasts — **read these, not raw csc**

### Result A — the sham absorbs almost the entire apparent loss

| labelling | mean csc | CI | CD | r vs \|CPI\| |
|---|---|---|---|---|
| context | −0.0137 | −0.0176 | −0.0043 | +0.269 |
| **sham** *(penalty handicap)* | **−0.0170** | **−0.0193** | **−0.0108** | +0.189 |
| time | −0.0134 | −0.0155 | −0.0081 | +0.144 |

Raw `csc` is negative and would read as "the split model loses coupling." The sham — which encodes **nothing** — produces nearly the same number. **The loss is the penalty, not biology.**

### Result B — a small, genuine, CD-concentrated context effect

| effect | mean ± sem | CI | CD | r vs \|CPI\| | session p vs 0 |
|---|---|---|---|---|---|
| **context − sham** | **+0.0032 ± 0.0001** | +0.0016 | **+0.0065** | +0.127 *(p=2e−91)* | 1.8e−08 |
| time − sham | +0.0036 ± 0.0001 | +0.0038 | +0.0027 | −0.035 *(flat)* | 3.2e−09 |

*Figure: `extra_controlled_contrasts.svg` — left panel = raw csc per labelling (the sham line **is** the penalty-handicap baseline); right panel = sham-corrected effects. Only the right panel is interpretable.*

### Result C — it is context, not drift

**⚠️ The trap:** the population **means** of the context and time effects are statistically indistinguishable (+0.0032 vs +0.0036, paired session-level **p = 0.32**). A naive read stops here and concludes *"it's just non-stationarity."* That would be wrong. The two effects have completely different **structure**:

| test | result | reading |
|---|---|---|
| context effect vs \|CPI\| | r = +0.127 | **CD-concentrated** (the remapping direction) |
| time effect vs \|CPI\| | r = −0.035 | **flat** — drift hits everyone equally |
| **context-beyond-drift** (ctx − time) | CD **+0.0039** vs CI −0.0022<br>r = +0.144, p = 1.2e−117 | the CD-specific component is **real context** |

**The decisive control** — if this were drift, it should vanish where context is decorrelated from time. It does not:

| confound stratum | n sessions | CD context effect | CD time effect | session p vs 0 |
|---|---|---|---|---|
| **LOW** (<0.3) *context ⊥ time* | 22 | **+0.0058** | +0.0036 | 9.5e−07 *** |
| MID (0.3–0.6) | 10 | +0.0055 | +0.0032 | 3.9e−03 ** |
| HIGH (≥0.6) *context ≈ time* | 8 | +0.0085 | +0.0007 | 7.8e−03 ** |

*Figure: `extra_context_effect_by_confound.svg`.*

### Result D — but it is far too small to be the story

Because the CI>CD gap is a **difference** and the context effect raises **both** endpoints (CD +0.0065, CI +0.0016), the gap narrows only by the **differential**:

```
(ce_CD − ce_CI) / gap = (0.0065 − 0.0016) / 0.0557 = 8.7%
```

> **Correction:** an earlier draft reported ~12%. That was `ce_CD/gap`, which wrongly credits the CI uplift as zero. Caught by adversarial review; the honest number is **8.7%**, and the smaller value only strengthens the conclusion.

---

## Q6. By encoding class

Classifier ported from `Figure_4_analysis_plots.ipynb::build_neuron_df` (mixed_margin = 0.9), lesioning the **base** model. Verified **100.0000% identical labels** to the notebook across all 60,495 neurons.

| class | n | r shared | r split | CI shared | CD shared | CI split | CD split |
|---|---|---|---|---|---|---|---|
| Kinematics | 7,021 | −0.211 | −0.176 | 0.089 | 0.045 | 0.071 | 0.038 |
| Audio | 931 | −0.247 | −0.197 | 0.059 | 0.018 | 0.049 | 0.017 |
| Visual | 1,651 | −0.232 | −0.182 | 0.041 | 0.018 | 0.034 | 0.017 |
| Choice | 8,268 | −0.235 | −0.208 | 0.093 | 0.042 | 0.076 | 0.037 |
| Outcome | 5,423 | −0.120 | −0.090 | 0.107 | 0.070 | 0.089 | 0.063 |
| Mixed | 2,112 | −0.244 | −0.206 | 0.096 | 0.043 | 0.078 | 0.037 |

The negative slope holds in **every** class under both models. No class shows the CD-rescue the objection predicts.

*Figures: `extra_coupling_gain_vs_invariance_by_class_3way.svg`, `extra_coupling_delta_by_class_3way.svg`.*

---

## What would have gone wrong without each control

| control | without it, we would have concluded… |
|---|---|
| **sham** (penalty) | "the split model *loses* coupling (csc = −0.014), so context-specific coupling is negative/absent" — reading a regularisation artifact as biology, and **missing the real +0.0032 effect entirely**. |
| **time** (drift) | "there is a real context-specific coupling" — without knowing that a drift control produces an *equally large mean*. The claim would not have survived review. |
| **low-confound split** | "context ≈ time, so it's just non-stationarity" — the *opposite* error, discarding a real effect because the population means match. |
| **synthetic gate** | that a null result meant "no remapping", rather than "the model can't see it". The gate proves it can (+0.5051 at strong effect, +0.0395 at realistic effect). |

---

## Caveats

- **Cross-regime comparisons are invalid.** Absolute FDE/gain from the split model is not comparable to the shared model's (40 coupling columns vs 20, different penalty budget). Only the CI-vs-CD contrast *within* one fitting regime is interpretable — which is why every claim here is either a within-regime contrast or a sham-corrected difference.
- **Not bit-reproducible.** Neither the TF weight init (`tf.random.set_seed` is never called) nor the coupling PCA (`svd_solver='randomized'`, `random_state=None`) is seeded — both pre-existing, not introduced here. Measured impact: sd = 0.00018, **325× below the effect**. The train/test split *is* deterministic and was asserted identical to `GLM_uni` for all 120 fits.
- **Self-prediction leakage retained.** `exclude_col=None` (the target's own activity is in the PCA, ~1/2115) is kept for comparability with the published runs.
- **PCA fit on train+test** — inherited unchanged from the published pipeline; deliberately not "fixed", as that would break comparability.
- **The context effect is small.** +0.0032 is ~18× smaller than the gap it would need to explain. It is robust (p = 1.8e−08 session-level, survives the drift control) but should be described as a *second-order* effect, not a mechanism.

---

## Bug found in the published runner

`GLM_uni_coupling.py:261` calls `run_lesion_models` with `skip_existing=True` hardcoded. Running `--no-skip --lesions` therefore refits the full model but reuses **cached** lesion FDEs, so `lesion_all.pkl` pairs a new `full_test_frac_dev` with stale `delta_frac_dev` — `delta + lesion ≠ full`. Only bites with that explicit flag combination. **Fixed in the split runner; still present in the published one.**

---

## Files

| path | what |
|---|---|
| `analysis/notebooks/Figure_4_extra_analysis_plots.ipynb` | executed; Figure-4 conventions, all its coupling plots recreated with the split overlaid + the controlled contrasts |
| `analysis/split_coupling_analysis.py` | cross-session analysis; Panel 5 = the controlled contrasts |
| `analysis/split_coupling_{neurons,by_class}.csv` | per-neuron dataframe (25,406 rows) + per-class summary |
| `models/unisensory/GLM_uni_coupling_split.py` | runner, `--mask context\|sham\|time`, integrity asserts |
| `core/session_pipeline.py::add_coupling_predictor` | `split_by_context=` / `split_labels=`; default path verified **bit-identical** to git HEAD |
| `testing/validate_split_coupling.py` | synthetic gate (13/13); `--coupling-gain --tgt-rate` for power checks |
| `testing/verify_split_results.py` | audits every result vs `GLM_uni` masks; deletes unverifiable pkls |
| `runners/run_phase3_parallel.sh` | 3 workers × 8 threads (M2 Ultra, 24 cores) — **2.2–2.5× throughput**, ~46 h for 120 fits |
| `figures/figure_4_extra/` | 12 SVGs |
| `analysis/reports/results_2026-07-16_split_coupling.html` | this report with figures embedded |

---

## Bottom line

**Fig. 4 holds.** CD neurons genuinely couple to the population less than CI neurons — the gap survives per-context coupling weights, and survives the penalty, drift, and confound controls. The stationarity objection is **refuted**.

**And the objection was not baseless.** A small, genuine, CD-concentrated context-specific coupling exists (+0.0032; CD +0.0065; survives where context ⊥ time) — but it closes only **~8.7%** of the gap.

**Neither of the two outcomes the test was designed to distinguish.** The gap is real *and* there is a second-order context-remapping effect underneath it, an order of magnitude too small to explain it. It took three controls to separate the ~0.003 real effect from the ~0.015 penalty handicap and the confounded drift.

*All 120 fits verified: train/test splits bit-identical to `GLM_uni_results`; coupling splits live (w differs per group in 2115/2115 neurons on the pilot); 0 failures.*
