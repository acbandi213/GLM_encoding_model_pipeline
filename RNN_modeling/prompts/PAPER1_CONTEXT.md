# Paper 1 modeling — shared context brief

**Every Paper 1 prompt references this file. Read it first.**

**Run every prompt from the `GLM_encoding_model` repo root.** All paths below are relative to that root.

---

## Project split (2026-07-16)

The manuscript has been split into two papers.

- **Paper 1** — encoding across unisensory and multisensory tasks. Figs. 1, 2, 3, 5 (minus 5m), 6 (minus 6l–m). **This is the active paper.**
- **Paper 2** — population coupling. Fig. 4, 5m, 6l–m. **Out of scope. Do not work on coupling.**

**Consequence that matters:** coupling was the only non-GLM axis corroborating the CI/CD partition. Without it, *every* remaining piece of evidence for the partition comes from the same FDE measurement — CPI is a ratio of FDEs, encoding class is a ΔFDE lesion profile, the Fig. 5 enhancement is a ΔFDE, the Fig. 6 reorganization is a change in a ratio of FDEs. One measurement, one failure mode. Measurement-validation is therefore load-bearing, not a formality.

---

## The scientific goal

Establish, mechanistically, **what makes a unit context-invariant (CI) or context-dependent (CD), and what those subpopulations are for.**

**Headline target:** CCGP (cross-condition generalization performance, Bernardi et al. 2020) and shattering dimensionality (SD) are *population-geometry* measures that have never been attributed to identifiable neurons. The claim to test:

> **CCGP is carried by CI units; SD is carried by CD units.** The Bernardi tradeoff is a division of labour between two identifiable subpopulations, not a property of the population as a whole.

Correlational in the mice, causal in the model (lesion CI → CCGP collapses).

---

## Definitions — use these exactly

```
CPI = (FDE_visual − FDE_audio) / (FDE_visual + FDE_audio)
```

FDE_visual / FDE_audio are **held-out predictive performance** of a model trained on visual + audio trials jointly and evaluated per context. **Not** lesion contributions.

- **Responsive:** FDE > 0.1 in at least one context
- **CI:** |CPI| < 0.1 · **CD:** |CPI| ≥ 0.8 · **Intermediate:** everything between
- **Encoding class:** leave-one-group-out lesion of the **base** model, assigned to the largest ΔFDE; "mixed" when the top two are within 10%

---

## Real-data reference numbers

Population (39-session analysis set, n = 25,114 responsive of 60,495):

| quantity | value |
|---|---|
| responsive fraction | 0.406 |
| CI | 6,634 (26.4% of responsive) |
| CD | 3,456 (13.8%) |
| **intermediate** | **~59.8%** |
| **CI:CD ratio** | **1.92** |

Decoding (Fig. 2, n = 39 sessions): choice within 0.93 / 0.91, across 0.73 / 0.73. Outcome within 0.97 / 0.96, across 0.82 / 0.83.
Subpopulation decoding (Fig. 3f): CI within 0.97, across 0.93. CD within 0.81, **across 0.55 (near chance)**.
Across-context accuracy scales with CI fraction (r = 0.69, P < 0.001) but not CD fraction (r = 0.29, n.s.).

Encoding classes: choice 8,187 (32.6%) · kinematics 6,986 (27.8%) · outcome 5,296 (21.1%) · mixed 2,087 (8.3%) · visual 1,636 (6.5%) · audio 922 (3.7%).

**Session count:** the registry has **40**; the notebooks comment out `KO-6-00/2026-04-06`, giving the **39** that reproduces n = 25,114 exactly. Match whichever set you are comparing against and say which you used.

---

## RNN reference numbers (enriched model, 39 runs, `RNN_modeling/report/seed_loo.csv`)

| | model | real | status |
|---|---|---|---|
| CI:CD ratio | **1.05** (only 42% of runs CI>CD) | **1.92** | ~2× off |
| CI frac of responsive | 0.353 | 0.264 | over |
| CD frac of responsive | 0.366 | 0.138 | **2.6× over** |
| mass at extremes | **72%** | **40%** | far too polarized |
| responsive fraction | 0.398 | 0.406 | good |
| task accuracy | 0.888 | 0.75–0.76 | high |

**CI and CD units emerge without being imposed** (~33 CI / 34 CD of ~93 responsive per run). The partition emerges; the proportion is wrong and the population is over-polarized.

---

## Project history — read before proposing anything

The RNN work has **five failed phases**, all of them attempts to reproduce the coupling result (Paper 2, now out of scope). Read `RNN_modeling/context/memory/MEMORY.md`, then `RNN_modeling/context/memory/rnn-fde-residual-confound.md`.

**This history does not directly threaten Paper 1's modeling** — the failures were about coupling *gain*, a quantity Paper 1 does not use. But the *failure modes* recur and are the reason for the rules below.

### Failure modes that have actually happened in this codebase

1. **Single-seed results that were noise.** Measured across-seed SD: gain 0.086, slope ~0.19. Configs must differ by ≳0.26 single-seed to be distinguishable. Several published-internally "findings" were retracted at z ≈ 1.6.
2. **Silent no-op knobs.** `cd_gate` was a persistent buffer overwritten by the checkpoint; `g_ci` was dead code behind a `NameError`. Entire sweeps measured nothing. *A knob that silently does nothing looks exactly like a knob that doesn't help.*
3. **Self-prediction leakage — twice.** Naive block coupling included the target in its own class PCA and fabricated a 5× effect. The same leakage recurred in the split-coupling synthetic validation, where 14 clone targets formed their own principal component. **Assume it will happen again.**
4. **Synthetic validation that passed while measuring nothing.** Three bugs (PCA of `exp(drive)` not recovering linear latents; context ≡ time; group-level leakage) made a validation "PASS" with no signal present.
5. **Nested-model reasoning failing under group lasso.** A model with more groups pays more penalty, declines, under-fits, and loses FDE on *train and test*. The null for a structure-differing comparison is not zero — it must be measured with a structure-matched sham.

---

## Non-negotiables

- **Import the GLM pipeline, never fork it.** `core/session_pipeline.py` is the engine. RNN activity is injected as `neural.deconv` via monkeypatched `BASE_DATA_PATH` with `mouse_ID='RNN'` — see `testing/synthetic_session.py`.
- **Port classifiers, don't reinvent them.** The encoding classifier is `build_neuron_df` in `analysis/notebooks/Figure_4_analysis_plots.ipynb` (`mixed_margin=0.9`, lesion the **base** model). It has been verified 100% label-identical across 60,495 neurons — keep it that way.
- **Multi-seed or it didn't happen.** 8–10 seeds, report mean ± SD, compare against a measured null, never against zero.
- **Prove every knob is live** before trusting a sweep. Assert it changes the forward pass.
- **Leave-one-out everywhere** a unit could contribute to its own predictor.
- **Report negative results as results.** "Mechanism X does not move Y" belongs in the memory file.
- **Never write outside the repo and `BASE_DATA_PATH`** (`/Volumes/Akhil Data/Akhil/ProcessedData` — external drive, check it's mounted).
- **Ask before any run over ~30 min or any multi-seed sweep.**

---

## Adopted design conventions — Wang et al. 2026, Neuron 114

*Dynamic coordination and segregation mechanisms in higher cortex for parallel task processing* (doi:10.1016/j.neuron.2026.06.001). Mouse M2, dual-task, 2P + opto + RNN. **Adopt their conventions rather than inventing our own** — they are published, validated, and make our results directly comparable.

**Architecture (their Methods, verbatim where it matters):**

- Rate RNN, 100 units, τ = 100 ms, **sigmoid** activation, σ_rec = 0.05
- **80 excitatory / 20 inhibitory, Dale's law via `W_rec = W_rec,+ · D`** where `W_rec,+` is non-negative trainable and `D` is a fixed diagonal ±1 mask
- **Readout from excitatory units only**
- Init: gamma(shape 0.1, scale 1.0) for E→E, gamma(0.2, 1.0) for I→I, scaled by class size for stability
- von Mises-tuned input units; BPTT + Adam, lr 0.01, batch 16; L2 on `W_rec` and L1 on unit activity, both 1e-4

**Why adopt the E/I structure now, even though Paper 1 doesn't need it:** Sourmpis et al. 2026 (eLife) showed generic sigmoidal RNNs generalize poorly to held-out optogenetic perturbations, and that structured E/I is what fixes it. Paper 2's in-silico holographic work will need it. Building it in now costs little and avoids a later port that breaks a working solution.

**Two-phase training, and this is the important one:** they train single-task first with all parameters free, then dual-task with **`W_in` and `W_out` frozen, updating only `W_rec`**. This is directly applicable to our uni → CG → ICG arc and is the principled way to ask whether regime change requires input/readout remapping or only recurrent reorganization.

**Network screening:** they trained 20 networks and analyzed the **10** that met pre-stated behavioural criteria. Defensible, but **the criteria must be pre-specified and the exclusion count reported** — otherwise it is a garden of forking paths, and our across-seed variance makes us especially vulnerable.

**Robustness:** their geometry result was shown to survive varying L1/L2, dropout, and hidden-layer size (their Fig. S9). Match this.

**Differences from our task, worth keeping straight:**

- **Their context is explicitly cued** (6 context input units, 2 per condition). **Ours is uncued — context must be inferred from which modality is informative.** This remains our differentiator; no RNN in this literature uses uncued modality context.
- **Dual-task (do two things at once) demands *segregation* to avoid interference. Context-dependent single-task (do the same thing from different cues) demands *sharing* to enable abstraction.** Opposite computational pressures. The two papers bracket the space, and that is a useful framing rather than a conflict.
- Their per-unit classes ("coordination units") are defined **by their weights on the coding dimensions themselves**. Ours are defined by an **independent GLM encoding model**. Ours is the cleaner attribution and we should say so.

## Key code locations

| what | where |
|---|---|
| GLM engine | `core/session_pipeline.py` |
| Session registry | `config/session_registry.py::PPC_AVC` |
| Model runners | `models/unisensory/`, `models/multisensory/` |
| Fig. 2 decoding (SVM, trial balancing, coding dimension) | `analysis/notebooks/Figure_2_analysis_plots.ipynb` |
| Encoding classifier | `analysis/notebooks/Figure_4_analysis_plots.ipynb` cell 3 |
| Existing context-invariance work | `analysis/notebooks/Q2_Context_Invariance.ipynb` |
| RNN tasks | `RNN_modeling/rnn/task*.py` |
| RNN GLM readout | `RNN_modeling/readout/glm_readout.py` |
| RNN reports | `RNN_modeling/report/*.html` |
| Memory | `RNN_modeling/context/memory/` |

## Reporting

HTML report in `RNN_modeling/report/` following `RNN_modeling/report/results_2026-07-14_remap_breakthrough.html`. **Lead with the null and the negative results, not the best seed.** Update `RNN_modeling/context/memory/` with anything that would change a future decision.
</content>
