# Computational modeling plan — reproduce, then perturb

**Rev. 3** · 2026-07-16 · rewritten around the stated goal
**Goal:** reproduce the biological findings in a network, then run the holographic experiment in silico — excite CI vs CD units, measure influence as a causal readout of coupling — and ablate.

> Rev. 1–2 framed this as a defensive Fig. 7. That was the wrong frame. The arc below is the real one, and it changes what E2's bar is *for*.

---

## The arc

```
E2  reproduce the biology          ← load-bearing, currently unmet
 ↓
E7  what generates coupling?        ← the bridge (new; was cut from rev. 1)
 ↓
E6  in-silico holographic           ← stimulate CI vs CD, measure influence
 ↓
E5  ablation                        ← CI vs CD, behaviour + redundancy + rule switch
```

E4 (frozen-weight reorganization) is a **signature**, not a stage — it belongs inside E2 as one more thing the model must reproduce.

---

## 1. E2 is load-bearing. There is no route around it.

**You cannot ask "does exciting a CI unit produce more influence than a CD unit" in a model where CI and CD units couple identically.** The current best RNN has slope **+0.031 (flat)** against the real **−0.27**. In that model CI and CD units have the same coupling, so the influence experiment has no contrast to measure — and any difference you *did* find would be a property of the model's failure, not a prediction about biology.

This kills the "pivot to E4 standalone" option floated in rev. 2, and for the same reason: a frozen-weight reorganization claim in a model with no coupling architecture is a claim about the wrong network.

So E2's bar is not bureaucratic. **The multi-signature bar is precisely what makes E6 meaningful** — see §2.

**Current state:** CI solved (0.084). CD wrong (0.147). Slope flat, not negative. Emergence failed every route; twopop passed at N=96 and failed at N=256; two-axis failed at N=256. A simpler enriched model already reached flat (+0.067), statistically identical to the two-population apparatus. **The model can produce "no relationship." It has never produced "CI couples more than CD."**

### 1a. Re-baseline the targets first — one hour, gates everything

The RNN has two coupling readouts (`global_coupling_loo` = gate-1, `block_coupling_loo` = gate-2). The paper has two quantities:

| quantity | CI | CD | model |
|---|---|---|---|
| Global coupling gain (the **r = −0.27** route) | **0.094** | **0.037** | `GLM_uni_coupling` |
| Subpop-LOO diagonals (Fig. 4j/k) | **0.087** | **0.063** | `GLM_all_ctx_cpl_subpop_results` |

The RNN was tuned to 0.087/0.063 *while* targeting slope −0.27 — a subpop-LOO target paired with a global-model slope. **This may be fine**: if the RNN's CI/CD gains come from `block_coupling_loo`, 0.087/0.063 are correct and only the slope pairing was loose. If they come from `global_coupling_loo` split by group, targets are 0.094/0.037 and the CD defect is ~4× off, not ~2.3×.

**Read the readout, settle it, restate the target table with the source model named for every number.** Nothing else moves first.

### 1b. The new sixth signature

The split-coupling run (2026-07-16) added a constraint that did not exist when the model was last tuned:

> **Context-specific coupling: +0.0032 sham-corrected · CD +0.0065 · CI +0.0016 · r = +0.127 with |CPI|**

This is a direct constraint on `cd_remap` strength, and it **cuts toward the known failure mode**. The RNN's problem has always been CD units co-varying too much under a shared broadcast; the data says CD units should remap their coupling *slightly*. A noisy, graded, belief-driven gate would naturally produce partial, variable gating → small context-specific coupling. The mechanism fix and the new target point the same way.

### 1c. Signatures the model must hit — one parameter set

| # | signature | target | source model |
|---|---|---|---|
| 1 | responsive fraction | 0.406 | base |
| 2 | CD fraction | 0.138 | base |
| 3 | CI coupling gain | **re-baseline (1a)** | name it |
| 4 | CD coupling gain | **re-baseline (1a)** | name it |
| 5 | coupling–\|CPI\| slope | −0.27 | `GLM_uni_coupling` |
| 6 | **context-specific coupling (CD-concentrated)** | **+0.0032; CD +0.0065, CI +0.0016** | split, sham-corrected |
| 7 | *(E4)* CPI scrambles across rule switch | r ≈ 0.011 | cross-task |
| 8 | *(E4)* coupling conserved across switch | r ≈ 0.604 | cross-task |

**Simultaneously.** Two earlier configs had offsetting errors (base-nuisance: CD right/CI wrong; remap: CI right/CD wrong) — a single-metric report hides exactly that.

**Discipline:** across-seed SD is 0.086; single-seed configs must differ by ≳0.26 to be distinguishable. 1 seed → 8–10 seeds. And prove the knob is live — two prior bugs (`cd_gate` buffer overwritten by checkpoint; `g_ci` dead via `NameError`) made entire sweeps no-ops.

**Group-lasso sham:** any RNN comparison between variants with different group structure has a **non-zero null** and needs a structure-matched sham. On real data the sham absorbed −0.017 of an apparent −0.014 "effect." This applies to the block-coupling analyses directly.

---

## 2. The circularity trap in E6 — and the design that escapes it

**The objection, stated plainly:** you *impose* that CI units are more coupled. You then stimulate them and find they have more influence. You have measured your own assumption.

**Why it is not actually circular — this is the intellectual core of the experiment.** Statistical coupling (GLM ΔFDE: how much of a unit's activity the population predicts) and causal influence (perturbation: how much stimulating it moves others) are **different quantities**, and the mapping between them depends entirely on *how* coupling arises:

- Coupling from **shared input drive** → the unit is a *receiver*. Stimulating it should produce **little** influence.
- Coupling from **recurrent in-degree** → also afferent. Ambiguous.
- Coupling from **recurrent out-degree / hubness** → the unit is a *broadcaster*. Stimulating it should produce **large** influence.

This is exactly the Okun arrow-reversal: Okun's causal test predicts *"the response of a neuron **to** optogenetically driven increases in local activity"* and synapses **received** — the afferent direction. Whether a coupled neuron *exerts* more influence is untested, and there are principled reasons it might not (motor cortex: the *weakly* coupled cells were the behaviourally potent ones; Chettih & Harvey: net **suppression**).

**So the model can genuinely surprise you — but only if you don't hand it the answer.** And the honest problem is that the data constrains the *statistics*, not the *mechanism*. A single imposed architecture returns whatever mechanism you chose.

### The fix: multi-mechanism convergence (E7)

> **Build 2–3 architecturally distinct models that ALL reproduce signatures 1–8, differing in *how* CI coupling is generated** — e.g. (i) shared-input drive, (ii) recurrent in-degree, (iii) recurrent out-degree/hub structure. Then ask whether they make the **same** influence prediction.

Both outcomes are wins:

- **They converge** → the prediction is robust to the mechanism, not an artifact of one arbitrary choice. You have a real in-vivo prediction, defensible against "your model just returns your assumption."
- **They diverge** → the holographic experiment **discriminates between mechanisms**. That is a *stronger* motivation than a point prediction: *"this experiment distinguishes a shared-input from a recurrent-hub account of population coupling."* Nobody has that.

This also makes E2's multi-signature bar do real work: **the more independent signatures one parameter set must hit, the less freedom the architecture has, and the more the surviving mechanisms mean something.** Signature 6 (+0.0032) is especially valuable here because it constrains CD coupling *dynamics*, not just magnitude.

**Novelty of E7 itself:** the coupling ← degree vs input-weight vs PC1-loading dissociation is **unclaimed**. Sweeney & Clopath explicitly declared the degree mechanism "outside the scope of our study"; Reimann 2022 found degree but conflated it with manifold alignment.

---

## 3. E6 — in-silico holographic

**Design:** stimulate single units (and small ensembles) selected by CI/CD label and by coupling gain; measure the influence map over the rest of the network. Outputs: influence magnitude vs coupling gain; vs |CPI|; influence spread; sign (excitation vs net suppression); and whether CI stimulation shifts choice.

**State the hypothesis two-sided.** A high-coupled unit producing *more suppression* is a live outcome and predicting it in advance makes the experiment stronger.

**Deliverable for the real experiment:** effect size, number of cells to stimulate, trials needed — i.e. the power calculation for the 2P holographic experiment.

### The E/I timing question — decide deliberately

Sourmpis et al. 2026 (eLife) showed **generic sigmoidal RNNs generalize poorly to held-out optogenetic perturbations**, and that structured E/I + spiking is what fixes it. **Your model is a rate RNN with no Dale's law.** This paper predicts its perturbation predictions will be wrong.

Two orders, and the tradeoff is real:

- **Add E/I now** → land E2 once, on the architecture E6 actually needs. But it's a harder problem and E2 has never landed on the *easy* architecture.
- **Land E2 on the current architecture first, then port** → fail fast. If the mechanism can't work without Dale's law, it certainly won't work with it. Risk: the port breaks the solution and E2 is redone.

**Recommendation: land it on the current architecture first.** The information value of knowing whether the mechanism works at all dominates, and a mechanism that only works without Dale's law is a finding too. But budget the port — E6 without E/I is a hypothesis generator, not a twin, and should be labelled as such.

---

## 4. E5 — ablation

Ablate CD units, CI units, matched random sets. Measure per-context accuracy, the congruent redundancy gain (+9.0%), and rule-switch learning.

**Predictions:** CI ablation impairs all contexts (mirrors the opto: −16.3% visual, −23.3% audio, −19.4% congruent, deficit not different across contexts — a signature the model should reproduce). CD ablation is context-specific, abolishes the redundancy gain, blocks implicit rule inference.

**In-vivo realizable:** classify CD cells online with the GLM, holographically suppress them. Converts the paper's named limitation ("does not yet test whether CD reorganization is causally necessary") into a designed experiment with a model-derived effect size.

**Pre-register.** E2 tunes parameters against signatures 1–8. E5's and E6's predictions must be declared **held-out** and reported once, or they're fitting exercises dressed as predictions.

---

## 5. Sequence and gates

| # | step | cost | gate |
|---|---|---|---|
| 1 | **Re-baseline targets (1a)** | hours | restate table, name the source model for every number |
| 2 | **Belief-driven gate + signature 6** | days | 1 seed → 8–10 seeds. **Does the slope move off flat toward −0.27?** |
| 3 | *(if 2 passes)* E4 signatures 7–8 | days | frozen `W_rec` reproduces scramble + conservation |
| 4 | **E7 multi-mechanism** | weeks | ≥2 mechanisms pass 1–8 |
| 5 | **E6 influence** | weeks | convergence test across mechanisms |
| 6 | E5 ablation | days | pre-registered |
| 7 | *(optional)* E/I port | weeks | required before calling E6 a twin |

**Stopping rule for step 2.** The slope has gone +0.527 → +0.031 across the whole project and has never gone negative. If the belief-driven gate + signature-6 constraint doesn't move it materially toward −0.27 across 8–10 seeds, the constructive route has failed and the arc stops — because E7/E6/E5 all inherit E2's architecture. That is worth deciding in advance rather than in the moment.

---

## 6. Parallel data track — no model dependency

Independent of everything above, and cheap:

- **T1 (open).** The fit-quality confound is untouched by the split test. Disjoint-split estimation (CPI on trial-split A, gain on split B) + matched-FDE stratification + a permutation-based CD label whose bias runs backwards. Closes the last measurement objection to Fig. 4.
- **E3 + the new correlation.** Sign-reversal fraction at matched firing rates — and correlate it against the split run's per-neuron `context_specific_coupling` index. **Do the neurons that remap their tuning also remap their coupling?** Neither test answers this alone; it's days of work; and a yes makes it one coherent remapping phenomenon supporting the periphery story.
- **Manuscript fixes** — see §7.

---

## 7. Manuscript fixes (unchanged from rev. 2, still open)

- **Narrow the coupling novelty claim.** "First evidence coupling indexes a representational axis" → "…a representational-**geometry/abstraction** axis, in behaving animals, in a context-dependent decision task." Reimann 2022 already claims soloists/choristers "encode information using different strategies."
- **Caveat "coupling is a stable cellular attribute"** — Doost/Thiele 2025 (bioRxiv): attention reduces coupling; some cells switch condition-dependently.
- **Engage Raposo 2014 head-on** — "category-free" PPC is the direct opposite of CI/CD, cited (ref 6) only for cross-modal generalization. Escape: they tested tuning categories, never coupling.
- **Must-cite:** **Kuan et al. 2024 Nature 627:367–373** (PPC 2P+EM, opponent inhibition motif — glaring omission); Sweeney & Clopath 2020 (the "stable backbone / flexible substrate" framing is theirs); Waterhouse et al. 2026 PLOS CB (coupling↔stability in the Driscoll PPC data — cite before a referee does); Dubreuil 2022; Chettih & Harvey 2019; Reimann 2022; Daie 2021; MICrONS 2025.
- **Report the +0.0032 result** — one sentence. It's directionally supportive: CD neurons do reconfigure coupling more than CI neurons, just not enough to explain the gap.
- **Fix the runner bug** — `GLM_uni_coupling.py:261` hardcodes `skip_existing=True`; `--no-skip --lesions` pairs a fresh full model with stale cached lesion FDEs. Check whether that combination ever produced published numbers.

---

## Sources

- [Okun et al. 2015, Nature](https://www.nature.com/articles/nature14273) — coupling; the causal test is the **afferent** direction
- [Chettih & Harvey 2019, Nature](https://www.nature.com/articles/s41586-019-0997-6) — influence mapping from tuning similarity, never coupling
- [Sourmpis et al. 2026, eLife](https://elifesciences.org/articles/106827) — generic RNNs fail perturbation generalization; E/I fixes it
- [Sweeney & Clopath 2020, eLife](https://elifesciences.org/articles/56053) — coupling↔plasticity; degree mechanism "outside scope"
- [Reimann et al. 2022, PLOS ONE](https://doi.org/10.1371/journal.pone.0261702) — soloists/choristers "different coding strategies"; degree
- [Dubreuil et al. 2022, Nat Neuro](https://www.nature.com/articles/s41593-022-01088-4) — subpopulation structure; no CI class; feedforward not recurrent
- [Kuan et al. 2024, Nature](https://www.nature.com/articles/s41586-024-07088-7) — PPC wiring motifs
- [Daie et al. 2021, Nat Neuro](https://www.nature.com/articles/s41593-020-00776-3) — photostim coupling in ALM
- [Raposo et al. 2014, Nat Neuro](https://www.nature.com/articles/nn.3865) — category-free PPC
- [Waterhouse et al. 2026, PLOS Comp Biol](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1013130) — coupling↔stability in PPC
</content>
