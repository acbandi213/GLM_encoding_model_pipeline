# Prompt A — Geometry battery on the real data

**Read `RNN_modeling/prompts/PAPER1_CONTEXT.md` first.** Run from the `GLM_encoding_model` repo root.
**Real data only. No RNN work, no training, no coupling analysis in this prompt.**

---

## 1. Why this runs first

Paper 1's headline claim is:

> **CCGP (cross-condition generalization performance) is carried by context-invariant units; shattering dimensionality is carried by context-dependent units.** The Bernardi tradeoff is a division of labour between two identifiable subpopulations, not a property of the population as a whole.

The RNN's job, later, is to supply causal evidence via lesions. **But if CI units don't carry CCGP in the actual mice — or if the effect is explained by CI units simply being better-fit — there is nothing for the model to explain.**

This prompt is the go/no-go. It needs no training, costs days, and produces a Paper 1 figure either way. It also fills a genuine gap: the paper reports cross-context decoding but never places it in the CCGP / parallelism / shattering framework the abstraction literature uses. Fig. 2's cross-context decoding is already a special case of CCGP — this makes that explicit and adds the measures that are missing.

**Do not tune anything to reach a positive result. The point of running this first is that it can say no.**

---

## 2. The condition structure — get this right, everything depends on it

The task has three binary variables that are **fully crossed**:

```
context  (visual / audio)  ×  stimulus (left-rewarded / right-rewarded)  ×  choice (left / right)
        = 8 conditions
```

**Outcome is not a fourth variable — it is the XOR of stimulus and choice** (correct when they match). That is exactly the Bernardi-style design, and outcome being a nonlinear dichotomy is a feature: it is the kind of dichotomy shattering dimensionality exists to measure.

This also matches what the pipeline already does — Methods balance trials across "the four stimulus × choice combinations" within each context, i.e. these 8 cells.

**Consequence for feasibility:** 4 of the 8 conditions are error trials (choice ≠ stimulus). At ~75% accuracy these are the scarce cells, and they are what limits the battery. Phase 0 must quantify this before anything is promised.

Use the same epochs as Fig. 2 — stimulus epoch (cue onset → +2 s) and choice epoch (−2 s → turn onset). Report both; do not pool them silently.

---

## 3. Phase 0 — Audit and feasibility *(no analysis yet)*

Report all of the following, then **stop**:

1. **Trial counts per condition per session.** The 8-cell table above, per session, with the min across cells. State plainly:
   - Is the full 8-condition battery feasible? With 8 conditions there are **35 balanced (4v4) dichotomies** for SD, and CCGP requires held-out conditions.
   - If error cells are too thin, what is the largest defensible condition set? A 4-condition version (context × choice, correct trials only) still supports CCGP for choice across context — that is the minimum viable analysis and it is still worth doing.
   - **Do not promise a battery the data cannot support.** Say what is feasible and propose the fallback.
2. **What already exists.** Read `analysis/notebooks/Figure_2_analysis_plots.ipynb` (SVM decoding, trial balancing, coding-dimension computation) and `analysis/notebooks/Q2_Context_Invariance.ipynb`. Report what is reusable. **Reuse the existing trial-balancing and cross-validation conventions — do not invent new ones**, or the numbers will not be comparable to Fig. 2.
3. **CI/CD labels.** Confirm the route (`GLM_uni_results` → per-context FDE → CPI → thresholds) and that it reproduces **CI = 6,634** and **CD = 3,456** on the 39-session set. If it doesn't, stop and report — everything downstream depends on these labels.
4. **Per-session subpopulation sizes.** Distribution of CI and CD counts per session. CCGP on a subpopulation needs enough neurons; report the minimum viable n and how many sessions clear it.
5. **Decide: per-session or pseudo-population?** Per-session is cleaner and gives an n for statistics. If per-session CI/CD counts are too small, a pseudo-population pooled across sessions may be required — state the choice and its cost.

---

## 4. Phase 1 — Implement the battery

Follow Bernardi et al. 2020 (Cell 183:954–967). **State any deviation explicitly in the report.**

**CCGP.** For a given dichotomy, train a linear decoder on a subset of conditions and test on **held-out conditions never seen in training**; average over all valid train/test splits of conditions. With 4 conditions per side, train on 3-vs-3 and test on the held-out 1-vs-1.

**Parallelism score.** Pair conditions across the two sides of a dichotomy, compute the coding vector for each pair, take the mean cosine similarity between pairs, maximized over pairings.

**Shattering dimensionality.** Mean cross-validated decoding accuracy across all balanced dichotomies.

**CD alignment** *(added — nearly free, and the link to the modeling)*. Cosine similarity between the choice coding dimension in the visual context and in the audio context (`CD_choice,vis` vs `CD_choice,aud`). The paper already computes both per context (Fig. 2c,e).
This is the exact quantity Wang et al. 2026 (Neuron) manipulate via a loss term, so reporting it makes the result directly comparable and gives the later modeling a real-data target. Near ±1 = shared choice representation; near 0 = orthogonal/context-specific.
Report at the population level **and** from CI-only and CD-only subpopulations. *Prediction: high alignment from CI units, near zero from CD units.*

### Requirements — these are what make it interpretable

- **Match neuron count** for every subpopulation comparison, by subsampling to the smaller group over many random draws. **CCGP is strongly n-dependent; an unmatched comparison is meaningless.**
- **Also match on mean FDE.** CI neurons are better fit than CD neurons *by construction*. If CI carries more CCGP because those are simply higher-SNR units, that is a confound, not a result. **Report both the n-matched and the (n + FDE)-matched comparison.** This is the single most important control in this prompt.
- **Balance trials across conditions** (subsample to the min cell) exactly as Fig. 2 does.
- **Shuffle null for every measure** — permute the decoded label within condition.
- Report mean ± s.e.m. with n stated (sessions or draws — say which), Wilcoxon signed-rank for paired session-level comparisons, Mann–Whitney U unpaired.

---

## 5. Phase 2 — The comparisons

1. **Full population**, per session: CCGP, PS, SD for the choice, stimulus, context, and outcome (XOR) dichotomies. This is the descriptive backbone and a Paper 1 figure on its own.
2. **CI vs CD vs intermediate**, n-matched and (n+FDE)-matched.
   *Prediction: CI carries higher CCGP; CD carries higher SD; the two anticorrelate across subpopulations.*
3. **CCGP vs CI fraction, per session.** The paper reports across-context decoding scaling with CI fraction (r = 0.69, P < 0.001) and not with CD fraction (r = 0.29, n.s.). Does CCGP proper reproduce that?
4. **Sliding |CPI|.** CCGP and SD by |CPI| decile, n-matched per bin. **A monotone CCGP decline with |CPI| is the strongest form of the claim** — stronger than the binary CI/CD contrast, because it doesn't depend on the threshold choice.
5. **Intermediate units** (|CPI| 0.1–0.8). ~60% of the responsive population and completely unexamined. Do they carry CCGP, SD, both, or neither?

---

## 6. Phase 3 — Controls that decide whether this is real

Run all of these. **The result is not reportable without them.**

| control | why |
|---|---|
| **FDE-matched CI vs CD** | The headline confound — CI units are better fit by construction. If the effect dies here, it dies. |
| **Non-sensory CD only** | Visual (n=1,636) + audio (n=922) = **2,558 sensory-encoding neurons** against a CD population of **3,456**. A large share of CD may be *trivially* CD — a sensory neuron whose stimulus is simply **absent** in the other context (Methods: in the visual context, only gratings were presented). Recompute every CI/CD comparison excluding the visual and audio encoding classes. **If it survives, the result is about coding strategy; if not, it is about how many sensory neurons PPC has.** |
| **Per-encoding-class** | Does the CI>CD CCGP gap hold *within* choice, outcome, and kinematics separately? |
| **Random subpopulations, size-matched** | The null for any subpopulation claim. |
| **Shuffle null** | Per measure. |
| **Both epochs** | Stimulus and choice epochs separately — the result should not depend on which one you picked. |

---

## 7. Traps specific to this analysis

This codebase has produced confident wrong answers before. The ones that apply here:

- **Self-prediction / leakage.** It has happened twice — naive block coupling included targets in their own PCA and fabricated a 5× effect; clone targets formed their own principal component in a synthetic validation. Here the analogue is subtler: **the CI/CD labels come from a GLM whose FDE is computed on the same trials you are decoding from.** Check whether the decoder's train/test trial split can be made disjoint from the GLM's, and if not, say so explicitly as a limitation.
- **n-dependence.** CCGP, PS, and SD all scale with neuron count and trial count. Every comparison must be matched on both. An unmatched difference is not evidence.
- **Threshold artifacts.** CI (|CPI|<0.1) and CD (|CPI|≥0.8) are arbitrary cuts on a continuum. The sliding-decile analysis (Phase 2.4) is the threshold-free version — **if the binary contrast is significant but the decile trend is flat, believe the decile trend.**
- **Don't report a single unmatched headline number.** Report the matched version first.

---

## 8. Phase 4 — Report

HTML report in `analysis/reports/` following the existing convention (see `analysis/reports/results_2026-07-16_split_coupling.html`), plus a per-session CSV and a per-neuron CSV.

**Structure the report around the controls, not the headline.** Lead with the FDE-matched and non-sensory-CD comparisons. If the effect exists only in the unmatched analysis, say so in the TL;DR.

Answer these in one line each, at the top:

1. Is the full 8-condition battery feasible, or was a reduced set used?
2. Does CI carry more CCGP than CD, **n- and FDE-matched**?
3. Does it survive excluding sensory-encoding neurons?
4. Is the |CPI| decile trend monotone?
5. What do intermediate units carry?
6. What is the CD alignment (cos sim of the two choice CDs), population and by subpopulation?

---

## 9. The gate

**GO** — CI carries more CCGP than CD, FDE-matched, surviving the non-sensory restriction, with a monotone decile trend. The modeling proceeds to lesion-based causal attribution (prompt C).

**NO-GO** — the effect is explained by fit quality or by sensory neurons. The headline claim is then wrong and it is far better to know now. Report it plainly; **the geometry battery remains a Paper 1 contribution either way**, just a different one.

---

## 10. Non-negotiables

- **Analysis only.** Do not modify `core/` or `models/`. If a pipeline change seems necessary, propose it and stop.
- **Do not touch coupling** — that is Paper 2.
- `BASE_DATA_PATH` is `/Volumes/Akhil Data/Akhil/ProcessedData`, an external drive. **Check it is mounted and fail loudly if not.**
- Sessions come from `config/session_registry.py::PPC_AVC`. The registry has **40**; the notebooks exclude `KO-6-00/2026-04-06` to give the **39** that reproduces n = 25,114. **Use 39 for anything compared against published numbers, and state which set you used.**
- Port the encoding classifier from `analysis/notebooks/Figure_4_analysis_plots.ipynb` (`build_neuron_df`, `mixed_margin=0.9`, lesion the **base** model) — it is verified 100% label-identical across 60,495 neurons. Do not reimplement it.
- **Ask before any run over ~30 min.**
- **Report negative results as results**, and update `RNN_modeling/context/memory/` with anything that would change a future decision.
</content>
