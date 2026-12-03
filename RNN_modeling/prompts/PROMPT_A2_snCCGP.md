# PROMPT A2 — Single-neuron CCGP (snCCGP)

**An FDE-free replication of the CI/CD partition. Real data only. No training, no RNN.**

Read `RNN_modeling/prompts/PAPER1_CONTEXT.md` first. Run from the `GLM_encoding_model` repo root. This prompt is a sibling of Prompt A (geometry battery) and can run before, after or alongside it. Coupling is Paper 2 and out of scope.

**This prompt ends at Gate 2. Do not go past it.** Gates 3–4 (taxonomy + neuron-dropping; Fig. 5/6 replication) are a separate prompt, written only after Gate 2 says GO.

---

## 0. Why this exists

After the coupling split, **every remaining piece of evidence for the CI/CD partition comes from the same GLM FDE measurement.** CPI is a ratio of FDEs, encoding class is a ΔFDE lesion profile, Fig. 5's enhancement is a ΔFDE, Fig. 6's reorganization is a change in a ratio of FDEs. One estimator, one failure mode, no independent corroboration.

snCCGP is the second estimator. It measures the same thing — how well a neuron's choice signal generalizes across contexts — **from activity alone**: no GLM, no deviance, no ratio. If CI neurons have high snCCGP and CD neurons do not, the partition is confirmed by a measurement with a completely different failure mode, and the monoculture objection dies.

**It is also the population measure, evaluated one cell at a time.** Fig. 2g reports within 0.93 / across 0.73 for the population. snCCGP runs the *identical* estimator with a single neuron as the feature matrix. That framing is the paper's, and it is why the port must be faithful rather than reinvented.

**Novelty, so you know what you are protecting.** A literature sweep (2026-07-28) found zero published work on per-neuron CCGP or leave-neuron-out contribution to geometry metrics. The closest is Lin, Nieder & Jacob 2023 (*Sci Adv*), which decomposed PFC geometry into components carried by small subpopulations — but with sparsity/PCA loadings, **not** CCGP/PS/SD, and post hoc rather than from an independent model. Do not weaken the claim by sloppy method; it is currently unclaimed.

---

## 1. Definitions — use these exactly

Per session, per neuron *i*:

- **Contexts** `c ∈ {1 = visual, 2 = audio}` (`task_df['context']`; 0 = congruent, excluded here)
- **Choice** `y ∈ {0 = L, 1 = R}`
- **Stimulus** `s` — `Visual_Stim ∈ {0°, 90°}` in context 1, `Audio_Stim ∈ {0, 1}` in context 2
- **Feature** `x_i(trial)` = mean single-neuron activity over `frame_range` of the concatenated epochs, exactly as `GLMCodingDirectionAnalyzer._get_features` computes it for populations

Quantities:

| symbol | definition | population analogue |
|---|---|---|
| `sn_within_c(i)` | stratified 5-fold CV accuracy, trained and tested within context *c* | Fig. 2g "within" |
| `sn_within(i)` | mean over the two contexts | Fig. 2g "within" |
| `snCCGP(i)` | mean of (train ctx 1 → test ctx 2) and (train ctx 2 → test ctx 1) accuracy | **Fig. 2g "across"** |
| `snGap(i)` | `sn_within(i) − snCCGP(i)` | within − across |

**snCCGP is signed and can fall below 0.5.** Do not fold it to `|snCCGP − 0.5|`. A neuron whose choice preference *reverses* across contexts produces below-chance cross-context accuracy; a neuron that is simply undriven in one context sits at chance. That difference is information, and it yields a three-way taxonomy from activity alone:

| class | `sn_within_1` | `sn_within_2` | `snCCGP` | interpretation |
|---|---|---|---|---|
| **Invariant** | > null | > null | **> 0.5** | generalizing choice code |
| **Remapping** | > null | > null | **< 0.5** | context-specific, sign-reversed |
| **Absent** | > null | ≈ null (or vice versa) | ≈ 0.5 | undriven in one context |
| Non-coding | ≈ null | ≈ null | undefined | excluded from headline |

This is the non-GLM version of the trivially-CD audit — it separates *stimulus-absent* CD from *remapping* CD without using encoding class. Compute and report it at Gate 2 descriptively; the full taxonomy analysis is the next prompt.

**Analysis population is defined by activity, not by the GLM.** Include a neuron if `sn_within_c` exceeds its permutation null in at least one context. Do **not** pre-filter by `FDE > 0.1` for the headline — that would smuggle FDE back in. Report the overlap with the 25,114 FDE-responsive set as a descriptive.

**Primary variable is choice. Outcome is the pre-registered replication** (Fig. 2h analogue, within 0.97/0.96, across 0.82/0.83), and it has an advantage worth stating: outcome is not confounded with stimulus.

---

## 2. Expected magnitudes — read this before you panic

Population decoding is 0.92 within / 0.73 across. **Single neurons will be far lower.** Expect `sn_within` ≈ 0.55–0.70 for genuinely choice-coding cells and `snCCGP` ≈ 0.50–0.62. **The CI-vs-CD contrast is the result; the absolute values are not.** If single-neuron accuracies come back near population values, something is leaking — check the CV split first.

---

## 3. Gate 0 — data audit and the stimulus-balancing question **[STOP AND REPORT]**

**Nothing else runs until this is settled.**

The manuscript states: *"Trials were balanced across the four stimulus × choice combinations so that decoding could not exploit stimulus or choice frequency imbalances."* Reading `analysis/notebooks/Figure_3_analysis_plots.ipynb` cell 34 (`GLMCodingDirectionAnalyzer`), I do not see that implemented — the class passes `class_weight='balanced'` to `LinearSVC` and offers an `outcome_filter`, neither of which balances stimulus against choice. **This matters enormously here**: on correct-only trials, choice ≡ stimulus, so "choice" decoding is partly stimulus decoding, and cross-context generalization would be low for any sensory-driven neuron *for trivial reasons*. That would manufacture the snCCGP result in the direction we want. Unacceptable.

Do:

1. **Trace the actual call sites** that produced Fig. 2g/h and Fig. 3f. Report, for each published panel: which analyzer class, `epochs`, `frame_range`, `outcome_filter`, `n_splits`, `C`, and whether any balancing happens upstream in `DataLoader` / the construction of `AVC_data_normalized.pkl` / `analysis/notebooks/data_processing.py`. Quote the code.
2. **Per session (39-session set: the registry has 40; `KO-6-00/2026-04-06` is commented out in the notebooks and 39 is what reproduces n = 25,114)** report trial counts by context × stimulus × choice × outcome. Give the histogram of the smallest cell per context per session, and the number of sessions surviving a minimum-per-cell threshold `K` for `K ∈ {10, 15, 20, 25}`.
3. **State whether stimulus-balanced choice decoding is feasible**, and at what `K`, and how many sessions and neurons survive.
4. **If the published panels were not stimulus-balanced: re-run Fig. 2g/h and Fig. 3f with balanced trials** and report old vs new side by side (mean ± s.e.m., N = sessions, Wilcoxon signed-rank, exact p). Expect the across-context numbers to move. **Report the direction honestly even if it weakens the headline 0.73.** This is the point of the exercise.

**STOP. Report. Do not proceed to Gate 1 without a decision.**

---

## 4. Gate 1 — build and validate the estimator **[STOP AND REPORT]**

### Where the code goes

Core logic in **`analysis/sn_ccgp.py`** (a module, not a notebook), driven by a thin runner notebook `analysis/notebooks/Geometry_battery_snCCGP.ipynb`. Import the existing classes; do not fork them.

Suggested surface:

```python
def build_balanced_trial_sets(task_df, contexts=(1, 2), min_per_cell=15,
                              n_repeats=20, seed=0) -> list[np.ndarray]
    """Trial-index sets with equal counts in each (context, stimulus, choice) cell."""

def single_neuron_decode(x, y, ctx, method='linearsvc', n_splits=5,
                         seed=42) -> dict
    """Returns sn_within_per_ctx, snCCGP, and the 2x2 accuracy matrix for ONE neuron."""

def compute_snccgp_session(session_data, variable='choice', **kw) -> pd.DataFrame
    """One row per neuron: sn_within_1, sn_within_2, snCCGP, snGap, n_trials, mean_rate."""

def permutation_null(..., n_perm=200, pool_by=('n_trials_bin',)) -> pd.DataFrame
def split_half_reliability(..., n_repeats=20) -> pd.DataFrame
```

### Two estimators, one of them fast

Point estimates use the **identical** `Pipeline([StandardScaler, LinearSVC(C=1.0, class_weight='balanced', max_iter=5000)])` and `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` as `GLMCodingDirectionAnalyzer`. That is non-negotiable for the "same estimator at n = 1" claim.

The permutation null and the bootstrap need ~200 × 25,000 fits, which is why you also implement a **vectorised threshold estimator**: for a 1-D feature the decision boundary is a threshold, so per fold compute the training-fold class means, place the boundary at the (class-weighted) midpoint, take the sign from the class means, and score. Written over all neurons at once with numpy this is seconds, not hours. **Do not write a per-neuron Python loop over 25,000 neurons × 200 permutations — it will run for a working day and you will be tempted to cut the permutation count.**

Permute choice labels **within (context × stimulus) cells** so the null preserves stimulus structure. Pool permutations across neurons within trial-count strata to get a better-resolved null cheaply.

### Acceptance criteria — all five must pass

| | check | criterion |
|---|---|---|
| **V1** | Feed `single_neuron_decode` the *whole population* as features and compare to `GLMCodingDirectionAnalyzer` on the same sessions and seed | within/across accuracies identical to ≤1e-6. Proves the port is faithful. |
| **V2** | Fast threshold estimator vs `LinearSVC`, ≥2,000 real neurons | Pearson r ≥ 0.99 for both `sn_within` and `snCCGP`; mean abs. difference ≤ 0.01. **If this fails, use LinearSVC everywhere and say the null is expensive** — do not ship a fast path that disagrees. |
| **V3** | Permutation null calibration on label-shuffled data | null mean 0.500 ± 0.005; false-positive rate of the "coding neuron" criterion at α = 0.05 is 0.05 ± 0.01 |
| **V4** | Split-half reliability of `snCCGP` (trial-wise halves, stratified by context × stimulus × choice, 20 repeats, Spearman–Brown corrected) | reported, not thresholded. If corrected reliability < 0.3 the measure is too noisy per-neuron and Gate 2 must be read against that ceiling — flag it loudly rather than proceeding quietly. |
| **V5** | **Positive control.** Inject synthetic neurons into the real trial structure with known ground truth: (a) invariant choice tuning, (b) sign-reversing across context, (c) driven in one context only, (d) pure stimulus tuning, (e) pure noise | the taxonomy in §1 must recover a–c correctly, (d) must land in *Absent* or *Remapping* — **note which, it tells you how much of the CD population is stimulus-driven** — and (e) must fall below the coding criterion at the nominal rate |

V5 is not optional. This codebase has twice produced a validation that "passed" with no signal present (`RNN_modeling/context/memory/rnn-fde-residual-confound.md`). Ground truth or it didn't happen.

**STOP. Report all five. Do not proceed on a partial pass.**

---

## 5. Gate 2 — the headline **[STOP AND REPORT]**

### Pre-register first

Before computing anything in this section, **write the predicted direction and rough magnitude into the report file and commit it.** Then compute. The predictions are:

- CI neurons (|CPI| < 0.1) have `snCCGP` above chance; CD neurons (|CPI| ≥ 0.8) are at or below chance
- the CI–CD difference survives matching on `sn_within`
- CD splits into an *Absent* mode dominated by visual/audio encoding classes and a *Remapping* mode dominated by choice/outcome/kinematics classes

### Analyses

1. **Distribution** of `snCCGP` over coding neurons, against the null. Fraction significantly above chance, significantly below, and at chance.
2. **Headline correlation.** `snCCGP` vs `|CPI|`. Report **all three**: neuron-level Pearson r (N neurons, exact p); **per-session paired CI vs CD mean, Wilcoxon signed-rank, N = 39**; per-mouse, N = 7. The neuron-level r alone is not publishable — neurons within a session are not independent, and a referee will say so.
3. **Matched-decodability stratification.** Deciles of `sn_within` — *not* of FDE, which would reintroduce the GLM. Within each decile, CI vs CD mean `snCCGP`. Report the full stratum table, not a pooled number. **This is the analysis that can kill the item**: if CI and CD differ only because CI neurons are better-decodable in general, CPI and snCCGP are both SNR proxies.
   Use stratification, not partial correlation — `|CPI|` is a ratio and linear residualization leaves ratio structure intact (see `feedback_group_lasso_nesting` and the T1 note in `RNN_modeling/prompts/figure7_modeling_plan.md`).
4. **Disjoint trial splits.** Fixed-seed trial-wise split A/B, shared between both measures: CPI computed from split A, `snCCGP` from split B. Reuse `analysis/cpi_reliability.py`, which already recomputes CPI on disjoint held-out frame halves by applying the fitted Poisson weights (`mu = exp(Xw + w0)`) with **no refit** — keep that, and make the split trial-wise so the two measures share no trials. This removes the only route by which shared trial noise could manufacture the correlation.
5. **Non-sensory replication.** Repeat 2–4 excluding visual- and audio-encoding neurons (n = 1,636 + 922 = 2,558). If the CI/CD difference in `snCCGP` survives there, the partition is not just "sensory cells lose their stimulus."
6. **By encoding class.** Mean `snCCGP` for choice / kinematics / outcome / mixed / visual / audio.
7. **Attenuation ceiling.** Report the observed r against `sqrt(rel_snCCGP × rel_CPI)`. You have `rel_snCCGP` from V4; get the continuous split-half r for CPI from `analysis/cpi_reliability.py` (the existing split-half work reports weighted κ 0.535 / 0.591 on labels — you need the continuous version). **An r of 0.3 against a ceiling of 0.4 is a strong result; an r of 0.3 against a ceiling of 0.9 is a weak one.** Say which.

### Required negative controls

- `snCCGP` vs mean deconvolved rate and vs trial count, before and after stratification
- **Locomotion.** Choi & Lee 2025 (*Nat Commun*) show locomotion gates auditory input to mouse PPC, and these are running mice in VR. Either match trials on running speed within each (context, stimulus, choice) cell, or regress running speed out of the single-neuron feature, and show the headline survives. A referee will ask whether CPI is partly a locomotion-state index.
- Per-session replication of every pooled result; a single session or mouse must not be driving it

### Verdict criteria — state these in the report before unblinding

- **GO** — CI > CD in `snCCGP` survives (a) matched `sn_within` stratification, (b) disjoint trial splits, (c) exclusion of sensory neurons, and (d) the per-session Wilcoxon.
- **NO-GO** — the effect disappears under matched stratification. Then CPI and `snCCGP` are both measuring decodability, and the CI/CD partition has a serious problem. **Report it as a result. Do not rescue it.** That finding is worth more than a fragile positive.
- **AMBIGUOUS** — reliability (V4) too low to resolve. Report the ceiling and propose aggregation (neuron groups or session level) rather than pushing a noisy per-neuron claim.

**STOP. Report. This prompt ends here.**

---

## 6. Non-negotiables

- **Trial-wise splits only, never frame-wise.** Deconvolved calcium is temporally autocorrelated; a frame-wise split leaks and will inflate everything. Every train/test split happens *before* any resampling or concatenation.
- **Balanced subsampling repeated ≥20 times** with different seeds; report mean ± SD across repeats, not a single draw.
- **No neuron contributes to its own null or its own selection criterion.**
- **Stats reporting:** mean ± s.e.m., N (mice / sessions / neurons), the test, and the exact p — for every comparison. Paired across sessions or mice → Wilcoxon signed-rank; unpaired → Mann–Whitney U; correlations → Pearson r. (`feedback_stats_reporting`)
- **39 sessions**, and say so. Report the 40-session number too if it differs.
- **Import the pipeline, never fork it.** Reuse `GLMCodingDirectionAnalyzer`, `DataLoader`, `analysis/cpi_reliability.py`.
- **Report negative results as results.** "snCCGP does not track |CPI| after matching" belongs in `RNN_modeling/context/memory/` the same day you find it.
- **Ask before any run over ~30 min.**
- **Never write outside the repo and `BASE_DATA_PATH`** (`/Volumes/Akhil Data/Akhil/ProcessedData` — check it is mounted).

---

## 7. Out of scope

- **Coupling.** Paper 2. If this drifts toward coupling, stop.
- **Any RNN.**
- **Population CCGP / parallelism / shattering dimensionality** — that is Prompt A. The only exception is re-running Fig. 2g/h and Fig. 3f under Gate 0.
- **Neuron-dropping curves, the full taxonomy analysis, and the Fig. 5i / Fig. 6 κ replication** — the next prompt, written after Gate 2.

---

## 8. Reporting

HTML report in `analysis/reports/results_<date>_snccgp.html`, following the format of `RNN_modeling/report/results_2026-07-14_remap_breakthrough.html`. **Lead with the null, the negative controls and the reliability ceiling, not the best-looking panel.**

Save the per-neuron table (`session_id`, `neuron_idx`, `sn_within_1`, `sn_within_2`, `snCCGP`, `snGap`, null p-values, `n_trials`, `mean_rate`, plus `CPI`, `FDE_full` and encoding class joined in) to a versioned parquet/csv in `analysis/derived/`. Everything downstream will want it.

Update `RNN_modeling/context/memory/` with anything that would change a future decision — including, especially, whatever Gate 0 turns up about the published balancing.
