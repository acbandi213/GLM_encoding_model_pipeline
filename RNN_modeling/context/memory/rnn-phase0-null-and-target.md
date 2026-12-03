---
name: rnn-phase0-null-and-target
description: "READ FIRST (2026-07-17). THE ANSWER: encoding model's first multi-seed run — CI>CD in 0/11, slope +0.324±0.037 = 16 SEM from target. Constructive route FAILED, now measured not guessed. cd_remap IS real (5/5 paired, +0.046) but insufficient. Target is route A CI 0.094/CD 0.037, NOT 0.087/0.063. pc_ownership_CI does NOT drive the slope. ROOT CAUSE FOUND: RNN is ~10x too low-dimensional at matched N and its PR is FLAT in N (6.18@128 -> 5.85@256) while real PPC scales 38 -> 61. Historical rows DON'T reproduce (code drift)."
metadata:
  node_type: memory
  type: project
---

**★★★★ THIS SUPERSEDES THE TARGET NUMBERS, THE NOISE CLAIMS, AND THE MECHANISM TABLE IN
[[rnn-fde-residual-confound]]. ★★★★**
Doc: `report/results_2026-07-16_phase0_rebaseline.html` · script: `analysis/phase0_rebaseline.py` (reruns
everything incl. the multi-seed stats, trains nothing) · batch: `analysis/enc_batch.sh`.

## 0. THE ANSWER (2026-07-17) — THE CONSTRUCTIVE ROUTE HAS FAILED, AND IT IS NOW MEASURED

The encoding model's **first multi-seed run ever** (N=256, 2 arms paired on identical checkpoints, because
`cd_remap` is export-only):

| arm | n | slope | CI gain | CD gain |
|---|---|---|---|---|
| baseline (`7b73bb9f` + nuisance) | 5 | **+0.324 ± 0.037** | **+0.005** | +0.102 |
| + `cd_remap 1.0` | 6 | **+0.324 ± 0.057** | +0.040 | +0.116 |
| **REAL (route A)** | 39 | **−0.268** | **0.094** | **0.037** |

- **CI > CD in 0/11 runs. Slope negative in 0/11.** Sign test **p=0.001**. Target is **16.1 SEM** away
  (baseline) / 10.5 (remap). **Not a noise problem — a reliable, replicated wrong answer.**
- **`cd_remap` IS REAL but INSUFFICIENT.** Paired: CI gain **5/5 seeds up, +0.0455, p=0.072**. So the memory's
  "first mechanism ever to move CI" **replicates in direction** — but the claimed **0.015→0.084 is really
  0.005→0.050**, it raises CD too (+0.020), and **it does NOTHING to the slope (Δ−0.005, p=0.96)**.
- **Phase 0's power estimate HELD**: measured encoding seed SD **0.117** (predicted 0.130 from the enriched
  family); ci_gain SD **0.034** (predicted 0.054 — the enriched estimate was 1.6x conservative). The
  homoscedasticity caveat survived.
- **⚠️ baseline seed 4 FAILS REPRODUCIBLY**: `AssertionError: Loss is nan` in the COUPLING GLM
  (`glm_class.py:356`) — while the *remap* arm of the same checkpoint succeeds. Data-dependent divergence in the
  group-lasso solver. Baseline arm is n=5. The paired test uses only seeds in both arms, so it is unaffected.

**⚠️⚠️ THE HISTORICAL ROWS DO NOT REPRODUCE — CODE DRIFT, NOT NOISE.** Re-running `7b73bb9f` (same config, same
checkpoint, same seed) gives slope **+0.419 vs the recorded +0.374**, and **ci_gain FLIPS SIGN** (0.0147 →
−0.0036); nCD 28→33. **It is NOT stochastic**: two fits of the identical base model give **0 identity flips** and
**|CPI| corr = 1.0000**, and the design matrix is identical (same 33,600 frames, same 9/14 group counts as
`fix_A_composition.log`). Cause: **`core/session_pipeline.py` carries 134 uncommitted lines.**
**=> The mechanism table in [[rnn-fde-residual-confound]] describes a codebase that no longer exists. NEVER pool
historical seed_loo.csv rows with new ones.**

## 1. THE TARGET WAS THE WRONG NUMBER FOR THE ENTIRE PROJECT

**Every `slope_loo` / `ci_gain_loo` / `cd_gain_loo` cell in ALL SIX report CSVs is a GLOBAL gain**
(`global_coupling_loo`, `readout/glm_readout.py:454`; PCA source `np.ones(Y.shape[1])` = whole population,
target excluded, `:479`). Only `ci_on_ci`/`cd_on_cd` are BLOCK (`block_coupling_loo`, `:359-361`).

| route | CI | CD | ratio | source |
|---|---|---|---|---|
| **A — GLOBAL. THE TARGET. What every CSV measures.** | **0.0942** | **0.0371** | **2.54x** | `GLM_uni_coupling` − `GLM_uni`, cell 43; n=6,634/3,456 |
| B — block diagonal (Fig 4j/k). **NOT a target.** | 0.0869 | 0.0627 | 1.39x | `GLM_all_ctx_cpl_subpop`, session-level |
| slope r(gain,\|CPI\|) = **−0.2681**, n=25,114 | | | | `GLM_uni_coupling` — **route A, always was ✓** |

**PROOF the two were crossed:** the reference table at `rnn-fde-residual-confound.md:93-97` matches
seed_loo.csv's route-A columns to 3 decimals (`ba0c5e29` +0.031/0.049/0.061 == csv 0.0314/0.0485/0.0611;
`a9791279` +0.527/0.072/0.185 == csv 0.527/0.0716/0.1855) — yet its "REAL" row reads `−0.27 | 0.087 | 0.063`.
**Route-A gains vs route-B targets, in one row, for the whole phase.** The split-coupling subproject
[[split-coupling-subproject]] diagnosed this exact error and the RNN side never got the memo.

**THREE MEMORY CONCLUSIONS ARE NOW FALSE:**
1. "THE GAP IS NOW PRECISE AND SMALL: need CI 0.049 to overtake CD 0.061; data 0.087>0.063" — real gap is
   **2.54x, nearly twice as demanding**.
2. "The ~3x-inflated caveat is **GONE** with nuisance on" — **FALSE**. vs route-A 0.037, CD 0.061 is **1.65x
   inflated**.
3. "C's CD gain 0.059 ≈ real 0.063" — vs 0.037 that is **1.6x too high**.
Each read as "we are nearly there". Each was the wrong denominator.

**⚠️ 0.087/0.063 ARE NOT SUBPOP-LOO — the prompt AND this project's memory both had it wrong.** They come from
`GLM_all_ctx_cpl_subpop`, a **SHARED-DESIGN** model (every neuron inside its own class's PCA). **The LOO subpop
model has NEVER been run on real data** (`GLM_subpop_coupling_loo_results` exists in none of the 40 sessions).
Worse: 0.087/0.063 are **exactly the two numbers that `GLM_all_ctx_cpl_subpop.py`'s own docstring flags as
untrustworthy** ("the within-class DIAGONAL is NOT leakage-free"; self-share 0.59% CI / 1.13% CD), and it records
that this same leakage **fabricated a 5x dissociation on a 128-unit RNN that collapsed under LOO**. We drove a
leakage-corrected model onto a leakage-inflated target.

**⚠️ THE PAPER'S "0.094" IS A DIFFERENT QUANTITY** — it is the **outcome encoding-class** gain (Fig 4e, n=5,296);
0.037 is a Fig-6j conflict ΔFDE. The route-A CI/CD split landing on those digits is a **coincidence**. Grepping the
PDF for 0.094 "confirms" the wrong thing. Route A is an internal number (`split_coupling_analysis.py`), not published.

**⚠️ responsive 0.406 is the 40-SESSION value.** The paper's 39-session value (the one that goes with 25,114 /
3,456 / −0.27) is **0.4151** ("41.5% of all imaged cells, n=25,114/60,495"). Signature 1's target was wrong.

**⚠️ THE REAL PIPELINE IS NOT LEAVE-ONE-OUT, though Methods say it is.** `exclude_col` defaults to None
(`session_pipeline.py:439`) and no fitted runner passes it — one shared 5-PC basis per session for every neuron.
**Immaterial for −0.27** (self-share ≈0.064% at n≈1,551; lesion-delta integrity check 0.000e+00). Material for
the subpop route. This is a Methods-vs-code discrepancy in the paper — flag to Akhil, do not act on it.

## 2. THE NULL WAS A MIXTURE — "CI GAIN = CD GAIN" IS A SIMPSON'S PARADOX

`seed_loo.csv` is **NOT "39 runs, enriched model"**. It is **18 enr + 16 enc + 4 ppc + 1 behav**, and the 16 enc
rows are the **entire mechanism sweep at one seed each**. The prompt's arithmetic reproduces exactly
(slope mean +0.0913, med +0.0790, range [−0.3151,+0.5270], 25.6% neg, ci 0.2452, cd 0.2463) — the interpretation
does not.

| family | n | cfgs | slope | CI gain | CD gain | CI−CD | CI>CD | p |
|---|---|---|---|---|---|---|---|---|
| enriched | 18 | 3 | −0.021 | 0.4234 | 0.3779 | **+0.0455** | 13/18 | **0.0136** |
| encoding | 16 | 16 | +0.204 | 0.0258 | 0.0760 | **−0.0503** | 1/16 | **0.0001** |
| ppc | 4 | 2 | +0.092 | 0.3440 | 0.3360 | +0.0079 | 2/4 | 0.759 |
| **POOLED = the prompt's null** | 39 | 22 | +0.091 | **0.2452** | **0.2463** | **−0.0011** | 16/39 | **0.923** |

**NOTHING IN THAT FILE IS "NOISE AROUND ZERO." Two families are significantly non-zero with OPPOSITE signs and
cancel.** enc sits near the real MAGNITUDE but on the wrong side of the diagonal; enr sits on the right side but
~5x out in magnitude.
- "n_resp: 60–69" is **literally the first six rows** of the file (true range **51–133**) — the top was eyeballed
  while the means were computed over all 39 rows. The enc rows start at line 25.
- **PROMPT_E2:57's "gain SD 0.086" is a MISQUOTE** — commit `777ffc7` says "Coupling-SLOPE SD 0.122 → 0.086". Real
  within-config GAIN SDs are 0.021–0.067, never 0.086.

## 3. POWER IS NOT THE BLOCKER — 5 SEEDS DETECTS −0.27

| quantity | pooled SD (all 39) | **within-config SD** | overstated |
|---|---|---|---|
| slope_loo | 0.1843 | **0.1298** | 1.42x (2.02x in n) |
| ci_gain_loo | 0.1999 | **0.0542** | 3.69x |
| cd_gain_loo | 0.1548 | **0.0274** | 5.66x |
| CI−CD paired | 0.0723 | **0.0642** | 1.12x |

df=17; 95% CI on the slope SD [0.097, 0.195] → treat "5 seeds" as a point estimate with a ~2x band.
Exact noncentral-t, alpha=.05, power=.80: **−0.27 → 5 seeds**; −0.10 → 16; −0.05 → 55.
**route-A gain gap (0.057) → 12 seeds; route-B gap (0.024) → 58.** Fixing the target made the experiment **5x
cheaper AND more demanding**. The existing 6-seed protocol was ALREADY ADEQUATE.

## 4. THE ENRICHED CONFIG — HONEST VERSION (do not over-read; I did at first)

`enr_g1.2_pf4.0_la0.1` (N=**128** — the enriched default, not 96!), 6 seeds: slope mean **−0.1329** (SD 0.1565),
**95% CI [−0.2971, +0.0313] — CONTAINS BOTH 0 AND −0.27.** vs 0 p=0.0921; vs −0.27 p=0.0846. Gain gap +0.0884
p=0.042 **but p=0.127 Bonferroni x3** (best-of-3, post hoc). **It is a NULL RESULT IN BOTH DIRECTIONS** — an
uninformative interval from low power. **PROMPT_E2:152's "has never RELIABLY gone negative" SURVIVES this config.**
What IS true: it is the only place the right sign has appeared across replicated seeds; it costs ~5 more seeds to
settle; **it was never scaled** (the N=256 scale-up ran on `pf2.0_la0.0`, the FLAT config, +0.004 → +0.067).

**UNEXPLAINED STRUCTURAL CLUE (worth a round):** the enriched family matches the real data on the axis this
project itself calls "the discriminator" — CI-backbone FDE — and the encoding family does not:

| model | CI FDE | CD FDE | ratio CD/CI | resp | CD frac |
|---|---|---|---|---|---|
| **REAL** | **0.265** | **0.196** | **0.740** | **0.4151** | **0.138** |
| enr pf4.0_la0.1 (N=128) | 0.198 ✓ | 0.167 ✓ | **0.845 ✓** | 0.495 | 0.500 ✗ |
| enc (N=256) | 0.477 ✗ | 0.191 | **0.400 ✗** | 0.418 | 0.421 ✗ |

The memory's own diagnosis was "the CI backbone is fit ~2x too well → no residual left to couple → CD couples more
→ positive slope". **The enriched model satisfies that condition and produces the right sign.** Confounded
(different task/architecture/composition) and enr is badly wrong elsewhere (CD frac 3.6x, gains ~5x route A) — but
**the simple model has the sign and the elaborate one does not, and nobody has chased it.**

## 5. N IS THE WRONG AXIS (affordable, but do not)

N=512 ~2.5 h/run; N=1024 ~4.9–6.0 h/run; nothing breaks. **But:**
- **The prompt's cost model is INVERTED.** Training is **NOT O(N²)** — measured **N^0.83**, and it is only **4–7%
  of a run**. The **per-unit LOO refit loop is 79–85% and LINEAR in N** (`session_pipeline.py:962`). No crossover.
- **Seed variance is ~100% GLM sampling noise**, not network variability (6-seed SD at N=256 = 0.0863 ≈ analytic
  Pearson SE over n_resp=122 = 0.0903). **N buys the same √n as seeds, more expensively.**
- **It is a SIGN error, not a resolution problem**: model +0.0665 ± 0.0352 is **9.55 SEM** from −0.27.
- **N amplifies the failure mode**: structural CD = 0.1404·N → **144 CD at N=1024** vs 36 at N=256; CD-block
  self-coupling scaling with CD size is exactly why twopop's N=96 pass died at N=256.
- **⚠️ THE METRIC IS N-DEPENDENT → GAINS ARE NOT COMPARABLE ACROSS N.** Top-5 PC variance explained falls 56.9%
  (N=96) → 41–50% (N=256) while `n_pcs` stays pinned at 5 (`glm_readout.py:47`). The real data takes 5 PCs from
  **~1,551 neurons**. **STRONG CANDIDATE for why EVERY model family's gains are 4–6x route A — a fidelity
  question, not a noise question. Measure top-5 PC variance explained in the real data; that is signature 9.**
- **NOTE: the enriched default is N=128**, not 96 (`run_enriched_seeds.py:113`; the `_N` suffix appears only when
  N≠128). "All runs are N=96 or N=256" is wrong.

## 6. BUGS FOUND (not looked for)

- **`loo_sharded.py:76`: `tag.split('_s')[-1]`** on a hashed enc tag → `'1_a9791279_cs0.7_cg0.15'`. **16/39 rows
  have a non-integer seed**, and `make_results_doc.py:91` filters on `.isdigit()` → **every encoding row has been
  SILENTLY DROPPED from every generated report.**
- **The block LOO was NEVER sharded** (`loo_sharded.py` shards only the global LOO) → `block_coupling_loo` runs
  serially at **69% of the observed N=256 run** (3,104 s of 4,506 s) — more than the global LOO + all 4 joint fits
  + training COMBINED. Sharding it is worth **~2x on every run**.
- **The LOO throws away a vectorisation the solver already has.** TF's solver is vectorised over neurons
  (`glm_class.py:161`); the LOO calls it once per target with `Y[:,[t]]`. At matched frames 1 neuron ~37 s vs 256
  neurons ~168 s = **4.6x for 256x the work** → paying the fixed cost 187x is a **~40x overhead on 85% of runtime.
  Bigger than N, hardware and MPS combined, and it is pure software.**
- `torch.set_num_threads()` (in 21 files) governs ~4% of runtime — **the GLM is TensorFlow** and its threading is
  never configured. Live instance of the "knobs that do nothing" pattern.
- **Tag does not identify config in 4/6 CSVs** (`twopop_N96_ci0.6_s1_f5e009b7` appears **23x** with identical
  logged columns and slope_naive −0.393…+0.024). The tag hashes only the TRAIN config. Those files cannot be
  grouped by config at all. `seed_loo.csv` is clean (dedupes on `date`).
- Block off-diagonal names inverted between layers (`run_encoding_seeds.py:258` assigns `mean_gain_cd_on_ci` to
  column `ci_on_cd`). Diagonals unaffected.

## 7. PHASE 1 DIAGNOSIS (2026-07-17, no training) — TWO RESULTS

**A. `pc_ownership_CI` DOES NOT DRIVE THE SLOPE. The E2 prompt's Phase-1 premise is REFUTED.**
The prompt asserts ownership is "the **direct upstream cause** of the slope, and it is what mechanisms must
move." Measured: pooled r = **−0.270** [−0.543, +0.054]; **partial r = −0.036, p=0.834**; sign **flips** between
families (encoding +0.531, enriched −0.499). A verifier attacked it four ways (responsive-matched denominator,
current CSV, DV redundancy, centring) and could not break it: −0.276 / −0.273. **A clean null. Do not gate
mechanisms on it.**
BUT (verifier correction): once you control for responsive fraction — the naive baseline is **~2.0, not 1.0**,
and it correlates with resp_frac at r=+0.426 — **the CD target DOES exist**: encoding CD own **2.66x more**
top-5 PC variance than real CD (**1.008 vs 0.379**, p=0.0017). Responsive-matched: real CI 1.494 / CD 0.379;
encoding CI 1.056 / CD 1.008; enriched CI 1.789 / CD 0.593.

**B. ★ THE ROOT CAUSE NOBODY HAS ADDRESSED: THE RNN IS ~10x TOO LOW-DIMENSIONAL AND ITS PR IS FLAT IN N. ★**
Measured on 19 real sessions / 7 mice, mirroring the real pre-PCA chain exactly (the mirror reproduces the
project's own cached `pr_all`/`k90` to the digit — a real validation):

| quantity | real | model | reading |
|---|---|---|---|
| top-5 PC VE, **N-matched** | 0.279 @128 / 0.213 @256 | 0.636 @128 / 0.663 @256 | **2.3–3.1x richer basis** |
| **PR, N-matched** | **38.2 @128 / 60.9 @256** | **6.2 @128 / 5.9 @256** | **~10x too low-D** |
| **does PR grow with N?** | **17.5→29.3→38.2→60.9→147.7** (N=48→96→128→256→full) | **6.18 → 5.85** | **THE DEFECT** |

**Real PPC gains dimensionality with population size; this RNN's is FLAT in N.** So Phase 0's "N is the wrong
axis" needs amending: N is the DOMINANT lever on dimensionality *in real data* (3.05x swing in ve5, 8.4x in PR
from neuron count alone) — **the RNN's failure to respond to it IS the finding**. Every lever ever tried
redistributes coupling *within* a ~6-dimensional shared subspace; the paper's effect lives in a ~60–150-D one.
**This is a claim about the RNN's dynamics, not about CI/CD labels.**

**⚠️ TWO SUB-AGENT CLAIMS THAT DID NOT SURVIVE — do not repeat:**
- "There is NO affordable N / N does nothing to dimensionality" — **refuted by a control the investigator ran and
  did not report.** N-matching a real FOV swings PR 8.4x. The corr(N,PR)≈0 was computed across model configs
  where architecture co-varies with N.
- "A single power law ve5 ≈ 1.68·PR^−0.50 governs real and model alike" — it is an **ALGEBRAIC IDENTITY** of
  eigenspectra; fitting pure synthetic spectra with no brain and no RNN gives corr −0.992, exponent −0.478. Not a
  discovery, and its "4% calibration" is circular.
- UNVERIFIED, worth checking: the claim that the paper's whole CI>CD effect reproduces from a 3-line linear PCA
  statistic (real R²_CI/R²_CD **2.418** vs gain ratio **2.539**, 19/19 sessions). If true it is both a free inner
  loop and a real claim about what the coupling GLM measures. It did NOT get an adversarial pass.

## 8. WHAT THE EVIDENCE NOW SAYS TO DO

1. **Fix the target table** (done): route A **0.094/0.037**; responsive **0.4151**; stop targeting 0.087/0.063.
2. **STOP PROPOSING CI/CD MECHANISMS.** Ownership doesn't drive the slope; the levers are exhausted; the
   architecture fails **0/11** with the null now measured. The stopping rule is met — not because the model is
   noisy but because it is **reliably wrong**.
3. **DO NOT SCALE N on this architecture** — not because N is wrong in principle (it is the right axis in real
   data) but because *this* RNN's PR is flat in N, so N buys only cost.
4. **THE LIVE QUESTION IS DIMENSIONALITY:** why does a 256-unit RNN on this task sit at PR≈6 when 256 real PPC
   neurons sit at PR≈61? Upstream of every coupling result; decides whether the constructive route can work at
   all. Candidates never tried: task richness / n_streams, input noise structure, trial-unique variability,
   `recurrent_noise`, the fact that the task is low-D by construction.
5. **Do not trust historical rows** (§0 — code drift).
6. **Speedups are IN** (§6): block LOO sharded, `--shard_loo K` on the driver, NSH 8. `--route ci|cd|block` on
   `loo_sharded.py`. Validated: sharded == serial (the only delta, 1.8e-6, is the solver's own unseeded init,
   which the serial path shows identically at 1.79e-6).
   **The "batch LOO targets into the vectorised solver" idea is DEAD** — LOO builds a DIFFERENT design matrix per
   target (`session_pipeline.py:972-974`, `exclude_col=excl`), so the solver's shared-X vectorisation cannot
   apply. Both the cost agent and its verifier got this wrong.
