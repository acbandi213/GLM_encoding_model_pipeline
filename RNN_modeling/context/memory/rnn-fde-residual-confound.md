---
name: rnn-fde-residual-confound
description: "N=256 two-axis FAILED (+0.527); ALL FOUR levers exhausted (cs / nuisance / graded gate / g_ci) — every one helps CD more than CI. NEXT MOVE: model_encoding.py is MISSING model_twopop's ADDITIVE recurrent CI-shared injection + orthogonalize_ci_shared_against_motor() — the only mechanism that ever produced the target sign (-0.39)."
metadata: 
  node_type: memory
  type: project
  originSessionId: 932babde-f700-4fba-b258-49664bbf7944
---

**★★★★★ STOP — READ [[rnn-phase0-null-and-target]] FIRST (2026-07-16). TWO THINGS IN THIS FILE ARE WRONG
THROUGHOUT AND THEY CHANGE EVERY CONCLUSION BELOW. ★★★★★**
1. **EVERY "REAL 0.087 / 0.063" IN THIS FILE IS THE WRONG TARGET.** All the CI gain / CD gain numbers here are
   **GLOBAL** gains (`global_coupling_loo`), whose real target is **CI 0.0942 / CD 0.0371 (2.54x)**. 0.087/0.063
   are BLOCK diagonals from a **shared-design, leakage-inflated** model (`GLM_all_ctx_cpl_subpop`) — and they are
   **NOT subpop-LOO**, as this file repeatedly claims; the LOO subpop model was never run on real data. So:
   "the gap is precise and small", "the ~3x inflation caveat is GONE with nuisance on", "CD 0.061 ≈ real 0.063",
   "cd_remap lands CI on the REAL 0.087" — **all false, all the wrong denominator.** vs route A, CD 0.061 is
   still 1.65x inflated and remap's CI 0.084 vs 0.094 is short, not "solved".
2. **EVERY SINGLE-SEED RANKING IN THIS FILE IS UNREPLICATED.** All 16 encoding rows in `seed_loo.csv` are seed 1
   and the single-seed slope SD is **0.13**. The `cd_remap` dose-response (0.015→0.036→0.084) called "the first
   mechanism ever to move CI" is **THREE SINGLE-SEED POINTS**. It may be real; it has never been tested.
Also corrected there: responsive target is **0.4151** (39-session), not 0.406 (40-session).

**★ THE ADDITIVE INJECTION WAS PORTED AND TESTED (2026-07-14, same day) — IT FAILED. DO NOT REDO IT. ★**
`model_encoding.py` now HAS the additive drive + `orthogonalize_ci_shared_against_motor()`
(`--ci_shared_drive`, `--orthog_ci_shared`, `--ci_shared_cd_leak`). The orthogonalization works exactly as
designed (motor projection cut **3,751,863×**, **99%** of the CI perturbation retained). It still failed:
drive 0.2 orthogonalized → slope **+0.267** (base nuisance: +0.031), **CI gain 0.049 → 0.048 (NO CHANGE)**,
CD gain 0.061 → 0.097 — even though **CI FDE fell 0.514 → 0.446**.
- **WHY:** the drive loads on CI only (cd_leak=0) and is orthogonal to behaviour, but **recurrence carries it
  to CD** (`amp_cross=0.25`), and CD's low FDE means the same absolute shared signal is a large FRACTION of its
  total. `gain ≈ shared/total`: adding shared variance to CI raises numerator AND denominator; leaking to CD
  raises only the numerator.
- **=> "shared variance stolen by the behavioural regressors" was TOO NARROW** — orthogonalizing against motor
  did not help, so that is NOT the binding constraint.
- **=> "lower CI FDE → higher CI gain" is REFUTED (4th time).** Across all configs CI FDE spans 0.44–0.51 while
  CI gain wanders 0.019–0.072 with NO relationship. **STOP TARGETING CI FDE.** (FDE contaminating |CPI| still
  stands — verified vs real data — but it does NOT drive coupling gain.)
- **=> FIVE levers now fail identically** (ci_shared_gain / nuisance / graded gate / g_ci / additive drive):
  **every intervention raises CD gain** (0.061 → 0.097 → 0.119 → 0.155 → 0.185). **The BEST config is the
  SIMPLEST: nuisance alone — slope +0.031, CI 0.049, CD 0.061 (≈ real 0.063). Everything added makes it worse.**
- drive=0.5 orthogonalized → slope **+0.024**, CI 0.046, CD 0.061 (gains REAL) but responsive collapses to
  **0.246** (real 0.406). Still CI < CD. Not a pass.
- **⚠️⚠️ THE NOISE FLOOR IS MEASURED — USE IT, DO NOT EYEBALL SLOPE DIFFERENCES.**
  **The slope IS a correlation** — `corr(gain,|CPI|)` over `n_responsive` units — so `SE(r) ≈ (1−r²)/√(n−1)`
  ≈ **0.07–0.13** at our n=63–107. Commit `777ffc7` MEASURED across-seed SD = **0.086** at N=256 (6 seeds) and
  found it **matches the 1/√(responsive) sampling prediction (0.089)** → seed variance IS unit-sampling noise.
  **With one seed, two configs must differ by ≳0.26 to be distinguishable.**
  Pairwise vs the best config (nuisance +0.031, n=102), z = d/√(SE1²+SE2²):
  | comparison | d | z | verdict |
  |---|---|---|---|
  | baseline +0.527 | +0.496 | **4.08** | **REAL** |
  | + g_ci 1.8 (+0.416) | +0.385 | **2.97** | **REAL** |
  | + graded gate (+0.260) | +0.229 | 1.68 | **NOISE — n.s.** |
  | + g_ci 1.5 (+0.245) | +0.214 | 1.56 | **NOISE — n.s.** |
  | + drive 0.2 (+0.267) | +0.236 | 1.68 | **NOISE — n.s.** |
  | + drive 0.5 (+0.024) | −0.007 | 0.04 | **NOISE — identical** |
  **CORRECTION TO EARLIER CLAIMS IN THIS FILE:** "graded gating made the slope worse", "g_ci 1.5 made it
  worse", "drive 0.2 made it worse" are **NOT SIGNIFICANT (~1.6σ)** — they were over-claimed. Only the
  baseline→nuisance improvement and g_ci 1.8's harm are real. Also drive 0.2 vs 0.5 (z=1.51) is n.s., so the
  "non-monotonic" reading is unsupported.
  **WHAT SURVIVES REGARDLESS:** best config **+0.031 is n.s. from 0** (z=0.31 → genuinely FLAT) and
  **3.03σ ABOVE the −0.27 target** (the gate failure is REAL, not a noise call). **CD gain > CI gain in 9/9
  configs → sign test p≈0.002**, independent of any single slope estimate. **That is the robust finding.**
- **⚠️ FLAG FOR THE RE-SCOPE DECISION:** commit `777ffc7` records the **ENRICHED** model already reaching
  **+0.067 (n.s. from 0)** at N=256 — statistically IDENTICAL to today's two-axis "best" (+0.031; z=0.04
  apart). And the two-axis BASELINE (+0.527) is ~6σ WORSE than that enriched baseline. Different task and
  architecture, so NOT a clean comparison — but it suggests the whole two-population/two-axis apparatus may
  have bought **flat**, which a simpler model already had. **Verify this properly before relying on it.**
- **UNTRIED structural idea:** the drive reaches CD via the cross-block connections (`amp_cross=0.25`);
  isolating CD (`amp_cross`→~0.05) would stop the leak — but it is a TRAINING knob AND it weakens the very
  architecture the paper posits. Decide whether that models PPC or just curve-fits before spending a round.
- **RE-SCOPE CONVERSATION IS NOW LIVE** per Akhil's own decision rule ("try recurrent injection first, THEN
  decide"). Take it to him before another lever.
Also fixed: a **checkpoint-migration shim** (`_migrate_cfg` in the driver) — the `ci_shared_noise` →
`ci_shared_gain`/`ci_shared_drive` split broke loading of EVERY pre-split checkpoint (TypeError); the shim maps
the old key and drops unknown ones. All 5 N=256 checkpoints verified loading with weights intact.

**★★★★ THE ROOT CAUSE (2026-07-14, from the paper's own definition). THE MODEL'S "CD" IS THE WRONG
OBJECT. This supersedes every lever/mechanism below. ★★★★**
Paper, verbatim: *"|CPI| ≈1 identifies a context-dependent neuron, **captured in only one** [context]...
example dependent neuron, **FDE = 0 in visual context** and FDE = 0.83 in audio context, CPI = −1.0"*.
And Fig 2d: real CD neurons *"reversed their preferred choice across contexts (SI = 0.834 visual, −0.752
audio)"* — **ACTIVE IN BOTH, REMAPPED TUNING.**
**FDE = 0 means UNPREDICTABLE, NOT SILENT.** The model realizes CD by an export-time gate
(`cd_gate_off=0.15`) that ATTENUATES a CD unit's drive to near-zero in its non-preferred context —
i.e. it makes CD units **SILENT**. Both give |CPI|≈1 and CD FDE≈0.20 (the model matches the data on
every summary statistic!), but:
- **SILENCED** → every CD unit of a given ctx_pref goes quiet TOGETHER, trial after trial → ONE HUGE
  COHERENT CONTEXT-LOCKED MODE → it owns the coupling PCs → **CD←CD 0.12–0.29 (real: 0.063)**.
- **ACTIVE-BUT-UNPREDICTABLE (remapping)** → each neuron is driven by something else in the other
  context, privately → **NO shared mode** → CD couples little. This is what real PPC does.
**=> THIS is why CD out-couples CI in ALL 12 configs, why PURIFYING CD makes it WORSE (graded gate,
and run A below), and why every add-variance lever failed — they all fought the block instead of
removing it.** The block is an ARTIFACT OF THE GATE, not a property of context-dependence.
**THE FIX:** in the non-preferred context, REPLACE a CD unit's typed drive with a **PRIVATE, per-unit,
unmodeled drive** (its own random projection / private noise process) instead of attenuating it. Result:
active in both contexts, predictable in one, unexplained in the other → |CPI|≈1 with **NO shared
silence mode** → CD←CD collapses toward the real 0.063 → CI should win by default.
(Corroborating: phase-1 `weak_vs_strong_cd()` found the model's CD is 7/8 "weak-form" = gain change,
only 1/8 remapping — the model has almost no remappers; the paper's CD are remappers.)

**★★★★★★ PROJECT RE-SCOPED (Akhil, 2026-07-15). THE RNN IS AN INFERENCE ENGINE, NOT A MODEL TO BE
VALIDATED AGAINST THE SLOPE. ★★★★★★**
Akhil's two decisions:
1. **PRIMARY GOAL = use the RNN to answer questions the encoding model CANNOT.** Namely: (a) **what does
   GLM coupling actually MEASURE — connectivity vs shared input?** (this is *the paper's own stated
   limitation*: "Functional coupling is statistical, not anatomical, and could reflect direct
   connectivity, shared input, or common modulation" — and the RNN is the ONLY place `W_rec` ground truth
   is known); (b) **what does the coupling asymmetry IMPLY about mechanism in the data?** Both are ROBUST
   to the slope and are publishable alongside the paper. **M5.1 (the slope) is now a FIDELITY CHECK, not
   the goal.**
2. **PART B IS REFRAMED — drop the qualitative claim.** "Stimulate CI → more influence" is **TRUE BY
   CONSTRUCTION** (CI=backbone is *assigned*, not learned), so it is a restatement of the assignment, not
   a prediction. Deliver ONLY what is not circular: **does GLM coupling gain PREDICT causal influence**
   (the correlational→causal bridge the paper flags as unresolved), the quantitative influence-vs-|CPI|
   curve, and **effect sizes / N to power the real 2P-opto experiment**.

**★ THE FIRST INFERENCE-ENGINE RESULT (2026-07-15) — REAL CD NEURONS REMAP, THEY DO NOT SILENCE.**
`RNN_modeling/analysis/test_cd_silent_or_remap_real.py` (39 sessions, CD n=3,507, CI control n=6,589;
reads `glm_data_stacked.pkl` Y + metadata.context + the fitted CPI — no refits):

| quantity | value |
|---|---|
| **CD activity ratio (non-preferred / preferred)** | **median 0.613** (mean 0.640) |
| CI control (expect ~1) | **0.985** ✓ validates the method |
| CD neurons still clearly active (ratio > 0.5) | **67.6%** |
| CD neurons near-silent (ratio < 0.2) | **3.3%** |

**Real CD neurons keep ~61% of their activity in their non-preferred context; only 3.3% go quiet. The
model's `cd_gate_off=0.15` (→ ~15% activity) is WRONG FOR 97% OF REAL CD NEURONS.**
**WHY THIS IS A RESULT AND NOT A DIAGNOSTIC:** the encoding model ALONE cannot make this claim — FDE=0
is agnostic between "silent" and "unexplained". It took the RNN to force the question: we built CD as
SILENCED, that ALWAYS inverted the coupling asymmetry (CD>CI) across ~20 configs, the real data has the
asymmetry the OTHER way → therefore real CD must stay active → direct test confirms 0.61. **The coupling
asymmetry is EVIDENCE FOR REMAPPING. This came out of a model FAILURE.**

**=> THE DATA-DERIVED CALIBRATION TARGET (replaces slope-tuning):** the model's CD units must show an
activity ratio of **~0.61**, not ~0.15. NOTE `cd_remap=1.0` makes the off-context drive scale-matched →
ratio ≈ **1.0** (too high); pure silencing → ≈0.15 (too low). A BLEND hits 0.61:
`sqrt(r² + ((1−r)·g)²) = 0.61` with g=0.15 → **cd_remap ≈ 0.6**. Add `cd_gate_spread` (~0.3–0.5) for the
observed spread (67.6% >0.5, 3.3% <0.2). **Calibrate the model to the MEASURED activity ratio, then ask
what coupling measures — do not tune for the slope.**
**THE CLOSED LOOP TO RUN:** set the model's CD activity ratio to the measured 0.61 → does CD coupling
fall to the real 0.063? If yes, the model *quantitatively explains the coupling asymmetry from the
measured activity ratio* — that is the inference-engine result, and it fixes M5.1 as a side effect.

**★★★★★ THE REMAP RESULT (2026-07-14) — CI IS SOLVED. CD IS NOW THE SOLE DEFECT. ★★★★★**
`cd_remap` (replace the off-context drive with each CD unit's OWN private projection, instead of
silencing it) on the paper-correct composition (`7b73bb9f`, export-only so it reuses that training):

| cd_remap | CI gain | CD gain | slope | responsive |
|---|---|---|---|---|
| 0.0 (SILENCING = old) | **0.015** | 0.123 | +0.374 | 0.402 |
| 0.5 | **0.036** | 0.102 | +0.188 | 0.355 |
| 1.0 (paper-like) | **0.084** | 0.147 | +0.376 | 0.383 |
| **REAL** | **0.087** | **0.063** | **−0.27** | 0.406 |

- **CI GAIN IS MONOTONIC IN cd_remap: 0.015 → 0.036 → 0.084, landing on the REAL 0.087.** A clean
  DOSE-RESPONSE (not one lucky draw) and **the first mechanism in the entire project that moves CI at
  all** — nine levers had failed to shift it out of 0.019–0.072. **Silencing was suppressing the
  backbone's coupling; remapping releases it.** USE cd_remap=1.0.
- **CD gain (0.123/0.102/0.147) and the slope are NOISY (SE≈0.1) with NO trend.** Do NOT read the
  slope column as a dose-response; only the CI column is a real effect.
- **=> THE PROBLEM IS NOW ISOLATED TO ONE SIDE: CD gain 0.147 vs the real 0.063 (2.3x).**
  Note base-nuisance (silencing, OLD composition) had **CD right (0.061≈0.063) but CI wrong (0.049)**;
  remap has **CI right (0.084≈0.087) but CD wrong**. NEITHER config has both. The two fixes are
  complementary — do not revert remap to recover CD.
- **A SCALING BUG (mine) was found and fixed mid-test:** `W_in_remap` is a FULL random projection while
  the real drive is ROUTED (non-typed channels ×`input_off_leak`), so an unscaled remap drove CD **~10x
  HARDER in its non-preferred context than its preferred one** (amplitude 0.773 vs 0.079) — inflating
  CD's variance/coupling, the exact opposite of the intent. Fixed by per-unit row-norm matching
  (off/pref ratio now **1.01**): "remapped" must mean DIFFERENT, not LOUDER. The mis-scaled run's
  better-looking slope (+0.170) was an artifact of an inflated CI gain (0.115); the honest CI is 0.084.
- **MY LEADING GUESS FOR THE REMAINING CD EXCESS (UNTESTED, and my hit-rate today is poor — 5 refuted
  mechanisms — so treat as a hypothesis, not a plan):** remap changed WHAT CD units are driven by but
  not WHEN — at every context switch ALL CD units of a ctx_pref flip drive SIMULTANEOUSLY, so the shared
  mode may now be the SYNCHRONISED SWITCH rather than the silence. **Counter-evidence: real context
  switches also happen synchronously (after 50 correct trials) and real CD still couples only 0.063** —
  so synchrony alone cannot be the whole story. Other candidates: `amp_cd_cd=0.5` (measured CD←CD 0.224
  ≫ real 0.063 despite connectivity being weaker than CI's — so the excess is NOT from wiring), or the
  CD population still being ~2x over-represented (0.255–0.30 of responsive vs the real 0.138).

**THE PAPER-CORRECTED RUNS A/B/C (2026-07-14) — ALL WORSE THAN BASE. Read the confound note.**

| run | slope | CI gain | CD gain | responsive | CI FDE | tag |
|---|---|---|---|---|---|---|
| base nuisance (OLD composition) | **+0.031** | 0.049 | 0.061 | 0.398 | 0.514 | ba0c5e29 |
| A composition only (NEW) | +0.374 | 0.015 | 0.123 | 0.402 | 0.516 | 7b73bb9f |
| B A + motor_readout_frac 0.15 | +0.152 | 0.041 | 0.083 | 0.301 | **0.538 ↑** | 16b28893 |
| C B + ci_baseline 0.20 | +0.191 | 0.028 | **0.059** | 0.414 | 0.417 | 7f0ee9c1 |
| REAL | −0.27 | 0.087 | 0.063 | 0.406 | 0.265 | — |

- **⚠️ base-vs-A/B/C is CONFOUNDED**: base uses the OLD composition, A/B/C the NEW one. The clean
  within-composition read: **V_beh HELPED (A +0.374 → B +0.152)**; the composition change itself HURT.
- **THE PANEL'S V_beh PREDICTION IS REFUTED.** Predicted CI FDE 0.514 → 0.265 via `motor_readout_frac`;
  **it went UP to 0.538.** WHY: the net is RECURRENT — the 187 excluded CI units still drive the 33
  motor-projecting ones through W_rec, so the backbone stays movement-correlated and the GLM's velocity
  predictors still capture it. **You cannot decouple a backbone from behaviour by pruning the readout
  when the backbone recurrently GENERATES the behaviour.** (C did lower CI FDE to 0.417 — via
  ci_baseline, not V_beh — and CI gain still FELL to 0.028. More evidence FDE does not drive gain.)
- **ci_baseline (rate ordering) did not raise CI gain either** (0.041 → 0.028). C's CD gain 0.059 ≈ the
  real 0.063, but CI 0.028 ≪ real 0.087.
- **★ THE INSIGHT: TWO ERRORS WERE PARTIALLY CANCELLING.** With a SILENCING gate you *want* CD spread
  thin across encoding types (the OLD composition) — that dilutes the silence-block and is the ONLY
  reason the two-axis redesign helped at all. But that is NOT the paper's composition. The model was
  compensating for a WRONG CD MECHANISM (silencing) with a WRONG CD COMPOSITION (CD tail 15–35% instead
  of ~5.7%). Fixing the composition alone re-concentrates CD into sensory → the silence-block becomes
  MORE coherent → worse. **The composition fix is only correct TOGETHER WITH the remap fix.** Do not
  revert the composition on the strength of run A.

**RUN A (composition fixed to the paper) MADE IT WORSE — and that CONFIRMS the above.**
`enc_N256_s1_7b73bb9f`: slope **+0.374** (base nuisance +0.031), **CI gain 0.015** (was 0.049), CD gain
**0.123**, responsive 0.402 (real 0.406 ✓), CD frac 0.272 (was 0.421). Fixing the composition cut the CD
tail in non-sensory classes (20%→5.7%), which made the surviving CD **MORE sensory-concentrated (64% vs
45%)** → the silence-block became MORE coherent → CD coupled MORE. Matching the paper's composition while
keeping the SILENCE gate makes things worse, exactly as the root-cause predicts.

**★★★ READ THE PAPER (2026-07-14). TWO FINDINGS THAT OVERRIDE EVERYTHING ABOVE. ★★★**
Paper: `/Users/akhilbandi/Documents/Portfolio/runyan lab/Context Project/Manuscript/
Dissociable_parietal_subnetworks_support_adaptive_decisions.pdf` (35pp). Extract text with
`pip install pymupdf` then `fitz` (no poppler/brew on this machine, so the Read tool cannot render it).

**1. THE PAPER EXPLICITLY REFUTES THE "COUPLING ∝ RATE / Okun choristers" FIX. DO NOT BUILD IT.**
Discussion, verbatim: *"coupling has been understood as a largely fixed cellular attribute where neurons are
'choristers' or 'soloists' independent of their stimulus preference. Our data show that in parietal cortex,
coupling is **not preference-blind**... **This addresses the alternative that highly coupled neurons are simply
more active or more broadly correlated.** Instead, coupling is organized along the same context axis that
defines the decision code."* The paper's CENTRAL conceptual advance is that coupling indexes a
REPRESENTATIONAL axis, **NOT** an activity-level attribute. Making coupling scale with rate/drive would
implement the very alternative the paper refutes. **The real numbers agree:** corr(FDE,gain) = **+0.095**
(weak) vs corr(|CPI|,gain) = **−0.226** (strong) — coupling tracks CONTEXT, not fit quality. The model's
problem is NOT a missing rate→coupling law; it is a **SPURIOUS strong −0.374 FDE→gain dependence that real
PPC does not have** (real is +0.095).

**2. ★ THE MODEL'S COMPOSITION DOES NOT MATCH THE PAPER — and `model_encoding.py` CONTRADICTS ITS OWN COMMENT.**
The comment above `_DEFAULT_TYPES` says *"Rough nod to the paper's composition (Choice 33%, Kinematics 28%,
Outcome 21%, sensory ~10%, Mixed 8%) and per-group CPI (sensory almost all CD; decision/movement mostly CI
with a **CD tail**)"* — but the code sets choice **0.26** (paper 0.326), sensory **0.16** (paper **0.102**),
and implements the "CD tail" as **15–35%** when the paper implies **~5.7%**.

| quantity | PAPER | MODEL | error |
|---|---|---|---|
| sensory class size (of responsive) | **0.102** (visual .065 + audio .037, Fig 3i) | 0.16 | 1.6× |
| CD **within** non-sensory classes | **~5.7%** (derived: CD .138 − sensory .102×~.875) | **15–35%** | **3–6×** |
| overall CD fraction of responsive | **0.138** (n=3,456/25,114) | 0.301 assigned → **0.421 measured** | **2.2–3.1×** |
| **CD as % of the WHOLE population** | **5.7%** (3,456 / 60,495) | **30%** (77/256) | **5.3×** |

**WHY THAT LAST ROW IS THE WHOLE STORY:** Methods — *"the deconvolved activity of the rest of the
simultaneously recorded population (**all other neurons**) was reduced to its top 5 principal components"*,
over **~1,500 neurons/FOV**. In real PPC, CD is **5.7% of that population and CANNOT dominate the PCs**. In
the model CD is **30%** AND synchronously context-gated (every CD unit of a context switches together) → one
enormous mode that OWNS the top-5 PCs → CD couples most → positive slope. **All five levers were fighting
this dominance instead of removing it.** (Measured: CD out-loads CI on the top-5 PCs, ratio 1.17 baseline.)

**THE PAPER-GROUNDED FIX (do this before any other lever):** set `_DEFAULT_TYPES` to the paper's Fig-3i
composition with a real CD *tail*, e.g.
`kinematics 0.278/CD 0.057 · choice 0.326/CD 0.057 · outcome 0.211/CD 0.057 · sensory 0.102/CD 0.875 ·
mixed 0.083/CD 0.057` → overall CD ≈ **0.140** (paper 0.138). This is a TRAINING knob (retrain).
Caveat to check: functional CD (0.421) already exceeds structural CD (0.301) because badly-fit CI units get
spurious |CPI|≥0.8 (31 of 45 functional-CD units were structurally CI) — so shrinking the structural block
reduces PC dominance but will NOT by itself fix the spurious-CD tail.

**Other paper facts worth having:** ~1,500 neurons/FOV, 60,495 total / 39 sessions / 7 mice; responsive
41.5% (FDE>0.1 in at least one context); CI |CPI|<0.1 n=6,634, CD |CPI|≥0.8 n=3,456; coupling gain
0.077/0.079 visual/audio (n.s. — coupling is NOT modality-specific); slope r=−0.27 n=25,114; block: CI←CI
0.087 vs CI←CD 0.013, CD←CD 0.063 vs CD←CI 0.019; class gains outcome .094 > choice .078 = mixed .078 >
kinematics .075 ≫ visual .030 > audio .022. Coupling is CONSERVED across contexts, across congruent
evidence, and neuron-by-neuron across the conflict regime change (r=0.604) **while CD identity is completely
scrambled (CPI uni-vs-conflict r=0.011)** — i.e. coupling is STRUCTURAL, not task-driven.

**AKHIL'S DECISIONS (2026-07-14) — binding for the next round:**
1. **KEEP `nuisance_gain=1.0`** as the base config, and **revisit the homogeneous control later** (re-run a
   VALID one — with positive gains — once a config has real gains, so the control is interpretable). The
   confound-vs-mechanism question stays OPEN and is knowingly deferred: nuisance is kept because it is the only
   thing that fixed the ~3× magnitude inflation and decoupled gain from fit quality, NOT because it was cleared.
2. **TRY THE RECURRENT INJECTION FIRST, THEN decide whether to re-scope M5.1.** The gate stays the negative
   slope for now. If the additive injection also fails, re-scope with the knowledge that every plausible
   mechanism has been tried (the model already reproduces the STRUCTURE and now the MAGNITUDES, and the slope is
   ~40% fit-quality artifact even in the real data).

**★★ THE NEXT MOVE (Akhil asked to flag this, 2026-07-14) — FULL HANDOFF:
`RNN_modeling/prompts/CLAUDE_CODE_NEXT_ROUND_RECURRENT_INJECTION.md` ★★**
`model_encoding.py` **inherited only HALF** of `model_twopop.py`'s shared-CI machinery. It has the
**MULTIPLICATIVE** export gain (`ci_shared_modulation`, a log-gain) — now proven bounded at BOTH ends and
unable to work. It is **MISSING the ADDITIVE recurrent injection** — the only mechanism that has ever produced
the target sign (**−0.39**, twopop; discarded then for "wrecking export behavior"). Port from `model_twopop.py`:
1. additive low-rank shared DRIVE in `step()` (`:319-321`): `pre = pre + ci_shared_noise * (z @ ci_shared_P.T)`,
   k latent sources per STEP projected onto CI, gated by `_ci_shared_on` (export-only → training unperturbed);
2. `enable_ci_shared(on)` (`:324`);
3. **`orthogonalize_ci_shared_against_motor()` (`:355-373`) — THE CRITICAL PIECE**: projects the shared loading
   orthogonal to the motor readout so the mode perturbs CI activity **WITHOUT moving the motor output** — i.e.
   the fix for the very "wrecked export behavior/balance" problem that caused the idea to be abandoned;
4. `ci_shared_cd_leak` (how much shared drive loads on CD).
**⚠️ NAME COLLISION TRAP:** `ci_shared_noise` = std of an **ADDITIVE drive** in twopop, but a **MULTIPLICATIVE
log-gain std** in model_encoding. The twopop "cs≈0.7 sweet spot" does **NOT** transfer. Split the names
(`ci_shared_drive` vs `ci_shared_gain`) and re-sweep from scratch — silently reusing the name is how this
capability got lost in the first place.
**WHY IT IS THE RIGHT LEVER:** orthogonalizing against the motor readout makes the shared drive **independent
of behaviour BY CONSTRUCTION** = shared-but-unmodelable variance on the backbone = exactly what the unifying
mechanism (★ below) demands, and precisely what the four failed levers could not deliver.

**The N=256 definitive test of the two-axis model (`model_encoding.py`) FAILED (2026-07-14).**
Config: seed 1, N=256, iters 1000, cs=0.7, cg=0.15 (tag `enc_N256_s1_a9791279`).
GATE-1 global LOO slope = **+0.527** (want <0; data −0.27). CI gain 0.072 ≤ CD gain 0.185.
Better than the sensory-only-CD model (+0.753, CD 0.318) but the SIGN IS STILL WRONG.

**The redesign's own goal WAS achieved** — so "fragment CD across encoding types" is NOT the fix:
- CD is genuinely spread: functional-CD spread {kinematics 9, choice 22, outcome 5, sensory 3, mixed 6}.
- Population healthy: responsive 107/256 (0.418, real 0.406 ✓), CD two-sided (visCD 27 / audCD 18), acc 0.893.
- Fragmenting axis 1 did not help because the slope is not caused by the CD block at all (see below).

**THE REAL DIAGNOSIS (quantitative, verified vs the real data):**
1. **The slope lives INSIDE the backbone, not between blocks.** Within structural-CI units only,
   corr(gain,|CPI|) = **+0.583** (n=85). Holding structural class constant does not remove it. The
   structural design is actually working, just swamped: struct-CI gain 0.126 > struct-CD gain 0.108,
   corr(gain, struct_CD) = −0.069 (correct sign, tiny).
2. **Coupling gain ≈ f(leftover residual) = f(1 − FDE).** corr(fde_total, gain) = −0.374.
3. **|CPI| is fit-quality contaminated by construction.** CPI = (fde_vis − fde_aud)/(fde_vis + fde_aud + 1e-8)
   [`core/session_pipeline.py:625`] — a RATIO with fit quality in the DENOMINATOR, so a badly-fit unit
   gets a noise-dominated ratio pinned near ±1 = spuriously "CD". RNN: corr(fde_v+fde_a,|CPI|) = −0.747;
   worst-fit quartile 85.2% CD, best-fit quartile 0.0% CD. Slope decays as the confound predicts:
   +0.53 (all) → +0.17 (best half) → **+0.01 (best quartile)**. Partial corr controlling FDE = +0.40
   (does NOT fully collapse → contamination is a large driver, NOT the whole story).

**THE DECISIVE COMPARISON — ran the same analysis on the REAL data** (mounted at
`/Volumes/Akhil Data/Akhil/ProcessedData`, 40 fitted sessions, pooled n=25,406 responsive ≈ the paper's
25,114; reads `<mouse>/<date>/GLM_uni_results/GLM_uni_full.pkl`, no refit needed):

| quantity | REAL | RNN N=256 |
|---|---|---|
| fraction responsive | 0.406 | 0.418 ✓ |
| CD fraction (|CPI|≥0.8) | **0.138** | **0.421** (3.0× too many) |
| mean FDE of CI units | **0.265** | **0.477** ← THE ANOMALY |
| mean FDE of CD units | 0.196 | 0.191 ✓ (matches!) |
| FDE ratio CD/CI | **0.740** | **0.400** |
| corr(fde_v+fde_a,|CPI|) | **−0.404** | −0.747 (1.9× stronger) |
| worst-fit quartile → frac CD | 0.314 | 0.852 |

**KEY: the confound EXISTS IN THE REAL DATA TOO (−0.404, consistent across all 40 sessions, range
−0.49…−0.28) and the real data STILL yields −0.27.** So the confound alone is not the discriminator.
The discriminator is the **CI backbone's FDE**: the RNN's CD units are fit ~exactly like real CD units
(0.191 vs 0.196), but the RNN's CI backbone is fit ~2× too well (0.477 vs 0.265) → no residual left to
couple (gain 0.072) while CD retains residual (0.185) → CD couples more → positive slope. This is the
quantitative confirmation of the Phase-5 qualitative note "the CI backbone is too well-modeled".

**=> The target is now a NUMBER, not a knob feel: drive CI FDE 0.477 → ≈0.265 while holding CD ≈0.19
(match the real CD/CI FDE ratio 0.74 and CD fraction 0.138).** The backbone needs MORE shared UNMODELED
variance. `ci_shared_noise` is the knob that injects exactly that (export-only → one training serves a sweep).

**CORRECTIVE TO THE HANDOFF:** `CLAUDE_CODE_PHASE5_TWOAXIS_HANDOFF.md` suggests strengthening the gate
(`cd_gate_off` → 0.05–0.10) to push more units past |CPI|≥0.8. **That is the WRONG direction** — a harder
gate silences CD units further in their non-preferred context, lowering their FDE and pushing them deeper
into the noise tail that manufactures the positive slope. The RNN already has 3× too many CD units.

**DIAGNOSIS CONFIRMED, AND `ci_shared_noise` IS A DEAD END (cs sweep at N=256, export-only, 2026-07-14).**
The control worked — cs=0.0 (no shared gain) gives the HIGHEST CI FDE, exactly as the residual-variance
diagnosis predicts. But cs is **bounded well short of the target** and cannot reach CI FDE 0.265:

| cs | 0.0 | 0.7 | 1.2 | 1.8 | REAL target |
|---|---|---|---|---|---|
| mean FDE of CI units | 0.581 | 0.477 | **0.357** (floor) | 0.406 (rises!) | **0.265** |
| fraction responsive | 0.480 | 0.418 | 0.309 | **0.133** | 0.406 |
| FDE ratio CD/CI | 0.380 | 0.400 | 0.561 | 0.499 | 0.740 |
| corr(fitquality,\|CPI\|) | −0.738 | −0.747 | −0.538 | — | −0.404 |

**cs=1.2 LOO = +0.079 is DEGENERATE, NOT progress — do not read it as a near-pass.** The slope fell
+0.527→+0.079 but **both gains went NEGATIVE (CI −0.031, CD −0.025)**: a negative gain means the network PCs
make held-out prediction WORSE, i.e. the coupling signal COLLAPSED. The "flat" slope is a correlation between
two near-zero noise quantities, not a reproduction. This is the memory's "cs=1.0 over-modulates → gains
collapse" warning, now confirmed at N=256. **So cs is bounded from BOTH ends — below by an unreachable FDE
target, above by coupling collapse. There is no window; the lever is closed.**
**IMPLICIT GATE CRITERION, NOW EXPLICIT: a valid config needs SUBSTANTIAL POSITIVE gains (data 0.06–0.09)
AND a negative slope.** Any config reporting a good slope with ~zero gains is measuring nothing — always check
`ci_mean_gain`/`cd_mean_gain` before believing a slope.

CI FDE is **non-monotonic** — it bottoms at ~0.357 (cs≈1.2) then RISES. Cause: **survivorship bias** — as cs
grows, marginal units fall under the responsive threshold (FDE>0.1), so the surviving "CI" units are the
best-fit ones and their mean climbs back (at cs=1.8 only 4 CI units remain — noisy but directionally clear).
CD FDE stays ~0.19–0.22 throughout (the shared gain is CI-specific, as designed). **So cs cannot hit the
target at any value; do NOT keep tuning it.** Raising cs also craters responsiveness (0.133 vs real 0.406).

**NEXT LEVER (Akhil approved 2026-07-14): `nuisance_gain` — possibly the MECHANISM, not a confound.**
`task_behav.nuisance_gain` (m2/m3 "spontaneous" movement) is exported as `movement.nuisance_*` but NOT
modeled by the base GLM's velocity predictors → at gain>0 it is an **UNMODELED, context-invariant, low-rank
shared signal** on the units that read out movement (the CI backbone, via `motor_route`). That is EXACTLY the
missing ingredient. The two-pop build set it to **0** as a "design-review confound" (`task_behav.py:83-90`)
because it could produce a coupling gradient without recurrence. But real PPC HAS it (Stringer/Musall
uninstructed movement), so it may be the actual mechanism. CAVEAT: Phase 4 tried "behavioral-variance
dominance" and got the WRONG sign — but that was WITHOUT the CI-backbone architecture.
**THE DECISIVE PAIR:** structured + nuisance vs `--homogeneous` + nuisance. Structured negative & homogeneous
flat → backbone causally necessary → MECHANISM. Both negative → nuisance alone → CONFOUND, review was right.

**NUISANCE RESULT (2026-07-14) — the intervention WORKS but MY MECHANISM WAS WRONG. Read both halves.**
`nuisance_gain=1.0`, N=256, seed 1, cs=0.7, structured (train hash `ba0c5e29`; homogeneous = `b35344d2_homog`):

| config | LOO slope | CI gain | CD gain | responsive | CI FDE | valid? |
|---|---|---|---|---|---|---|
| cs=0.7 baseline (no nuis) | +0.527 | 0.072 | 0.185 | 0.418 | 0.477 | valid, wrong sign |
| cs=1.2 (no nuis) | +0.079 | −0.031 | −0.025 | 0.309 | 0.357 | **DEGENERATE** |
| **structured + nuisance** | **+0.031** | **0.049** | **0.061** | 0.398 | 0.514 | **VALID, flat** |
| homogeneous + nuisance | +0.104 | −0.059 | −0.012 | 0.428 | — | **DEGENERATE** |
| REAL | −0.27 | 0.087 | 0.063 | 0.406 | 0.265 | — |

1. **MY FDE MECHANISM IS REFUTED.** I predicted nuisance → unmodeled backbone variance → CI FDE 0.477→0.265.
   **CI FDE went UP to 0.514.** The test was VALID (checked `export_behav.py:78-81`: y_velocity=M_SPEED,
   x_velocity=M_STEER only — nuisance is genuinely NOT in the GLM's predictors). Likely why: the nuisance
   movements are **smooth deterministic sinusoids the net is TRAINED to reproduce**, with efference fed back
   as input (`train_behav.py:9` loss = MSE over [speed, steer, nuisance x2]) → the backbone becomes MORE
   structured/movement-locked → the GLM explains it BETTER. Real uninstructed movement is stochastic and
   trial-unique; a learned sinusoid is not. **`nuisance_gain` is not a model of unmodeled movement — it is a
   learned motor task.** So "give the backbone unmodeled variance" remains UNTESTED as a hypothesis.
2. **BUT THE INTERVENTION HELPED, via an unknown route.** Slope **+0.527 → +0.031** (flat) with **REAL positive
   gains**, and for the first time the coupling MAGNITUDES MATCH THE DATA (CD 0.061 vs real 0.063; CI 0.049 vs
   0.087). **The standing "model coupling is ~3x inflated vs data" caveat is GONE with nuisance on.** Behaviour
   preserved (acc 0.888) and responsiveness 0.398 ≈ real 0.406.
3. **GATE-1 STILL FAILS** — flat (+0.031) is not negative (−0.27). Best non-degenerate result to date ≠ a pass.
4. **The confound-vs-mechanism test is INCONCLUSIVE on the slope**: the homogeneous control DEGENERATED
   (gains negative) so its +0.104 measures nothing. It does establish that **a flat structure has NO coupling
   at all** → the backbone is necessary for coupling to EXIST (not an idle bystander). But it cannot support
   "backbone necessary for the NEGATIVE slope".
5. **THE GAP IS NOW PRECISE AND SMALL: need CI gain (0.049) to OVERTAKE CD gain (0.061)**; data 0.087 > 0.063.

**GATE-2 (block LOO) on the cs=0.7 baseline:** CI←CI 0.0584 > CI←CD 0.0500 (1.17×, data 6.7×) and
CD←CD 0.2238 > CD←CI 0.0350 (6.40×, data 3.3×) — both dissociations DIRECTIONALLY CORRECT. **CD←CD fell
0.289 (twopop) → 0.224**, so the two-axis redesign did bound it — but it is still ~3.5× the data's 0.063,
which is exactly why CD out-couples CI. (The nuisance config's global CD gain is 0.061, so its CD←CD is
likely near-real — worth measuring.)

**`gain ≈ f(1−FDE)` IS REFUTED AT THE PER-UNIT LEVEL — do not repeat this claim.** The class-MEAN
agreement (model CD FDE 0.200→gain 0.061 vs real 0.196→0.063) looked like a mechanism and is
COINCIDENCE. Per-unit: baseline r(FDE,gain) = −0.374, **nuisance config r = −0.029 (≈ZERO)**, pooled
fit `gain = 0.129 − 0.111·FDE` with **R² = 0.033**. The fit's own extrapolation fails: it predicts CD
gain 0.107 at the real CD FDE vs the actual 0.063. **So "get CI FDE to 0.265 and the gate passes" is
NOT supported** — FDE is a real *contaminant* of |CPI| (that part stands, verified vs real data) but it
does NOT determine coupling gain. Script: session scratchpad `gain_vs_fde.py`.
**Genuinely useful side-finding: nuisance DECOUPLES gain from fit quality** (r −0.374 → −0.029). That is
why the confound weakens (−0.747 → −0.669) and the magnitudes become realistic — with nuisance on, the
readout measures coupling rather than partly measuring "how badly is this unit fit".

**`ci_shared_noise` IS CLOSED IN BOTH REGIMES (with and without nuisance).** Every cs > 0.7 collapses the
coupling. With nuisance (train hash `ba0c5e29`): cs=0.7 → slope +0.031 / CI 0.049 / CD 0.061 (VALID);
cs=1.0 → slope **−0.078** but CI −0.006 / CD −0.022 (**DEGENERATE — the negative sign is a collapse
artifact, NOT a pass**); cs=1.3 → +0.112 / CI −0.061 / CD −0.037 (degenerate). Also, with nuisance ON, cs
no longer lowers CI FDE at all (0.514 → 0.513) — it only kills marginal units (responsive 0.398 → 0.293
→ 0.250). **Stop tuning cs.**

**BUG FOUND + FIXED (mine, 2026-07-14): `cd_gate` must be `persistent=False`.** It was a normal buffer, so
it rode in the checkpoint `state_dict`; `load_state_dict` then OVERWROTE the freshly-drawn graded gate with
the training-time values → **every gate sweep was a SILENT NO-OP** (the graded-gate run reproduced the
cd_gate_off=0.15 config digit-for-digit: responsive 102 / CI 30 / CD 34 / visCD 15 / audCD 19). Fixed in
`model_encoding.py`. No other run was affected — they all used cd_gate_off=0.15, exactly the value the
checkpoint held, so they were correct by coincidence. **Lesson: any buffer derived from EXPORT-ONLY config
must be persistent=False, else the checkpoint silently overrides the sweep.**

**BEST CONFIG TO DATE = nuisance_gain 1.0, cs 0.7, structured (`enc_N256_s1_ba0c5e29`)**: slope **+0.031**
(from +0.527), CI 0.049 / CD 0.061 (REAL, ≈ data 0.087/0.063), responsive 0.398 (real 0.406), acc 0.888.
FLAT, not negative → **gate-1 still FAILS**. Remaining gap: **CI (0.049) must overtake CD (0.061)**.

**GRADED GATING (`cd_gate_off=0.45, cd_gate_spread=0.5` + nuisance): FIXES THE POPULATION, BREAKS THE GATE.**
CD fraction **0.333 → 0.200** (real 0.138 — most of the way there) and CI count 30→35, confirming the handoff's
"strengthen the gate to 0.05–0.10" is BACKWARDS (the excess CD units were badly-fit units with noise-inflated
|CPI|). **But the slope got WORSE: +0.031 → +0.260** (CI gain 0.049→0.019, CD gain 0.061→**0.119**).
**MECHANISM (important, and it vindicates the ORIGINAL co-active-CD-block story):** with a weaker mean gate +
spread, the units still clearing |CPI|≥0.8 are those drawn with the STRONGEST gates = the most extremely
context-gated = the most CO-ACTIVE within their context. **Making the CD population PURER CONCENTRATES the
co-activity → CD←CD goes UP.** Corollary/caveat: the nuisance config's flat +0.031 may itself be partly an
artifact of CD being DILUTED with weakly-coupled marginal units, not a genuine CI>CD reversal.
**THIRD REFUTATION of `gain ≈ f(1−FDE)`:** here CI FDE went DOWN (0.514→0.462) while CI gain ALSO went DOWN
(0.049→0.019) — opposite to the residual prediction. The relationship is dead; **FDE contaminates |CPI| but
does NOT determine coupling gain.** Stop invoking it as a mechanism.

**NEXT LEVER (untried, running 2026-07-14): `g_ci` — it is currently 0.0, i.e. the CI↔CI sub-block has
NEVER been renormalized** (only the global g=1.2). Making the backbone near-critical amplifies recurrent
noise along the BACKBONE's OWN modes = internally generated, GLM-unmodeled, CI-specific variance — the
structural version of what cs fakes at export time, and unlike cs it does not scale all activity down (so
it should not crater responsiveness). RISK from twopop history: super-critical g_ci sends noise HIGH-RANK
and the top-5 coupling PCs miss it; g_ci=2.2 breaks training. Testing g_ci ∈ {1.5, 1.8} × nuisance=1.0.
**PRE-EXISTING BUG (fixed 2026-07-14): the `g_ci` branch was DEAD CODE that had NEVER run.**
`model_encoding.py` had `int(is_ci.sum())` but `is_ci` never existed as a local (only `is_cd` / `is_ci_t`)
→ **any `g_ci>0` raised NameError at construction**. Unnoticed because g_ci defaults to 0.0. Fixed to use
`is_ci_t`. So the CI backbone was never renormalized — not a design choice, a dead branch.
**Calibration once fixed:** at g_ci=0 the CI-block radius is ALREADY **1.196** (the global g=1.2 renorm
effectively sets it, since the backbone IS the dense part) → g_ci=1.3 would be only a ~9% nudge. Use 1.5/1.8.
**GENERAL LESSON from BOTH bugs (cd_gate persistence + g_ci NameError): a knob that SILENTLY DOES NOTHING
looks exactly like a knob that DOESN'T HELP.** Both would have produced a clean, wrong "this lever is
exhausted" conclusion. Before believing any negative sweep result, prove the knob actually changed something
(different outputs; a no-op reproduces a prior config DIGIT-FOR-DIGIT — real stochastic runs never do).

**g_ci RESULT (nuisance=1.0, cs=0.7): the lever WORKS for its stated purpose and STILL LOSES.**
g_ci=1.5 (`ab5f25c4`): CI FDE **0.514 → 0.440**, CI gain **0.049 → 0.070** (toward real 0.087), population
HEALTHY (responsive 0.395 ≈ real 0.406 — cs could never do this), acc 0.885, gains REAL. **But CD gain rose
FASTER (0.061 → 0.119) → slope +0.031 → +0.245.** g_ci=1.8 (`d83ea665`) trained fine too (acc 0.889,
responsive 0.391) — 2.2 is the breakage point, 1.8 is safe.
NB this PARTIALLY UN-REFUTES the FDE→gain link: here CI FDE fell AND CI gain rose, as the residual story
predicts. The link is **real but weak and inconsistent** (per-unit R²=0.033; the graded-gate run moved both
DOWN together). Treat it as a real effect, NOT a clean lever. Do not state it as either "the mechanism" or "dead".

**★ THE UNIFYING MECHANISM (best current explanation — this is probably why Phase 4 "FAILED EVERY ROUTE") ★**
Coupling gain is **FRACTIONAL** deviance explained (delta_frac_dev). CD units are barely explained by behaviour
(FDE ~0.18–0.20) while CI units are heavily explained (0.44–0.51). So CD carries a LARGE POOL OF UNEXPLAINED
VARIANCE, and **any** shared network fluctuation explains a large FRACTION of it — whereas the same
fluctuation on a CI unit is mostly already absorbed by the modelled predictors (movement/choice/outcome/position).
**=> EVERY mechanism that injects shared variance helps CD MORE than CI.** Verified across ALL FOUR levers
tried: ci_shared_noise, nuisance_gain, graded gating, g_ci — all four raise CD coupling at least as much as CI.
**This also EXPLAINS the real data instead of explaining it away:** real CI units sit at FDE **0.265**, far less
explained than the model's 0.44–0.51 — so real CI units HAVE ROOM to couple (0.087 > CD 0.063). The model's
backbone does not. **The target remains CI FDE → ~0.265, but the requirement is sharper: the backbone needs
LARGE UNEXPLAINED variance that is SHARED, while CD's unexplained variance must be PRIVATE (decorrelated).**
Known dead end for the CD side (from twopop): `cd_private_noise` (multiplicative gain) does NOT decorrelate
(scale-invariant); `cd_dynamics_noise` collapses the CD population at the strength needed.

**New driver/model knobs added (2026-07-14):** `run_encoding_seeds.py --nuisance_gain` (in the TRAIN hash →
forces retrain) and `--cd_gate_spread` (EXPORT-only). `model_encoding.cd_gate_spread` draws each CD unit's
off-context gate from Beta(mean=cd_gate_off) so context-dependence is GRADED not binary — targets the |CPI|
shape (N=256 had 75% of responsive units at the extremes vs real 40%, CD fraction 0.421 vs 0.138).
spread=0 is bit-identical to the old scalar path. rdtag gains `_gs{spread}` (else configs share cached pkls).

Diagnostics are now a reusable module: **`RNN_modeling/analysis/diagnose_fde_confound.py`**
(`--date <rdtag> [--no-real] [--no-loo]`; reads cached fits + the real data, refits nothing).
Doc: `report/results_phase5_M5.1_twoaxis_N256.html`. See [[rnn-phase5-twopop]] for history.
