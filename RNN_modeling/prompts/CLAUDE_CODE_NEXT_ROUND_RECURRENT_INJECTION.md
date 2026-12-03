# Claude Code — NEXT ROUND (was: port the additive recurrent CI-shared injection)

> # ⚠️⚠️ SUPERSEDED (2026-07-14) — READ `CLAUDE_CODE_NEXT_PHASE_CD_COUPLING.md` INSTEAD.
> This doc is history only: the additive injection was PORTED and TESTED — it failed (CI gain 0.049->0.048).
> **The real finding since:** the model's "CD" was the WRONG OBJECT — the paper defines CD as
> "captured in only one" context (FDE=0 = UNPREDICTABLE, not silent; Fig 2d: real CD are ACTIVE in
> both with REVERSED tuning). The model SILENCED them, synchronising every CD unit into one
> context-locked mode that owned the coupling PCs. `cd_remap` fixes it: **CI gain 0.015→0.036→0.084,
> monotonic, landing on the real 0.087 — CI IS SOLVED.** CD (0.147 vs 0.063) is the only defect left.


> # ⚠️ UPDATE 2026-07-14 (same day): THE PORT IS DONE, AND IT FAILED. DO NOT REDO IT.
> The additive injection + `orthogonalize_ci_shared_against_motor()` is now **implemented, verified, and
> tested** in `model_encoding.py` (`--ci_shared_drive`, `--orthog_ci_shared`). The orthogonalization works
> exactly as designed — it cuts the drive's motor projection **3,751,863×** while retaining **99%** of the
> perturbation on CI. **It still did not work:**
>
> | config | LOO slope | CI gain | CD gain | CI FDE |
> |---|---|---|---|---|
> | nuisance alone (BEST) | **+0.031** | 0.049 | **0.061** | 0.514 |
> | + drive 0.2 (orthogonalized) | +0.267 | **0.048** | 0.097 | 0.446 |
> | REAL | −0.27 | 0.087 | 0.063 | 0.265 |
>
> **CI gain did not move (0.049 → 0.048) even though CI FDE fell 0.514 → 0.446.** The drive loads on CI only
> (`cd_leak=0`) and is orthogonal to behaviour — yet **recurrence carries it to CD anyway**, and CD's low FDE
> means the same absolute shared signal is a large FRACTION of its total. `gain ≈ shared/total`: adding shared
> variance to CI raises its numerator AND denominator; leaking to CD raises only the numerator.
>
> **=> "the backbone's shared variance is stolen by the behavioural regressors" was TOO NARROW.** Orthogonalizing
> against motor did not help, so theft-by-regressor is NOT the binding constraint.
> **=> "lower CI FDE → higher CI gain" is REFUTED from four directions.** Across all configs CI FDE spans
> 0.44–0.51 while CI gain wanders 0.019–0.072 with NO relationship. **Stop targeting CI FDE.**
> **=> FIVE levers now fail identically** (ci_shared_gain, nuisance, graded gate, g_ci, additive drive):
> **every intervention raises CD gain** (0.061 → 0.097 → 0.119 → 0.155 → 0.185). The BEST config is the
> SIMPLEST one — **nuisance alone, slope +0.031, CD gain 0.061 ≈ the real 0.063.** Everything added makes it worse.
>
> **The one structural idea NOT yet tried** (flagged, untested): the drive reaches CD via the **cross-block
> connections** (`amp_cross=0.25`). Isolating CD from the backbone (`amp_cross` → ~0.05) would stop the leak —
> but it is a TRAINING knob (retrain) and it weakens the very architecture the paper posits. Judge whether that
> is a model of PPC or just curve-fitting before spending a round on it.
>
> **Per Akhil's decision ("try recurrent injection first, THEN decide"): the injection has now been tried and
> failed. THE RE-SCOPE CONVERSATION IS NOW LIVE — take it to Akhil before another lever.** The model already
> reproduces the STRUCTURE (corr(gain, struct_CD) = −0.069) and the MAGNITUDES (CD 0.061 vs 0.063), and the
> global slope is ~40% fit-quality artifact even in the real data (−0.404). Read the "Strategic question"
> section at the end.
>
> Everything below is still accurate as CONTEXT (mechanism, real-data facts, bugs, gotchas) — only the
> "one thing to do" is now spent.

Work in `RNN_modeling/` (branch `rnn-recurrence-model`). Rules unchanged: core logic in `.py` classes, thin
drivers, **import the GLM pipeline (never fork it)**, small commits, surface assumptions, **ask before any
multi-hour compute batch**, update the results doc each round. Session that produced this: 2026-07-14.

> **START HERE — read `RNN_modeling/context/memory/` first** (`MEMORY.md`, then **`rnn-fde-residual-confound.md`
> = MOST CURRENT**, then `rnn-phase5-twopop.md`, `rnn-encoding-classifier-spec.md`). The live memory dir
> (`~/.claude/projects/.../memory/`) is machine-specific and does NOT sync — run
> `./RNN_modeling/context/sync_memory.sh pull` on a new machine.
>
> **⚠️ `CLAUDE_CODE_PHASE5_TWOAXIS_HANDOFF.md` IS SUPERSEDED. Several of its instructions are now DISPROVEN
> (see "Corrections" below). Read it for architecture/history only, not for next steps.**

---

## Akhil's decisions (2026-07-14) — binding

1. **KEEP `nuisance_gain=1.0`** as the base config; **revisit the homogeneous control later**. The
   confound-vs-mechanism question is **knowingly deferred, not settled** — nuisance is kept because it is the
   only thing that fixed the ~3× magnitude inflation and decoupled gain from fit quality. Once a config has
   REAL (positive) gains, re-run a **valid** homogeneous control so it is actually interpretable (the one run
   on 2026-07-14 degenerated to negative gains and proves nothing).
2. **Try the recurrent injection FIRST; then decide whether to re-scope M5.1.** The negative slope stays the
   gate for now. If the additive injection also fails, re-scope with the knowledge that every plausible
   mechanism has been tried.

## TL;DR — the one thing to do

`model_encoding.py` **inherited only HALF** of `model_twopop.py`'s shared-CI machinery. It has the
**multiplicative** export-time gain (`ci_shared_modulation`) — which the 2026-07-14 sweeps proved is
**bounded at both ends and cannot work**. It is **MISSING the ADDITIVE recurrent injection**, which is the
only mechanism that has **ever produced the target sign (−0.39)**.

**PORT THESE THREE THINGS from `rnn/model_twopop.py` → `rnn/model_encoding.py`:**
1. **Additive low-rank shared drive in `step()`/`forward()`** (`model_twopop.py:319-321`):
   `pre = pre + c.ci_shared_noise * (z @ self.ci_shared_P.T)` — k latent noise sources per STEP projected
   onto the CI units, gated by `self._ci_shared_on` (export-only, so training is unperturbed).
2. **`enable_ci_shared(on)`** (`model_twopop.py:324`) — the export-time toggle; call it from the driver.
3. **`orthogonalize_ci_shared_against_motor()`** (`model_twopop.py:355-373`) — **THE CRITICAL PIECE.**
   Projects the shared loading `P` orthogonal to the motor readout so the mode perturbs CI activity
   **WITHOUT moving the motor output**. This is the fix for the "recurrent injection wrecked export
   behavior/balance" note that caused the idea to be abandoned. Driver must call it BEFORE export.
   (Also consider porting `ci_shared_cd_leak` — the knob controlling how much shared drive loads on CD.)

**⚠️ NAME COLLISION TRAP:** `ci_shared_noise` means **different things** in the two models —
in `model_twopop` it is the **std of an ADDITIVE drive**; in `model_encoding` it is a **log-gain std
(MULTIPLICATIVE)**. Do not assume the twopop "cs≈0.7 sweet spot" transfers. Re-sweep the additive amplitude
from scratch. Decide deliberately whether to keep one name for both paths or split them (recommended: split,
e.g. `ci_shared_drive` vs `ci_shared_gain`) — silently reusing the name is how this got lost.

### ⚠️ CRITICAL PROVENANCE — verified by grepping the whole repo (2026-07-14)

**`enable_ci_shared()` and `orthogonalize_ci_shared_against_motor()` are NEVER CALLED ANYWHERE.** Both are
**dead code in `model_twopop.py` too.** `_ci_shared_on` is set to `False` in `__init__` and never flipped by any
driver. The comment at `model_twopop.py:218` — *"Before export the driver calls
orthogonalize_ci_shared_against_motor()"* — is **aspirational; no driver does.**

**So the real history is NOT "injection was tried with orthogonalization and failed":**
- The **−0.39** result (right sign, wrecked behaviour) came from the **UN-orthogonalized** recurrent injection.
- `orthogonalize_ci_shared_against_motor()` was then **written as the fix for exactly that** — and **never
  tested**. The driver switched to the multiplicative `ci_shared_modulation` path and the orthogonalization has
  sat unused ever since.
- **=> INJECTION + ORTHOGONALIZATION HAS NEVER BEEN RUN.** It is untested code, not a failed approach.

**Also: `ci_shared_additive` DOES NOT EXIST.** `enable_ci_shared`'s docstring says *"legacy path… prefer
ci_shared_additive"* and `run_twopop_seeds.py:215` references `model.ci_shared_additive` — **it is defined
nowhere.** Stale naming from a refactor; the export actually calls `ci_shared_modulation` (multiplicative).
**Do not go looking for it.** (Consider deleting/fixing those two stale comments while you are in there.)

**WHY THIS SPECIFICALLY (the mechanism, derived + verified 2026-07-14):**
`gain ≈ shared_variance / total_variance`. The model's CI backbone **generates the behaviour**, so its shared
fluctuations are CORRELATED WITH THE GLM'S OWN PREDICTORS (movement/choice/outcome/position) and get
attributed to those, not to coupling — **the backbone's shared variance is stolen by the behavioural
regressors.** CD's shared variance (context-gating co-activity) has no such competitor, so the PCs capture all
of it → CD always couples more. Real PPC CI units sit at FDE **0.265** precisely because their shared drive is
NOT explained by measured behaviour → it is available to couple (0.087 > CD 0.063).
**`orthogonalize_ci_shared_against_motor()` makes the shared drive orthogonal to behaviour BY CONSTRUCTION** —
i.e. exactly the "shared but unmodelable" variance the diagnosis calls for. This is why it is the right lever
and the four tried levers are not.

---

## The gate (unchanged) — and the criterion that MUST be applied

1. **Global LOO slope < 0**, target ≈ **−0.27** (real data, n=25,114). **LOO ALWAYS — naive is misleading.**
2. **⚠️ A SLOPE IS ONLY MEANINGFUL IF THE GAINS ARE SUBSTANTIAL AND POSITIVE (data: CI 0.087 / CD 0.063).**
   This bit us twice on 2026-07-14: `cs=1.0` gave slope **−0.078** (right sign!) with gains **−0.006/−0.022**
   — the coupling had COLLAPSED; the negative sign was a collapse artifact, not a pass. **ALWAYS read
   `ci_mean_gain`/`cd_mean_gain` before believing a slope.**
3. Block dissociation: CI←CI > CI←CD and CD←CD > CD←CI (data 0.087/0.013 and 0.063/0.019).
4. Healthy population: responsive ≈ 0.406, CD fraction ≈ 0.138, two-sided CD, acc 0.75–0.88.
5. **Multi-seed at N=256 (≥8 seeds)** — the real gate. **ASK AKHIL FIRST.** Do NOT run it until a config
   passes gate-1 on a single seed; seeds only measure the variance of whatever config you give them.

---

## State of play — every lever tried at N=256 (seed 1). ALL FOUR FAIL THE SAME WAY.

| config | LOO slope | CI gain | CD gain | responsive | CI FDE | CD frac | verdict |
|---|---|---|---|---|---|---|---|
| baseline cs0.7 (`a9791279`) | +0.527 | 0.072 | 0.185 | 0.418 | 0.477 | 0.421 | valid, wrong sign |
| cs=1.2 | +0.079 | −0.031 | −0.025 | 0.309 | 0.357 | — | **DEGENERATE** |
| **nuisance cs0.7 (`ba0c5e29`)** | **+0.031** | **0.049** | **0.061** | 0.398 | 0.514 | 0.333 | **BEST — flat, gains REAL** |
| nuisance cs1.0 | −0.078 | −0.006 | −0.022 | 0.293 | 0.513 | 0.267 | **DEGENERATE (fake sign!)** |
| nuisance cs1.3 | +0.112 | −0.061 | −0.037 | 0.250 | — | 0.219 | DEGENERATE |
| homogeneous + nuisance | +0.104 | −0.059 | −0.012 | 0.428 | — | — | DEGENERATE (control unusable) |
| nuisance + graded gate | +0.260 | 0.019 | 0.119 | 0.400 | 0.462 | **0.200** | pop ✓ / slope ✗ |
| nuisance + g_ci 1.5 (`ab5f25c4`) | +0.245 | 0.070 | 0.119 | 0.395 | 0.440 | 0.297 | CI gain ↑ but CD ↑ more |
| nuisance + g_ci 1.8 (`d83ea665`) | +0.416 | 0.062 | 0.155 | 0.391 | 0.425 | 0.350 | worse still |
| **REAL DATA** | **−0.27** | **0.087** | **0.063** | **0.406** | **0.265** | **0.138** | — |

**Every lever that injects shared variance raises CD coupling ≥ CI coupling** (the mechanism above). This is
almost certainly why Phase 4 "FAILED EVERY ROUTE".

**What IS already achieved (do not lose these):**
- **nuisance_gain=1.0 makes the coupling MAGNITUDES match the data for the first time** (CD 0.061 vs real
  0.063). The project's standing "model coupling ~3× inflated" caveat is **GONE**. It also **decoupled gain
  from fit quality** (per-unit r(FDE,gain) −0.374 → −0.029). **Keep nuisance_gain=1.0.**
- Graded gating fixes the CD fraction (0.421 → 0.200 vs real 0.138) but costs slope — revisit AFTER the
  additive injection works; it may combine differently.
- Responsiveness ≈ real (0.398 vs 0.406), behaviour healthy (acc 0.888), CD spread across encoding types ✓.

---

## Corrections to the OLD handoff (`CLAUDE_CODE_PHASE5_TWOAXIS_HANDOFF.md`) — all verified

1. **"Fragment CD across encoding types → CD←CD stays bounded → slope negative at N=256" — FALSIFIED.**
   The fragmentation WORKED (CD spread {kin 9, choice 22, outcome 5, sensory 3, mixed 6}) and the slope was
   still **+0.527**. Worse: the graded-gate run showed that **PURIFYING CD CONCENTRATES the co-activity**
   (CD gain 0.061→0.119) — the original co-active-block story is real, and context-gating (not encoding type)
   is the co-activity axis. Fragmenting axis 1 cannot fix a shared mode living on axis 2.
2. **"try `cd_gate_off` ≈ 0.05–0.10 to push more units past |CPI|≥0.8" — WRONG DIRECTION.** The model has
   **3× too many** CD units (0.421 vs 0.138). Excess CD units are BADLY-FIT units with noise-inflated |CPI|,
   not genuine context-dependence. Move `cd_gate_off` **UP** (0.45 tested → CD frac 0.200) with
   `cd_gate_spread`.
3. **The encoding-classifier group→type map in that doc is WRONG** and would silently mis-score every neuron:
   there is **no `choice` group** (it is **`choice_spatial`**), and **`turn_onset`** is omitted (it merges into
   Choice). Also: **the paper's classifier ALREADY EXISTS** — `build_neuron_df(..., mixed_margin=0.9)` in
   `analysis/notebooks/GLM_analyses_paper_figures.ipynb` cell 3 — **port it, don't invent one**. Lesion the
   **BASE** model (not the coupling model, whose deltas are contaminated by the network_pc groups) and use
   `base['predictor_info']` (the SPLIT pinfo), NOT `_load_filtered()`'s 4th element (UNSPLIT → mis-indexes
   columns). Full spec: `rnn-encoding-classifier-spec.md`.

---

## Bugs fixed 2026-07-14 — and the lesson

- **`cd_gate` must be `persistent=False`** (`model_encoding.py`). It was a normal buffer → rode in the
  checkpoint → `load_state_dict` OVERWROTE the freshly-drawn graded gate with training-time values →
  **every gate sweep was a SILENT NO-OP** (a run reproduced a prior config DIGIT-FOR-DIGIT). **RULE: any
  buffer derived from EXPORT-ONLY config must be `persistent=False`.**
- **`g_ci` was DEAD CODE** (pre-existing): `int(is_ci.sum())` — `is_ci` never existed as a local (only
  `is_cd`/`is_ci_t`) → **any `g_ci>0` raised NameError**. Unnoticed because g_ci defaults to 0.0. Fixed.
  Note: at g_ci=0 the CI-block radius is ALREADY 1.196, so small values are a no-op; 2.2 breaks training.
- **★ LESSON: a knob that SILENTLY DOES NOTHING looks exactly like a knob that DOESN'T HELP.** Both bugs would
  have produced a clean, wrong "that lever is exhausted". **Before believing any negative sweep result, prove
  the knob actually changed the output.**

---

## Hypotheses REFUTED 2026-07-14 (do not re-run these)

- **"nuisance_gain gives the backbone unmodeled variance → CI FDE 0.477→0.265"** — **REFUTED**, CI FDE went
  **UP to 0.514**. The test was valid (`export_behav.py:78-81`: velocity = speed/steer only; nuisance genuinely
  unmodeled). Why: the nuisance movements are **smooth deterministic sinusoids the net is TRAINED to reproduce**
  (`train_behav.py:9` loss = MSE over [speed, steer, nuisance×2]) with efference fed back → the backbone becomes
  MORE structured/movement-locked → the GLM explains it BETTER. **`nuisance_gain` is a learned motor task, NOT
  a model of unmodeled movement.** (It still helps — see "already achieved" — just not via this mechanism.)
- **`gain ≈ f(1−FDE)`** — **REFUTED as a clean law** (per-unit R² = **0.033**; nuisance config r = −0.029; the
  graded-gate run moved CI FDE and CI gain DOWN together). It is a **real but weak** effect (g_ci DID lower CI
  FDE and raise CI gain). **FDE is a verified CONTAMINANT of |CPI| — that part stands, checked against the real
  data — but it does NOT determine coupling gain.** Do not state it as either "the mechanism" or "dead".

---

## Verified facts about the REAL data (checked this session — reusable)

Real data is at `/Volumes/Akhil Data/Akhil/ProcessedData`, **40 fitted sessions**, pooled **n=25,406**
responsive ≈ the paper's 25,114. Read `<mouse>/<date>/GLM_uni_results/GLM_uni_full.pkl` — **no refitting
needed**. Tool: **`RNN_modeling/analysis/diagnose_fde_confound.py`** (`--date <rdtag> [--no-real] [--no-loo]`).
- **The |CPI| fit-quality confound is REAL IN THE DATA TOO**: corr(fde_vis+fde_aud, |CPI|) = **−0.404**
  (consistent across all 40 sessions, −0.49…−0.28) — **and the real data still yields −0.27.** So the confound
  is NOT the discriminator, and **"the readout is broken" is NOT the conclusion — the readout is faithful.**
- CPI = `(fde_vis − fde_aud)/(fde_vis + fde_aud + 1e-8)` (`core/session_pipeline.py:625`) — a ratio with fit
  quality in the DENOMINATOR, so badly-fit units get a noise-dominated ratio pinned near ±1 = spuriously "CD".
- Real: responsive 0.406 · CD frac 0.138 · CI FDE **0.265** · CD FDE 0.196 · CD/CI FDE ratio 0.740.

---

## How to run (M2 Ultra, 24 cores / 128 GB)

`results/` (~18 GB) is git-ignored and need NOT sync — every driver is config-hash checkpoint-cached and
**retrains on a cache miss** (N=256 ≈ 4–8 min). **TensorFlow is required** (the GLM core is TF-based); pin
**`pip install "tensorflow<2.18"`** → 2.17.1, which leaves numpy at 1.24.3 (plain `pip install tensorflow`
pulls numpy 2.x and breaks torch 2.3.0).

```bash
# 1) fit (export-only knobs reuse the cached training; nuisance_gain is in the TRAIN hash -> retrains)
RNN_THREADS=12 python RNN_modeling/analysis/run_encoding_seeds.py \
    --seed 1 --n_units 256 --iters 1000 --nuisance_gain 1.0 --ci_shared_noise <A>

# 2) sharded LOO — the real speedup (the in-process --loo path re-runs the WHOLE base+coupling fit, ~25 min)
D="rd_enc_N256_s1_<hash>_cs<A>_cg0.15"
for s in $(seq 0 11); do OMP_NUM_THREADS=2 python RNN_modeling/analysis/loo_sharded.py "$D" --shard $s --nshards 12 & done; wait
python RNN_modeling/analysis/loo_sharded.py "$D" --combine     # <-- READ THE GAINS, NOT JUST THE SLOPE

# 3) diagnose vs the real data
python RNN_modeling/analysis/diagnose_fde_confound.py --date "$D"
```
- **Watcher bug:** `pgrep -f "run_encoding_seeds"` matches the watcher's OWN args → false "still running".
  **Wait on PIDs** (`while kill -0 $PID`) or grep the log for "appended"/gate lines.
- Driver logs are stdout-BUFFERED — an empty log is normal; check `%CPU` to confirm liveness, not log size.
- `loo_sharded.py` uses a default `ReadoutConfig()`, which is FINE: `include_velocity` only affects
  `build_stacked` (build-time, already applied by the driver); the shards only `_load_filtered` the saved data.

---

## Prioritized next steps

1. **Port the additive recurrent injection + `orthogonalize_ci_shared_against_motor()` + `ci_shared_cd_leak`**
   into `model_encoding.py` (split the `ci_shared_noise` name!). Verify the port actually engages (per the
   silent-no-op lesson: confirm the output CHANGES, and that behaviour/acc survives the orthogonalization).
2. **Sweep the additive amplitude from scratch** at N=256 × nuisance_gain=1.0. Watch **CI gain vs CD gain**
   and **gains > 0**. Target: CI ≈ 0.087 > CD ≈ 0.063, slope < 0, responsive ≈ 0.406.
3. **Paired homogeneous control** at the winning amplitude (loads the shared mode on ALL units → must FLATTEN
   the slope). NOTE: the homogeneous control DEGENERATED (negative gains) in the nuisance runs — check its
   gains are real before drawing any conclusion from it.
4. **Then** re-try graded gating (`cd_gate_off` 0.45 / `cd_gate_spread` 0.5) on top, for the CD fraction.
5. **Then** multi-seed N=256 (≥8 seeds, sharded, mean±SEM) — **ASK AKHIL FIRST**, and only after a single seed
   passes gate-1.
6. Deferred (all blocked behind gate-1): encoding classifier + Fig i/j + gate-3, then **Part B** (the in-silico
   opto deliverable, `perturb/photostim.py`).

**Strategic question worth raising with Akhil if the additive injection also fails:** the global slope is
~40% fit-quality artifact **even in the real data** (−0.404 confound), yet the model ALREADY reproduces the
STRUCTURAL claim (backbone couples more: corr(gain, struct_CD) = −0.069) and now the MAGNITUDES. If Part B's
opto predictions rest on structure rather than on the slope's exact value, M5.1 may deserve re-scoping rather
than another lever. That is Akhil's call, not a unilateral one.

Docs: `report/results_phase5_M5.1_twoaxis_N256.html` (this round, with figures) ·
`report/results_phase5_M5.1_twopop.html` (prior) · data: `report/encoding_seed_metrics.csv`, `report/seed_loo.csv`.
