# Claude Code — Phase 5 two-axis handoff (encoding type × context-dependence)

> # ⚠️⚠️ SUPERSEDED (2026-07-14) — READ `CLAUDE_CODE_NEXT_PHASE_CD_COUPLING.md` INSTEAD.
> This doc is history only: its central hypothesis (fragment CD across encoding types) is FALSIFIED.
> **The real finding since:** the model's "CD" was the WRONG OBJECT — the paper defines CD as
> "captured in only one" context (FDE=0 = UNPREDICTABLE, not silent; Fig 2d: real CD are ACTIVE in
> both with REVERSED tuning). The model SILENCED them, synchronising every CD unit into one
> context-locked mode that owned the coupling PCs. `cd_remap` fixes it: **CI gain 0.015→0.036→0.084,
> monotonic, landing on the real 0.087 — CI IS SOLVED.** CD (0.147 vs 0.063) is the only defect left.


> # ⚠️ SUPERSEDED (2026-07-14) — READ `CLAUDE_CODE_NEXT_ROUND_RECURRENT_INJECTION.md` INSTEAD.
> This doc is kept for **architecture + history only**. Its central hypothesis was tested and **FALSIFIED**,
> and three of its instructions are **WRONG** and will silently corrupt your results:
> 1. **"Fragment CD across encoding types → slope negative at N=256" — FALSIFIED.** The fragmentation WORKED
>    and the N=256 LOO slope was still **+0.527**. Purifying CD makes it couple MORE, not less.
> 2. **"try `cd_gate_off` ≈ 0.05–0.10" — WRONG DIRECTION.** The model has 3× too many CD units (0.421 vs the
>    real 0.138); a harder gate makes it worse. Move `cd_gate_off` UP, with `cd_gate_spread`.
> 3. **The classifier group→type map below is WRONG** — there is no `choice` group (it is `choice_spatial`),
>    and `turn_onset` is missing. Also the paper's classifier ALREADY EXISTS (`build_neuron_df`,
>    `mixed_margin=0.9`) — port it, don't invent one.
>
> **The one thing to do next:** `model_encoding.py` is MISSING the **additive recurrent CI-shared injection**
> + `orthogonalize_ci_shared_against_motor()` that `model_twopop.py` has — the only mechanism that has ever
> produced the target sign (−0.39). See the new handoff.

Work in `RNN_modeling/` (branch `rnn-recurrence-model`). Rules: core logic in `.py` classes, thin
drivers, **import the GLM pipeline (never fork it)**, small commits, surface assumptions, **ask before any
multi-hour compute batch**, update the results doc each round (Akhil wants a readable
question→method→result doc with figures). Today = 2026-07-14.

> **START HERE — read `RNN_modeling/context/memory/` first** (`MEMORY.md` index, then `rnn-phase5-twopop.md`
> = most current, then `rnn-phase4-ppc-model.md`, `rnn-coupling-result.md`, `rnn-modeling-subproject.md`).
> Those are portable copies of the project memory. Claude Code's live memory dir (`~/.claude/projects/.../memory/`)
> is **machine-specific and does NOT sync** — on a new machine it will be empty, so read the in-repo copies.
> See `RNN_modeling/context/README.md` (incl. how to re-seed the live memory dir).

### Running on a fresh machine (e.g. the M2 Ultra / 128 GB)
- **You do NOT need `RNN_modeling/results/`** (~18 GB of checkpoints + GLM pkls, git-ignored). Every driver is
  checkpoint-cached by a **config hash** and simply **retrains/refits on a cache miss**. Training is cheap
  (N=256 ≈ 4 min). If iCloud hasn't synced `results/`, just run — it rebuilds what it needs.
- **Use the extra cores.** The drivers set `torch.set_num_threads(6)` (tuned for an 8-core box) — raise it on
  the M2 Ultra. The LOO is the bottleneck; use `analysis/loo_sharded.py` with more shards (it splits per-target
  LOO fits across processes and each shard caches its own pkls, then `--combine`). The ≥8-seed N=256 batch that
  was ~10–14 h should be far faster here — but **still ask Akhil before launching it**.
- Everything else (code, `prompts/`, `context/`, `report/`) lives in the repo/iCloud and travels with it.

---

## TL;DR — where we are and what to do

We are building a biological two-population PPC model whose GLM **population-coupling** readout reproduces
the paper (Bandi et al., "Dissociable parietal subnetworks"), then perturbing it (the headline Part-B
in-silico opto experiment). The prior "sensory-only-CD" model (`model_twopop.py`) **passed at N=96 but FAILED
at N=256** (global LOO slope flipped to **+0.75**, opposite the data's −0.27). Root cause, now proven: that
model made CD ≡ one context-gated **sensory** population — a single co-active block whose self-coupling
(CD←CD) **scales with the CD population size**, so at N=256 it dominates the coupling PCs and CD couples most.

**The fix (this redesign), from Akhil + paper Fig h–j:** context-dependence (CPI) is ~**orthogonal** to
encoding type. Real CD neurons are spread across ALL encoding groups (sensory are ~all CD; Kinematics /
Choice / Outcome / Mixed are mostly CI with a CD minority). So the new model, `rnn/model_encoding.py`, builds
**two independent axes**: encoding type × context-dependence. CD units now span all encoding types → they
track **different** signals → they do **not** co-vary as one block → CD←CD should stay bounded and the global
slope should stay **negative even at N=256**. That is the hypothesis to test.

**Immediate next step:** the definitive **N=256 LOO** run of the new model (does CD←CD stay bounded / slope
stay negative at scale?). Then: encoding-group classifier + Fig i/j + gate-3, homogeneous control, multi-seed
batch (ask first), then Part B.

---

## The gate (M5.1) and the targets (real data)

Reproduce, on the leave-one-out (LOO) coupling readout — **the naive slope is misleading here, always LOO**:
1. **Global slope** `corr(coupling_gain, |CPI|) < 0`, target ≈ **−0.27** (n=25,114).
2. **Block dissociation**: CI←CI > CI←CD and CD←CD > CD←CI. Data: CI←CI 0.087 vs CI←CD 0.013; CD←CD 0.063 vs
   CD←CI 0.019. Also corr(|CPI|, CI-coupling)=−0.093, corr(|CPI|, CD-coupling)=+0.239.
3. **Encoding-class ordering** (gate-3, previously deferred): outcome 0.094 / choice 0.078 / kinematics 0.075 /
   mixed 0.078 ≫ visual 0.030 / audio 0.022 — decision/movement couple, sensory couple least.
4. Healthy populations: ~41.5% responsive, CD two-sided, sane accuracy (~0.75–0.88) and dimensionality.
5. **Multi-seed at N=256** (≥8 seeds, mean±SEM). Single seeds are noise; the failure only surfaced at N=256.
Coupling MAGNITUDES are inflated ~3× vs data — **the anchor is the SIGN/slope**, not the magnitude.

Also reproduce paper **Fig i** (encoding-group composition: Kinematics 27.8%, Choice 32.6%, Outcome 21.1%,
Visual 6.5%, Audio 3.7%, Mixed 8.3%) and **Fig j** (per-encoding-group CPI distributions).

---

## History (why we are here) — condensed; full detail in `../context/memory/`

- **Phase 4 (emergence): FAILED every route** (h_i prior, behavioral-variance dominance, high-D evidence,
  behavioral noise) — all gave the WRONG sign (CD couples MORE). The coupling readout is FAITHFUL; the model
  was missing structure.
- **Phase 5 two-pop (`model_twopop.py`): built the CI-backbone / CD-periphery architecture directly.**
  Structural alignment correct (backbone = invariant + more-coupled). But the ΔFDE readout inverted (CD>CI)
  by default. Adding a shared low-rank **CI state gain** (Stringer/Musall) at amplitude `ci_shared_noise=0.7`
  (the "cs 0.7" sweet spot, found via a PC-loading diagnostic) passed at N=96 (LOO slope **−0.077**, block
  dissociation 5.4×/6.6×) — **but N=256 FAILED (+0.75)** because the sensory-only CD block scales with N.
- **This redesign:** make CD heterogeneous across encoding groups so the block fragments.

---

## The new architecture — `rnn/model_encoding.py` (`EncodingTwoAxisNetwork`)

Two orthogonal axes, both built in (assigned, not learned — this phase's mandate):

- **Axis 1 — encoding type** (kinematics / choice / outcome / sensory / mixed): assigned per unit and realized
  by **per-type input routing** (`type_channels`): a kinematics unit is driven by place-fields + speed
  efference, a choice unit by the steer command + evidence, an outcome unit by the outcome input, a sensory
  unit by evidence + stim features, mixed by a blend. The base GLM then classifies each unit by which
  predictor group explains it (paper's lesion encoding profile).
- **Axis 2 — context-dependence** (CI vs CD): a fraction of units WITHIN EACH type are CD (`type_specs` third
  field). CD is realized by an **export-time context-gate** (`cd_gate_off`) that attenuates a CD unit's drive
  in its NON-preferred context, so its encoding — of whatever variable — becomes context-dependent (high
  |CPI|). CI units get the same drive UNGATED. The gate is applied only at export (`enable_cd_gate`/
  `set_context`, driven from `export_behav`), so training is unperturbed and CD never collapses.
- **Coupling structure** (keyed on the CI/CD context axis, same machinery as `model_twopop`): CI units
  (context-invariant, across ALL types) form the dense, strongly-recurrent **backbone**; CD units (across
  types) are the weakly-coupled periphery (`struct` block mask, CI-block near-critical via `g_ci`). A shared
  low-rank **CI state gain** (`ci_shared_modulation`, `n_ci_shared`/`ci_shared_noise`, export-time) gives the
  backbone its coupling. Because CD spans encoding types, the CD block is **fragmented** — no single CD mode
  dominates the population PCs — so CD←CD should stay bounded.

Default composition (`_DEFAULT_TYPES`): kinematics 30% (15% CD), choice 26% (20% CD), outcome 20% (20% CD),
sensory 16% (85% CD), mixed 8% (35% CD) → ~30% CD overall, spread across all types.

**Structural sanity check (done, passed):** CD spread = {kinematics:12, choice:13, outcome:10, sensory:35,
mixed:7} at N=256 (NOT all-sensory ✓); block connectivity CI←CI dense/strong, CD←CD moderate, cross weak,
radius=1.2, hollow diagonal ✓; context-gate attenuates only CD units' drive in the non-preferred context
(×0.15) and leaves CI untouched ✓; forward/step run; config round-trips.

**N=96 end-to-end smoke (done, PASSED — pipeline validated):** trains fine (steady acc 0.85 — per-type routing
did not hurt learning), healthy battery (280 trials), responsive 55/96. Built-in CD aligns with functional
|CPI| (corr **+0.65** — the context-gate produces context-dependent encoding as intended). The (few) functional
CD units are spread across encoding types (1 kinematics + 1 choice, **NOT sensory** ✓). Only 2 functional CD
(|CPI|≥0.8) at N=96 — small-N, and it suggests the gate may need strengthening (**try `cd_gate_off` ≈ 0.05–0.10**
to push more built-in-CD units past |CPI|≥0.8) and/or more units. Naive slope −0.18 (naive is unreliable — the
N=256 LOO is the real test). No pipeline bugs. **The definitive test is N=256 LOO (next step 1).**

---

## Key files

REUSE (do not fork the GLM pipeline):
- `readout/glm_readout.py` — the FAITHFUL GLM coupling readout. `global_coupling_loo` (gate-1),
  `block_coupling_loo` (gate-2, LOO variant). `ReadoutConfig(include_velocity=True)`. Base = `GLM_uni`.
  **Lesion machinery already exists**: `core.session_pipeline.run_lesion_models` returns per-group
  `delta_frac_dev` (= paper Fig-h encoding profile) for ALL groups; the readout already calls it via
  `fit(run_lesion=True)` but currently only harvests the `network_pc` (coupling) groups.
- `analysis/loo_sharded.py` — 4× faster global LOO (shard + combine); use it for N=256 batch speed.
- `rnn/task_behav.py`, `rnn/train_behav.py` — closed-loop motor T-maze + TBPTT trainer (reused). Channel
  layout is in `task_behav.py` (IDX_* constants, efference, place fields, stim features).
- `readout/export_behav.py` — rolls the net, injects real movement, recurrent noise ON. **Has the CD-gate
  hook** (`enable_cd_gate`/`set_context`, guarded by hasattr) and the shared-gain hook (`ci_shared_modulation`).

NEW (this redesign):
- `rnn/model_encoding.py` — `EncodingTwoAxisNetwork` + `EncodingModelConfig`. THE new architecture.
- `analysis/run_encoding_seeds.py` — driver: maps task channels → encoding types, trains, exports (gate on),
  runs the LOO gate, reports the functional-CD encoding spread. Config-hash checkpoint cache (export-only
  knobs `ci_shared_noise`/`cd_gate_off` excluded → one training serves all their values). CSV:
  `report/encoding_seed_metrics.csv`.

REFERENCE / control:
- `rnn/model_twopop.py` — the prior sensory-only-CD model (failed at N=256). Keep as the "monolithic-CD"
  control to show the redesign fixes the scaling.

Group→encoding-type map (for the classifier): choice→Choice, outcome→Outcome, velocity(+position_only)→
Kinematics, audio_stim(+audio_context)→Audio, visual_stim(+visual_context)→Visual; Mixed = no dominant group.

---

## What's DONE vs NEXT

DONE: model_encoding.py built + structurally sanity-checked; run_encoding_seeds.py driver; export CD-gate hook;
N=96 end-to-end smoke PASSED (trains 0.85, CD spread across types, built-in-CD↔|CPI| corr +0.65, no bugs).
Paper-style figure script `analysis/make_paper_style_figs.py` (CPI/CI-CD + coupling-slope panels).

NEXT (prioritized):
1. **The definitive N=256 LOO test** of the new model: `python RNN_modeling/analysis/run_encoding_seeds.py
   --seed 1 --n_units 256 --iters 1000 --ci_shared_noise 0.7 --loo`. Check: CD healthy + two-sided + spread
   across encoding types; **global LOO slope < 0** (the thing that failed before); CD←CD bounded (block LOO).
   May need to sweep `ci_shared_noise` (≈0.5–0.9) and `cd_gate_off` (≈0.1–0.2) — both export-only, so one
   training serves the sweep. LOO is slow at N=256 (~30–60 min); shard with `loo_sharded.py`.
2. **Encoding-group classifier** in the readout: add a helper that runs `run_lesion_models`, takes the argmax
   of the behavioral-group `delta_frac_dev` per responsive unit (with a Mixed rule), and returns the encoding
   type. Reproduce **Fig i** (composition), **Fig j** (per-group CPI), and **gate-3** (per-class coupling
   ordering). Verify the built-in `model.encoding_labels()` roughly matches the GLM-derived types.
3. **Homogeneous control** (`--homogeneous`): flat struct + shared gain on all units → must FLATTEN the slope
   (isolates the backbone's causal role). Run paired at each seed.
4. **Multi-seed N=256 batch** (≥8 seeds, structured + homogeneous, sharded LOO, mean±SEM). **Multi-hour —
   ASK Akhil before launching.** This is the real gate.
5. **Part B (M5.2) — the headline:** in-silico single-cell photostim (`perturb/photostim.py`): inject a brief
   drive to unit i during task trials, measure `influence[i→j]`, build the influence matrix. Predict: CI stim →
   larger total + CI→CI influence than CD stim; CD stim → concentrated on CD; influence declines with |CPI|;
   context-resolved. Deliver the influence-vs-|CPI| curve + the CI/CD 2×2 influence matrix in the exact form
   the real 2P-opto experiment produces, + effect sizes to power the experiment. The correlational→causal
   bridge (GLM coupling vs causal influence) is a key analysis.

---

## Gotchas (hard-won — do not relearn these)

- **LOO always.** Naive coupling is misleading here: naive was +0.003/+0.75 while LOO was −0.077 at N=96 cs 0.7.
- **Multi-seed, and test at N=256.** The whole failure only appeared at N=256; N=96 hid it (small CD block).
- **CD-block self-coupling SCALES with CD size** — the entire reason for this redesign. Watch CD←CD (block LOO).
- **`ci_shared_noise` amplitude is critical** — too high over-modulates and collapses gains. Use the PC-loading
  diagnostic (SVD the smoothed activity Y; check whether the top-5 PCs load on CI vs CD units) to find the
  sweet spot; cs≈0.7 for the old model.
- **recurrent noise ON in the export** (the shared-fluctuation source). **Balanced battery** (context×choice×
  outcome). `include_velocity=True`.
- **Watcher pgrep bug:** `pgrep -f "run_..._seeds"` matches the watcher/check command's OWN args → false "still
  running". Detect completion by grepping the log for "appended" / the gate lines, not pgrep.
- `results/` is ~GBs, git-ignored. `BASE_DATA_PATH` monkeypatched to `RNN_modeling/results`, `mouse_ID='RNN'`.
- Model checkpoints/readouts are keyed by a config hash; export-only knobs are excluded so one training serves
  a `ci_shared_noise`/`cd_gate_off` sweep. Old checkpoints predating a new buffer load with `strict=False`.

---

## Results doc

Update the readable question→method→result HTML in `report/` each round (Akhil validates by reading these).
Latest: `report/results_phase5_M5.1_twopop.html` (the two-pop rounds + the N=256 failure). Add a two-axis
section when the N=256 result is in. Paper-style panels via `analysis/make_paper_style_figs.py`.
