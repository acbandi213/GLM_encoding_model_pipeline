# Claude Code — NEXT PHASE: the RNN as an INFERENCE ENGINE

> ## ★ THE PROJECT WAS RE-SCOPED BY AKHIL (2026-07-15). READ THIS BEFORE ANYTHING ELSE. ★
>
> **The RNN is no longer a model to be validated against the −0.27 slope. It is an INSTRUMENT for
> answering questions the encoding model cannot.** M5.1 (the slope) is now a **fidelity check**, not the
> goal. Two decisions, binding:
>
> **1. PRIMARY GOAL — use the RNN to answer what the data alone cannot:**
> - **(a) What does GLM coupling actually MEASURE — connectivity, shared input, or common modulation?**
>   This is *the paper's own stated limitation* (Discussion: *"Functional coupling is statistical, not
>   anatomical, and could reflect direct connectivity, shared input, or common modulation by behavioral
>   state. Distinguishing these will require connectivity mapping or dense electrophysiology."*). **The
>   RNN is the only place `W_rec` ground truth is known** — so it can answer this directly, and the
>   answer is robust to the slope. First evidence already in hand: `corr(gain, structural_CD) = −0.069`
>   — the TRUE connectivity barely showed through, while a shared-input artifact (the silencing mode)
>   dominated the measurement.
> - **(b) What does the coupling asymmetry IMPLY about mechanism in the data?** ALREADY DELIVERED ONCE
>   (see "the first inference-engine result" below) — and it came out of a model FAILURE.
>
> **2. PART B IS REFRAMED — drop the qualitative claim.** "Stimulate CI → more influence" is **TRUE BY
> CONSTRUCTION**: CI = backbone is *assigned*, not learned, so that prediction merely restates the
> assignment. **Deliver only what is NOT circular:**
> - **does GLM coupling gain PREDICT causal influence?** (the correlational→causal bridge the paper flags
>   as unresolved — this is the question the real opto experiment actually asks);
> - the quantitative **influence-vs-|CPI| curve**;
> - **effect sizes / N** to power the real 2P-opto experiment.
>
> **Consequence for how you work:** stop tuning for the slope. **Calibrate the model to MEASURED
> properties of the real data** (see the activity-ratio target below), then ask what coupling measures.

---

# (previous framing) bring CD's coupling down — CI is already solved

Work in `RNN_modeling/` (branch `rnn-recurrence-model`). Rules: core logic in `.py` classes, thin drivers,
**import the GLM pipeline (never fork it)**, small commits, surface assumptions, **ask before any multi-hour
compute batch**, update the results doc each round (Akhil validates by reading them). Session that produced
this: 2026-07-14.

> **START HERE — read `RNN_modeling/context/memory/` first** (`MEMORY.md`, then
> **`rnn-fde-residual-confound.md` = MOST CURRENT AND LONG — read it fully**, then `rnn-phase5-twopop.md`,
> `rnn-encoding-classifier-spec.md`). The live memory dir does NOT sync across machines; run
> `./RNN_modeling/context/sync_memory.sh pull` on a new machine.
>
> **SUPERSEDES** `CLAUDE_CODE_PHASE5_TWOAXIS_HANDOFF.md` (its hypothesis is falsified) and
> `CLAUDE_CODE_NEXT_ROUND_RECURRENT_INJECTION.md` (its "one thing to do" was done, and failed).
>
> Round report with all figures/tables: `report/results_2026-07-14_remap_breakthrough.html`.

---

## TL;DR — the problem is now HALF solved and isolated to ONE side

| config | CI gain | CD gain | verdict |
|---|---|---|---|
| base nuisance (silencing, OLD composition) | 0.049 ✗ | **0.061 ✓** | CD right, CI wrong |
| **remap 1.0 (paper composition)** — `7b73bb9f`, `_rm1.0` | **0.084 ✓** | 0.147 ✗ | **CI right, CD wrong** |
| **REAL** | **0.087** | **0.063** | — |

**CI IS SOLVED.** `cd_remap` produced a clean **dose-response** in CI gain — **0.015 → 0.036 → 0.084**
(real 0.087) — the first mechanism in the project ever to move CI (nine levers had it stuck at 0.019–0.072).
**Your one job: get CD gain 0.147 → ~0.063 without losing CI.** Everything else already matches
(responsive 0.383 vs 0.406, acc 0.891, CD spread across types, both dissociation directions).

**DO NOT revert the remap or the composition to recover CD.** They are complementary; base-nuisance's good CD
came from a *silencing* gate plus a *wrong* composition — two errors partially cancelling (see memory).

---

## Why CI got solved (so you don't undo it)

The paper defines CD as *"captured in only one"* context — **FDE = 0 means UNPREDICTABLE, not silent** — and
Fig 2d shows real CD neurons **active in both contexts with reversed tuning** (remapping). The model
**silenced** CD units (`cd_gate_off=0.15`), which synchronised every CD unit of a ctx_pref into one huge
context-locked mode that owned the top-5 coupling PCs. Both give |CPI|≈1 and CD FDE≈0.20 — **the model matched
every summary statistic while implementing the wrong object.** `cd_remap=1.0` replaces the off-context drive
with each unit's OWN private projection: active, unmodellable, no shared mode.

---

## ★ THE FIRST INFERENCE-ENGINE RESULT (2026-07-15) — and the calibration target it gives you

**REAL CD NEURONS REMAP; THEY DO NOT SILENCE.** `analysis/test_cd_silent_or_remap_real.py`
(39 sessions, CD n=3,507, CI control n=6,589; reads `glm_data_stacked.pkl` Y + `metadata['context']` +
the fitted CPI — no refits, nothing written to the real data dir):

| quantity | value |
|---|---|
| **CD activity ratio (non-preferred / preferred)** | **median 0.613** (mean 0.640) |
| CI control (expect ~1) | **0.985** ✓ the method is sound |
| CD still clearly active (ratio > 0.5) | **67.6%** |
| CD near-silent (ratio < 0.2) | **3.3%** |

**Real CD neurons keep ~61% of their activity in the non-preferred context. The model's
`cd_gate_off=0.15` is wrong for 97% of them.**

**Why this is a RESULT, not a diagnostic:** the encoding model alone CANNOT make this claim — FDE = 0 is
agnostic between "silent" and "unexplained". It took the RNN to force the question: we built CD as
SILENCED; that inverted the coupling asymmetry (CD>CI) in ~20 straight configs; the real data has the
asymmetry the OTHER way; therefore real CD must stay active — and the direct test confirms 0.61.
**The coupling asymmetry is EVIDENCE FOR REMAPPING.** This is exactly the inference-engine goal, and it
emerged from a model FAILURE. Write it up.

### The data-derived calibration target (use this INSTEAD of slope-tuning)
The model's CD units must show an **activity ratio ≈ 0.61**, matching the measurement.
- `cd_remap=1.0` → the off-context drive is scale-matched → ratio ≈ **1.0** (too high).
- pure silencing (`cd_gate_off=0.15`, `cd_remap=0`) → ratio ≈ **0.15** (too low).
- **A BLEND hits it:** `sqrt(r² + ((1−r)·g)²) = 0.61` with g=0.15 → **`cd_remap ≈ 0.6`**.
- Add `cd_gate_spread ≈ 0.3–0.5` to reproduce the observed spread (67.6% >0.5, 3.3% <0.2).
- **Add a driver diagnostic that MEASURES the model's CD activity ratio** and match it to 0.61 — that is
  now the calibration criterion, not the slope.

### ★ THE CLOSED LOOP TO RUN FIRST
Set the model's CD activity ratio to the measured **0.61** → **does CD coupling fall to the real 0.063?**
- **If yes:** the model *quantitatively explains the coupling asymmetry from the measured activity
  ratio*. That IS the inference-engine result — and it fixes M5.1 as a side effect.
- **If no:** the activity ratio is not the controlling variable, and that is itself informative — report
  it rather than tuning onward.

---

## THE JOB (secondary, and now downstream of the above): CD gain 0.147 → 0.063

**Candidate 1 (LEADING, untested) — the gate uses GROUND-TRUTH context; it should use the network's BELIEF.**
`export_behav.py:55` calls `model.set_context(meta['context'])` — **the true context label**. So every CD unit
switches on a *perfect, instantaneous, shared binary* signal at every block boundary. But this is a **LATENT
context task**: context is uncued and the mouse/network must INFER it from reward history (the network already
computes this — the whole point of regime ii; belief is decodable). Real CD neurons' context-dependence must
follow that **noisy, lagging, graded** belief.
- **Why it could be the shared mode:** a perfect binary broadcast shared by all CD units is maximally
  synchronising. A per-unit noisy/lagged read of a *graded* belief desynchronises the switch.
- **How:** drive the gate from the network's own context belief (or a per-unit noisy version of it) instead of
  `meta['context']`. Export-time; the belief signal already exists in the task/net.
- **⚠️ Counter-evidence, state it honestly:** real context switches ARE synchronous (after 50 correct trials)
  and real CD still couples only 0.063 — so synchrony alone cannot be the whole story. This is a hypothesis.

**Candidate 2 — the CD population is still ~2× over-represented.** CD is 0.255–0.30 of responsive vs the real
**0.138**. Structural CD is now 0.141 of the population (correct), but **functional CD exceeds it** because
badly-fit CI units get spurious |CPI|≥0.8 (31 of 45 functional-CD units were structurally CI in the baseline).
Those spurious CD units are the *badly-fit* ones, which carry high coupling gain → they inflate the CD mean.
**Cheap check first (no retrain): recompute CD gain using STRUCTURAL CD only** (`model.cd_mask_structural()`)
instead of functional |CPI|≥0.8. If structural-CD gain ≈ 0.063, the excess is a labelling artifact, not a
mechanism — and the fix is to make CI units better-conditioned, not to touch CD.

**Candidate 3 — NOT the wiring.** `amp_cd_cd=0.5` is already *weaker* than `amp_ci_ci=1.0`, and the real data
has CD←CD (0.063) < CI←CI (0.087). Yet measured CD←CD = 0.224. **So the excess is not from connectivity** —
lowering `amp_cd_cd` treats a symptom. Deprioritise.

---

## The gate, and the ONLY honest way to read it

1. **Global LOO slope < 0**, target **−0.27** (real, n=25,114). **LOO always** — naive is misleading.
2. **⚠️ A SLOPE IS MEANINGLESS UNLESS THE GAINS ARE SUBSTANTIAL AND POSITIVE** (real: CI 0.087 / CD 0.063).
   This trapped us twice: `cs=1.0` gave slope **−0.078** (right sign!) with gains **−0.006/−0.022** — the
   coupling had COLLAPSED. **Always read `ci_mean_gain`/`cd_mean_gain` first.**
3. **⚠️ SINGLE-SEED DIFFERENCES BELOW ~0.26 ARE NOISE.** The slope IS a correlation over ~100 units →
   `SE ≈ (1−r²)/√(n−1)` ≈ 0.07–0.13; commit `777ffc7` measured across-seed SD = 0.086 matching the
   1/√responsive prediction. Several "findings" from 2026-07-14 were later shown n.s. (z≈1.6).
   **Prefer `A_CI/A_CD`** (absolute shared deviance ratio; real **2.07**, model ≤0.90) or class-mean gains —
   far more stable than the slope.
4. Healthy population: responsive ≈0.406, CD fraction ≈0.138, two-sided CD, acc 0.75–0.88.
5. **≥8 seeds at N=256 — ASK AKHIL FIRST, and only once a single seed shows CI > CD.** Seeds buy PRECISION,
   not the effect (`777ffc7`: *"scaling buys precision, not the biological −0.27 effect"*). 8 seeds → SEM 0.03.

**Akhil's sequence (binding):** impose it architecturally → confirm on 1 seed → **8–10 seeds** → **Part B**
(the in-silico opto deliverable, `perturb/photostim.py`).

---

## Verified facts — do not re-litigate these

- **The paper is CLEAN. The −0.27 is biology.** `test_snr_confound_real.py` partials out imaging-pipeline ROI
  features (suite2p meanF/npix/skew/iscell-prob — independent of the GLM): −0.226 → **−0.220, only 3%
  removed**, negative in 98% of 40 sessions. `corr(meanF,|CPI|) = −0.004` → the confound chain doesn't exist.
  The "decile-10 collapse" red flag is **refuted** (brightest-3-deciles gap +0.049, nCI 1,962). An earlier
  rate-matching estimate (34% artifact) used rate from the SAME Y as the fits → it removes real signal; the
  imaging-independent test is the valid one. **Do not re-specify the target.**
- **The readout is FAITHFUL.** The fit-quality confound (corr(fitquality,|CPI|) = −0.404) exists in the REAL
  data too and it still yields −0.27.
- **Real-data reference** (`/Volumes/Akhil Data/Akhil/ProcessedData`, 40 fitted sessions, pooled n=25,406 ≈ the
  paper's 25,114; read `<mouse>/<date>/GLM_uni_results/GLM_uni_full.pkl` + `GLM_uni_coupling_results/` — no
  refits): responsive .406 · CI frac .264 · CD frac .138 · CI FDE .265 / gain .087 · CD FDE .196 / gain .063 ·
  corr(FDE,gain) **+0.095** · ~1,500 neurons/FOV · block CI←CI .087/CI←CD .013, CD←CD .063/CD←CI .019.
- **Absolute-deviance framing (use this, not "residual pool"):** real CI has a **1.37× BIGGER** residual pool
  than CD; its FDE fraction is higher only because its total deviance is 1.50× bigger. Real CI is simply more
  strongly driven on every axis. **There is no anomaly** — `gain ≈ shared/total` is not violated.

## Hypotheses REFUTED by test — do not re-propose

1. "CD is one co-active *sensory* block → fragment across encoding types" — fragmentation WORKED, slope +0.527.
2. "`nuisance_gain` gives the backbone unmodeled variance" — CI FDE went **UP**. It is a *learned motor task*
   (smooth deterministic sinusoids the net is trained to reproduce), not unmodeled movement. **Keep it on
   anyway** (Akhil's call): it is what made the coupling MAGNITUDES match and it decoupled gain from fit quality.
3. "`gain ≈ f(1−FDE)`" — per-unit R² = **0.033**. Lowering CI FDE does NOT raise CI gain (shown 4×).
4. "the backbone's shared variance is stolen by the behavioural regressors" — an orthogonalised CI drive
   (motor projection cut **3,751,863×**, 99% of CI perturbation retained) did **not** move CI gain.
5. "the readout is blind to the backbone (CD owns the PCs)" — the drive FLIPPED PC dominance to CI (ratio
   1.17 → 0.80); CI gain still flat.
6. "coupling ∝ firing rate (Okun choristers)" — **the paper explicitly refutes this**: *"This addresses the
   alternative that highly coupled neurons are simply more active... coupling is organized along the same
   context axis."* Do not build it.
7. "shrink V_beh via `motor_readout_frac`" — CI FDE went **UP** to 0.538. The net is **recurrent**: excluded
   CI units still drive the motor-projecting ones through `W_rec`. **You cannot decouple a backbone from
   behaviour by pruning the readout when the backbone GENERATES the behaviour.**

## Bugs fixed (and the lesson)

- **`cd_gate` must be `persistent=False`** — it rode in the checkpoint, so `load_state_dict` overwrote the
  drawn gate and **every gate sweep was a SILENT NO-OP** (a run reproduced a prior config *digit-for-digit*).
- **`g_ci` was DEAD CODE** — `is_ci` never existed as a local → any `g_ci>0` raised NameError. Fixed. Note the
  CI-block radius is ALREADY 1.196 at g_ci=0, so small values are a no-op; 2.2 breaks training.
- **Remap scaling** — `W_in_remap` is a FULL random projection while the real drive is ROUTED, so an unscaled
  remap drove CD **~10× harder** off-context than on-context. Fixed by per-unit row-norm matching (ratio 1.01).
  **"Remapped" must mean DIFFERENT, not LOUDER.**
- **`_migrate_cfg`** — the `ci_shared_noise` → `ci_shared_gain`/`ci_shared_drive` split broke every pre-split
  checkpoint (TypeError). Shim maps the old key and drops unknowns.
- **★ RULE: a knob that SILENTLY DOES NOTHING looks exactly like a knob that DOESN'T HELP.** Two of these
  would have produced a clean, wrong "that lever is exhausted". **Before believing a negative sweep, prove the
  knob changed the output** (a no-op reproduces a prior config digit-for-digit; real stochastic runs never do).

## Machine / how to run (M2 Ultra, 24 cores)

**TensorFlow is required** (the GLM core is TF-based): `pip install "tensorflow<2.18"` → 2.17.1, which leaves
numpy at 1.24.3 (plain `pip install tensorflow` pulls numpy 2.x and breaks torch 2.3.0). For the paper PDF:
`pip install pymupdf` (no poppler/brew here, so the Read tool cannot render it).
`results/` (~18 GB) is git-ignored and need not sync — drivers are config-hash cached and retrain on a miss
(N=256 ≈ 4–8 min).

```bash
# export-only knobs (cd_remap / ci_shared_gain / cd_gate_* / ci_shared_drive) reuse the cached training
python RNN_modeling/analysis/run_encoding_seeds.py --seed 1 --n_units 256 --iters 1000 \
    --nuisance_gain 1.0 --ci_shared_gain 0.7 --cd_remap 1.0
D=rd_enc_N256_s1_7b73bb9f_cs0.7_cg0.15_rm1.0
for s in $(seq 0 7); do OMP_NUM_THREADS=2 python RNN_modeling/analysis/loo_sharded.py "$D" --shard $s --nshards 8 & done; wait
python RNN_modeling/analysis/loo_sharded.py "$D" --combine        # READ THE GAINS FIRST
python RNN_modeling/analysis/diagnose_fde_confound.py --date "$D"  # vs the real data
```
- **The in-process `--loo` path re-runs the WHOLE base+coupling fit (~25 min) before the block LOO.** Use
  `loo_sharded.py` instead; it is the real speedup.
- **Watcher bug:** `pgrep -f "run_encoding_seeds"` matches the watcher's OWN args → false "still running".
  **Wait on PIDs** (`while kill -0 $PID`) or grep the log for "appended".
- Driver logs are stdout-BUFFERED — an empty log is normal; check `%CPU` for liveness, not log size.

---

# ★ THE TWO PRIMARY DELIVERABLES (the re-scoped project)

## D1 — "What does GLM population coupling actually measure?"
**This answers the paper's own stated limitation, and only the RNN can.** In the model you know the
ground truth the experiment cannot see: `W_rec` (true connectivity), and every shared-input source
(`ci_shared_P`, the context gate, `nuisance_gain`, recurrent noise).

Design (each factor is independently controllable — that is the whole point):
1. **Vary true connectivity with shared input held fixed** (`amp_ci_ci`, `p_ci_ci`, `W_rec` scale) →
   how much does coupling gain move?
2. **Vary shared input with connectivity held fixed** (`ci_shared_gain`/`ci_shared_drive`, the context
   gate, `nuisance_gain`) → how much does coupling gain move?
3. **Report the decomposition**: what fraction of measured coupling gain is attributable to
   connectivity vs shared input vs common modulation?
**Evidence already in hand:** `corr(gain, structural_CD) = −0.069` — connectivity barely showed through,
while the silencing shared-mode dominated. If that holds up, the headline is: *GLM coupling gain is
dominated by shared input, not connectivity, unless <conditions>* — a methodological result that stands
on its own, is robust to the slope, and directly motivates the opto experiment.
**Caveat to state:** this is a claim about the readout **in this model's regime**; establish which
regime the real data is in (the FDE/rate/dimensionality comparisons in
`diagnose_fde_confound.py` are the bridge).

## D2 — Part B, REFRAMED (drop the qualitative claim)
`perturb/photostim.py`: inject a brief drive to unit *i* during task trials, measure `influence[i→j]`,
build the influence matrix. **Do NOT report "CI stim → more influence" as a prediction — it is true by
construction (CI=backbone is assigned).** Report instead:
1. **The correlational→causal bridge:** does GLM coupling gain (what the experiment CAN measure)
   predict causal influence (what it CANNOT)? Scatter + correlation, per unit. **This is the question
   the real opto experiment actually asks**, and the model is the only place both are knowable.
2. **The quantitative influence-vs-|CPI| curve** — shape and magnitude, not just sign.
3. **Effect sizes + N** to power the real 2P-opto experiment (how many stimulated neurons × trials for
   a given effect). **This is the deliverable of most practical value to the lab.**
4. Context-resolved: is influence conserved across contexts, as coupling is (paper: r=0.604 across the
   conflict regime change)?
**Fidelity prerequisite:** the coupling→influence mapping inherits any error in the coupling measure —
so D2 needs the CD defect closed (or its effect on the mapping quantified and stated).

---

## Deferred (all blocked behind the gate)

- Encoding classifier + Fig i/j + gate-3 — **full verified spec in `rnn-encoding-classifier-spec.md`**. The
  paper's classifier ALREADY EXISTS (`build_neuron_df`, `mixed_margin=0.9`) — port it, don't invent. The old
  handoff's group map is WRONG (no `choice` group — it's `choice_spatial`; `turn_onset` omitted).
- Homogeneous control — re-run a VALID one (it degenerated to negative gains every time; it proves nothing
  until its gains are real). The nuisance confound-vs-mechanism question is **knowingly deferred, not settled**.
- **Part B (the deliverable)** — in-silico single-cell photostim, influence matrix, influence-vs-|CPI| curve,
  CI/CD 2×2, effect sizes to power the real 2P-opto experiment.
