# Roadmap (scientific staging)

> **Superseded for execution by [`../PLAN.md`](../PLAN.md)**, which turns these
> stages into 14 work packages with acceptance criteria, compute estimates and
> gates. This file remains the shorter statement of the scientific argument and
> the order it has to be made in. Where the two differ, PLAN.md is authoritative
> — notably: both monkeys are now **pooled** (Stage 6's held-out replication is
> gone; see STANDING_RULES S1), and the mouse-side re-analysis in
> "Cross-cutting" is **out of scope** for this repo.

Ordered, with an explicit decision gate at each step. The point of the gates is
that several later steps are only worth doing if an earlier one comes out a
particular way.

---

## Stage 0 — Re-validate the data (blocking, ~half a day)

All 26 files are a **new export** (`044e...`) and every v1 number was computed on
the old one (`171af...`).

1. Port `matio.py` + `convert.py`; run the v1 test suite against the new files.
   The v1 record gives the passing count as 37, then 75, then 84 at different
   dates, so **do not gate on an absolute number** — gate on **0 skipped**. A
   skipped data-dependent test means the data glob is pointing at the wrong
   place, which is the exact failure that let the loader bug reach the v1
   pipeline (23 tests silently skipped, suite green, nothing exercised).
2. Reproduce v1's verified facts on `0136a`: 374 / 430 units, 400 correct saccade
   trials (50 per direction), 1330 correct pursuit trials, event medians
   `TARG_ON` 533 / `saccadeOnset` 1562 / `PURSUIT_TARG_ON` 1028 /
   `pursuitOnset` 1142 ms, rates 7.7 / 3.6 Hz.
3. Verify `mdir1`/`purs1`/`rfmp1` decode in **all 10 Monkey Y** sessions, which
   have never been read. Check column universality.

**Gate:** if (2) fails, every inherited threshold is stale and must be re-derived
before anything downstream is trusted. Say so explicitly rather than continuing.

---

## Stage 1 — DGI before any GLM (~1-2 days)

The model-free DGI needs only epoch spike counts, so this runs before the
encoding model and answers the framing question early and cheaply.

1. Extract per-trial epoch counts (Noneman's visual / saccade / pursuit windows).
2. Compute `dgi_with_noise_ceiling` per unit, per probe, both monkeys.
3. Plot: the DGI distribution; split-half reliability per task; DGI vs firing
   rate; DGI vs tuning-depth ratio; PD-shift histogram.
4. Compare against v1's `|CPI|` on the 11 overlapping sessions.

**Gate — the framing check.** If DGI and `|CPI|` agree (rank corr high, similar
CI/CD split), v1's asymmetry was cosmetic and the existing results stand. If they
dissociate — which `r(log rate, |CPI|) = -0.394` predicts — DGI becomes the
primary axis and everything downstream is recomputed on it.

**Second gate — is there a mixture at all?** If DGI piles up at +1, FEF's
directional code is abstract across oculomotor mode and the CI/CD partition has
nothing to partition. That is a real (and publishable) result, but it changes the
project: the coupling question becomes moot and the story becomes the contrast
with PPC.

---

## Stage 2 — Population cross-task decoding (~2-3 days)

The mouse's headline test, never run on FEF (mouse: within 0.93/0.91, across
0.73, chance 0.50).

1. Decode direction from the simultaneous population, within task vs across task,
   direction-balanced, per probe, per hemisphere.
2. Then the decisive version: decode from **CI-only vs CD-only** subpopulations,
   unit-count matched, and correlate each session's across-task accuracy with its
   CI fraction (mouse: `r = 0.693, P < 0.001`; CD fraction n.s.).

Use **ramp direction** for pursuit, never step direction.

**Gate:** step 2 is what makes the single-neuron partition functionally
meaningful. If cross-task decoding does not scale with the CI fraction, the
partition is descriptive and the coupling result loses its motivation.

---

## Stage 3 — The encoding model (~1 week + compute)

1. Port `predictors.py` with the `direction_shared` / `direction_diff`
   reparameterization.
2. Re-run the design QC: full rank, condition number < 100, max `|r|` with
   `ctx_main` < 0.35.
3. Ablate the three candidate additions (`magnitude`, `pupil`,
   `catchup_amplitude`) on >= 8 probes across both monkeys —
   **with `equalize_contexts=True`, on full data.** This trap was hit twice in
   v1 and produced a `dFDE_pur` of +0.0183 instead of the true +0.0029.
4. Fit **all 26 sessions / 52 probes** at the bin size WP5 selects; then compute
   `CPI`, `CPI_dir`, and the model-based DGI. Both monkeys are pooled.
5. Check model-based DGI against model-free DGI. **Material disagreement means
   the design is absorbing direction into another group** — a design bug, not a
   nuisance.

---

## Stage 4 — Coupling (~1 week + compute)

1. Fix `exclude_col` -> proper leave-one-out; re-run the base coupling model.
2. **Re-run the Figure-4d slope on `1 - DGI_corrected`** instead of `|CPI|`.
   This is the highest-value new analysis: DGI is scale-free, so the mechanism
   that manufactured the v1 slope no longer operates and the test becomes
   interpretable for the first time. Report raw r, rate-partial r,
   within-rate-decile r, and the session-level slope.
3. Re-run the within-target LOO subpopulation test on DGI classes. v1 result to
   beat: CI targets +0.0082 (17/19 probes, p = 1.9e-05), CD targets +0.0045
   (14/19, p = 0.029).
4. Coupling gain per task (mouse: identical across contexts, P = 0.185) — not yet
   run for FEF.
5. Encoding-class coupling ordering — needs the lesion profile, and note the
   missing `outcome` class (see `05_PREDICTORS.md` §5).

---

## Stage 5 — The FEF-only extensions (~2 weeks)

In value order:

1. **Cross-hemisphere coupling.** Build the coupling predictor from the
   *contralateral* probe. Prediction: the CI backbone is the inter-hemispherically
   coupled part. Requires the trial-shuffled null and a clock-alignment check.
2. **Laminar organization** of CI/CD identity and coupling gain (`unit_depths()`
   exists and is unused). Answers a stated limitation of the mouse paper.
3. **Cell class from waveform** (`sorting.templates`, unused). The sharp test:
   does the DGI-coupling relationship survive *within* cell class, or is it a
   cell-class effect? This is the most likely reviewer objection.
4. **RF from `rfmp1`** — retinotopic direction predictors, and RF-overlap as a
   coupling control.
5. **Three-way VSP generalization** — a 3x3 matrix instead of the mouse's 2x2,
   mapping directly onto the collaborators' framework.

---

## Stage 6 — SUPERSEDED

This stage previously held out Monkey Y as a pre-registered replication set. That
decision was **reversed on 2026-08-03**: both monkeys are pooled from the start.
Four guards substitute for the hold-out — pre-registered thresholds,
leave-one-session-out jackknife on every headline claim, monkey as a factor with
the interaction tested, and a stated comparison family for every sweep. See
`../prompts/STANDING_RULES.md` S1.

---

## Cross-cutting

**Out of scope, kept here as a manual note only.** Re-testing the *mouse's* own
Figure 4d under rate control would be the single highest-leverage cross-check —
if PPC's `r = −0.27` also shrinks under partial-r | rate and rate-matched CI/CD,
FEF is not failing to replicate, and the claim needs restating in the
within-target form that survives in both. It touches the mouse repo, not this
one, and **no work package schedules it.**

**Ask the Mayo lab for the per-unit QC table.** `protocol.quality_metrics` stores
only the metric *settings*; the actual values are not in the files. Noneman's
pipeline used five criteria and rejected 67% of Kilosort4 clusters
(35190 -> 11411). v1 identified the absence of unit QC as the top fixable cause
of the low-rate units that generated the coupling artifact — a proper gate would
remove them rather than controlling for them after the fact.
