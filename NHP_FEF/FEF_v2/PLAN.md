# Execution plan

Fourteen work packages in dependency order. Each is scoped to one or a few Claude
Code sessions and states its own acceptance criteria, so a session can be started
cold from `prompts/KICKOFF.md` + this file's section for that WP.

**Read `prompts/STANDING_RULES.md` first, every time.**

Environment: local Mac (M2 Ultra class), anaconda py3.11, tensorflow 2.x, CPU
only. Data read-only from `/Volumes/Akhil Data/Akhil/FEF_Data/data`; results to
`.../FEF_Data/model_results_v2`.

---

## AMENDMENTS AFTER WP0 (2026-08-04)

WP0 measured the dataset and three planning assumptions were wrong. These
amendments are authoritative over the text below wherever they conflict.
Evidence: `results/WP0_data_validation.md`.

**A1 — the monkeys are NOT pooled.** The 2026-08-03 pooling decision is
reversed. Monkey Y is a *different protocol*, not a second sample: backward-step
pursuit only, one 15 deg/s ramp speed, one eccentricity, and <=25 correct
saccade trials per direction in 7 of 10 sessions.

- **Monkey S is the primary arm**: 16 sessions, **32 probes**, 23,904 units,
  and it contains all 11 sessions v1 fit.
- **Monkey Y is a separate replication/contrast arm**: 10 sessions, 16 probes,
  fit and reported on its own.
- This **restores a genuine held-out set**, which is exactly what
  STANDING_RULES S1's four guards were written to substitute for. Keep all four
  guards regardless — they are good practice — but S1's framing is now
  conservative rather than load-bearing.
- Useful consequence: the primary arm is **~46 h** for a base pass, close to the
  49 h this plan originally budgeted. The compute overrun in A3 was mostly Y.

**A2 — it is 48 probes, not 52.** Four Monkey Y sessions recorded one
hemisphere (`Ya_250429_s385`, `Ya_250430_s386`, `Ya_250506_s390`,
`Ya_250514_s394`). Restate every probe denominator:

| WP | was | now |
|---|---|---|
| WP2 acceptance | 45 of 52 | **28 of 32** (S), reported separately for Y |
| WP6 acceptance | >=48 of 52 complete | **>=30 of 32** (S) |
| WP7 acceptance | 40 of 52 | **25 of 32** (S) |
| WP8 acceptance | 45 of 52 | **28 of 32** (S) |
| WP11 sessions | 20 of 26 | **>=13 of 16** (S); ceiling is 22 bilateral sessions overall |

`DEV4` and `DEV8` are redefined in `fef/config.py` — the old definition named two
single-probe sessions, so DEV4 was really 3 probes and DEV8 was 6, and WP5's
">=6/8 probes" rule was undefined. They are now Monkey S only and span both
step-direction eras: **DEV4 = `0136a` + `0160a`**, **DEV8 = + `0137a` + `0143a`**,
plus **`DEV_Y` = `Ya_250619_s412`** for validating the Y arm.

**A3 — fit cost is ~1.8x per probe.** Median probe holds **752 units**, not the
~402 of v1's reference session. WP5's DEV pass must **measure and record the real
min/probe** before any long run is launched.

**A4 — new work package WP0.5 (per-unit QC), before WP1.** See its section
below. The files carry no per-unit quality metrics, but three of the authors'
five published criteria are computable from what is released. This was previously
"deferred, ask the Mayo lab"; it is now a work package because it is also the
main lever on A3.

**A5 — predictor degeneracy is wider than WP4 assumed.** `jump` /
`step_direction` are degenerate for Monkey Y (0% forward-step in all 10
sessions), not just `magnitude`. Within Monkey S, `0142a` has ramp speeds
{15, 20} and `0147a` has eccentricities {10, 15, 20}, so `magnitude` levels are
not universal even within the primary arm.

**A6 — `REPEATED_BLOCK_SESSIONS` is four, not two**: `0145a` and
`Ya_250522_s399` (a three-way `purs1/2/3` repeat) join `0146a` and `0147a`. All
decode distinctly. The time-vs-task decorrelation argument has not been
re-measured for the two new ones.

**A7 — dependence is measured on TWO axes, not on DGI alone** (2026-08-04,
Akhil's call). "Context-dependent" names two different things and DGI sees only
one of them:

- **Remapping** — tuned in both tasks, tuning differs or reverses. DGI measures
  this. It is what mouse Fig 2d shows.
- **Exclusivity** — tuned in one task only. **DGI cannot measure this**, because
  a correlation needs variance in both arms.

Measuring dependence only on both-tuned units therefore deletes an entire kind of
dependence and biases the survivors toward invariance. WP2 reports **DGI**
(remapping, within the both-tuned bin, scope stated) **and `tuning_depth_ratio`**
(exclusivity, defined even when one task has no tuning), and any "CD fraction"
names its components. Registered in `THRESHOLDS.json` →
`task_relevance.two_kinds_of_dependence`. **WP1 must keep every post-QC unit in
the epoch table with per-task tuning flags as columns** — no unit is dropped at
extraction, so the bin decision stays reversible.

---

## The compute reality — read this before sequencing anything

v1 measured ~40 min per probe for a 112-feature design at 25 ms bins. Scaling to
40 ms bins (fewer frames) and 251 features (v2 design):

| fit | features | min/probe | 52 probes | nights @10 h |
|---|---|---|---|---|
| base GLM | 251 | ~56 | **~49 h** | ~5 |
| coupling arm (base reused) | 271 | ~61 | **~52 h** | ~5 |
| direction lesion (drops 4 groups, 111 cols) | 111 | ~25 | **~22 h** | ~2 |
| 6 super-group lesions | ~220 | ~295 | **~255 h** | **~26** |

Two consequences that shape the whole plan:

1. **The full encoding-class lesion sweep is infeasible at 52 probes.** WP10
   restricts it to a 16-probe subset, and says so in the results.
2. **The analyses that need no GLM at all come first.** WP2 (model-free DGI) and
   WP3 (population decoding) run on epoch spike counts in hours, not nights, and
   between them answer the two questions that decide whether the rest of the
   project is worth running. Do them in week one.

Two caveats on the table. **251 is an upper bound** — it assumes WP5 adopts all
three candidate groups (`magnitude` 12 + `pupil` 5 + `catchup_amplitude` 6). If
all three are rejected the design is 228 columns and the base pass is ~44 h, not
49 h. And every long run carries a **+4 h DEV4 validation pass** (S7) that the
per-WP estimates below include.

Summed per-WP estimates for the core path WP0-WP9: **~216 h**. At the table's own
10 h/night that is **~22 nights — 4 to 5 weeks** with no failures and no slack.
Plan for 5.

---

## Dependency graph

```
WP0 ─┬─> WP1 ──> WP2 ─┬─> WP3               (no GLM; week 1)
     │               ├─> [GATE A (provisional), GATE B]
     │               ├┄┄> WP7   (WP2 supplies the model-free DGI WP7 checks against)
     │               ├┄┄> WP9   (WP2 supplies THRESHOLDS.json)
     │               └┄┄> WP12  (WP2 supplies DGI)
     └─> WP4 ──> WP5 ──> WP6 ─┬─> WP7 ──> WP9 ──> WP10 ──> WP11
                              └─> WP8 ──> WP9
  WP12 = WP12a (DGI x depth/class, after WP2) + WP12b (coupling x depth/class, after WP8)
  WP13 (figures/writeup) runs after each of WP2, WP3, WP9, WP11, WP12
```
Solid arrows are compute dependencies; dotted arrows carry an artifact (a CSV or
`THRESHOLDS.json`) rather than a fit.

---

# Phase I — Foundations (no fits)

## WP0 — Environment and data re-validation

**Objective.** Establish that the new export decodes and that inherited constants
still hold. Nothing downstream is trustworthy until this passes.

**Prereqs.** None. **Compute.** ~2 h, no fits.

**Steps.**
1. Create the runtime env; confirm `numpy`, `scipy`, `pandas`, `sklearn`, `h5py`,
   `tensorflow` import. Confirm `tf.config.list_physical_devices('GPU')` is empty
   (expected; the fit is CPU-bound) so timings are predicted correctly.
2. Copy `nhp/matio.py`, `nhp/convert.py`, `tests/test_matio.py`,
   `tests/test_converter.py` from `../` into `fef/io/` and `tests/`. Repoint the
   data-discovery glob at `fef.config.SESSIONS_DIR`.
3. Run `pytest tests/ -q`. **Gate on 0 skipped**, not on a pass count (the v1
   record says 37, 75, and 84 at different dates).
4. Decode `kendra_scrappy_0136a` and check against v1's verified facts:
   374 lFEF / 430 rFEF units; probe depths 7.2 / 9.8 mm; `mdir1` 432 trials ->
   400 correct, exactly 50 per direction; `purs1` 1467 -> 1330 correct, 82-84 per
   direction; event medians `TARG_ON` 533, `TARG_OFF` 650, `FIX_OFF` 1360,
   `saccadeOnset` 1562, `PURSUIT_TARG_ON` 1028, `pursuitOnset` 1142 ms; mean
   rates 7.7 Hz saccade / 3.6 Hz pursuit; measured saccade amplitudes 10.45 /
   19.51 deg against commanded 10 / 20.
5. Decode **all 26 sessions**, including the 10 Monkey Y sessions that have never
   been read. For each, record: blocks present, trial counts by task and outcome,
   unit counts per probe, condition levels (`angle`, `distance`, `speed`,
   `jump`), and column-set differences from `0136a`.
6. Confirm the repeated-block handling still resolves on `0146a`
   (`mdir1/mdir2/purs1/purs2`) and `0147a` (`mdir1/mdir2/purs1`) — this is the
   silent mis-decode risk that would read the photodiode trace as `eyePos`.

**Deliverables.** `results/WP0_data_validation.md` with a 26-row session table;
`fef/io/` populated; tests green.

**Acceptance = the gate, one numeric test.** All 26 sessions decode, column
universality is checked across both monkeys, and step 4 shows **no material
mismatch**, defined as:

- any unit count differing by **> 2%**,
- **any** difference in a correct-trial count or a per-direction cell count,
- any event median shifted by **more than one 40 ms bin**,
- any mean rate differing by **> 10%**.

**Gate.** Material mismatch -> **stop and report**. Every inherited threshold in
`fef/config.py` and `docs/` is then stale and must be re-derived before Phase II.
Non-material mismatches are logged with the new value and the plan continues. Do
not proceed by assuming continuity.

**Guardrails.** Do not modify `matio.py`'s table-disambiguation witnesses. Do not
"fix" a decode failure by relaxing `_find_table`'s ambiguity check.

---

## WP0.5 — Per-unit quality control (added 2026-08-04)

**Objective.** Build the per-unit QC gate the released files do not contain, and
pin down the recording-truncation fact that WP1's trial filter depends on.

**Why it was added.** This was "deferred — ask the Mayo lab" until WP0 found
(a) that the dataset holds 37,331 pre-QC units at a median of 752 per probe,
making QC the main lever on the ~1.8x compute overrun (amendment A3), and
(b) that the manuscript states all five of its criteria explicitly, three of
which are computable from what was released.

**Prereqs.** WP0. **Compute.** ~15 min, no fits.

**Steps.**
1. **Register the thresholds first** (S1.1) — done, in `THRESHOLDS.json` under
   `unit_qc`, before any value was computed. They are **adopted verbatim** from
   Noneman Methods lines 167-177, not tuned: nothing in WP0.5 chooses a number.
2. Compute per unit: `firing_rate` (>= 0.1 Hz), `amplitude_cutoff` (<= 0.1,
   Allen/SpikeInterface histogram method), `isi_violations_ratio` (<= 0.10,
   Hill et al., with the 1.0 ms threshold **stored in the files themselves**).
3. `nn_hit_rate` and `l_ratio` **cannot** be computed — both need per-spike PC
   features and the files carry `pc_feature_ind` but not the values. Report the
   gap (S8) and register two **proxies** in their place, reported and never
   gated on: max off-diagonal `similar_templates`, and distance to the nearest
   other unit. These matter disproportionately here, because contamination
   between two nearby units manufactures exactly the correlation WP8-WP11
   measures.
4. Emit `depth_um` and `peak_trough_ms` in the same pass — WP1 step 3 and WP12
   need both, and the read is already paid for. Use the layout guard for
   single-probe sessions (amendment A2).
5. **Recording truncation.** Measure each probe's last spike time and flag every
   trial after it. Report per probe, never per session.

**Deliverables.** `model_results_v2/WP0.5/unit_qc.csv` (per unit);
`results/WP0.5_unit_qc_summary.csv`, `results/WP0.5_recording_truncation.csv`;
`results/WP0.5_unit_qc.md`.

**Acceptance.** (i) Rejection rate is reported against the authors' own 67%
(35,190 -> 11,411 across 47 probe-sessions) and any large divergence explained —
ours should be somewhat *lower*, since we apply 3 of 5 criteria. (ii) The two
uncomputable criteria are named with their blocker, not silently dropped.
(iii) The QC gate's effect on the **firing-rate distribution** is reported, since
rate is the confound that dissolved v1's Figure-4d result and the gate is not
rate-neutral.

**Guardrail.** Do not tune a threshold to hit the paper's 67%. The thresholds
are the paper's; the rejection rate is a result, not a target.

---

## WP1 — Epoch extraction and the trial table

**Objective.** One tidy per-trial, per-unit table per session that every
no-GLM analysis reads. This is the workhorse artifact.

**Prereqs.** WP0. **Compute.** ~3-4 h for 26 sessions, no fits.

**Steps.**
1. For every session x probe x task, extract per-trial:
   - spike counts in each Noneman epoch: **visual** [50, 150] ms after target
     onset (saccade task), **saccade** [-50, +50] ms around saccade onset,
     **pursuit** [-50, +50] ms around pursuit onset; plus a **baseline** window
     per task (`config.EPOCH_BASELINE = (-100, 0)` ms relative to target onset);
   - condition labels: `angle`, `distance`/`speed`, `jump`, `result`, delay,
     trial index, `imec_sec`;
   - **`movement_direction`** — the direction the eye actually went, computed
     from `eyePos`, and for pursuit the **ramp direction**. This is the column
     every cross-task comparison uses. Do **not** use `angle` for pursuit
     without resolving the step: on backward-step trials the target *appears*
     at `angle + 180`.
2. Apply the trial filters: correct trials only, both pursuit step directions
   kept, and the **recording-truncation gate**.

   **The truncation gate replaces v1's `DROP_DEAD_TRIALS` heuristic as primary.**
   WP0.5 found the cause of the "dead recording tail": Noneman Methods lines
   129-131 truncate each recording at a motion artifact, so the sorted spike
   train ends before the behavioural session does and every later trial has
   literally zero spikes on that probe. The exact rule — drop trials whose
   `imec_sec` onset exceeds that probe's last spike — needs no tuned fraction,
   has a published cause, and agrees with v1's heuristic where both apply
   (0136a lFEF: truncation removes 49.0% of correct pursuit trials; v1's gate
   kept 51%). Keep `DROP_DEAD_TRIALS` as a **cross-check** and report where the
   two disagree.

   Two properties to carry forward, both in
   `results/WP0.5_recording_truncation.csv`:
   - **It is per PROBE, not per session.** On `0137a` the lFEF train ends at
     2485 s and loses 70.7% of its correct pursuit trials while rFEF runs to
     6819 s and loses none.
   - **It hits pursuit almost exclusively** — 8.3% of all correct pursuit trials
     against 0.2% of saccade — because the pursuit block runs second. Any
     saccade-vs-pursuit asymmetry must be defended against this, and
     `0137a`/`0144a`/`Ya_250522_s399` differ >1.5x between hemispheres in
     retained pursuit trials, which is a candidate explanation for v1's
     contradictory lFEF/rFEF claims (`docs/01_TASKS_AND_VARIABLES.md` §5).
3. Attach per-unit covariates: depth from `sorting.spike_positions`
   (`matio.unit_depths()` exists and is unused), mean rate per task, waveform
   peak-trough width from `sorting.templates`.
4. Write one parquet/CSV per session x probe to the server.

**Deliverables.** `model_results_v2/epochs/<session>_<hemi>.parquet`;
`results/WP1_epoch_extraction.md` documenting the schema and the filter counts.

**Acceptance — positive control, REVISED 2026-08-04 (Akhil's call).**

> **The old criterion was ">50% of units direction-tuned in the saccade epoch".
> It failed at a 32.8% median probe and was replaced.** Not because it failed —
> because it was **calibrated on data rather than on the null**. 50% is close to
> `0136a` lFEF's 71.6%, and `0136a` is the 4th-best probe of 48; the median probe
> is less than half that, and tuning plateaus at 30-40% even in the
> best-powered probes. The bar was measuring "is this probe as good as the
> reference session", not "is the epoch alignment right", which is what the
> control is *for*.
>
> The replacement is anchored to the **permutation null**, which is 5% by
> construction at alpha = 0.05 and cannot be renegotiated after seeing the data.
> A misaligned epoch anchor drives tuning to exactly that 5%, so a criterion
> stated as a multiple of chance fails loudly when alignment breaks and passes
> when it does not — regardless of how strongly any particular probe is tuned.

Direction tuning, permutation test (1000 shuffles, Noneman eq. 1-2), **saccade
epoch, post-QC units**. Chance = 5%.

1. **Median probe >= 3x chance (>=15%)** in the **primary arm (Monkey S)**.
2. **>= 80% of primary-arm probes >= 2x chance (>=10%).**
3. **A direct alignment check that does not depend on tuning at all:** median
   \|eye direction − commanded `angle`\| **<= 5 deg**, in both tasks and both
   pursuit step directions. This is the criterion's actual purpose, tested
   directly rather than by proxy.
4. **Monkey Y is reported, not gating** — it is the replication arm, and its
   saccade weakness is a trial-count fact (7 of 10 sessions at <=25 correct
   saccade trials per direction), not an alignment fact.

Measured 2026-08-04: **(1) 37.1% = 7.4x — PASS. (2) 32/32 = 100% — PASS.
(3) 2.0 / 1.4 / 2.2 deg — PASS. (4) Y median 14.3% = 2.9x, 11/16 probes >= 2x.**
Pooled across both arms: median 32.8% = 6.6x, 43/48 probes >= 2x.

If the alignment ever does break, (3) fails first and unambiguously.

Second control — **CORRECTED 2026-08-04, the original text was wrong.** It read
"`movement_direction` agrees with `angle` on forward-step pursuit trials and
differs by ~180 deg on backward-step trials". That describes `step_direction`,
not `movement_direction`. In a Rashbass step-ramp the target steps *opposite* the
ramp on backward trials and then ramps **toward `angle`**, so the eye moves
toward `angle` in both cases. Implementing the original text would have flipped
the direction label on every backward-step pursuit trial — 50-75% of them — and
corrupted every cross-task comparison in the project.

Measured on `0136a` lFEF: median |eye direction − `angle`| is **2.0 deg on
forward-step and 1.4 deg on backward-step** trials, while |`step_direction` −
`angle`| is 0 deg and exactly 180 deg. The corrected control is therefore:

- `movement_direction` (measured from `eyePos`) agrees with `angle` on **both**
  step directions, to within a few degrees;
- `step_direction` agrees with `angle` on forward-step and differs by 180 deg on
  backward-step — already pinned by
  `test_step_direction_flips_only_backward_pursuit`.

**Guardrails.** Do not silently drop a session that fails; log it (S8).

---

# Phase II — The framing question (no fits, week 1)

## WP2 — Model-free DGI across all 26 sessions

**Objective.** Answer, cheaply and before any GLM, whether FEF has a CI/CD
mixture on direction tuning — and whether the new axis agrees with v1's CPI.

**Prereqs.** WP1. **Compute.** ~1-2 h, no fits.

**Steps.**
1. **Pre-register thresholds first.** Write `THRESHOLDS.json` — the
   **authoritative** source for every downstream partition; the `DGI_*_THRESH`
   constants in `fef/config.py` are provisional defaults that WP2 overwrites.
   Contents: the reliability floor (0.2) and the rule for the CI/CD cuts,
   committed **before** the distribution is inspected. Recommended rule, stated
   in advance: cuts chosen so the CI/Int/CD *proportions* match the mouse's
   62.5% / 19.9% / 17.6%, so the comparison is proportion-matched rather than
   value-matched across two different metrics.
   **First reconcile that reference.** `fef/config.py` flags those proportions as
   coming from v1's read of `split_coupling_neurons.csv` (62,519 / 25,406, split
   at 0.33/0.67) while the manuscript reports 60,495 / 25,114 and defines CI/CD
   at 0.1/0.8. Recompute the proportions from **one** source and record which,
   before using them — the entire FEF class partition is anchored to this number.
   If they cannot be reconciled, fall back to the absolute rule
   (`DGI_CI_THRESH` / `DGI_CD_THRESH`) and say so.
2. Run `fef.readout.tuning.dgi_with_noise_ceiling` per unit, per probe, using the
   saccade epoch vs the pursuit epoch, `n_splits=50`.
3. Also compute, per unit: `reliability_a/_b`, `pd_shift`, `selectivity_index`
   per task (harmonic=2, Noneman's convention, so numbers are quotable on their
   axis), `tuning_depth_ratio` (**pass saccade first** — it returns
   `depth(b)/depth(a)`, and the doc's quantity is pursuit/saccade), and mean rate
   per task.
4. Build the 3x3 VSP generalization matrix. **Saccade-vs-pursuit uses
   `dgi_with_noise_ceiling`** (disjoint trials); **visual-vs-saccade uses
   `dgi_between_epochs`** (same trials, so it draws one shared within-direction
   split and forms the cross term from opposite halves only). Splitting the two
   epochs of one trial independently would put the same trial in both halves and
   let shared trial-level noise inflate the cross term — biasing *toward* the
   invariance conclusion. Visual-vs-pursuit is cross-task and cross-epoch: use
   `dgi_with_noise_ceiling` on the two trial sets. Budget ~2 h of implementation
   for the wiring; the estimators themselves are already written and tested.
5. Plots: DGI distribution pooled and per monkey; reliability per task; DGI vs
   log rate (**must be flat — this is the whole point**); DGI vs tuning-depth
   ratio; PD-shift histogram; the 3x3 matrix.
6. On the 11 sessions v1 also fit, correlate DGI against v1's `|CPI|`.

**Deliverables.** `model_results_v2/WP2/dgi_units.csv`; `THRESHOLDS.json`;
`results/WP2_dgi.md` with figures.

**Acceptance — an equivalence bound, not a failure to reject.** Compute
`r(DGI_corrected, log rate)` **within each probe** across its usable units.
Require **|r| < 0.10 in at least 45 of 52 probes**. (Accepting a plain "not
significant" would let an underpowered analysis pass automatically.) Also report
the S4 battery on this relationship — raw, rate-partial, within-rate-decile — for
consistency with every other rate claim. If the bound fails, the noise correction
is not doing its job; inspect the reliability floor before interpreting anything.

**GATE A (PROVISIONAL) — the framing check.** Compare DGI against v1 `|CPI|` on
the 11 overlapping sessions.

> v1's CPI was computed on the **old export**, which S10 forbids trusting, and
> WP0 validates only decode-level facts — it never refits, so it cannot validate
> a CPI. New-export CPI first exists at the end of WP6. **GATE A is therefore
> provisional: record the answer here, and re-run the same comparison against
> WP6's `all_sessions_cpi_units.csv` as a mandatory step of WP6.** The WP6
> version is binding.
- *They agree* (probe-level rank corr > 0.6 and CI/CD proportions within 10
  percentage points): v1's asymmetry was cosmetic. **DGI still leads** — it is
  the axis WP9-WP11 are built on, and `docs/04_READOUTS.md` §1 already
  establishes CPI is rate-manufactured — but add a **CPI-classes arm** to WP10
  as a robustness check, since agreement makes it cheap and informative.
- *They dissociate:* DGI is the axis. WP9-WP11 run on DGI only, with CPI
  reported alongside as the contrast.

Either way, **write the answer into `results/WP2_dgi.md` and proceed** — this
gate changes emphasis, not whether the project continues.

**GATE B — is there a mixture at all?** Defined on an **absolute** DGI value,
deliberately not on the CI/CD cuts: those are proportion-matched, i.e. quantiles,
so a fixed fraction sits above them by construction and this gate could never
fire. The test is `config.DGI_GATE_B_ABS` / `DGI_GATE_B_FRAC`:

> **> 85% of usable units with `DGI_corrected` > 0.7.**

If it fires, FEF's directional code is abstract across oculomotor mode and there
is nothing to partition. That is a real and publishable result, but it **ends the
coupling arm**: skip WP8-WP11 and redirect to characterising the invariance —
the VSP matrix (WP2 step 4), **WP12a** (laminar and cell-class structure of DGI,
with the coupling terms dropped since WP8 is cancelled), and the comparison with
PPC. WP13's schedule re-keys to WP2, WP3 and WP12a. **Stop and check in with
Akhil before making that turn.**

---

## WP3 — Population cross-task direction decoding

**Objective.** The mouse's headline test (Fig. 2f-h), never run on FEF: does the
direction code transfer across tasks, and does transfer scale with the CI
fraction (Fig. 3f)?

**Prereqs.** WP1, WP2 (needs the CI/CD labels). **Compute.** ~2-4 h, no fits.

**Steps.**
1. Per probe: build the trial x unit matrix of epoch spike counts. Balance trials
   across the 8 directions so the decoder cannot exploit frequency imbalance.
2. Linear SVM (`sklearn`, linear kernel, grid-searched C), 5-fold CV. Decode
   direction **within task** (train saccade / test saccade; train pursuit / test
   pursuit) and **across task** (train saccade / test pursuit and the reverse).
   Report 8-way accuracy and, for a number directly comparable to the mouse's
   binary 0.93/0.73, a balanced binary contrast (e.g. left vs right hemifield).
3. Chance is 1/8 for the 8-way and 0.5 for the binary; compute an empirical null
   by label permutation, not the analytic value.
4. **The decisive analysis:** repeat using CI-only and CD-only subpopulations,
   **matched on unit count** (subsample the larger to the smaller), and correlate
   each probe's across-task accuracy with its CI fraction and separately with its
   CD fraction. Mouse: `r = 0.693, P < 0.001` for CI; CD `r = 0.291, P = 0.073`.
5. Use `movement_direction` throughout. Never `angle` for pursuit.

**Deliverables.** `model_results_v2/WP3/decoding.csv`;
`results/WP3_decoding.md`.

**Acceptance.** Within-task accuracy exceeds the permutation null on >80% of
probes. If it does not, the epoch counts or the direction labels are wrong.

**Gate — this one can stop Phase III.**
- *Across-task accuracy at the permutation null:* FEF's direction code does not
  generalize at all, so there is no partial-generalization phenomenon for the
  CI/CD partition to explain. **Stop before WP5** — do not spend ~150 h of fits —
  and check in with Akhil. The result is publishable as a contrast with PPC.
- *Above chance but not scaling with the CI fraction:* the partition is
  descriptive rather than functional. **Proceed, but flag it in the headline** of
  `results/WP3_decoding.md` — it materially weakens the motivation for WP9-WP11,
  and that should be visible before the compute is spent, not after.
- *Above chance and scaling with CI fraction:* proceed as planned; this is the
  mouse's result reproduced, and the strongest motivation for Phase IV.

---

# Phase III — The encoding model

## WP4 — Port and rebuild the design matrix (QC only, no fits)

**Objective.** A v2 design that is full rank, well conditioned, and does not
alias the task indicator — with the direction reparameterization the readout
needs.

**Prereqs.** WP0. Can run in parallel with WP2/WP3. **Compute.** ~1 h, no fits.

**Steps.**
1. Port `nhp/predictors.py` -> `fef/design/predictors.py`, keeping the group
   architecture and the raised-cosine basis code unchanged.
2. Replace `direction` (48) + `context_direction` (24) with `direction_shared`
   (48) + `direction_diff` (48) per `docs/05_PREDICTORS.md` §3. Implement the
   closed-form recovery of per-task tuning weights.
3. Implement, behind config flags, `magnitude` (12), `pupil` (5),
   `catchup_amplitude` (6) — all **off** by default until WP5 says otherwise.
4. Handle Monkey Y: `magnitude` is degenerate (one eccentricity, one ramp speed).
   The group must be zero-width or dropped for Y sessions without changing the
   group indexing for S. Test it.
5. **Re-measure the QC numbers — v1's do not carry over at 251 columns.** Full
   rank; condition number (v1: 77.4, target < 100); max `|r|` with `ctx_main`
   (v1: 0.299, target < 0.35). Also fit the second variant
   (`direction_sac` / `direction_pur`) so WP7 can compare parameterizations.
6. Regenerate the design-vs-behaviour QC plot.

**Deliverables.** `fef/design/`; `results/WP4_design.md` with the QC table and
the plot; tests for rank, conditioning, aliasing, and the Monkey-Y case.

**Acceptance.** Full rank; condition number < 100; max `|r|` with `ctx_main`
< 0.35. If conditioning fails, reduce the direction harmonic order before
dropping groups, and report the change.

---

## WP5 — Predictor ablations on the development subset

**Objective.** Decide `magnitude`, `pupil`, `catchup_amplitude` on evidence, and
settle the bin size that v1's own record disagrees about.

**Prereqs.** WP4. **Compute.** **~50 h** — 7 fits per probe, not 4. Breakdown:
4 fits (reference + 3 leave-one-group-out) x 8 probes x 56 min = 30 h; go/delay
refit +7.5 h; bin sweep on **DEV4 only** (25 ms ~90 min/probe, 50 ms ~45 min)
+9 h; DEV4 validation pass +4 h.

**Steps.**
0. **S7 validation pass on DEV4 first** (~4 h), before any long arm.
1. Development subsets, defined in `fef/config.py`: **DEV8** = `0136a`, `0137a`,
   `Ya_250429_s385`, `Ya_250430_s386`, both hemispheres = 8 probes;
   **DEV4** = `0136a` + `Ya_250429_s385`, a strict subset of DEV8.
   `magnitude` can only be judged on the Monkey S probes (Y has one eccentricity
   and one ramp speed), so its adoption rule is >=3/4 S probes.
2. Leave-one-group-out ablation for each candidate, paired per unit, Wilcoxon.
   **Pass `equalize_contexts=True` and run on full data** (S5). Adopt a group if
   it is positive on >=6/8 probes.
3. **Resolve the bin-size conflict.** v1's own record disagrees: `../README.md`
   (pre-gate, 25 units, v1.1 design) found `FDE_pur` peaking at **25 ms**, while
   `../prompts/CLAUDE_CODE_HANDOFF_2026-07-24.md` §5 (gated, full design) found
   40 ms roughly doubling it. Re-run the sweep once on **DEV4** — 25 / 40 / 50 ms,
   same probes, same design, gated data.
   **Decision rule, fixed in advance:** `BIN_MS` is set by the **median
   `FDE_pursuit` across the 4 probes**, with pursuit PSTH R² as tiebreak if two
   bin sizes land within 10% of each other. Report `FDE_saccade` too, so the
   effect on the sac/pur ratio is visible.
4. Re-check the go/delay asymmetry: refit without `go` and `delay` and measure
   the change in the matched sac/pur FDE ratio. This bounds how much of the
   1.48x is design asymmetry versus intrinsic burst-vs-ramp.

**Deliverables.** `results/WP5_ablations.md` with a per-probe table per
candidate; updated `fef/config.py` defaults with the evidence cited inline.

**Acceptance.** (i) Every adopted or rejected group has a per-probe number
behind it — none adopted on plausibility. (ii) `BIN_MS` is set by the step-3 rule
and `fef/config.py` records the median `FDE_pursuit` at all three bin sizes
inline. (iii) The go/delay refit reports the matched sac/pur FDE ratio with and
without those groups.

**Guardrails.** No `--trial-step` subsetting (S5). Do not reopen retinal slip,
target velocity, signed acceleration, or the drift regressor (S9).

---

## WP6 — Production base fit, all 52 probes

**Objective.** The per-neuron base model everything downstream differences
against.

**Prereqs.** WP5. **Compute.** ~49 h (~44 h if WP5 rejected all three candidate
groups) + 4 h DEV4 pass. Run overnight, resumable.

**Steps.**
1. Freeze `fef/config.py` and write `model_results_v2/models/base_v2/manifest.json`
   — config snapshot, bin size, predictor flags, git SHA, date.
2. Validate end-to-end on the 4-probe subset first (S7), ~4 h.
3. Launch the full sweep with `--skip-existing`, logging per session.
4. Aggregate to `all_sessions_cpi_units.csv` with columns: per-task FDE, `CPI`,
   the v1 gates (`responsive`, `credible`, `cpi_edge_artifact`), rate, depth,
   waveform width, monkey, hemisphere.
5. Report per probe: responsive %, median per-task FDE, the sac/pur ratio, signed
   CPI. Flag probes contributing mostly noise — v1 named 0141a lFEF (3.3%
   gated), 0140a rFEF (5.0%), 0141a rFEF (5.6%), 0147a lFEF (FDE_pur 0.016).
6. **Re-run GATE A against this CPI.** This is the binding version of the WP2
   gate — it is the first CPI on the new export. Record whether it changed the
   answer.

**Deliverables.** the fits; `all_sessions_cpi_units.csv`;
`results/WP6_base_fit.md`.

**Acceptance.** (i) >=48 of 52 probes complete. (ii) **Any probe with
responsive < 5% is excluded from downstream analyses and logged with its counts**
(S8) — not "carried with a caveat", which is a criterion that can never fail.
(iii) The binding GATE A comparison is recorded in `results/WP6_base_fit.md`.

---

## WP7 — Direction lesion: `CPI_dir` and model-based DGI

**Objective.** The bridge statistic, and the design QC check that the GLM is
actually capturing direction.

**Prereqs.** WP6 (the fits) **and WP2** (the model-free DGI its acceptance test
compares against). **Compute.** ~37 h — the lesion design is 111 columns, so
~25 min/probe x 52 = ~22 h, plus ~15 h for step 4 on DEV8.

**Steps.**
0. **S7 validation on DEV4** before the full sweep.
1. Refit dropping `direction_shared` + `direction_diff` + `sustained_direction`
   + `catchup_direction` (140 columns removed, 111 remaining), same split and
   lambda path.
2. `DirFrac_task = (FDE_full,task - FDE_nodir,task) / FDE_full,task`;
   `CPI_dir = (DirFrac_sac - DirFrac_pur)/(DirFrac_sac + DirFrac_pur)`.
3. Reconstruct per-task tuning curves from the fitted weights (non-direction
   predictors at their task-conditional means, sweep the harmonics, `exp(eta)`)
   and compute **model-based DGI** with CV folds as the split-halves.
4. Repeat steps 1-3 for the `direction_sac`/`direction_pur` parameterization
   from WP4 — this measures the group-lasso's invariance prior. **DEV8 only**: it
   needs both a second base fit and a second lesion sweep, which at 52 probes
   would be ~70 h for a methodological control. Report it as a subset result.

**Deliverables.** `results/WP7_direction_lesion.md`; the three CI/CD axes
(`CPI`, `CPI_dir`, DGI model-free and model-based) in one table.

**Acceptance — one criterion, both branches defined.** Model-based DGI and
model-free DGI (WP2) must agree at probe level: **Spearman rank correlation
> 0.6 in at least 40 of 52 probes.**

- *Passes:* proceed; model-based DGI is primary, model-free corroborates.
- *Fails:* the design is likely absorbing direction into another group — a design
  bug. Diagnose first; the likely culprits are `sustained_direction` and the
  eye-kinematics groups. **If a fault is found, fix it and refit. If none is
  found, proceed to WP8 on the model-free DGI only and do not report model-based
  DGI or `CPI_dir` as a primary axis.** WP8 is not blocked either way — but which
  axis it uses is decided here.

---

# Phase IV — Coupling

## WP8 — Base + coupling fits

**Prereqs.** WP6. **Compute.** ~52 h + 4 h DEV4 pass.

**Steps.**
0. **S7 validation on DEV4** before the full sweep.
1. **Implement per-target leave-one-out PCA.** v1 passed `None`, so a high-variance unit loads on PC1
   and partly predicts itself — inflating its own gain in exactly the direction
   of the Figure-4d confound. `COUPLING_EXCLUDE_SELF = True` is **already set in
   `fef/config.py`** — the flag is not the work; the leave-one-out PCA behind it
   is. Do not report this step complete on the flag alone.
2. Build coupling predictors: 5 population PCs x 4 raised-cosine causal lag
   bases over 12 frames (~480 ms at 40 ms), 20 columns as 5 groups, z-scored.
3. Fit with the identical split, CV, lambda path and balancing as the base model
   (**assert it**, S5).
4. `gain = mean over tasks (FDE_coupling - FDE_base)`, and **also report gain per
   task separately** — the mouse's claim that coupling is structural rested
   partly on it being equal across contexts (0.077 vs 0.079, P = 0.185) and the
   FEF analog has never been run.
5. Sensitivity: n_pcs in {3, 5, 10}, lag window in {200, 500, 1000} ms, on the
   8-probe subset only.

**Deliverables.** `all_sessions_coupling.csv`; `results/WP8_coupling_fits.md`.

**Acceptance.** (i) Coupling improves held-out FDE for **>60% of neurons in at
least 45 of 52 probes**, reported per probe (S2), not pooled. (ii) Mean gain with
per-target leave-one-out must be **below the corresponding v1 value on the
overlapping sessions** — v1's reference figures, from
`../RESULTS_coupling_11sessions.md`: pooled CI gain **+0.0495** (n=227), CD gain
**+0.0385** (n=1224). If the new gain is not lower, the leave-one-out is not
doing anything; check it before proceeding.

---

## WP9 — Figure 4d on the new axis

**Objective.** The graded test, re-run on a scale-free x-axis. **This is the
highest-value analysis in the project.**

**Prereqs.** WP7, WP8. **Compute.** analysis only, ~4 h.

**Steps.**
1. Regress coupling gain on `1 - DGI_corrected` (and, for continuity, on
   `|CPI|` and `|CPI_dir|`).
2. For each, report the full S4 battery: raw r, partial r | log rate,
   within-rate-decile r, probe-level mean +/- SEM, and the leave-one-session-out
   jackknife max p.
3. Rate-matched CI vs CD gap (nearest-neighbour on log rate).
4. Restrict to reliable units (both split-half reliabilities above the floor) and
   repeat — the DGI analog of v1's "credible units only" control, which was the
   control that most cleanly killed the v1 effect.
5. Threshold sweep on the CI/CD cuts; report stability.

**Deliverables.** `results/WP9_coupling_slope.md` — a decisive question ->
method -> result document.

**Acceptance.** The full S4 battery plus the jackknife is reported for **all
three** x-axes (`1 - DGI_corrected`, `|CPI|`, `|CPI_dir|`), with n stated per
probe, and the pre-registered threshold sweep from step 5 included. The WP passes
when every branch below can be evaluated from the document alone — i.e. the WP is
accepted on the analysis being complete, not on the result coming out any
particular way.

**Interpretation, decided in advance — the four possible outcomes.**
- Negative slope surviving all four controls on DGI: **the graded mouse result
  does replicate**, and v1's negative was a property of the CPI axis, not FEF.
- Slope flat on DGI while v1's raw `|CPI|` slope was negative: confirms the v1
  effect was the rate artifact. This is the outcome the rate analysis predicts.
- Slope negative on DGI but killed by the rate partial: gain itself is
  rate-bound; report and lean on WP10.
- **Slope positive on DGI** (opposite sign to the mouse's -0.27), surviving the
  controls: context-*dependent* FEF neurons are the more coupled ones — a real
  and reportable reversal of the backbone architecture, not a null. Check it
  against WP10's 2x2 matrix, which measures a different thing and can disagree
  without either being wrong. Do not bury this outcome as "no replication".

---

## WP10 — CI/CD subpopulation coupling (the anchor result)

**Objective.** Re-run the test that replicated in v1, on the new class labels.

**Prereqs.** WP9. **Compute.** Two separable costs. (a) The subpopulation LOO
itself — **measure on 2 probes before committing**; v1 ran 19 probes / 564
targets. (b) Step 6's encoding-class lesion sweep on 16 probes — **~79 h, about
8 nights**, more than WP6's entire 52-probe production fit. Budget it explicitly
or defer it; do not discover it mid-run.

**Steps.**
1. Port `nhp/subpop_loo.py`, keeping the `fit_kwargs` passthrough (S5).
2. Classes from `THRESHOLDS.json` (the pre-registered DGI cuts). **If GATE A
   came out "they agree", also run a `|CPI|`-classes arm** as the robustness
   check that branch calls for. Check per-probe class sizes:
   v1 needed 0.33/0.67 rather than the mouse's 0.1/0.8 because at the tighter
   cut the median probe had only 10 CI units and 5 probes had <6.
3. **Source-matched arm is primary** — subsample the larger source to the
   smaller's size and rate distribution. In v1 matching *rescued* the CD half
   (+0.0029 n.s. -> +0.0045, p = 0.029) and produced a symmetric double
   dissociation; the mechanism is visible as
   `r(CI-source size advantage, CI preference) = +0.482, p = 0.037`.
4. Report the 2x2 block matrix and the within-target own-vs-other preference,
   paired within target. v1 numbers to beat: CI targets **+0.0082, 17/19 probes,
   p = 1.9e-05**; CD targets **+0.0045, 14/19, p = 0.029**.
5. Robustness: leave-one-probe-out jackknife (max p), within-target preference vs
   target log rate, well-fit targets only, per hemisphere, per monkey.
6. **Restricted encoding-class lesion sweep.** The full 6-group sweep is ~255 h
   at 52 probes — infeasible. Run it on a **16-probe subset** to get the
   FEF analog of the mouse's class ordering (outcome +0.094 > choice +0.078 >
   kinematics +0.075 > visual +0.030 > audio +0.022). Note that FEF has **no
   outcome class** while error trials are excluded (`docs/05_PREDICTORS.md` §5) —
   report the ordering without it and state the omission.

**Deliverables.** `results/WP10_subpop_coupling.md`.

**Acceptance.** (i) The source-matched within-target contrast is computed for
both classes with per-probe sign counts and a leave-one-probe-out jackknife max
p. (ii) **Sanity floor:** CI own-class preference > 0 in at least 13 of 19
usable probes with jackknife max p < 0.05 would reproduce v1 (+0.0082, 17/19,
p = 1.9e-05); anything materially weaker needs an explanation in the document,
not a footnote. (iii) No rate covariate appears anywhere in the within-target
statistic — the target neuron is identical in both conditions, so rate is
controlled by construction; if a rate covariate is needed, the implementation is
wrong.

Note that step 6's 16-probe subset **cannot** reproduce v1's "17/19 probes" sign
counts; report proportions, and state the probe count with every number.

---

## WP11 — Cross-hemisphere coupling (the novel extension)

**Objective.** Is the context-invariant backbone local, or is it the part of the
code shared between hemispheres? The mouse dataset cannot ask this.

**Prereqs.** WP10. **Compute.** ~52 h + 4 h DEV4 pass.

**Steps.**
0. **S7 validation on DEV4** before the full sweep.
1. **Verify clock alignment first.** Both probes' 384 contacts were sampled at
   30 kHz with synchronization signals on the same PXI chassis via SpikeGLX, so a
   common clock exists — but confirm empirically: cross-hemisphere event-locked
   latency should be ~0. Do not interpret any lag before this passes.
2. Build the coupling predictor from the **contralateral** probe's PCs and
   recompute gain and the 2x2 class matrix.
3. **The essential control:** a trial-shuffled null, **1000 surrogates per
   probe**. Shuffle trials of the same condition (direction x task x step
   direction) between hemispheres and recompute the gain. Both hemispheres share
   task-locked drive; without this null, shared drive is the obvious alternative
   explanation and a reviewer will say so.
4. Compare within- vs cross-hemisphere gain, per class. Backbone prediction: CI
   neurons are disproportionately cross-hemisphere coupled; CD neurons local.
5. Repeat the WP10 own-class preference test with a contralateral source.

**Deliverables.** `results/WP11_cross_hemisphere.md`.

**Acceptance.** Observed cross-hemisphere gain exceeds the **99th percentile of
1000 trial-shuffled surrogates in at least 20 of 26 sessions**, with the shuffle
count and percentile stated. If it does not, report the null result — a
shared-drive explanation is then the honest reading, and that is a legitimate
outcome for this WP, not a failure.

**Note on S3.** Standing rule S3 says never pool hemispheres in a fit. WP11 is the
single deliberate exception: targets in one hemisphere, coupling predictors from
the other. The behavioural design and the target's own activity stay within
hemisphere; only the coupling source crosses. State this explicitly in the
results doc.

---

# Phase V — Moderators and writeup

## WP12 — Laminar position and cell class

**Objective.** Two limitations named in the mouse paper's own discussion,
directly answerable with Neuropixels.

**Split into two halves with different prerequisites**, because the coupling
terms cannot run early:

- **WP12a — DGI x depth/class.** Prereqs: **WP2** (DGI), **WP1** (depth and
  waveform width). Runs in week one, before any fit. This is the half that
  answers the reviewer objection early.
- **WP12b — coupling x depth/class.** Prereqs: **WP8** (coupling gain).

**Compute.** analysis only, ~4 h total.

**Steps.**
1. Depth: regress DGI (WP12a) and coupling gain (WP12b) on unit depth, per
   probe, with a shuffled null (1000 shuffles) as Noneman did. Their VSP-depth effect was real but small
   (0.03-0.04 mm per 1 Hz, R² = 0.028, outside all 1000 shuffles) — expect the
   same magnitude and do not over-read it.
2. Cell class: peak-trough width from `sorting.templates`, split narrow vs broad
   at the distribution trough. WP12a reports CI/CD proportions by class; WP12b
   runs **the sharp test: does the DGI-coupling relationship survive within cell
   class?** Population coupling is classically
   higher in fast-spiking cells, so if it does not survive, the backbone is a
   cell-class effect. This is the most likely reviewer objection to the whole
   claim — run it early enough to matter.
3. Report CI/CD proportions by class and by depth.

**Deliverables.** `results/WP12a_moderators_dgi.md` (week one) and
`results/WP12b_moderators_coupling.md` (after WP8).

**Acceptance.** (i) Both the depth and the cell-class analyses report an
observed statistic against a 1000-shuffle null, as Noneman did — their own VSP
depth effect was real but small (R² = 0.028, outside all 1000 shuffles), so
expect that magnitude and do not over-read it. (ii) WP12b passes when the
DGI-coupling partial r is reported **separately within each cell class** with n
per class; if the relationship holds in the pooled data but not within either
class, the backbone is a cell-class effect and the document must say so in its
headline.

**Under GATE B** (no CI/CD mixture): WP12a runs alone, with the coupling terms
dropped.

---

## WP13 — Figures and the results document

**Prereqs.** Runs incrementally after each of WP2, WP3, WP9, WP11, WP12 — not
once at the end. **Compute.** analysis only; ~3-4 h per round.

**Steps.**
1. A registry-driven figure notebook, following
   `notebooks/Figure_4_FEF_analysis_plots.ipynb` conventions.
2. Figure set mirroring the mouse paper: Fig 2 analog (single-neuron motifs +
   cross-task decoding), Fig 3 analog (DGI distribution, encoding classes,
   CI-fraction vs transfer), Fig 4 analog (coupling gain vs DGI, 2x2 subpopulation
   matrix), plus the FEF-only panels (cross-hemisphere, laminar, cell class, the
   3x3 VSP matrix).
3. Every figure exports SVG next to PNG.
4. One question -> method -> result document per round (S11).

**Deliverables.** `notebooks/figures_v2.ipynb`; `figures/<wp>/` per round; a
running `RESULTS.md` that assembles the per-WP documents into one narrative.

**Acceptance.** Every figure regenerates from the registry with no manual step,
and every panel's n, unit of analysis (probe vs neuron) and threshold are stated
in the caption.

---

# Deferred, with reasons

| item | why deferred |
|---|---|
| RF mapping (`rfmp1`) -> retinotopic predictors and an RF-overlap coupling control | high value, but it is a separate extraction pipeline (314 trials x 11 dots, `STIM_ON`/`STIM_OFF` cell arrays). Schedule as WP14 once the core path lands. |
| including error trials for an `outcome` group | changes the kinematic regime and the error pool is small (7.4% saccade / 9.3% pursuit on 0136a). Run as a labelled model variant, not the default. |
| per-unit QC gate | the metrics are not in the files — `protocol.quality_metrics` stores only settings. **Ask the Mayo lab for the per-unit table.** v1 identified this as the top fixable cause of the low-rate units that generated the coupling artifact. Worth an email now, since it could land before WP6. |
| spike-history filter | at 40 ms bins it cannot capture refractoriness and risks absorbing slow task signal. |
| multi-seed sweeps | v1's rule: multi-seed only if seed 0 shows a clear effect. Keep it. |
