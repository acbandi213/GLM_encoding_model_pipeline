# NHP FEF — complete variable inventory

Every variable present in the session `.mat` files, what the current GLM design
uses, and what it does not. Built by reading the files directly (not the
docs): `data_format_notes.txt` is incomplete — it lists 13 of the 44 saccade
columns and 14 of the 41 pursuit columns, and its `jump = 0` level does not
exist.

**Measured on** `kendra_scrappy_0136a` unless stated; column-set consistency
checked across all 11 sessions (2 of which currently fail to load — see §7).

Companion to `DESIGN_MATRIX.md` (which documents the design as built). This
file documents the **superset of what is available**.

---

## 1. Where things live

```
S
├── sess_name, metadata{monkey, probe_label[2], probe_depth_mm[2],
│                       probe_type, probe_config, probe_gridHole, experimenter}
├── protocol{preprocessing, sorting, postprocessing, quality_metrics, ...}
│        ← pipeline SETTINGS only; no per-unit QC values are stored
├── sorting{spike_times, spike_clusters, spike_positions, amplitudes,
│           templates, similar_templates, channel_positions, channel_map, ...}
└── <block>  for block in {mdir1 (saccade), purs1 (pursuit), rfmp1 (RF map)}
     ├── tbl          ← the per-trial table (MCOS-encoded; read by nhp/matio.py)
     ├── dat          ← the same trials pre-table (raw trialcodes, text, params)
     ├── params       ← block-level task parameters (the xml settings)
     ├── hdr          ← recording header (Fs 30 kHz, timeOrigin, nSamples)
     ├── spike_times, eye_times, eyedata, trial_events
```

Three task blocks per session, not two: **`rfmp1` is a receptive-field mapping
block** that is currently ignored entirely (§6).

---

## 2. Task-condition variables (the designed factors)

These are the experimenter-controlled variables. All are per-trial scalars in
`tbl`, and all are **identical in levels across all 9 readable sessions**.

| variable | task | levels | balance (0136a, correct trials) | in design? |
|---|---|---|---|---|
| `angle` | **both** | 8: 0,45,…,315° | 50/dir saccade; ~166/dir pursuit | ✅ `direction`, `context_direction`, `sustained_direction` (cos/sin, 2 harmonics) |
| `distance` | saccade | 2: **10, 20 deg** | exactly 25 per angle×distance cell | ❌ **not used** |
| `speed` | pursuit | 2: **10, 20 deg/s** | 81–84 per angle×speed cell | ❌ **not used** |
| `jump` | pursuit | 2: **−1, +1** | 661 / 669 | ❌ **+1 trials are discarded** (`PURSUIT_JUMP_KEEP=-1`) |
| `delay` | saccade | 5: 500–900 ms | 71–85 each | ⚠️ only as a 0/1 boxcar; duration not modeled |
| `targetOnsetDelay` | saccade | 3: 200, 300, 400 ms | 122–146 each | ❌ not used |
| `fixDuration` | **both** | 7 levels 800–1400 (sac); 41 levels 500–900 (pur) | — | ❌ not used |

**Target location is currently modeled as direction only.** The full commanded
target vector is `(angle, distance)` for saccade and `(angle, speed, jump)` for
pursuit; only `angle` enters the design. FEF is amplitude-tuned as well as
direction-tuned, and the two eccentricities are perfectly balanced within every
direction — so eccentricity is free to add and cannot confound direction.

**`jump` is the largest single data lever in the file.** Keeping only backward
steps discards **50.3 % of correct pursuit trials** (669 of 1330 in 0136a; the
same ~50 % split in every session). Backward vs forward step is fully crossed
with direction (82–85 trials per angle×jump cell), so it can be modeled as a
pursuit-side condition regressor instead of a filter.

Pixel↔degree conversion for the raw `dat.text` values: `pixPerCM = 36.83`,
`screenDistance = 34 cm` → `deg = atan(px / 36.83 / 34)`. Verified: 220 px =
9.97°, 455 px = 19.96°, matching the table's 10/20 deg.

---

## 3. Event times (candidate kernel anchors)

Milliseconds from `START_TRIAL`. Medians over correct trials, 0136a. The
analysis window is `target_on − 200 → target_on + 1500`, i.e. **333–2033 ms on
saccade** and **828–2528 ms on pursuit**.

### Saccade (`mdir1`)

| event | median | in window? | in design? |
|---|---|---|---|
| `FIX_ON` | 158 | ✗ | — |
| `FIXATE` (fixation acquired) | 188 | ✗ | — |
| `TARG_ON` | 533 | anchor | ✅ `target` |
| **`TARG_OFF`** (target flash ends, ~117 ms later) | **650** | ✅ | ❌ **unmodeled** |
| `FIX_OFF` (= go cue) | 1360 | ✅ | ✅ `go` |
| `saccadeOnset` / `SACCADE` | 1562 / 1576 | ✅ | ✅ `movement` |
| **`ACQUIRE_TARG`** | **1588** | ✅ | ❌ unmodeled |
| **`saccadeOffset`** | **1621** | ✅ | ❌ unmodeled |
| `REWARD` / `CORRECT` | 1789 | ✅ | ✅ `reward` |
| `END_TRIAL` | 2517 | ✗ | — |

### Pursuit (`purs1`)

| event | median | in window? | in design? |
|---|---|---|---|
| `FIX_ON` | 158 | ✗ | — |
| `FIXATE` | 297 | ✗ | — |
| `FIX_OFF` | 1028 | anchor | ✗ (coincides with target onset → collinear; correctly excluded) |
| `PURSUIT_TARG_ON` | 1028 | anchor | ✅ `target` |
| `pursuitOnset` | 1142 | ✅ | ✅ `movement` |
| **`PURSUIT_TARG_OFF`** (ramp ends) | **2045** | ✅ | ❌ **unmodeled** |
| **`TARG3_ON`** (re-fixation target appears) | **2062** | ✅ | ❌ **unmodeled** |
| **`TARG3_OFF`** | **2278** | ✅ | ❌ unmodeled |
| `REWARD` / `CORRECT` | 2279 | ✅ | ✅ `reward` (0–250 ms window in shared mode) |
| `END_TRIAL` | 2828 | ✗ | — |

**This is a concrete asymmetry against pursuit.** The pursuit ramp *ends* at
2045 ms — 1017 ms after target onset, squarely inside the analysis window — and
is followed 17 ms later by a new visual target (`TARG3_ON`). Neither event has a
kernel. The whole final ~480 ms of every pursuit trial contains an unmodeled
visual + motor transient, covered only by the slowly-varying `sustained` basis.
On the saccade side the equivalent gaps (`TARG_OFF`, `ACQUIRE_TARG`,
`saccadeOffset`) all sit within ~120 ms of an event that *is* modeled, so the
existing kernels partly absorb them; the pursuit ones do not.

Error/abort event times also exist (`BROKE_FIX`, `BROKE_TARG`, `BROKE_PURSUIT`,
`NO_CHOICE`, `IGNORED`) but only on the trials that are filtered out.

---

## 4. Continuous within-trial signals (1 ms resolution)

| signal | shape | task | in design? |
|---|---|---|---|
| `eyePos` | (n_ms, 2) deg | both | ✅ `eye_position` (h, v × 5 lags) |
| `eyeVel` | (n_ms, 2) deg/s | both | ✅ `eye_velocity` as \|speed\| + signed vx, vy × 5 lags |
| `eyeAcc` | (n_ms, 2) deg/s² | both | ⚠️ only \|accel\|; signed `eye_ax/ay` wired but `INCLUDE_SIGNED_ACCEL=False` (tested, +0.0005) |
| **`pupil`** | (n_ms, 1) | both | ❌ **never read** — arousal/effort covariate, within-task SD ≈ 34 (sac) / 51 (pur) |
| `diode` | (n_ms, 1) | both | ❌ photodiode; only useful for timing audit |
| `eyedata` | (n_ms, 2) raw | both | ❌ uncalibrated version of `eyePos` |
| *derived* `target_vx/vy` | — | pursuit | ⚠️ built in `convert.py`, `INCLUDE_TARGET_VELOCITY=False` (tested, −0.0003) |
| *derived* `slip_x/y` | — | pursuit | ⚠️ built, `INCLUDE_RETINAL_SLIP=False` (tested, +0.0003) |

### `saccades` — every detected saccade, `(onset, offset)` ms

Currently `convert.py` reads **onsets only**, drops the primary movement, and
`catchup_saccade` fits one amplitude- and direction-blind kernel bank.

Measured inside the analysis window, excluding the primary movement:

| | events/trial | trials with ≥1 | median amplitude | p90 amplitude | median duration |
|---|---|---|---|---|---|
| saccade task | 1.76 | 89 % | 0.71° | 1.99° | 40 ms |
| **pursuit task** | **4.35** | **100 %** | **1.34°** | **9.49°** | 34 ms |

Available but unused: each event's **offset** (→ duration), and its
**amplitude and direction** (from `eyePos[offset] − eyePos[onset]`). In a
saccade area, ~4.4 direction-carrying saccades per pursuit trial modeled without
direction is the largest identifiable pool of unexplained pursuit variance.

---

## 5. Trial-by-trial behavioural readouts

Not experimenter-controlled — these are what the monkey did. All per-trial
scalars, all present in every readable session, **none currently used**.

| variable | task | 0136a stats (correct trials) |
|---|---|---|
| `saccadeLatency` | saccade | median 200 ms, SD 25 ms |
| `saccadeOffset − saccadeOnset` (duration) | saccade | median 64 ms |
| `saccadeOffset_dRho` | saccade | endpoint radial error, median 0.02°, SD 3.9° |
| `saccadeOffset_dTheta` | saccade | endpoint angular error, median 0.04°, SD 5.6° |
| `saccadeOffset_dist` | saccade | endpoint distance error, median 1.09° |
| `pursuitLatency` | pursuit | median 105 ms, SD 40 ms |
| `result` | both | outcome categorical (see §2 of `DESIGN_MATRIX.md`) |

`saccadeOffset_*` give the **executed** target vector as distinct from the
commanded one — i.e. real trial-to-trial variation in where the eye actually
went, which the commanded `angle` cannot express.

---

## 6. Neural / per-unit and session variables

| variable | source | in use? |
|---|---|---|
| `spiketimes_1`, `spiketimes_2` | `tbl`, per trial per probe | ✅ the response |
| unit depth (µm) | `sorting.spike_positions` + `spike_clusters` | ⚠️ `matio.unit_depths()` exists, unused downstream |
| spike `amplitudes` | `sorting.amplitudes` | ❌ |
| waveform `templates` (383×61×n_units) | `sorting.templates` | ❌ → narrow/broad-spiking cell class |
| `similar_templates` (n×n) | `sorting` | ❌ → sort-quality / duplicate detection |
| `channel_positions`, `channel_map`, `channel_shanks` | `sorting` | ❌ → probe geometry, laminar position |
| probe label (`lFEF`/`rFEF`), `probe_depth_mm`, `probe_gridHole` | `metadata` | ✅ label used (hemispheres fit separately) |
| `imec_sec`, `time_sec`, `imecLFP_samp` | `tbl` | ⚠️ `imec_sec` → `time_norm`, but `INCLUDE_DRIFT=False` |
| per-unit QC (SNR, ISI violation, presence ratio…) | — | **not in the file** — `S.protocol.quality_metrics` stores only the metric *settings* |

### `rfmp1` — the ignored third block

314 trials × 11 flashed dots per trial (`ex_activeFixation` / `rfMapping_dots`),
dot positions on a 12×12 grid at ±495 px ≈ **±21.6 deg**, ~3.9 deg spacing,
recorded on the **same units** as the two task blocks (374 / 430).

This yields a **per-neuron receptive-field location** — the one thing that would
turn `angle` from an abstract 8-way factor into a retinotopic variable
(target-in-RF vs out, RF eccentricity, RF–target distance). Dot positions are in
`dat.text` / `params.trial`; onsets in `STIM_ON` / `STIM_OFF` (cell arrays, one
entry per dot).

---

## 7. The loader blocker — cause and fix (RESOLVED)

**2 of 11 sessions did not load.** `kendra_scrappy_0146a` and
`kendra_scrappy_0147a` raised `RuntimeError: Ambiguous MCOS table …` from
`matio._find_table`, so only 9 of 11 sessions were fittable.

**Cause: those two sessions have repeated task blocks.** 0146a holds
`mdir1/mdir2/purs1/purs2` and 0147a holds `mdir1/mdir2/purs1`. Two tables of the
same kind put two *name* cells of identical arity into MCOS, holding the **same
column names in a different order** — the order in which each block's event
codes first fired, so a block where the monkey never made a `NO_CHOICE` error
appends that column last. Neither arity nor the required-column test can
separate them.

This was never a crash risk so much as a **silent mis-decode** risk: picking
wrongly transposes column labels, and for 0147a the two orderings displace
everything after `BROKE_FIX` by two columns, which would have read the
photodiode trace as `eyePos`.

**Fix: verify the pairing rather than guess it,** using three independent
witnesses, on *every* table read:

| witness | what it checks | separates |
|---|---|---|
| `_dat_conditions` | decoded condition columns reproduce `S.<block>.dat.text`, the plain non-MCOS copy of the same trials | (not the repeats — their orderings agree through the condition columns) |
| `_outcome_agreement` | column `CORRECT` is finite on exactly the trials whose `result` is `'CORRECT'`, and likewise for every outcome label — an exact identity in every block of every session | **0146a** |
| `_structure_agreement` | storage kinds: `params` is a struct, eye traces are (n,2) cells, pupil/diode are (n,1) cells, spike times are nested cells | **0147a** |

All 36 blocks across all 11 sessions now decode, and repeated blocks resolve to
distinct tables. Pinned by `tests/test_matio.py`.

**Also found: the test suite had stopped testing anything.** `test_converter.py`
globbed for the session `.mat` in the repo only, so once the data moved to the
server all 23 data-dependent tests skipped and the run was green while
exercising nothing. That is why the loader bug reached the pipeline. The glob
now searches `config.SESSIONS_DIR` first: **75 passed, 0 skipped** (was 15
passed, 23 skipped).

### Non-universal columns

`IGNORED` is present in `mdir1` for only 1 of 9 single-block sessions;
`STIM8_ON` is missing from `purs1` in 0143a, 0149a, 0160a. Neither is used, but
any new predictor must be checked for universality — the other 40 (`purs1`) /
43 (`mdir1`) columns are present everywhere.

### Bonus: the repeated blocks are the only interleaved sessions

The repeats are the same task (same xml, same condition levels) and they
**interleave in time**:

```
0146a   sac 7-920s   pur 947-2812   sac 2855-3321   pur 3346-5258
0147a   sac 856-2655 pur 2688-4748  sac 4799-4926
```

Every other session runs one saccade block then one pursuit block. Pooling the
repeats (`config.POOL_TASK_BLOCKS`) therefore does two things:

* **data** — 0146a goes 320 → 480 correct saccade and 640 → 1280 correct
  pursuit trials; 0147a gains 35 saccade trials;
* **confound** — 0146a's correlation between session time and task identity
  drops **0.821 → 0.512** (0147a 0.871 → 0.773). Every other session sits at
  0.72–0.87. These are the only sessions in which recording drift can be
  separated from task identity, which is precisely why `INCLUDE_DRIFT` is off.

---

## 8. The CPI-validity constraint on any new variable

CPI is read from the FDE difference between tasks, so **no predictor may alias
the task indicator** (`DESIGN_MATRIX.md` §2; guarded by
`test_no_predictor_aliases_context`, current max |r| = 0.298).

Measured trial-level |r| with the saccade/pursuit indicator (0136a, correct
trials):

| variable | \|r\| with context | verdict |
|---|---|---|
| `cos(angle)` | **0.001** | free to use |
| `distance`, `speed`, `jump`, `delay`, `targetOnsetDelay` | undefined in one task | **symmetric-budget** variables — legal, but each must be centered within its own task (the treatment already applied to `delay_boxcar`, which went 0.606 → 0.000) |
| `fixDuration` | **0.777** | needs within-task centering (levels differ by task: 800–1400 vs 500–900) |
| latency (`saccadeLatency` / `pursuitLatency`) | **0.705** | needs within-task centering / z-scoring |
| session time (`imec_sec`) | **0.723** | already excluded (`INCLUDE_DRIFT=False`; the basis itself hits 0.886) |
| `pupil` | not yet measured | expect a task offset → center within task |

Within-task centering is the general fix and is already implemented
(`predictors._center_nuisance_within_task`); it makes a column orthogonal to
its own task's indicator by construction.

---

## 9a. Status (2026-07-24) — what has been acted on

| finding | status |
|---|---|
| 2 sessions unreadable | **fixed** — all 36 blocks in 11 sessions decode (§7) |
| test suite silently skipping | **fixed** — 84 passed, 0 skipped (was 15/23) |
| `jump=+1` discarded (50 % of pursuit) | **included**, with `step_direction` + `jump` predictors (`DESIGN_MATRIX.md` §3a) |
| `mdir2`/`purs2` ignored | **pooled** (`POOL_TASK_BLOCKS`) — §7 |
| `PURSUIT_TARG_OFF` unmodelled | **modelled** — `stim_offset` group, the most robust addition (4/4 probes) |
| catch-up saccades direction-blind | **modelled** — `catchup_direction` group |
| `distance` / `speed` unused | implemented as `magnitude`, **left off** — underpowered (1/4 probes) |
| `pupil`, latencies, endpoint error | not acted on — still available |
| `rfmp1` RF mapping | not acted on — still available |

Net effect on the design: 182 → 204 predictors, full rank, condition 77.4,
context aliasing unchanged at 0.299. Pursuit FDE up on both hemispheres and the
saccade-over-pursuit imbalance down (lFEF 1.23 → 1.04, rFEF 1.81 → 1.50).

**A methodological trap worth remembering.** The ablation harness must pass
`equalize_contexts=True` to match `nhp/train.py`, and must run on full data.
With equalisation off, adding pursuit trials makes the pooled fit
pursuit-dominated and reports ΔFDE_pur +0.0183 instead of the true +0.0029 —
an artifact that looks exactly like the hoped-for result. On a `--trial-step 2`
subset the effect vanishes entirely, because both arms hit the same balancing
cap. Both traps were hit and corrected here.

## 9. Summary — what the design does not currently see

Ordered by how directly each bears on the open problem (pursuit is under-fit
relative to saccade by 1.49× even among neurons tuned in both tasks).

**Pursuit-side, most likely to matter**

1. `jump = +1` trials — 50 % of correct pursuit data, currently thrown away.
2. `PURSUIT_TARG_OFF` / `TARG3_ON` — an unmodeled visual+motor transient inside
   the analysis window, with no saccade-side equivalent.
3. Catch-up saccade **amplitude and direction** (4.35/trial, p90 9.5°),
   currently fit direction-blind.
4. `speed` (10 vs 20 deg/s) — target-speed tuning, flagged untested in the
   handoff.

**Both tasks**

5. `distance` / eccentricity — the missing half of "target location", perfectly
   balanced against direction.
6. `pupil` — arousal covariate, free, 1 ms resolution, never read.
7. Per-neuron RF from `rfmp1` — turns direction into retinotopy.
8. Trial-by-trial behaviour: latencies, saccade duration, endpoint error.
9. `delay` duration (5 levels) and `targetOnsetDelay` (3 levels) as graded
   regressors rather than the current binary boxcar.

**Note on interpretation:** #1–#4 change the pursuit *fit*, which is what the
user's standing directive requires be fixed before CPI and the coupling slope
are trusted. #5–#9 are model completeness, not the pursuit gap.
