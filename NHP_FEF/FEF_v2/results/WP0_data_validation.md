# WP0 — Environment and data re-validation

> **The WP0 gate FIRES: material mismatch.** The task side of `0136a` is
> bit-identical to v1 — every trial count, every per-direction cell, all 14 event
> medians. The **spike sorting is not**: 2-4% fewer units carrying ~10% more
> spikes. Anything derived from a *fit* is stale; nothing derived from the *task*
> is.
>
> And re-validating the other 25 sessions turned up **three things the gate was
> not looking for**, each of which changes the plan rather than a constant:
> `PLAN.md`'s **"52 probes" is wrong (it is 48)**, the fit budget is **~1.8x**
> what PLAN assumes, and **Monkey Y is a different protocol**, not a second
> sample of the same one.

2026-08-04 · export `044e61186379fd29` (v1: `171af6ac94149c62`) · 26 sessions /
48 probes / 37,331 units · no fits.
Scripts: `scripts/wp0_validate_0136a.py`, `scripts/wp0_survey_sessions.py`,
`scripts/wp0_figures.py`.
Data (S6 — detail on the server, summary in the tree):
`model_results_v2/WP0/WP0_session_survey.json` (full per-session record, 190 KB)
and `WP0_0136a_validation.json`; `results/WP0_session_survey.csv` (48-row
summary) and `results/WP0_0136a_validation.json` (5 KB) in the repo.

---

## The question

Every v1 number — unit counts, responsiveness gates, CI/CD thresholds, expected
FDEs, coupling gains — was measured on export `171af6ac94149c62`. Every file on
disk is now `044e61186379fd29`. STANDING_RULES **S10**: nothing inherited is
trusted until WP0 passes. So: **does the new export decode, and do the inherited
constants still hold?**

---

## Method

1. Build the runtime env; confirm TensorFlow sees no GPU, since PLAN's
   ~56 min/probe estimate assumes a CPU fit.
2. Port `nhp/matio.py` and `nhp/convert.py` **byte-identically** into `fef/io/`
   (only the config import repointed), plus their tests, with data discovery
   pointed at `fef.config.SESSIONS_DIR` and nowhere else.
3. `pytest tests/ -q`, **gated on 0 skipped**, not on a pass count.
4. Re-measure v1's verified `0136a` facts and apply PLAN's four
   material-mismatch criteria.
5. Decode all 26 sessions: blocks, trial counts by task and outcome, unit counts
   and total sorted spikes per probe, condition levels, column differences
   from `0136a`.
6. Confirm the repeated-block MCOS witnesses still resolve.

---

## Result 1 — the environment is as PLAN assumes

Python 3.11.5 (arm64), numpy 1.24.3, scipy 1.11.1, pandas 2.0.3, sklearn 1.3.0,
h5py 3.16.0, tensorflow 2.17.1, pyarrow 11.0.0. All import.
`tf.config.list_physical_devices('GPU')` returns `[]` and only `CPU` is present —
**confirmed CPU-bound**, so PLAN's timing model is the right one to scale.

---

## Result 2 — the task side of `0136a` is bit-identical

29 of 31 checks reproduce v1 exactly. Nothing about the behaviour, the trial
structure, or the event timing moved.

| quantity | v1 (`171af…`) | v2 (`044e…`) | verdict |
|---|---|---|---|
| `sess_name`, `monkey`, probe labels | — | identical | ok |
| probe depths | 7.2 / 9.8 mm | 7.2 / 9.8 mm | ok |
| `mdir1` trials → correct | 432 → 400 | 432 → 400 | ok |
| `mdir1` correct per direction | 50 x 8 | 50 x 8 | ok |
| `purs1` trials → correct | 1467 → 1330 | 1467 → 1330 | ok |
| `purs1` correct per (angle x jump) cell | 82-85 | 82-85 (16 cells, sum 1330) | ok |
| 14 event medians (`FIX_ON` … `TARG3_ON`) | see below | max deviation **0.5 ms** | ok |
| saccade amplitude, 10 deg commanded | 10.45 deg | 10.54 deg | ok (+0.9%) |
| saccade amplitude, 20 deg commanded | 19.51 deg | 18.57 deg | ok (-4.8%) |

Event medians, correct trials, ms from `START_TRIAL` — every one within half a
millisecond of v1, against a tolerance of one 40 ms bin:

`mdir1`: FIX_ON 158.0 · FIXATE 188.5 · **TARG_ON 533.0** · TARG_OFF 650.0 ·
**FIX_OFF 1359.5** · **saccadeOnset 1561.5** · ACQUIRE_TARG 1588.0
`purs1`: FIX_ON 158.0 · FIXATE 297.0 · FIX_OFF 1028.0 ·
**PURSUIT_TARG_ON 1028.5** · **pursuitOnset 1142.0** · PURSUIT_TARG_OFF 2045.0 ·
TARG3_ON 2062.0

Two notes on the table. **The 20 deg amplitude is method-sensitive, not
mismatched.** Measuring eye displacement between the `saccadeOnset` and
`saccadeOffset` columns gives 18.57 deg; measuring the same event from the
`saccades` detection cell gives 18.17. Neither reproduces v1's 19.51 exactly, and
v1's own measurement recipe is not recorded. Amplitude is **not** one of PLAN's
four criteria, both values are inside 10%, and the event times that would signal
a real misalignment are exact — so this is logged, not escalated.

**One v1 fact was mis-stated, not mis-measured.** `docs/03_PORT_AUDIT.md` says
"82-84 per direction" for `purs1`; `nhp/config.py` says "82-85 trials per
angle x jump cell". The second is the well-defined one — 1330 correct over 16
cells is 83.1 per cell, so *per direction* (angle only) is ~166. Measured: cells
82-85, angle-only counts 165-168 summing to 1330. Both v1 statements are
reproduced once the units are fixed; only the PORT_AUDIT prose was wrong.

---

## Result 3 — THE GATE: the spike sorting changed

Four checks fail, and they are one phenomenon.

| check | v1 | v2 | delta | criterion | verdict |
|---|---|---|---|---|---|
| `n_units` lFEF | 374 | **366** | -8 (-2.14%) | >2% | **MATERIAL** |
| `n_units` rFEF | 430 | **414** | -16 (-3.72%) | >2% | **MATERIAL** |
| mean rate, saccade | 7.7 Hz | **8.61 Hz** | +11.8% | >10% | **MATERIAL** |
| mean rate, pursuit | 3.6 Hz | **4.06 Hz** | +12.8% | >10% | **MATERIAL** |
| sac/pur rate ratio | 2.139 | 2.121 | -0.8% | >10% | ok |

**The unit counts are not a decode artifact.** Four independent sources inside
the file agree on 366 / 414: the `mdir1` block spike cell, the `purs1` block
spike cell, the trial table's `spiketimes_N` cell width, and the number of unique
ids in `sorting.spike_clusters`.

**The rates are measured on v1's footing.** v1's figure is "0.192 vs 0.090
spikes/bin at 25 ms" (`docs/01_TASKS_AND_VARIABLES.md` §5), which is a *pre-gate*
number — the dead-trial gate removes the pursuit rundown tail that made pursuit
look slow. Measured with the gate off, as v1 had it: 0.215 / 0.101 spikes/bin.
The **ratio** (2.121 vs v1's 2.139) reproduces to three decimals, which is what
confirms the footing is the same and the *level* is what moved. (Post-gate, for
the record: saccade 8.61 Hz, pursuit 7.98 Hz on 397 / 677 trials.)

**Diagnosis: a different sort, not the same sort with units rejected.** If the
new export were v1's sort minus a few clusters, total spikes would fall with the
unit count. Instead: v1 implies `0.192 x 374 = 71.8` spikes/bin summed over
units; v2 gives `0.215 x 366 = 78.7` — the same trials and bins holding
**~9.6% more retained spikes across 2.1% fewer clusters**. Kilosort merge/split
behaviour or a changed QC pass, not a subset.

**The old export no longer exists on the server**, so this cannot be verified by
direct comparison — only by the internal consistency above.

### What this makes stale

Everything below was computed on the old sort and must be re-derived, not
carried:

| constant / claim | where | status |
|---|---|---|
| `RESP_THRESHOLD`, `MIN_TASK_FDE`, `CI_THRESH`/`CD_THRESH` (0.33/0.67) | `fef/config.py` | **stale** — all read off v1 CPI distributions from fits on the old sort |
| WP8 acceptance target: CI gain +0.0495 (n=227), CD gain +0.0385 (n=1224) | `PLAN.md` §WP8 | **stale as a numeric target** — different neurons. The *direction* of the test (new gain must be below v1's) survives only as a qualitative check |
| WP10 acceptance: CI +0.0082, 17/19 probes, p=1.9e-05 | `PLAN.md` §WP10, `docs/06_COUPLING.md` | **stale**, and the probe denominator changes too (see Result 4) |
| named low-yield probes (0141a lFEF 3.3% gated, 0140a rFEF 5.0%, …) | `PLAN.md` §WP6 step 5 | **stale** — re-derive from the new fits |
| "374-430 units per probe" | `docs/06_COUPLING.md` §3 | **wrong for the dataset**: median is now 752 (Result 5) |
| 0.192 / 0.090 spikes/bin, 7.7 / 3.6 Hz | `docs/01_TASKS_AND_VARIABLES.md` §5 | **superseded**: 0.215 / 0.101, 8.61 / 4.06 Hz. The 2.1x ratio it is used to argue is unchanged |
| `BIN_MS = 40` justification | `fef/config.py` | justification is fit-derived and therefore stale, but **WP5 re-runs that sweep anyway** — no action needed beyond not quoting the old numbers |

`RELIABILITY_FLOOR`, `DGI_*` and the `MOUSE_PPC` block are **not** affected:
the first two are chosen, not measured, and the third is mouse data.

---

## Result 4 — PLAN's "52 probes" is wrong. It is 48.

**Four Monkey Y sessions are single-probe** (lFEF only): `Ya_250429_s385`,
`Ya_250430_s386`, `Ya_250506_s390`, `Ya_250514_s394`. All 16 Monkey S sessions
and the other 6 Monkey Y sessions are bilateral.

```
Monkey S   16 sessions x 2 probes  = 32 probes   23,904 units
Monkey Y    6 sessions x 2 probes  = 12 probes
            4 sessions x 1 probe   =  4 probes   13,427 units
                                    ---------
                                     48 probes   37,331 units
```

This propagates into four places:

1. **Every probe-denominator acceptance criterion.** "45 of 52" (WP2, WP8),
   "40 of 52" (WP7), ">=48 of 52 complete" (WP6) — the last is now
   ">=48 of 48", i.e. it demands a perfect run. These need restating against 48.
2. **DEV4 and DEV8 do not exist as specified.** `fef/config.py` defines
   `DEV4 = 0136a + Ya_250429_s385`, "both hemispheres = 4 probes" — but
   `Ya_250429_s385` has one hemisphere, so **DEV4 is 3 probes**. `DEV8` adds
   `0137a` + `Ya_250430_s386`, also single-probe, so **DEV8 is 6 probes**. WP5's
   adoption rule ("positive on >=6/8 probes") and its Monkey-S sub-rule
   (">=3/4 S probes") are both undefined as written.
3. **WP11 (cross-hemisphere coupling) loses 4 sessions before it starts** — only
   22 of 26 sessions have two simultaneous probes. Its acceptance criterion
   ("exceeds the 99th percentile in at least 20 of 26 sessions") is unreachable;
   the ceiling is 22.
4. **A latent code bug.** Single-probe sessions store `sorting.*` as plain
   arrays rather than a `(1, n)` cell of references, so
   **`matio.unit_depths()` raises `TypeError` on those four sessions**
   (`Accessing a group is done with bytes or str, not numpy.float64`).
   `sorting.templates` has the same split. `n_units()` is unaffected (it reads
   the per-block spike cell, which stays a cell even at n=1), and `convert.py`
   never touches `sorting`. **Blast radius: WP1 step 3 (depth + waveform width)
   and all of WP12.** `scripts/wp0_survey_sessions.py::sorting_field` shows the
   two-line guard; I have deliberately **not** patched `matio.py` — WP0's job is
   to validate, and PORT_AUDIT says port it unchanged.

---

## Result 5 — the fit budget is ~1.8x what PLAN assumes

![units per probe](../figures/WP0/WP0_units_per_probe.svg)

37,331 sorted units over 48 probes: **median 752 per probe**, mean 778, range
128 (`0140a` lFEF) to 1656 (`0158a` rFEF). v1's only recorded per-probe count is
`0136a` at (374+430)/2 = **402**.

PLAN's ~56 min/probe was measured on v1 probes. A Poisson GLM is fit per neuron,
so cost is ~linear in unit count:

| | PLAN | measured |
|---|---|---|
| base pass, all probes | 49 h (52 probes) | **~87 h (48 probes)** |
| ratio | — | **1.77x** |

Carried through the fit WPs (5, 6, 7, 8, 10, 11), the WP0-WP9 core path goes from
PLAN's ~216 h to roughly **~380 h** — from ~22 nights to ~38.

**Stated assumption:** fit cost linear in units, anchored on `0136a` = 402
units/probe. That anchor is a single session — v1 never recorded per-probe counts
for the other 21 probes, so the multiplier is an estimate, not a measurement.
**WP5's DEV validation pass is the cheap place to measure the real min/probe**
and should record it.

**There is a large lever here.** These are **pre-QC** counts — the files contain
no per-unit quality metrics (`protocol.quality_metrics` holds only settings), and
the Noneman pipeline's five criteria rejected **67% of Kilosort4 clusters**
(35,190 → 11,411). If that ratio holds, ~2/3 of the 37,331 units are junk that
would be fit at full price. **Asking the Mayo lab for the per-unit QC table is
now a compute lever worth ~50 h, not only a data-quality improvement** — it was
already the top deferred item in `docs/02_DATA_LAYOUT.md`.

---

## Result 6 — Monkey Y is a different protocol, not a second sample

![protocol heterogeneity](../figures/WP0/WP0_protocol_heterogeneity.svg)

Measured on **all** trials, not just correct ones — a level that exists but is
never performed correctly is a balance problem, whereas a level never presented
is a design difference, and only the second makes a predictor group degenerate.

1. **Monkey Y ran backward-step pursuit only.** `jump = -1` on 100% of pursuit
   trials in **all 10** Y sessions (e.g. 2230/2230 on `Ya_250429_s385`). So
   `jump` and `step_direction` are **degenerate for Monkey Y**, exactly as
   `magnitude` is. PLAN WP4 step 4 anticipates only `magnitude`; this doubles
   the problem and it must be handled the same way (zero-width or dropped for Y,
   without disturbing group indexing for S).
2. **`fef/config.py` has Monkey Y's ramp speed wrong.** `MONKEY_CONDITIONS`
   says `"Y": {"ramp_speed_dps": (10.0,)}`. Measured: **15 deg/s in all 10 Y
   sessions**, never 10. Eccentricity (10 deg) is correct.
3. **Monkey S is not homogeneous either.** The step-direction ratio splits the
   animal into two protocol eras: `0136a`-`0141a` at ~50/50 forward/backward,
   and `0142a`-`0160a` at **~25% forward**. `PURSUIT_JUMP_KEEP`'s comment
   ("the same ~50/50 split in every session") holds only for the first six.
4. **Two Monkey S sessions have non-standard magnitude levels.** `0142a` pursuit
   ramps are **{15, 20}** deg/s, not {10, 20}; `0147a` saccade eccentricities are
   **{10, 15, 20}** — three levels, not two. So `magnitude`'s levels are not
   universal even within Monkey S, and `MONKEY_CONDITIONS['S']` is wrong for
   both.

---

## Result 7 — trial counts make some sessions marginal

![correct trials](../figures/WP0/WP0_correct_trials.svg)

Monkey S is uniform and healthy: 320-640 correct saccade trials
(83-93% correct) and 641-1669 correct pursuit (79-91%).

Monkey Y is neither:

- **saccade-poor** — 7 of 10 sessions have <=200 correct saccade trials, i.e.
  <=25 per direction. `Ya_250429_s385` and `Ya_250430_s386` have **96** (12 per
  direction), and `Ya_250429_s385` is a **DEV4 session**.
- **highly variable pursuit accuracy** — 12.8% (`Ya_250430_s386`, 355/2778) to
  76.6%. `Ya_250522_s399` gets 303 correct pursuit trials from 2214 (13.7%),
  spread over three blocks.
- **inverted in two sessions** — `Ya_250520_s397` has 1405 correct saccade and
  240 correct pursuit, the opposite of every other session.

This bites hardest through `EQUALIZE_CONTEXTS = True`, which caps both tasks at
the per-direction minimum: a session with 12 correct saccade trials per direction
caps its 1708 pursuit trials down to match. **WP1 should carry a per-session
viability flag, and WP2/WP3 should state which sessions clear a per-direction
floor** rather than discovering it at fit time (S8).

---

## Result 8 — repeated blocks: 4 sessions, not 2, and all decode distinctly

`fef/config.py::REPEATED_BLOCK_SESSIONS` lists `0146a` and `0147a`. Measured:

| session | blocks | distinct? |
|---|---|---|
| `0145a` | mdir1 + mdir2 + purs1 + purs2 | yes |
| `0146a` | mdir1 + mdir2 + purs1 + purs2 | yes |
| `0147a` | mdir1 + mdir2 + purs1 | yes |
| `Ya_250522_s399` | purs1 + **purs2 + purs3** | yes |

`0145a` and `Ya_250522_s399` are new; the latter is the first **three-way**
repeat in the dataset. The three MCOS witnesses resolve every one — each repeated
block decodes to a distinct (trial count, angle sequence) fingerprint, so none is
the same table read twice. **This is the check that prevents reading the
photodiode trace as `eyePos`, and it passes on all 26 sessions.**

The config constant and the time-vs-task decorrelation argument attached to it
(0146a 0.821 → 0.512) need extending to the two new sessions.

---

## Result 9 — column universality across both monkeys

Checked against `0136a` (44 `mdir1` columns, 41 `purs1`). Only two columns are
ever missing:

- **`spiketimes_2`** — absent in exactly the 4 single-probe Y sessions.
  Expected: there is no second probe.
- **`STIM8_ON`** — absent in 6 sessions: `0142a`, `0143a`, `0149a`, `0160a`,
  `Ya_250520_s397`, `Ya_250619_s412`. `docs/02_DATA_LAYOUT.md` lists only three
  of these; the Monkey-Y cases were never checked. **Unused**, but the doc
  should be corrected.

No other column differs anywhere, in either animal. Column universality holds.

---

## The 26-session table

Trials pooled over repeated blocks. "fwd-step %" is over all pursuit trials.

| session | monkey | probes | units/probe | sac cor/tot | pur cor/tot | blocks | ecc (deg) | ramp (deg/s) | fwd-step % |
|---|---|---|---|---|---|---|---|---|---|
| 0136a | S | 2 | 366 + 414 | 400/432 | 1330/1467 | mdir1+purs1 | 10/20 | 10/20 | 50 |
| 0137a | S | 2 | 498 + 408 | 400/455 | 1504/1769 | mdir1+purs1 | 10/20 | 10/20 | 51 |
| 0138a | S | 2 | 383 + 516 | 400/448 | 1312/1552 | mdir1+purs1 | 10/20 | 10/20 | 52 |
| 0139a | S | 2 | 775 + 1316 | 400/450 | 1537/1883 | mdir1+purs1 | 10/20 | 10/20 | 50 |
| 0140a | S | 2 | **128** + 420 | 400/431 | 1600/1849 | mdir1+purs1 | 10/20 | 10/20 | 51 |
| 0141a | S | 2 | 755 + 1158 | 400/437 | 1440/1725 | mdir1+purs1 | 10/20 | 10/20 | 52 |
| 0142a | S | 2 | 589 + 1151 | 400/446 | 1669/1902 | mdir1+purs1 | 10/20 | **15/20** | 25 |
| 0143a | S | 2 | 512 + 1085 | 400/441 | 1280/1570 | mdir1+purs1 | 10/20 | 10/20 | 24 |
| 0144a | S | 2 | 621 + 1001 | 400/457 | 1177/1481 | mdir1+purs1 | 10/20 | 10/20 | 26 |
| 0145a | S | 2 | 721 + 1202 | 640/738 | 1280/1517 | **mdir1+mdir2+purs1+purs2** | 10/20 | 10/20 | 25 |
| 0146a | S | 2 | 654 + 423 | 480/550 | 1280/1435 | **mdir1+mdir2+purs1+purs2** | 10/20 | 10/20 | 25 |
| 0147a | S | 2 | 237 + 406 | 635/761 | 641/797 | **mdir1+mdir2+purs1** | **10/15/20** | 10/20 | 25 |
| 0149a | S | 2 | 876 + 963 | 400/457 | 1280/1470 | mdir1+purs1 | 10/20 | 10/20 | 26 |
| 0158a | S | 2 | 1365 + **1656** | 320/367 | 1164/1472 | mdir1+purs1 | 10/20 | 10/20 | 26 |
| 0159a | S | 2 | 1250 + 1319 | 400/440 | 1104/1254 | mdir1+purs1 | 10/20 | 10/20 | 25 |
| 0160a | S | 2 | 336 + 400 | 320/348 | 1184/1441 | mdir1+purs1 | 10/20 | 10/20 | 26 |
| 250429_s385 | Y | **1** | 293 | **96**/160 | 1708/2230 | mdir1+purs1 | 10 | 15 | **0** |
| 250430_s386 | Y | **1** | 545 | **96**/154 | **355**/2778 | mdir1+purs1 | 10 | 15 | **0** |
| 250506_s390 | Y | **1** | 749 | 104/178 | 864/1916 | mdir1+purs1 | 10 | 15 | **0** |
| 250514_s394 | Y | **1** | 1087 | 120/194 | 755/2440 | mdir1+purs1 | 10 | 15 | **0** |
| 250515_s395 | Y | 2 | 953 + 973 | 152/200 | 506/2207 | mdir1+purs1 | 10 | 15 | **0** |
| 250520_s397 | Y | 2 | 824 + 780 | 1405/2274 | 240/324 | mdir1+purs1 | 10 | 15 | **0** |
| 250522_s399 | Y | 2 | 1258 + 765 | 200/372 | **303**/2214 | **mdir1+purs1+purs2+purs3** | 10 | 15 | **0** |
| 250609_s405 | Y | 2 | 569 + 1238 | 166/802 | 1056/1491 | mdir1+purs1 | 10 | 15 | **0** |
| 250619_s412 | Y | 2 | 702 + 988 | 1008/1792 | 708/1827 | mdir1+purs1 | 10 | 15 | **0** |
| 250721_s422 | Y | 2 | 637 + 1066 | 400/677 | 665/1901 | mdir1+purs1 | 10 | 15 | **0** |

Every session also carries an `rfmp1` RF-mapping block (`Ya_250520_s397` has
`rfmp1` + `rfmp2`), deferred to WP14.

---

## Tests

```
125 passed in 723.18s (0:12:03)
```

**125 passed, 0 failed, 0 skipped.** The suite is 20 `test_tuning`, 82
`test_matio` (3 tests parametrized over all 26 sessions, 1 over the 2
repeated-block sessions, 2 fixed) and 23 `test_converter`. The gate is the
**zero skips**: a skip would mean the discovery glob is pointing where the data
is not, which is how 23 data-dependent tests passed vacuously in v1. The ported
suite globs `fef.config.SESSIONS_DIR` and nothing else — v1's repo fallback is
removed.

`tests/test_tuning.py` was **never collectable** before this session: it did
`import tuning as T`, which no path resolves. It has never run. Repointed at
`fef.readout.tuning`; all 20 pass.

**Two assertions were re-pinned to the new export**, with the old value recorded
in the docstring: `test_unit_counts` (374/430 → 366/414) and `test_trial_schema`
(374 → 366 columns). Pinning them to a number that can no longer be true would
make a permanently-red test that gets ignored; pinning them to the measured value
keeps them able to catch the *next* export change. Everything they assert is
otherwise unchanged.

### Dropped, and why (S8)

**9 predictor-contract tests were not ported** from v1's `test_converter.py`:
`test_predictor_info_contract`, `test_design_matrix_full_rank`,
`test_no_predictor_aliases_context`, `test_shared_groups_live_in_both_tasks`,
`test_design_is_full_rank`, `test_additions_keep_design_full_rank`,
`test_additions_do_not_alias_context`,
`test_additions_are_shared_or_cleanly_task_specific`,
`test_step_direction_only_changes_target_locked_columns`.

They import `nhp.predictors`, which pulls in `core.predictor_builder` from the
mouse repo. That module is **WP4's** port, and the design QC they check (full
rank, conditioning, `ctx_main` aliasing) is **WP4's own acceptance criterion**,
to be re-measured at 251 columns rather than v1's 204. They move to
`tests/test_predictors.py` in WP4. Nothing is lost; it is sequenced.

### One operational finding

Two readers of the same `.mat` on the SMB mount collide:
`BlockingIOError: [Errno 35] unable to lock file`. The first survey run and the
first test run were concurrent and produced 2 spurious session failures and 3
spurious test failures — **all of which cleared when re-run sequentially**. This
matters for WP6: a resumable 48-probe sweep that parallelises across sessions
will hit it. Either serialise, or set `HDF5_USE_FILE_LOCKING=FALSE` (safe here —
the data is opened read-only).

---

## Result 10 — acceptance

PLAN's WP0 acceptance has three parts.

| criterion | result |
|---|---|
| All 26 sessions decode | **PASS** — 26/26, 0 failures, every block including the 10 Monkey Y sessions never previously read |
| Column universality checked across both monkeys | **PASS** — only `spiketimes_2` (structural) and `STIM8_ON` (unused) ever differ |
| Step 4 shows no material mismatch | **FAIL** — 4 material mismatches (Result 3) |
| `pytest` 0 skipped | **PASS** — 125 passed, 0 failed, **0 skipped** |

Three of four criteria pass. The one that fails is the one the gate is written
on.

> ## **GATE: FIRED**
>
> PLAN.md §WP0: *"Material mismatch → **stop and report**. Every inherited
> threshold in `fef/config.py` and `docs/` is then stale and must be re-derived
> before Phase II. Do not proceed by assuming continuity."*
>
> **Stopping here as instructed. WP1 is not started.**

---

## What needs a decision (not mine to make)

The gate's own branch is prescribed — re-derive the stale constants before
Phase II — but four items need Akhil's call:

1. **The stale-constant list in Result 3.** Which of those are re-derived *before*
   Phase II versus re-derived *as a by-product* of WP6? Most are outputs of the
   fits WP6/WP8 run anyway; only the CI/CD cuts genuinely gate WP2, and WP2
   already pre-registers them into `THRESHOLDS.json`.
2. **48 vs 52 probes.** All probe-denominator acceptance criteria need
   restating, and `DEV4`/`DEV8` need redefining — the cheapest fix is to swap the
   single-probe Y sessions for bilateral ones (`Ya_250515_s395`,
   `Ya_250520_s397`) so DEV4 is genuinely 4 probes.
3. **The ~1.8x compute overrun.** Options: accept ~38 nights; ask the Mayo lab
   for the per-unit QC table first (potentially ~2/3 of the units, and it was
   already the top deferred item); or cap units per probe by rate and log the
   truncation (S8).
4. **Whether Monkey Y is analysed alongside Monkey S at all**, given it is a
   different protocol (backward-step only, 15 deg/s, one eccentricity, 12-25
   correct saccade trials per direction in 7 of 10 sessions). Pooling was decided
   on 2026-08-03 when Y was believed to be the same task with fewer levels.
   STANDING_RULES S1.3 already requires monkey as a factor; this is a stronger
   version of the same question.

Nothing here changes the scientific question, and nothing found is a decode
failure. The loader, the witnesses, and the converter all work on all 26
sessions of the new export.
