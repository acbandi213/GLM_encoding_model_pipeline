# NHP FEF — GLM encoding model & saccade-vs-pursuit CPI

Port of the mouse-PPC GLM encoding pipeline to macaque FEF Neuropixels data
(Noneman, Lopez, Smith & Mayo), testing whether the mouse **CPI** trend appears in
FEF with **task (saccade vs pursuit) as the context axis**.

Spec: [`NHP_FEF_GLM_conversion_PLAN.md`](NHP_FEF_GLM_conversion_PLAN.md).
This README records what was **verified** and where the implementation **deviates**
from that plan.

---

> ## ⚠️ READ FIRST — the v1 CPI result is an artifact
>
> The first full fit (`0136a_lFEF`, 374 units) produced **`|CPI|` median 0.99999975**
> and 28 of 35 responsive units labelled CD. That is **not** a finding of
> task-specific coding. It is the ratio edge effect: the GLM explained saccade
> trials but **essentially nothing on pursuit** —
>
> | | median | > 0.05 | > 0.1 | max |
> |---|---|---|---|---|
> | `FDE_full` | 0.036 | 147/374 | 35/374 | 0.351 |
> | `FDE_saccade` | 0.016 | 95/374 | 23/374 | 0.273 |
> | **`FDE_pursuit`** | **0.000** | **5/374** | **0/374** | 0.099 |
>
> 270/374 units have `FDE_pursuit` **exactly 0**, so CPI collapses to +1 by
> construction. Applying the artifact guard, **only 2 of the 28 CD units survive**.
>
> **The cause is the design matrix, not the data.** The pursuit data carries
> direction tuning nearly as strong as saccade (selectivity index median 0.234 vs
> 0.272; 60% vs 65% above 0.2). Two concrete defects, both now fixed behind
> `config.INCLUDE_SUSTAINED` / `INCLUDE_SIGNED_VELOCITY` (default on):
>
> 1. **Coverage.** Event kernels are short (`movement` spans [−150, +450] ms) but
>    pursuit is a sustained ramp from onset (bin ~30) to reward (bin ~145).
>    **28% of pursuit bins carried < 2% of peak event/direction energy** (7% for
>    saccade) — most of the pursuit epoch had no predictor at all. Adding a long
>    sustained basis × direction takes that from 28% → **1%**.
> 2. **No signed velocity.** The `eye` group held position plus *unsigned* speed
>    and acceleration magnitudes. Smooth-pursuit neurons encode the **direction**
>    of eye velocity, which no column represented. Added `eye_vx`, `eye_vy`.
>
> Validated A/B on a matched trial+unit subset (`tests/ab_pursuit_design.py`):
> pursuit FDE median **0.0050 → 0.0110** (improved for 22/30 units, units above
> 0.02 went 5 → 9) with saccade **unchanged** (0.0132 → 0.0131) — a targeted gain,
> not extra capacity. Design stays full rank (154/154).
>
> ### And the responsiveness gate was itself invalid
>
> An adversarial review (8 confirmed findings from 18 raised) caught a second,
> independent bug in the same result. `FDE_full` and the per-task FDEs **use
> different nulls**: `FDE_full` is scored against the grand mean across both
> tasks, each per-task FDE against that task's own mean. So a unit whose only
> property is a saccade-vs-pursuit *rate difference* is well explained by the
> pooled model — the design has an explicit `ctx_main` task indicator — and
> clears `FDE_full > 0.1` while contributing nothing within either task:
>
> ```
> FDE_full = 0.14–0.28,  FDE_saccade = 0.000,  FDE_pursuit = 0.000
>   ->  CPI = 0/(0+EPS) = 0  ->  labelled "CI" (context-INVARIANT)
> ```
>
> That is backwards: a maximally task-**dependent** unit lands in the
> context-**invariant** bucket — the very number compared against the mouse 62.5%
> CI reference. **All 4 of the v1 "CI" units were exactly this artifact.**
>
> `classify` now additionally requires real per-task signal in **both** tasks
> (`require_task_signal=True`). Re-scoring v1 lFEF under the corrected gate:
>
> | gate | passing | CI | Int | CD | \|CPI\| median |
> |---|---|---|---|---|---|
> | pooled only (buggy) | 35/374 | 4 (11%) | 3 (9%) | 28 (80%) | 1.000 |
> | **corrected** | **5/374** | 0 | 3 | 2 | 0.655 |
>
> ### It replicates on the other hemisphere
>
> `0136a_rFEF` (430 units, independent probe, same v1 design) fails the same way:
>
> | | lFEF (374) | rFEF (430) |
> |---|---|---|
> | `FDE_pursuit` median | 0.000 | 0.000 |
> | units with `FDE_pursuit` exactly 0 | 270/374 | 327/430 |
> | units with `FDE_pursuit` > 0.1 | 0 | 1 |
> | **passing the corrected gate** | **5/374** | **2/430** |
>
> **Status: 7 interpretable units out of 804 across both hemispheres — not a
> finding, a systematic failure of the v1 design.** Re-run with v1.1 before
> reading any CPI number. `cpi_units_v1.csv` is kept for the record and should
> not be interpreted.

## ⚠️ 10 ms binning is the dominant limitation — bigger than the design fix

Measured with `tests/bin_size_sweep.py` (same trials, same 25 units, v1.1 design
held fixed, only `BIN_MS` varied):

| bin | bins/trial | empty bins | spikes/bin | `FDE_full` | `FDE_sac` | `FDE_pur` | signal in **both** tasks | passing full gate |
|---|---|---|---|---|---|---|---|---|
| 10 ms | 170 | 84.4% | 0.171 | 0.032 | 0.012 | 0.009 | 3/25 | 0/25 |
| **25 ms** | 68 | 67.2% | 0.428 | 0.062 | 0.022 | **0.017** | **9/25** | 2/25 |
| 50 ms | 34 | 52.1% | 0.856 | **0.084** | **0.041** | 0.016 | 10/25 | **5/25** |

At 10 ms the mean rate (5.1 Hz) puts 0.05 spikes in a bin and ~85% of bins are
empty, so there is very little Poisson deviance for *any* model to explain — FDE
is floored by the binning, not by the design. Going to 25 ms **doubles pursuit
FDE and triples the number of units with real signal in both tasks**; 50 ms
roughly doubles saccade FDE again.

Note `FDE_pursuit` peaks at 25 ms and dips slightly at 50 ms while `FDE_saccade`
keeps climbing — consistent with pursuit carrying faster within-trial structure
that 50 ms starts to blur. Since CPI needs *both* tasks, **25 ms is the
recommended default**; 50 ms maximises the pooled gate but buys that with
saccade only.

The plan set ~10 ms as a default, not a requirement. Run with `--bin-ms 25`.
Kernels span 400–600 ms, so 25 ms bins remain comfortably time-resolved, and the
fit is ~2.5x cheaper.

### Confirmed at full scale: the design fix alone is not enough at 10 ms

Full `0136a_lFEF` fits, 374 units, design varied at fixed 10 ms binning:

| config | `FDE_full` | `FDE_sac` | `FDE_pur` | units `FDE_pur` > 0.05 | units `FDE_pur` = 0 | signal in both | passing gate |
|---|---|---|---|---|---|---|---|
| v1 @ 10 ms | 0.036 | 0.016 | **0.000** | 5 | 270/374 | 18 | 5 |
| v1.1 @ 10 ms | 0.039 | 0.020 | **0.000** | 10 | 240/374 | 35 | 7 |

The design fix is real and does what it was meant to — it doubles the units with
usable pursuit FDE, cuts the exactly-zero pursuit units by 30, and nearly doubles
the units with signal in both tasks — but **median `FDE_pursuit` is still 0.000**.
At 10 ms the binning floor dominates and no amount of design work escapes it.
Both levers are needed; binning is the larger one.

## Shared predictors across both tasks (the mouse-design principle)

CPI compares held-out FDE between two tasks, so the two tasks must be given the
**same explanatory power** — exactly as the mouse design does (visual and audio
get matched `*_context_pos` / `*_stim_pos` sets). The NHP design had drifted from
that: three groups were task-asymmetric.

| group | problem |
|---|---|
| `go` (4 cols) | dead on **every** pursuit trial (pursuit FIX_OFF coincides with target onset) |
| `reward` | 1 basis fell past the end of the pursuit window at a 500 ms span |
| `task_nuisance` (3) | `delay_boxcar` + `saccade_distance` saccade-only; `pursuit_speed` pursuit-only |

Net: **saccade trials could draw on 6 more live predictors than pursuit**,
structurally inflating `FDE_saccade` in the same direction as the confound. The
`SHARED_PREDICTORS_ONLY` default now drops `go` and `task_nuisance` and narrows
the reward window, leaving **177 columns, zero dead in either task** (verified by
`test_shared_design_is_symmetric`). The effect on the fit asymmetry was small
(1.19x -> 1.17x on a subset) — the firing-rate difference below dominates — but
it removes a real bias by construction rather than hoping the lasso handles it.

See `figures/design_vs_behaviour.png` (built by `python -m nhp.plot_design`):
behaviour on top, one row per predictor group, spikes at the bottom, for 3
saccade + 3 pursuit trials. The `context` row makes the symmetry visible — its
`ctx_main` band is solid red on saccade, solid blue on pursuit (sum coding), and
every column below exists in both.

## ⚠️ The 25 ms CPI works — but is confounded by residual fit asymmetry

At 25 ms with the v1.1 design the measurement finally functions: `0136a_lFEF`
gives **45 gated units with zero edge artifacts** (vs 5 for v1), `FDE_saccade`
median 0.119 and `FDE_pursuit` 0.049 among them.

| config (lFEF, 374 units) | `FDE_full` | `FDE_sac` | `FDE_pur` | signal in both | passing gate |
|---|---|---|---|---|---|
| v1 @ 10 ms | 0.036 | 0.016 | 0.000 | 18 | 5 |
| v1.1 @ 10 ms | 0.039 | 0.020 | 0.000 | 35 | 7 |
| **v1.1 @ 25 ms** | **0.070** | **0.039** | 0.000 | **93** | **45** |

**Do not read the CPI off that directly.** The naive number is `|CPI|` median
0.432 against the mouse 0.226, which reads as "FEF is markedly more
task-specific." It is not: among the gated units the model still fits saccade
**2.42x better** than pursuit, and CPI is a ratio of exactly those two
quantities. The signed CPI is +0.432 with 39/45 units saccade-preferring
(Wilcoxon p = 1.4e-10) — a systematic bias, not a symmetric split.

Raising the pursuit floor shrinks the asymmetry, and the effect **collapses
monotonically with it — independently on both probes** (804 units, 65 gated):

| pursuit floor | n | `FDE_sac`/`FDE_pur` | signed CPI | \|CPI\| | % sac-preferring | Wilcoxon p |
|---|---|---|---|---|---|---|
| 0.02 | 65 | 2.18x | **+0.432** | 0.432 | 82% | 2.3e-10 |
| 0.04 | 44 | 1.71x | +0.333 | 0.333 | 73% | 3.9e-07 |
| 0.06 | 29 | 1.74x | +0.200 | 0.200 | 62% | 9.8e-04 |
| **0.08** | **21** | 1.70x | **−0.003** | **0.160** | **48%** | **0.13 (n.s.)** |
| 0.10 | 8 | 0.90x | −0.040 | 0.054 | 25% | 0.64 (n.s.) |

Per probe, same monotonic collapse from independent recordings:

| | floor 0.02 | -> floor 0.08 |
|---|---|---|
| lFEF (45 gated) | +0.432, 87% sac | −0.056, 44% sac |
| rFEF (20 gated) | +0.397, 70% sac | +0.039, 50% sac |

Once the model explains both tasks comparably the saccade preference lands
exactly at chance (48%, p = 0.13) and `|CPI|` falls to 0.160 — *below* the mouse
0.226. The naive reading is therefore not merely overstated, it points the
**wrong way**.

### Tentative result

**FEF's saccade-vs-pursuit code looks at least as context-invariant as mouse
PPC's visual-vs-audio code, and probably more so** — i.e. a relatively abstract
oculomotor code, consistent across two independent probes.

Hold it loosely: n = 21 at the controlled floor, one session, and selection is
unmatched (the mouse reference keeps 40.6% of neurons, this keeps 8%; matching
the mouse to that fraction by `fde_base` moves its `|CPI|` to 0.143, which
narrows the gap). The residual `FDE_sac`/`FDE_pur` ratio is still 1.70 even at
the controlled floor.

The blocker is singular and well defined: **get `FDE_pursuit` comparable to
`FDE_saccade` for more units.** Until then CPI partly measures which task the
model fits better.

### Why more predictors have not closed it — the deficit is largely SNR

Three separate predictor additions (sustained bases, signed velocity, then
catch-up saccades + eye lags) each helped saccade more than pursuit or left
pursuit flat. The reason is not a missing regressor:

* **FEF fires 2.14x less during pursuit** — 0.192 vs 0.090 spikes/bin at 25 ms.
* Among units with signal in both tasks, the per-unit rate ratio (median 1.91x)
  almost exactly matches the FDE ratio (2.05x), correlated across units
  (Spearman rho = +0.28, p = 0.007).

Fewer spikes/bin means less explainable Poisson deviance — the same mechanism as
the binning result (which gave a 3x effect). Adding predictors cannot manufacture
deviance that the spike count does not contain. This is why **more sessions** is
the top lever: it raises the effective spike count AND supplies rate-matched
units for the clean test below.

Two things this session could NOT resolve, both n-limited:

* Within gated units the rate ratio does **not** predict CPI (rho = +0.16,
  p = 0.31), and only 2 gated units are rate-matched — so "CPI reads the rate
  difference" vs "CPI reads coding" cannot be separated here.
* The catch-up-saccade A/B (`tests/ab_catchup_lags.py`) ran on 4-5 gated units.
  Model-free, catch-up saccades modulate units only weakly and *less* in pursuit
  (median 0.35 vs 0.57 in the saccade task; primary movement is 1.00-1.69), so a
  shared kernel fits the saccade task better — the observed result. The kernels
  are kept (near-orthogonal, correct physiology) but flagged as not the fix.

Remaining levers, in order: **more sessions**; retinal-slip and velocity x
direction pursuit regressors tested *against* the rate hypothesis, not assumed
structural; 50 ms bins for saccade-side headroom.

Reproduce with `tests/ab_pursuit_design.py` and `tests/bin_size_sweep.py`; the
floor sweep is the analysis above over `results/scrappy/0136a_cpi_units.csv`.

## The measurement

One pooled Poisson GLM per neuron over both tasks; held-out deviance evaluated
separately per task:

```
CPI = (FDE_saccade − FDE_pursuit) / (FDE_saccade + FDE_pursuit)
```

`|CPI| ≈ 0` → abstract / context-invariant oculomotor code.
`|CPI| ≈ 1` → task-specific.

Saccade trials are labelled `context = 1` and pursuit `context = 2`, so the
existing mouse `vis_aud_ci` computation *is* this CPI with no new maths. It is
reported as `sac_pur_cpi`.

## Quick start

```bash
cd NHP_FEF
python -m pytest tests/ -q                       # 18 converter/contract tests
python tests/smoke_end_to_end.py                 # full path on a subset (~2 min)
python -m nhp.run_session <session.mat> --probe 0   # production fit (hours — see Cost)
python -m nhp.run_all_sessions                   # batch every session x probe
```

Then work through `notebooks/01_convert_and_inspect.ipynb` (alignment + tuning
control) and `notebooks/02_glm_and_cpi.ipynb` (FDE, CPI, validation gates).

---

## Deviations from the plan — read these

### 1. No MATLAB export is needed (plan §8 Step 1a)

The plan assumed `matlab/export_nhp_tables.m` would be run once to flatten the
MCOS-encoded `tbl` objects, because they are not readable by `h5py`/`scipy`.

**MATLAB is not installed on this machine.** Rather than fall back to the plan's
raw-event-code reconstruction (flagged there as "more code, more alignment
risk"), `nhp/matio.py` decodes the MCOS tables directly out of the v7.3 `.mat`:
the variable names and column data are stored as ordinary HDF5 cell arrays under
`/#subsystem#/MCOS`, and tables are located structurally by matching arity and
row count rather than by hard-coded indices.

This is **better than the intended path**, not merely equivalent: we read the
authors' own processed columns (`eyePos` in degrees, `saccadeOnset`,
`pursuitOnset`, `TARG_ON`, …) instead of re-deriving event times from event codes
and uncalibrated eye traces. The MATLAB script is kept as an independent
cross-check and as a fallback for future files.

### 2. `jump` has no 0 level

`data_format_notes.txt` documents `jump` as `-1 backward / 0 none / +1 forward`.
In `kendra_scrappy_0136a` the only values present are **−1 and +1**. The
`jump == -1` filter therefore keeps ~half the pursuit trials, not a third.

### 3. `result` is a label string, not the numeric code

The plan's open item asked for the correct-trial categorical string. It is
`'CORRECT'` (the numeric `150` lives in `dat.result`, not in `tbl`). Category
sets: saccade `{CORRECT, BROKE_FIX, BROKE_TARG, NO_CHOICE}`, pursuit adds
`{BROKE_PURSUIT, IGNORED}`.

### 4. CV balancing extended (plan §10 "CV note")

`fit_glm_single_session` balanced trials on binary `choice` (mouse L/R). FEF has
no binary choice, so it was given two new **backwards-compatible** parameters —
`balance_key` / `balance_levels`, defaulting to the exact previous behaviour —
and the NHP path passes `balance_key='trial_type'` to equalise all **8
directions within each task**. Mouse results are unaffected.

### 5. No separate go-cue kernel for pursuit

In step-ramp pursuit `FIX_OFF` coincides with `PURSUIT_TARG_ON` (both medians
1019 ms), so a pursuit go kernel would be collinear with the target kernel. The
`go` group is populated on saccade trials only.

### 6. Task-nuisance regressors are centred within their own task

`saccade_distance` / `pursuit_speed` / `delay_boxcar` are nonzero only on their
own task, which initially made them near-copies of the task indicator
(`r = 0.92` between `saccade_distance` and `ctx_main`). Left uncorrected,
`task_nuisance` would compete with `context` for exactly the variance CPI is read
off. They are now centred within their own support, giving `r ≈ 0` (the same
treatment `add_coupling_predictor` applies to context-masked coupling columns).
Peak column collinearity fell from 0.92 to 0.74.

### 7. Reward falls outside the window on 1% of saccade trials

With the window `target_on + [−200, +1500] ms`, reward lands past the end on
4/397 saccade trials and 0 pursuit trials; their reward kernel is legitimately
all-zero. Widening the window to cover them would cost ~18% more compute for 1%
of trials. Guarded by `test_reward_mostly_inside_window`.

---

## Verified data facts (`kendra_scrappy_0136a`)

| | saccade (`mdir1`) | pursuit (`purs1`) |
|---|---|---|
| trials | 432 → **400 correct** | 1467 → 1330 correct → **661** (`jump == −1`) |
| directions | 8, exactly **50 each** | 8, 82–84 each |
| conditions | eccentricity 10° / 20° | speed 10 / 20 °/s |
| target onset | 533 ms | 1019 ms |
| go cue | 1360 ms | 1019 ms (= target) |
| movement onset | 1562 ms (**200 ms after go**) | 1118 ms (**97 ms after target**) |
| reward | 1789 ms | 2270 ms |
| mean rate | 7.7 Hz | 3.6 Hz |

* Probes: `lFEF` (374 units, 7.2 mm) and `rFEF` (430 units, 9.8 mm), bilateral,
  same unit index across blocks. Each probe is fit as its own population.
* `eyePos` confirmed **in degrees**: measured saccade amplitudes 10.45° / 19.51°
  against commanded 10° / 20°, direction error median 2.1°, peak speeds
  485–840 °/s.
* Direction-tuning positive control passes: selectivity index median 0.275,
  65% of units above 0.2.

## Adversarial code review

18 candidate defects were raised across six independent dimensions and each was
verified refute-by-default; 8 survived and are fixed. Beyond the two scientific
bugs above:

| | fix |
|---|---|
| **Silent units decoded as 2 fabricated spikes.** MATLAB stores `[]` in a cell as a uint64 dataset holding the array's *dimensions* (`[1,0]`) tagged `MATLAB_empty=1`, not as a zero-length dataset. Reading it naively gave every silent unit "spikes" at t = 0 and 1 ms — 64/374 units in trial 0 alone, 128 fabricated spikes per trial. | `_is_empty_cell` checks the attribute. *No effect on fitted results*: those times fall before the earliest window start (173 ms) and were discarded by `_bin_spikes` — but it would corrupt counts on any session with an earlier target onset. |
| **MCOS tables were bound by row count alone.** The per-unit sorting tables (374, 430 rows) live in the same MCOS array as the trial tables (432, 1467, 314); mdir1 clears the 430-unit table by *two rows*. On a collision the index-gap tie-break deterministically returned the wrong table and the caller died much later with a bare `KeyError('result')`. | `_find_table` now requires the block's own columns and *raises* on genuine ambiguity instead of guessing. |
| **The back-compat test never executed the code it guarded.** It reimplemented both the old and new balancing blocks locally and compared the reimplementations — it still passed with the real balancing block stubbed to raise. | Rewritten to run the real `fit_glm_single_session` with only the GLM stubbed, plus a meta-test proving the assertions fail when the balancer is broken. |
| **The tuning positive control was alignment-blind.** Whole-trial mean rates barely move when the window shifts, so it could not detect the misalignment it is documented to catch. | `direction_tuning(around=...)` adds event-locked windows; new tests check the index beats its own shuffle null *and* degrades when the anchor is wrecked. |

Ten findings were refuted on inspection and no change was made — including
claims that the smoke test's CPI assertions cannot fail, that within-task
centering leaves `delay_boxcar` collinear, and that `BASE_DATA_PATH` rebinding
leaks across processes.

## Answers to the plan's open items (§16)

| open item | answer |
|---|---|
| exact `result` string for "correct" | **`'CORRECT'`**. Full sets: saccade `{CORRECT, BROKE_FIX, BROKE_TARG, NO_CHOICE}`; pursuit adds `{BROKE_PURSUIT, IGNORED}`. |
| `BIN_MS` and window bounds | `BIN_MS = 10`; window `target_on + [−200, +1500] ms` (170 bins). Set from the measured event times — it covers baseline→reward for both tasks with margin. |
| direction harmonic order | 2 (`cos θ, sin θ, cos 2θ, sin 2θ`); design matrix is full rank at that order. |
| keep both pursuit speeds? | **Keep both.** They are near-balanced after filtering (332 × 20 °/s, 329 × 10 °/s) and `speed` enters as a nuisance regressor, so no subsetting is needed. |
| λ path hard-coded to calcium scale? | **No.** `lambda_series = 10^linspace(−1,−5,5)` is set inside `fit_glm_single_session` independent of Y scale, and λ is selected per neuron by CV deviance. It fits raw counts without change — though λ0 does not converge within the 5000-iteration cap from a cold start (see Cost). |

## Pipeline reuse

`stack_design_matrices → prepare_features_for_glm → fit_glm_single_session` are
reused unchanged. `NHPPredictorBuilder` returns the same
`(design_matrices, names, predictor_info)` contract as the mouse
`generate_predictors`, with contiguous ascending group ranges covering every
column — required by the group lasso.

**Scaling.** The mouse path applies `Y_SCALE = 10` and `Y_SMOOTH_SIGMA = 5`
(calcium-specific) *inside* `open_glm_stacked_data`. The NHP runner goes straight
from `stack_design_matrices` (which returns raw Y) into the fit and never calls
that loader, so neither transform is applied — the Poisson GLM sees raw binned
spike counts. Asserted by `_check_raw_counts`.

**Results root.** `session_pipeline.BASE_DATA_PATH` is rebound at runtime to
`NHP_FEF/results/` (it is read as a module global at call time), so the mouse
data volume is never touched.

## Design matrix (112 predictors, full rank)

| group | cols | |
|---|---|---|
| `target` | 6 | raised cosines after target onset |
| `movement` | 6 | raised cosines around movement onset |
| `go` | 4 | after go cue (saccade only) |
| `reward` | 4 | after reward |
| `direction` | 48 | `[cos θ, sin θ, cos 2θ, sin 2θ]` × target/movement kernels |
| `context` | 13 | task indicator × (1, target, movement) |
| `context_direction` | 24 | task × direction harmonics × movement |
| `eye` | 4 | position h/v, speed, acceleration |
| `task_nuisance` | 3 | delay boxcar, pursuit speed, saccade eccentricity |

No intercept column (`GLM_CV` fits `w0` per neuron). **Coupling is deferred to
v2** per the plan.

---

## Cost

No GPU is available (TF 2.16.1, `list_physical_devices('GPU')` is empty), so the
fit runs on CPU at **~0.19 s/iteration** for 374 units × 123,590 training frames
× 112 features.

Measured convergence on `0136a_lFEF` — the warm start dominates, so the naive
`5 lambdas × 3 folds × 5000 iters` worst case (~4 h) does **not** materialise:

| fold | λ0 | λ1 | λ2 | λ3 | λ4 |
|---|---|---|---|---|---|
| 0 (cold) | 5000 *(cap, no conv.)* | 2300 | 400 | 300 | 100 |
| 1 (warm) | 400 | … | | | |

Only the very first lambda of the first fold is expensive; everything after it
warm-starts. Budget **~40 min per probe**, not hours.

That λ0 fold-0 cap is worth knowing about but is not a correctness problem: λ0 is
the *most* regularised model in the series, so its weights are near zero anyway
and per-neuron model selection almost never picks it.

Levers if it still needs to be faster, in order of value per unit of fidelity
lost:

* `--bin-ms 20` — halves the frame count (the plan's 10 ms was a default, not a
  requirement); kernels span 400–600 ms so 20 ms bins remain time-resolved.
* Narrow `WIN_PRE_MS` / `WIN_POST_MS`.
* Install `tensorflow-metal` for Apple-Silicon GPU acceleration (changes the
  environment, so not done here).

## Two caveats that decide how the result should be read

### `|CPI|` saturates at ±1 when one task's FDE is clipped (validation gate 3)

`fit_glm_single_session` clips every per-context FDE at 0. So whenever the model
fails to beat the null in one task, that FDE is exactly 0 and

```
CPI = (f − 0) / (f + 0) = ±1     for any f, however small
```

A unit with `FDE_saccade = 0.004`, `FDE_pursuit = 0` scores `|CPI| = 1.0` —
maximally "task-specific" — on essentially no explained deviance. That is an
edge effect of the ratio, not task-specific coding, and it is the same caveat
as the mouse analysis. It was **pervasive in the smoke run**.

Every row carries `cpi_edge_artifact` and `cd_credible`; `nhp.cpi.summarise`
reports CD both raw and guarded, and notebook 02 gate 3 plots the joint
`(FDE_saccade, FDE_pursuit)`. **Only quote the guarded CD count.**

### The responsiveness threshold is inherited from calcium and may not transfer

`RESP_THRESHOLD = 0.1` on `FDE_full` comes from the mouse analysis, where Y was
`×10`-scaled and Gaussian-smoothed deconvolved calcium. Raw 10 ms spike counts
are ~95% zeros, so Poisson deviance is much harder to explain and FDE is
systematically lower — the *same absolute cut can select almost no units*, which
would make the comparison vacuous rather than negative.

`nhp.cpi.suggest_threshold` computes a **percentile-matched** cut instead
(mouse called 40.6% of neurons responsive), and notebook 02 falls back to it
automatically when the absolute cut selects nothing. Report both.

### Mouse PPC reference (the comparison target)

From `analysis/split_coupling_neurons.csv`, restricted to `is_responsive`
(`fde_base > 0.1`): **25,406 / 62,519** neurons responsive, `|CPI|` median
**0.226**, and

| class | mouse PPC |
|---|---|
| CI (`\|CPI\| < 0.33`) | 62.5% |
| Int | 19.9% |
| CD (`\|CPI\| ≥ 0.67`) | 17.6% |

The headline question is whether FEF's saccade-vs-pursuit distribution is *more*
CI-dominated than this (a more abstract, task-general oculomotor code) or less.

## Layout

```
NHP_FEF/
  nhp/
    matio.py            MCOS .mat reader (replaces the MATLAB export)
    config.py           paths, binning, window, filters, thresholds
    convert.py          NHPSessionConverter -> glm_data_dict
    predictors.py       NHPPredictorBuilder -> (dm, names, pinfo)
    train.py            NHPGLMRunner: fit + CPI + unit table
    run_session.py      one session -> per-unit CPI table
    run_all_sessions.py batch + aggregate
  notebooks/            01 convert & inspect, 02 GLM & CPI
  matlab/               export_nhp_tables.m (optional cross-check)
  tests/                18 pytest checks + end-to-end smoke
  results/              per-session output (BASE_DATA_PATH root)
```
