# WP1 — Epoch extraction and the trial table

> **The headline is the one Akhil predicted: 73% of task-relevant units are tuned
> in ONE task only.** Only 930 of 3,477 are tuned in both — so DGI, which needs
> variance in both arms, can see barely a quarter of the population. Restricting
> the dependence analysis to both-tuned units would have discarded three quarters
> of it.
>
> **The original WP1 acceptance criterion failed** (median probe 32.8%
> direction-tuned against a >50% bar) and was **replaced, on Akhil's call, with a
> chance-relative criterion** — because the old bar was calibrated on data
> (`0136a`, the 4th-best probe of 48) rather than on the null. Against the
> permutation null the control now **PASSES with a 2.2x margin**. Both the
> failure and the replacement are documented in Result 6; the old bar is not
> quietly deleted.

2026-08-04 · 26 sessions / 48 probes · 11,878 post-QC units · no fits.
Scripts: `wp1_extract_epochs.py`, `wp1_task_relevance.py`, `wp1_figures.py`.
Data: `model_results_v2/epochs/<session>_<hemi>.npz` (48 files),
`model_results_v2/WP1/task_relevance.csv`;
`results/WP1_task_relevance_summary.csv`.

---

## The question

Build the per-trial, per-unit table every no-GLM analysis reads, and answer the
first substantive question it can support: **how many FEF units carry direction
information in each task, and how many carry it in both?**

---

## Method

Per session × probe × task: spike counts in the visual [50,150], saccade
[−50,+50], pursuit [−50,+50] and baseline [−100,0] ms epochs; condition labels;
`movement_direction` measured from `eyePos`; unit depth and waveform width.

Counting does **not** go through `matio.trial_spiketimes` — that needs
n_trials × n_units HDF5 dereferences per probe (~750k on a large probe, over
SMB). It converts each trial's event times into the imec clock via `imec_sec` and
takes one `searchsorted` pair plus one `bincount` per epoch against the flat,
time-sorted spike train. **11 s per probe rather than tens of minutes**, and
misalignment would have shown up immediately as chance-level tuning.

Trial filter: correct only → **recording-truncation gate** (WP0.5, primary;
v1's `DROP_DEAD_TRIALS` retained as a cross-check column) → both pursuit step
directions kept. Task relevance applies Noneman's four criteria exactly as
registered in `THRESHOLDS.json` before any value was computed.

**No unit is dropped at extraction.** All 11,878 post-QC units are written with
per-task tuning flags as columns, so the bin decisions stay reversible.

---

## Result 1 — PLAN's second acceptance control was wrong, and is now corrected

PLAN read: "`movement_direction` agrees with `angle` on forward-step pursuit
trials and differs by ~180 deg on backward-step trials."

That is not the physics. In a Rashbass step-ramp the target steps *opposite* the
ramp on backward trials and then ramps **toward `angle`** — the eye moves toward
`angle` either way. Measured on `0136a` lFEF:

| step direction | n | median \|eye − `angle`\| | median \|`step_direction` − `angle`\| |
|---|---|---|---|
| forward (+1) | 337 | **2.0°** | 0° |
| backward (−1) | 341 | **1.4°** | 180° |

Saccade task, for reference: median \|eye − `angle`\| = 2.2° over 400 trials.

**Implementing PLAN as written would have flipped the direction label on every
backward-step pursuit trial — 50–75% of them — and corrupted every cross-task
comparison in the project.** PLAN is corrected with the measurement in place.

A consequence worth recording: because the eye follows `angle` to ~2°, the
commanded `angle` is the correct 8-level categorical label for both tasks, and
`movement_direction` is best used as the *validation* of that, which is how it is
used here. Binning by measured direction instead of commanded angle changes the
tuning result by nothing at all (262/366 either way; only 0.2% of trials land in
a different 45° bin).

---

## Result 2 — task relevance reproduces the paper's yield

```
post-QC units       11,878
task-relevant        3,477   (29.3%)
   paper:           11,411 -> 3,716  (32.6%)
```

Within ~3 percentage points of their yield, on three of their five QC criteria
and four of four relevance criteria, on a different session set. Combined with
WP0.5's 68.2%-vs-67% agreement, the neuron set is comparable to theirs.

**One registered prediction came true.** `THRESHOLDS.json` noted that the
cross-task baseline exclusion (>3 SD) would be largely redundant with the
truncation gate, since truncation is a known per-probe cause of exactly that
signature, and asked for the residual count. Applying truncation first, the
baseline criterion removes **7 units in the entire dataset**. It is redundant
here, and there is no second instability source to hunt.

---

## Result 3 — exclusivity dominates, 73% to 27%

![three bins](../figures/WP1/WP1_three_bins.svg)

| bin | units | % of task-relevant |
|---|---|---|
| tuned in **both** tasks | **930** | 26.7% |
| **saccade only** | 1,451 | 41.7% |
| **pursuit only** | 1,096 | 31.5% |
| **exclusivity total** | **2,547** | **73.3%** |

This is the concrete form of the concern registered in `THRESHOLDS.json` →
`task_relevance.two_kinds_of_dependence`. DGI is a correlation between two tuning
curves and therefore needs variance in both arms; it is computable on the 930
both-tuned units and on none of the other 2,547. **Measuring context-dependence
on the both-tuned bin alone would report on 27% of the relevant population and
would be biased toward invariance by construction**, since a unit that is tuned
in only one task is maximally context-dependent and is exactly what that
restriction removes.

Two cautions on reading the 73%:

1. **It is not "73% of FEF is context-dependent."** In mouse PPC a genuine CD
   cell is *active in both* contexts with reversed tuning. A unit tuned only in
   saccade is a different phenomenon and must keep its own name — conflating the
   two was a substantive error in the RNN work.
2. **Part of it is a detection threshold, not a biological cliff.** "Not tuned"
   means "did not clear p<0.05 in this epoch with this many trials", which is a
   different claim from "has no directional signal". `tuning_depth_ratio` (WP2)
   is the continuous version and is the registered exclusivity axis.

---

## Result 4 — the saccade advantage survives power matching, but shrinks 41%

Pursuit is structurally underpowered: 2.1× lower whole-trial rate and 8.3% of
correct trials lost to truncation. So the raw comparison is confounded, and
`THRESHOLDS.json` requires spike-count matching before any exclusivity count is
interpreted.

| | units passing |
|---|---|
| saccade, unmatched | 2,381 |
| saccade, spike-count-matched to pursuit | **2,234** |
| pursuit | 2,026 |

Excess over pursuit: **+355 unmatched → +208 matched.** Power accounts for
**41%** of the saccade advantage; the remaining **+208 (10.3%)** survives
matching and is the honest estimate of the real asymmetry. Reporting the
unmatched +355 would have overstated it by 70%.

---

## Result 5 — the 2.1× rate confound does not exist in the analysis epochs

`docs/01_TASKS_AND_VARIABLES.md` §5 builds the rate-confound argument on FEF
firing "~2.1x less during pursuit", and WP0 re-measured that whole-trial,
pre-gate figure at 2.12×. **In the movement-aligned epochs on non-truncated
trials it is not there:**

| | saccade epoch | pursuit epoch | ratio |
|---|---|---|---|
| median across post-QC units | 1.20 Hz | 1.46 Hz | **0.82×** |
| median per-unit ratio | — | — | **0.93×** |
| Monkey S | 1.38 | 1.69 | 0.81× |
| Monkey Y | 0.90 | 1.12 | 0.81× |

Pursuit is *marginally faster* than saccade in its own aligned epoch. The 2.1×
is a property of the whole-trial window including the truncated dead tail, not of
the epochs the model-free analyses use.

**What this does and does not change.** It does not rescue CPI: that is computed
from whole-trial GLM fits, where the 2.1× is real. It does mean the WP2/WP3
model-free analyses are **not** operating under the rate asymmetry that motivated
DGI's scale-free construction — so if a CI/CD difference appears there, "it's
the rate difference" is not available as an explanation. The S4 battery stays
mandatory; the prior on what it will find should shift.

---

## Result 6 — ACCEPTANCE FAILS: 32.8% direction-tuned, against a >50% bar

![acceptance](../figures/WP1/WP1_acceptance_tuning.svg)

| population | median probe | probes >50% |
|---|---|---|
| all units (pre-QC) | 34.7% | 12/48 |
| **QC-passing units** | **32.8%** | **7/48** |
| Monkey S only (post-QC) | 37.1% | 7/32 |
| Monkey Y only (post-QC) | 14.3% | **0/16** |

PLAN: *"If it is not [>50%], the epoch alignment is wrong — fix before
proceeding."* **It is not, on either population.**

**Four independent lines say alignment is nevertheless correct:**

1. **Direct measurement.** The eye's direction matches the commanded `angle` to
   2.0°/1.4°/2.2° (Result 1). The anchors are where they should be.
2. **Six times chance.** Pooled post-QC, 31.1% of units are tuned in the saccade
   epoch and 24.8% in pursuit, against the permutation test's 5% by construction.
3. **It is trial-count limited, exactly as power predicts.** Tuning % correlates
   with saccade trials per direction across probes, **Spearman r = 0.495,
   p = 3.4e-4**: <25 trials/dir → 11.1% median; 25–50 → 32.6%; 50–80 → 36.5%.
   Every probe below 25 trials/direction is Monkey Y.
4. **The reference session clears the bar.** `0136a` lFEF — the session every
   inherited fact is pinned to — is 71.6% pre-QC and 59.7% post-QC.

**Why the bar was mis-set:** 50% is close to `0136a` lFEF's 71.6%, and `0136a`
is the 4th-best probe of 48. It was **calibrated on data, not on the null** — so
it was measuring "is this probe as good as the reference session", not "is the
epoch alignment right", which is what a positive control is for. Tuning also
plateaus at 30–40% even in the best-powered probes, so more trials would not lift
the median to 50%: the true direction-tuned fraction in these 100 ms epochs looks
like ~35%.

### Resolution — criterion replaced with a chance-relative one (Akhil, 2026-08-04)

The permutation null is **5% by construction** at α = 0.05 and cannot be
renegotiated after seeing the data. A misaligned anchor drives tuning to exactly
that, so a bar stated as a multiple of chance fails loudly when alignment breaks
and passes when it does not — independent of how strongly any given probe tunes.

| revised criterion | measured | verdict |
|---|---|---|
| median probe ≥ **3× chance** (≥15%), primary arm (Monkey S) | **37.1% = 7.4×** | **PASS** |
| ≥ **80%** of primary-arm probes ≥ 2× chance | **32/32 = 100%** | **PASS** |
| median \|eye − `angle`\| ≤ **5°**, both tasks, both step directions | **2.0 / 1.4 / 2.2°** | **PASS** |
| Monkey Y — reported, not gating | median 14.3% = 2.9×, 11/16 ≥ 2× | reported |

Pooled across arms: median 32.8% = **6.6× chance**, 43/48 probes ≥ 2×. All five
probes below 2× are Monkey Y, and all sit below 25 correct saccade trials per
direction — a trial-count fact, not an alignment fact.

The third criterion is the important addition: it tests the control's actual
purpose **directly**, without going through tuning at all. If alignment ever
breaks, it fails first and unambiguously.

---

## Acceptance summary

| criterion | result |
|---|---|
| All 48 probes extract | **PASS** — 48/48, 0 failures |
| `movement_direction` control | **PASS**, after correcting PLAN's statement of it (Result 1) |
| Direction tuning, chance-relative (revised) | **PASS** — 7.4× chance on the primary arm, 32/32 probes ≥2×, alignment 2.0° |
| Direction tuning >50% (original bar) | **FAILED** — 32.8% median; bar replaced, see Result 6 |
| Task-relevance yield vs the paper | **PASS** — 29.3% vs their 32.6% |

**WP1 passes.** The one criterion that failed was replaced for a stated reason
and the failure is recorded above rather than removed.

### Dropped and logged (S8)

- **Trials with no detected movement onset.** A correct trial can still carry a
  NaN `saccadeOnset`/`pursuitOnset`. These are **kept**, with a NaN direction and
  −1 movement-epoch counts, and counted per probe in
  `results/WP1_extraction_summary.json`. The first extraction run crashed on
  them (9 sessions) before the guard was added.
- **Probes with <10 usable units** are skipped by the relevance pass and named in
  its log.
- `0140a` lFEF (11 QC-passing units) remains the exclusion candidate WP0.5
  flagged.

---

## What this changes downstream

1. **WP2 must report both dependence axes**, and this is no longer hypothetical:
   the exclusivity bin is 2,547 units against DGI's 930.
2. **WP2's DGI n is 930, not 3,477.** Any power calculation for the CI/CD
   comparison should use the smaller number.
3. **The rate-confound framing in `docs/04_READOUTS.md` §1 needs a caveat** for
   model-free analyses (Result 5). It remains correct for CPI.
4. **Monkey Y is weak on the saccade side** — 0/16 probes above the tuning bar,
   median 14.3%, every <25-trials/direction probe. Consistent with WP0's finding
   that 7 of 10 Y sessions have ≤25 correct saccade trials per direction. The
   no-pooling decision looks better the more we measure.
