# WP0.5 — Per-unit quality control, and the recording-truncation fact

> **We can do the QC ourselves.** Three of the authors' five published criteria
> are computable from the released files, and they reject **68.2%** of clusters
> against the paper's own **67%** on all five. The neuron set is now comparable
> to theirs without waiting on anyone.
>
> Two consequences beyond the headline: the fit budget drops from ~55 h to
> **~18 h** for the primary arm, and the **cause of v1's "dead recording tail"
> is now known** — it is the manuscript's motion-artifact truncation, it is
> **per probe**, and it hits pursuit almost exclusively.

2026-08-04 · 26 sessions / 48 probes / 37,331 pre-QC units · ~35 min, no fits.
Scripts: `scripts/wp05_unit_qc.py`, `scripts/wp05_figures.py`.
Thresholds: `THRESHOLDS.json` → `unit_qc`, registered **before** any value was
computed (S1.1).
Data: `model_results_v2/WP0.5/unit_qc.csv` (per unit);
`results/WP0.5_unit_qc_summary.csv`, `results/WP0.5_recording_truncation.csv`.

---

## The question

The released files contain **no per-unit quality metrics** —
`protocol.quality_metrics` stores only the metric *names* and two settings. v1
identified the absence of unit QC as the top fixable cause of the low-rate units
that generated its coupling artifact, and WP0 then found 37,331 pre-QC units at a
median of 752 per probe, making QC also the main lever on the compute overrun.

**Can we reconstruct the authors' QC ourselves, from what was released?**

---

## Method

The manuscript states all five criteria explicitly (Methods, lines 167–177).
Checked one by one against the file contents:

| criterion | threshold | computable? | why |
|---|---|---|---|
| `firing_rate` | >= 0.1 Hz | **yes** | `spike_times` + duration |
| `amplitude_cutoff` | <= 0.1 | **yes** | per-spike `amplitudes` is present |
| `isi_violations_ratio` | <= 0.10 | **yes** | per-cluster spike times; the 1.0 ms ISI threshold is **stored in the files** |
| `nn_hit_rate` | >= 0.2 | **no** | needs per-spike PC features |
| `l_ratio` | <= 5 | **no** | needs per-spike PC features |

The files carry `pc_feature_ind` (*which* channels carry the PCs) but not the
feature values, so the two isolation metrics cannot be reconstructed. They are
recorded as `computable: false` in `THRESHOLDS.json` rather than quietly dropped
(S8), and two proxies were registered in their place — **reported, never gated
on**.

Implementations follow the standard definitions: Hill et al. (2011) /
SpikeInterface for the ISI ratio, the Allen/SpikeInterface histogram method for
`amplitude_cutoff`. **No threshold in this WP was chosen by us**; all three are
the paper's, adopted verbatim so the neuron set is comparable to theirs.

One definition needed care: **firing rate uses the probe's own recording
duration** (its last spike), not the behavioural session span. On a truncated
probe the session runs ~2x longer than the recording, and using the session span
would deflate every unit's rate by that factor — precisely the units this
criterion judges.

---

## Result 1 — 68.2% rejected, against the paper's 67%

```
37,331 units  ->  11,878 pass   (31.8% kept, 68.2% rejected)
   Monkey S:  23,904 ->  7,870  (32.9% kept) over 32 probes
   Monkey Y:  13,427 ->  4,008  (29.9% kept) over 16 probes

paper, all 5 criteria: 35,190 -> 11,411 (33% kept, 67% rejected)
```

Agreement to within ~1 percentage point, on 3 of 5 criteria and a different
subset of sessions. Two caveats keep this from being over-read: our rejection
rate should if anything be **lower** than theirs (we apply fewer criteria), and it
is marginally higher instead — so the criteria overlap heavily in *which* units
they remove, and our ISI implementation may be very slightly stricter than
theirs. Either way the surviving population is the right order of magnitude and
the right composition.

**The ISI cut does essentially all the work:**

| criterion | units failing | share of all units |
|---|---|---|
| `isi_violations_ratio` > 0.10 | 23,622 | **63.3%** |
| `firing_rate` < 0.1 Hz | 2,709 | 7.3% |
| `amplitude_cutoff` > 0.1 | 935 | 2.5% |

An `isi_violations_ratio` of 0.5 is what a Poisson process with **no refractory
period at all** scores. 178 units on `0136a` alone sit above 0.45. These are not
marginal single units; they are multi-unit clusters.

---

## Result 2 — QC is not rate-neutral, and not in the direction v1 assumed

![QC rate effect](../figures/WP0.5/WP05_qc_rate_effect.svg)

Firing rate is *the* confound in this project — it dissolved v1's Figure-4d
result — so the gate's interaction with rate has to be stated exactly rather
than assumed.

| rate band | units | % passing |
|---|---|---|
| < 0.1 Hz | 2,709 | **0.0%** (removed by construction) |
| 0.1 – 1 Hz | 10,232 | **49.9%** |
| 1 – 5 Hz | 14,237 | 26.8% |
| 5 – 15 Hz | 7,629 | 28.7% |
| > 15 Hz | 2,524 | 30.4% |

Median rate: **1.41 Hz among passing units vs 2.15 Hz among failing**. So the
surviving population shifts **downward** in rate — but not through a simple
"removes fast units" mechanism: everything above 1 Hz survives at a flat
~27–30%, while the 0.1–1 Hz band survives at twice that.

**This matters for the v1 story, and not helpfully.** v1's hypothesis was that
low-rate junk units generated the Figure-4d coupling artifact, and that unit QC
was the fix. But the rate cut removes only 7.3% of units, and the band v1 was
worried about — 0.1–1 Hz — is the band that *best survives* QC. **Applying the
authors' own QC does not remove the low-rate population.** The rate controls in
S4 remain fully load-bearing; QC does not substitute for them.

---

## Result 3 — the fit budget collapses

| arm | pre-QC units | post-QC | base pass pre-QC | base pass post-QC |
|---|---|---|---|---|
| Monkey S (primary, 32 probes) | 23,904 | 7,870 | ~55 h | **~18 h** |
| Monkey Y (16 probes) | 13,427 | 4,008 | ~31 h | **~9 h** |

Same linear-in-units assumption as WP0 Result 5, anchored on v1's 402
units/probe — still an estimate, and WP5's DEV pass should measure the real
min/probe. But the direction is unambiguous: **the ~1.8x compute overrun WP0
reported is not merely erased, the primary arm is now roughly a third of PLAN's
original 49 h estimate.** Combined with the no-pooling decision, Phase III is
comfortably affordable.

---

## Result 4 — per-probe yield, and one probe that should be dropped

![QC yield](../figures/WP0.5/WP05_qc_yield.svg)

Yield ranges from **8.6%** (`0140a` lFEF — **11 usable units out of 128**) to
**50.8%** (`0137a` lFEF). Median probe yields ~31%.

`0140a` lFEF is not analysable: 11 units cannot support a 5-PC coupling source,
and WP0 already flagged it as the lowest-count probe in the dataset. **Recommend
excluding it and logging the counts (S8)**; that is a WP6 decision, recorded here
so it is not discovered mid-run.

The waveform panel gives WP12 its input for free: median peak-trough **0.50 ms**
among passing units. **But the distribution is not cleanly bimodal** — it shows
several modes (~0.17, ~0.28, ~0.48 ms) plus a broad shoulder at 0.75–1.1 ms, and
the low modes fall near multiples of the 33.3 µs sample period, so some of that
structure is quantisation rather than biology.

WP12 §2 assumes a "distribution trough" to split narrow from broad at. **There
is no obvious single trough here.** A split at 0.35 ms gives 4,049 narrow vs
7,829 broad, but that value is illustrative, not derived — WP12 must choose and
**pre-register** its cut (S1.1), and should consider sub-sample interpolation of
the template peak before doing so, since at 30 kHz a 0.2 ms width is only 6
samples wide.

---

## Result 5 — the isolation proxies: one useful, one dead on arrival

| proxy | registered flag | result |
|---|---|---|
| `max_template_similarity` | > 0.8 | **13,075 units (35.0%)**, median 0.756 — *informative* |
| `nearest_unit_um` | < 20 µm | **37,014 units (99.2%)**, median 0.7 µm — *uninformative* |

The nearest-unit-distance proxy is **useless as registered**, and for a
structural reason: Neuropixels contacts are 20 µm apart vertically and unit
positions are interpolated from spike centroids, so nearly every unit sits within
20 µm of another. The threshold flags essentially the whole dataset.

Per S1.1 I have **not retuned it** — retuning a threshold after seeing what it
produced is exactly the move the rule forbids. It stays at 20 µm in
`THRESHOLDS.json`, is reported as uninformative, and a replacement (if wanted)
should be derived from the *pairwise* spike-train relationship — a
cross-correlogram contamination measure — rather than from geometry, and
registered before use.

`max_template_similarity` **is** informative, and its reading is uncomfortable:
35% of units have a template correlating above 0.8 with another unit on the same
probe. That is the population most likely to be an over-split single neuron, and
over-split pairs manufacture exactly the correlation WP8–WP11 measures.
**WP8 should carry a sensitivity analysis excluding high-similarity units**; it
is the closest available stand-in for the `nn_hit_rate`/`l_ratio` criteria we
cannot compute.

---

## Result 6 — v1's "dead recording tail" is the manuscript's truncation

![recording truncation](../figures/WP0.5/WP05_recording_truncation.svg)

Noneman Methods lines 129–131: recordings were **truncated at motion artifacts**,
minus a 5 s buffer. The consequence had never been connected to the data: the
sorted spike train **ends before the behavioural session does**, and every trial
after that point has literally zero spikes on that probe.

`sorting.spike_times` is in samples at 30 kHz (verified). On `0136a` the lFEF
train ends at 3121 s while the pursuit block runs to 5159 s.

**This is what `DROP_DEAD_TRIALS` was detecting.** On `0136a` lFEF the exact rule
removes **49.0%** of correct pursuit trials; v1's heuristic (population rate
< 0.30 × alive baseline) kept 51%. The exact rule is better on three counts: it
is per-probe, it has a published cause, and it needs no tuned fraction.

Three properties to carry into WP1:

1. **14 of 48 probes** lose correct trials.
2. **It hits pursuit almost exclusively** — **8.3%** of all correct pursuit
   trials against **0.2%** of saccade — because the pursuit block runs second.
   Any saccade-vs-pursuit asymmetry (and the entire CPI axis is one) must be
   defended against this.
3. **It is per PROBE, not per session**, and the within-session asymmetry is
   large:

   | session | lFEF pursuit kept | rFEF pursuit kept | ratio |
   |---|---|---|---|
   | `0137a` | 440 | 1504 | **3.42x** |
   | `Ya_250522_s399` | 303 | 109 | **2.78x** |
   | `0144a` | 1177 | 596 | **1.97x** |

   3 of 22 bilateral sessions differ by >1.5x. **This is a live candidate
   explanation for v1's contradictory lFEF/rFEF asymmetry claims**
   (`docs/01_TASKS_AND_VARIABLES.md` §5 records the two statements pointing
   opposite ways and calls the direction unmeasured). A hemisphere that kept 3.4x
   more pursuit trials will fit pursuit better for a purely technical reason.
   Worth testing directly once WP6 produces per-task FDEs.

---

## Acceptance

| criterion | result |
|---|---|
| Rejection rate reported against the authors' 67%, divergence explained | **PASS** — 68.2% vs 67%; the ~1 pt excess discussed in Result 1 |
| The two uncomputable criteria named with their blocker, not silently dropped | **PASS** — `nn_hit_rate`, `l_ratio`, both blocked by absent per-spike PC features; recorded in `THRESHOLDS.json` and proxied |
| The gate's effect on the firing-rate distribution reported | **PASS** — Result 2, per rate band, with the v1 implication stated |
| Guardrail: no threshold tuned to hit 67% | **HELD** — all three adopted verbatim from the manuscript and registered before computation |

**WP0.5 passes.**

---

## What this changes downstream

1. **WP1** gains a QC column per unit and must use the **truncation rule** as its
   primary trial filter, keeping `DROP_DEAD_TRIALS` as a cross-check
   (`PLAN.md` WP1 step 2, amended).
2. **WP6** should exclude `0140a` lFEF (11 usable units) and log it.
3. **WP8** should carry a high-`max_template_similarity` sensitivity arm, as the
   available stand-in for the isolation criteria we cannot compute.
4. **The S4 rate battery is not weakened by QC** — Result 2 shows QC leaves the
   low-rate population largely intact, so every rate control stays load-bearing.
5. **Still worth asking the Mayo lab** for `nn_hit_rate` and `l_ratio`. It is no
   longer blocking, and no longer a compute lever, but it is the one gap in
   reproducing their neuron set exactly.
