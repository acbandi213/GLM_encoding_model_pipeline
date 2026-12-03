# RNN coupling — multi-seed result & next steps (2026-07-10)

> Self-contained handoff for a fresh chat. Subproject: `RNN_modeling/` in the
> `GLM_encoding_model` repo, branch `rnn-recurrence-model`. Background docs to read:
> `prompts/CLAUDE_CODE_HANDOFF.md` (prior round), `prompts/PPC_RNN_recurrence_model_PLAN.md`,
> `prompts/RESULTS_SUMMARY.md`, and the memory files (`rnn-modeling-subproject`,
> `rnn-coupling-result`). Committed as `98dc2e9`. Results doc (rendered, with figures):
> `report/results_2026-07-10_coupling_slope.html`.

---

## TL;DR

The core success criterion of the whole modeling effort is to reproduce the biological
coupling finding — **coupling gain ΔFDE(coupling−base) to the whole population, target
excluded from the PCA, DECREASES with |CPI|** (context-dependent neurons less coupled than
context-invariant; real data **r ≈ −0.27**). The prior round reported the model "reproduces"
it at slope −0.13 on a single network.

**Multi-seed statistics overturn that.** Two corrections + one hard finding:

1. **The "−0.13" was the leakage-prone naive slope.** The leakage-corrected leave-one-out
   (LOO) slope of the shipped net is **−0.085**, not −0.13.
2. **Even −0.085 is one lucky draw.** Across **6 seeds** the baseline (unchanged §2.2
   enriched) config's LOO slope averages **+0.004 (≈ zero)**, swinging from −0.15 to +0.19.
   → **The model does NOT robustly reproduce the negative coupling slope** at this single
   dense (L1 = 0) recurrence level.
3. **The coupling slope is noise-dominated.** New training levers push it more negative on
   good seeds (best single-seed LOO **−0.315**, matching data), but paired across 6 seeds the
   lever effect is **Δ = −0.137 ± 0.089, t = −1.54, n = 6 — not significant** (helps 4/6 seeds,
   flips on 2). A 3-seed subset gave a *spurious* paired t ≈ −6; the effect shrank every time
   more data was added — the signature of a noise-dominated statistic.

**Implication for everything downstream:** no single-seed or small-subset coupling claim is
reliable. The M3 recurrence sweep must use **many paired seeds per level**, or the slopes are
meaningless.

---

## The numbers (all leakage-corrected LOO, `global_coupling_loo`)

Per-seed coupling slope `r(ΔFDE, |CPI|)`:

| seed | baseline (pf 2, no penalty) | strengthened (pf 4 + penalty) | paired Δ (win − base) |
|-----:|:---:|:---:|:---:|
| 1 | −0.110 | −0.315 | −0.205 |
| 2 | +0.040 | −0.077 | −0.117 |
| 3 | +0.014 | −0.195 | −0.209 |
| 4 | −0.149 | +0.002 | **+0.151** (flips) |
| 5 | +0.191 | −0.283 | −0.474 |
| 6 | +0.039 | +0.071 | **+0.033** (flips) |
| **mean** | **+0.004 ± 0.050** | **−0.133 ± 0.064** | **−0.137 ± 0.089** (t = −1.54) |

- Behaviour (steady-state accuracy ~0.81) and CD counts (~30, two-sided: both visual- and
  audio-preferring CD present) are **stable across all seeds** — it is specifically the
  *coupling slope* that is noisy, not the network.
- Coupling magnitudes are **directional evidence only** (recurrent noise is the sole shared
  pathway, so model gains ~0.4 are inflated vs data ~0.06–0.09). Only the *sign* and the
  *slope vs |CPI|* are anchors.

### Diagnostic: why the slope is weak/unstable — the LOO gain-vs-|CPI| profile is U-shaped

On the baseline net the gain-vs-|CPI| curve is **not monotone**: CI backbone gain ≈ 0.40 at
|CPI|≈0, a trough (~0.06–0.13) in the middle, then a **CD "bump" back up to ~0.33** at |CPI|≈1
(9 of 28 CD units have gain > 0.4 — residual *belief-gated* units that encode context as a
per-trial DC offset the GLM can't read, so it leaks into coupling). That CD bump competing with
the CI backbone is what makes the slope weak; the real data is monotone-decreasing.

---

## The lever that was found (works on good seeds, mechanism is sound)

Two knobs, explored at seed 1 with the fast naive slope, winner confirmed with LOO:

| config | naive slope | note |
|---|:---:|---|
| baseline `pf 2, la 0` | −0.127 | |
| `pf 4, la 0` (stronger place fields) | −0.164 | helps |
| `pf 2, la 0.1` (activity penalty alone) | −0.063 | **backfires** — sparsifies uniformly, raises coupling everywhere |
| **`pf 4, la 0.1` (both)** | **−0.337** (LOO −0.315) | strong on seed 1 |

- `place_field_gain` (`EnrichedTaskConfig`): scales the context-gated place-field inputs.
  Stronger → units become cleaner context-A-only place cells → silent in context B → GLM
  reads the silence → lower CD coupling.
- `lambda_act` (**new** knob in `rnn/train_enriched.py`): metabolic penalty on mean |hidden
  activity| (mean|h| ≈ 0.06, so `la = 0.1` adds ~0.006 to the loss). Alone it just sparsifies
  everything and raises coupling. **Combined** with strong place fields it works: the place
  fields give a cheap place-gated alternative, so the penalty pushes units off the expensive
  belief DC offset. On a good seed this raises the CI backbone above CD → steeper slope.
- **Caveat on the mechanism:** even on strong seeds the net keeps a residual CD bump; the
  negative slope comes as much from a *taller CI backbone* (the penalty sparsifies it) as from
  a lower CD periphery. It is not a clean monotone profile.

Winning config in full: `ModelConfig(n_units=128, g=1.2, recurrent_noise=0.10,
aux_position=True)`, `EnrichedTaskConfig(place_field_gain=4.0)`, `EnrichedTrainConfig(
n_iterations=1200, lambda_act=0.1)`. Reproduce a seed with:
`python RNN_modeling/analysis/run_enriched_seeds.py --seed S --place_field_gain 4.0 --lambda_act 0.1 --loo`

---

## Tooling built this round (all committed, `analysis/`)

- **`run_enriched_seeds.py`** — one config × seed: train (or load) → balanced export → GLM
  readout → naive slope (+ `--loo` for the leakage-corrected slope) → append metrics row.
- **`loo_sharded.py`** — the global LOO is ~60–70 sequential per-target GLM fits (~30 min
  single-process). This shards targets across processes (`--shard i --nshards K`, then
  `--combine`) for a ~4× speedup (~11 min). **Use this for the sweep** — LOO per net is the
  bottleneck.
- **`seeds_batch.sh <pf> <la> <seed...>`** — full pipeline per seed (train+fit, then sharded
  LOO + combine → `report/seed_loo.csv`). Resilient (a failed seed is skipped).
- **`make_{comparison,seed,paired}_fig.py`** — the three figures (before/after seed-1,
  per-seed spread, paired slopegraph), read from cached pkls / `seed_loo.csv`.
- **`make_results_doc.py`** — regenerates the results HTML reproducibly from the CSVs.
- **`loo_slope.py`** — LOO on an already-fit readout dir (naive + LOO in one shot).

Metrics live in `report/enriched_seed_metrics.csv` (per-seed naive + counts + acc) and
`report/seed_loo.csv` (per-seed LOO slope + CI/CD gains).

### Readout hygiene (established prior round, still load-bearing)
- Coupling PCA **must exclude the target neuron** (LOO) — use `global_coupling_loo` /
  `subpop_coupling_gain_loo` / `add_coupling_predictor(..., exclude_col=i)`. The naive
  self-inclusive slope is systematically more negative (inflates the CI backbone).
- Balanced battery: equal context×choice×outcome via `balance_trials`.
- ≥16 export streams (8 gave a biased CD identification).

### Timing / environment
- Train ~4 min (1200 iters, `torch.set_num_threads(6)`); export+base+coupling fit ~10–20 min
  (slower than the prior "~4 min" estimate); sharded LOO ~11 min. **One seed end-to-end
  ≈ 30–40 min.** No GPU / external drive. `BASE_DATA_PATH` monkeypatched to
  `RNN_modeling/results`, `mouse_ID='RNN'`; each net's readout under `results/RNN/rd_<tag>/`.
- Multithreaded CPU training is **not** bit-reproducible: the same seed gives slightly
  different nets run-to-run (float-reduction order), which is part of why the slope is noisy.
- `results/` is ~3.4 GB of GLM pkl outputs and is git-ignored / excluded from commits.

---

## NEXT STEPS (prioritized)

### 1. Decide the framing before more compute
The honest current state is a **null-ish result**: at this recurrence level the model does not
reliably reproduce the −0.27 slope, and the levers give a non-significant tendency. Two ways
forward, not mutually exclusive:
- **(a) Make the readout less noisy** so the effect (if real) becomes detectable, then
- **(b) Run the M3 recurrence sweep** to test whether recurrence *stabilises and strengthens*
  the slope (Kong's actual prediction — the backbone/periphery architecture should emerge
  *with* recurrence, so the dense L1=0 point being noisy is not itself a failure).

### 2. Reduce the seed variance (highest leverage on everything downstream)
The slope's SD (~0.13–0.17 per config) is the blocker. Candidate causes + fixes:
- **Small unit count.** Only ~60 responsive units per net → the correlation has high sampling
  noise. **Try 256–512 units.** Cheapest high-value experiment; likely the biggest win.
- **Readout vs solution variance.** Separate them: re-export the *same* trained net with
  different export seeds (isolates readout/Poisson noise) vs different training seeds (isolates
  the trained-solution variance). If readout noise dominates → more export trials / streams. If
  solution variance dominates → architectural change needed.
- **A CD-bump-specific lever.** The residual belief-gated CD units are the noise source. A
  *per-context* activity penalty (penalise activity specifically in the non-preferred context,
  not globally) should silence them → monotone profile → lower-variance slope. This is the
  targeted version of `lambda_act` and is the most promising new lever.

### 3. Power the comparison properly
With the observed paired SD (~0.22 on the diffs), detecting Δ ≈ −0.14 at 80% power needs
**≈ 20 paired seeds per level**, not 6. Either budget for that, or reduce the variance first
(step 2) so fewer seeds suffice. State the n explicitly in any coupling claim.

### 4. M3 recurrence sweep — the main event (do AFTER step 2)
Sweep L1 on `W_rec` (dense → sparse, ~6–10 log-spaced levels) — and/or spectral gain `g` — with
**paired seeds across levels** (same init, vary recurrence). At each level compute: LOO coupling
slope (mean ± SEM over seeds), CI/CD fractions, and hidden-manifold dimensionality
(participation ratio / k90). Tests: does the CI-backbone/CD-periphery slope **strengthen and
stabilise with recurrence**? `analysis/loo_sharded.py` + `run_enriched_seeds.py` are the
building blocks; `analysis/sweep_coupling.py` is an older scaffold (uses the *latent*, not
enriched, task — port it to the enriched task + LOO + per-level paired seeds).

### 5. Feedforward negative control (quick, do alongside the sweep)
`run_enriched_seeds.py --recurrent 0` on the enriched task, across several seeds → should give
~no coupling structure / a slope near zero with a tight distribution. This is the negative
control the sweep needs. (If the FF slope is *also* noisy around zero, that reinforces that the
recurrent net's near-zero baseline mean is the finding.)

### 6. Update the results doc every round
Akhil wants a readable question→method→result doc with figures each analysis round
(`make_results_doc.py` pattern; rendered artifact:
https://claude.ai/code/artifact/eaf049c0-201f-4bcd-adc2-9618dc01b625).

---

## The one methodological lesson to carry forward

**Report distributions, not points, and beware favorable subsets.** This round, three separate
"successes" evaporated under more data: the single-seed −0.315, the leakage-prone −0.13, and a
3-seed paired t ≈ −6. Every coupling number in this project must be a multi-seed (ideally
paired) mean with its spread, and subsets must not be cherry-picked. The coupling slope is a
low-signal, high-variance statistic at the current scale.
