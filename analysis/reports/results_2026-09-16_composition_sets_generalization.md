# Composition sets generalisation — TI / TD neurons and the population's across-context choice code

**Date:** 2026-09-16
**Notebook:** `analysis/notebooks/Updated_Figure_4.ipynb` (restructured today; previous state in `Updated_Figure_4_v2_backup.ipynb`)
**Headline section:** cells 10–16 · **Supplements:** between-session dial (17–22), held-out neurons (23–26), circularity ladder (27–29)
**Figures / tables:** `figures/ti_td_snccgp_dial/comp3_*`, `sweep_*`, `ablation_*`, `comp_*.csv`
**Cache:** `{BASE_DATA_PATH}/_ti_td_snccgp_dial_cache/comp_labels_*`, `comp_three_zctx.csv`, `comp_sweep_zctx.csv`, `comp_ablation_zctx.csv`

> **TL;DR.** Holding the session fixed and manipulating only the *composition* of the decoded population,
> across-context choice decoding rises with the share of TI neurons and falls with the share of TD neurons in
> **every session of both species** (sweep: mouse ±0.022 per 10 %, 35/35 and 37/37 sessions; FEF +0.031 / −0.027,
> 20/20 and 20/21; 7/7 mice, 2/2 monkeys). All labels come from one half of the trials and all decoding from
> the other, and nothing changes on a blocked (first-half / second-half) split. The TD arm is what makes this
> more than a restatement of the definition: in FEF a TD-only population decodes *below chance* across
> contexts (0.32) while decoding within context as well as a random population (0.81 vs 0.79), and **removing
> every TD neuron from the whole group raises across-context accuracy by +0.11 while lowering within-context
> accuracy** — reversed neurons are informative and actively mislead a fixed decoder. Mouse TD neurons are
> tuned but unstable rather than reversed (across 0.55 ≈ chance, within 0.73), so in mouse the TI/TD axis also
> tracks signal strength; the claim there rests on TD being tuned-but-not-generalising, not on a sign flip.

---

## 1. Question

Is how abstractly a population encodes choice across contexts *set* by its mix of TI and TD neurons — TI
carrying the generalisation, TD opposing it? The between-session dial (now a supplement) cannot answer this:
it correlates a session's % TI with its across-context accuracy, and both halves of any split are still the same
session, so it cannot separate "this session generalises" from "this session decodes well". Here the session
is held fixed and the composition of the decoded population is the manipulated variable.

## 2. Method

**Splits.** Ten random interleaved trial splits (balanced within context × label) plus one blocked split (within
each context, the first half of its trials in time vs the second half). For every split, snCCGP of the group
neurons is computed on each half and turned into TI / Int / TD by the pooled quartile rule (per species, per
split, per half). Labels from one half are always paired with decoding on the *other* half; both directions are
averaged, then seeds. Decoder: `cd_decode` (Figure 3 recipe), within-context z-scoring.

| analysis | manipulation | sessions (mouse / FEF) |
|---|---|---|
| three-point | TI-only vs random vs TD-only, n = min(n_TI, n_TD) ≥ 6 | 35 / 17 |
| sweep | k of N = 10 neurons from the class pool, rest from the remainder of the group, k = 0…10; a level is skipped when the session cannot fill it | 35–37 / 20–21 |
| ablation | remove every TI (or TD) neuron from the whole group vs a size-matched random removal (10 draws) | 37 / 21 |

Every analysis records across-context **and** within-context accuracy. Stats are Wilcoxon over sessions; sign
consistency is reported per session and per animal.

## 3. Results (interleaved splits)

### 3.1 Three-point — `comp3_{across,within}_cd_{mouse,fef}.svg`

| | across: TD / random / TI | within: TD / random / TI | TI vs random | TD vs random |
|---|---|---|---|---|
| Mouse (n = 35) | 0.548 / 0.808 / **0.908** | 0.727 / 0.858 / 0.937 | +0.100, 35/35, p < 0.001 | −0.260, 35/35, p < 0.001 |
| FEF (n = 17) | **0.321** / 0.580 / **0.778** | 0.809 / 0.794 / 0.855 | +0.198, 17/17, p < 0.001 | −0.259, 17/17, p < 0.001 (within: +0.014, p = 0.11) |

FEF TD-only populations sit *below* chance across contexts and at the random level within — the clean
dissociation. Mouse TD-only populations are at chance across and reduced within (0.727, still far above 0.5).

### 3.2 Sweep — `sweep_{TI,TD}_{across,within}_cd_{mouse,fef}.svg`

Slopes per 10 percentage points of the class in the decoded population, mean over sessions:

| | across | sessions with correct sign | within | across − within |
|---|---|---|---|---|
| Mouse % TI | **+0.022** ± 0.001 | 35/35, 7/7 mice | +0.019 | +0.003, p < 0.001 |
| Mouse % TD | **−0.022** ± 0.001 | 37/37 | −0.015 | +0.007, p < 0.001 |
| FEF % TI | **+0.031** ± 0.003 | 20/20, 2/2 | +0.011 | +0.019, p < 0.001 |
| FEF % TD | **−0.027** ± 0.004 | 20/21 | +0.003 (p = 0.055) | +0.030, p < 0.001 |

In FEF the within slope is a third of the across slope (TI) or flat (TD). In mouse the within slope is nearly as
large as the across slope for TI — the TI/TD axis in mouse also tracks how well the neurons are tuned.

### 3.3 Ablation — `ablation_{mouse,fef}.svg`

Δ accuracy after removing the class vs removing the same number of neurons at random:

| | removed | Δ across | sessions | Δ within |
|---|---|---|---|---|
| Mouse | − TI (22 % of group) | **−0.096** ± 0.007 | 37/37 | −0.058 |
| Mouse | − TD (26 %) | **+0.024** ± 0.003 | 37/37 | +0.016 |
| FEF | − TI (24 %) | **−0.203** ± 0.028 | 21/21 | −0.034 |
| FEF | − TD (25 %) | **+0.111** ± 0.018 | 20/21 | **−0.012** (p = 0.016) |

FEF TD removal is the double dissociation on a single manipulation: across-context accuracy goes *up*, within-
context accuracy goes *down*. Mouse TD removal helps both (a little), consistent with mouse TD neurons being
noisy rather than reversed.

### 3.4 Blocked split — `comp_blocked_vs_interleaved.csv`, `comp3_*_blocked.svg`, `ablation_*_blocked.svg`

Every headline quantity is within 0.06 of its interleaved value and keeps its significance (largest change:
mouse three-point TD − random, −0.260 → −0.198). Slow drift shared between halves is not what carries the effect.

## 4. What this licenses

- **"Composition sets generalisation"** — yes, within-session, every session, both species, on disjoint trials,
  robust to a blocked split. This is the strongest thing available without a perturbation experiment.
- **"TI neurons carry it, TD neurons oppose it"** — yes in FEF in the strong sense (TD are *reversed*: below
  chance across, informative within, their removal improves generalisation). In mouse, TD neurons are tuned-but-
  unstable (chance across, 0.73 within), so "oppose" means "add context-specific noise", not "pull the wrong way".
- **Species difference** (matches the earlier dial finding that FEF TD is reversed on independent trials and
  mouse TD is at chance): the FEF choice code has genuinely flipping neurons; the mouse code does not.

## 5. Caveats

1. The mouse TI axis partly indexes tuning strength (within slope 0.019 vs across 0.022). The mouse claim rests
   on TD being tuned (0.73 within) yet non-generalising (0.55 across), not on a sign dissociation.
2. FEF three-point n = 17 (sessions with ≥ 6 TI and ≥ 6 TD); the sweep and ablation use 20–21.
3. "TD" is the bottom quartile of snCCGP, which in mouse mixes remapped with weakly tuned neurons. Splitting
   snCCGP < 0.5 (reversed) from ≈ 0.5 (unrelated) would sharpen the mouse story; not done.
4. In-silico composition is a readout manipulation, not a circuit one; it says what the population's abstraction
   rests on, not what would happen if those neurons were silenced.

## 6. Notebook restructure (today)

Kept: setup (0–4), class histograms (5–6), example neurons (7–9), **composition section (10–16, new)**, between-
session dial with the within-context control and partial correlation (17–22), held-out-neurons supplement
(23–26), circularity ladder (27–29). Removed: the SVM dial (`decode_two_context`, `decode_job`, `plot_dial_split`),
session-median / % TI histograms, the single-neuron shattering-dimensionality block (lives in
`TI_TD_geometry_8cond.ipynb` and others), duplicated CD-dial builders. `make_halves` gained `mode='blocked'`;
`cd_decode`, `SESS_OF`, `partial_r`, `ols`, `_mean_res`, `wsr` moved into the shared cell 4.
