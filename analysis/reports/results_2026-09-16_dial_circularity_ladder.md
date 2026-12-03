# Circularity ladder for the % TI / % TD dial

**Date:** 2026-09-16
**Notebook:** `analysis/notebooks/Updated_Figure_4.ipynb`, new section after cell 33 (cells 34–36)
**Figures / tables:** `figures/ti_td_snccgp_dial/ladder_*`
**Cache:** `{BASE_DATA_PATH}/_ti_td_snccgp_dial_cache/{mouse,fef}_zctx_ladder_rung0.csv`

> **TL;DR.** The dial does not shrink when you de-circularise it. Running the same analysis at
> three rungs — snCCGP and decoding on the same trials and the same neurons, then on disjoint
> trials, then on disjoint trials *and* disjoint neurons — leaves % TI → across-context accuracy
> essentially unchanged (mouse r = +0.641 → +0.619 → **+0.681**; FEF r = +0.670 → +0.627 →
> **+0.648**) and % TD likewise (mouse −0.591 → −0.548 → −0.561; FEF −0.342 → −0.382 → −0.347).
> Selection on noise was never what produced the dial, and this is now a number rather than an
> assumption. **The live problem is specificity, not circularity:** % TI predicts *within*-context
> accuracy at least as well as across-context accuracy at every rung in both species (rung 2:
> mouse +0.745 vs +0.681, Williams p = 0.28; FEF +0.735 vs +0.648, p = 0.58), so % TI is largely a
> session signal-strength index. The one clean dissociation is **FEF % TD, which flips sign
> between the two axes** (across −0.347, within +0.251, Williams p = 0.010) and does so at all
> three rungs. No global SNR confound can produce a sign flip.

---

## 1. Question

The dial (Figure 4c–f) says a session with a larger fraction of TI choice/direction neurons decodes
better across contexts. Two things could make that true for uninteresting reasons:

- **Shared noise.** snCCGP is a noisy accuracy estimate. Take the top quartile on the same trials
  you then decode and you have selected neurons whose *noise* happened to look context-invariant,
  which inflates the decoder on those same trials.
- **Identity overlap.** A TI neuron is *defined* as one whose tuning survives the context switch, so
  a group made of them decodes across contexts better almost by construction. No trial split touches
  this — only decoding neurons that were never classified does.

Cells 30–33 already guard against both, but never show what the guards cost. How much of the dial
is double-dipping, and is % TI specific to invariance or just to signal strength?

## 2. Method

Three rungs, same sessions, same CD decoder (`cd_decode`), same normalisation (`NC_NORM = 'zctx'`),
same TI/TD labels source (`RES[...]['IDX']`, global pooled quartile cuts per index half):

| rung | snCCGP / % TI measured on | decoded with |
|---|---|---|
| 0 · circular | all trials, all group neurons | the same neurons, the same trials |
| 1 · trial split | half the trials, all group neurons | all group neurons, the **other** half of the trials |
| 2 · + neuron split | half the trials, half the neurons | the **other** half of the neurons, the other half of the trials |

Rung 1 and rung 2 are the existing `reference/all_group` and `neuron_split/half_group` rows of `NCD`;
rung 0 is new (`rung0_table`). The trial split is `make_halves(y, ctx, seed=7)`, balanced within every
(context × label) cell, and both directions (index half 0 → decode half 1, and the reverse) are averaged.

Only sessions present on all three rungs are used (`common`), so the rungs are like-for-like: mouse
n = 37 of 39, FEF n = 21 of 26 (5 FEF sessions have fewer than `2 × MIN_UNITS` = 12 direction neurons).

Every rung also records **within**-context accuracy against the same x. Across and within are
themselves correlated and share x, so they are compared with **Williams' test** for dependent
correlations (df = n − 3), not by eyeballing two p-values.

Decoder level per rung (mean over sessions), for reference:

| | mouse within / across | FEF within / across | decoded units (median) |
|---|---|---|---|
| 0 · circular | 0.930 / 0.883 | 0.883 / 0.652 | 172 / 43 |
| 1 · trial split | 0.919 / 0.875 | 0.879 / 0.643 | 172 / 43 |
| 2 · + neuron split | 0.900 / 0.850 | 0.834 / 0.613 | 86 / 22 |

## 3. Result

### 3.1 De-circularising does not shrink the dial

`ladder_across_cd_{mouse,fef}_{TI,TD}.svg` — the same scatter drawn at each rung. The cloud barely
moves.

| dataset | x | rung 0 circular | rung 1 trial split | rung 2 + neuron split |
|---|---|---|---|---|
| Mouse PPC | % TI | +0.641 (slope +0.065) | +0.619 (+0.062) | **+0.681 (+0.076)** |
| Mouse PPC | % TD | −0.591 (−0.079) | −0.548 (−0.081) | **−0.561 (−0.092)** |
| Macaque FEF | % TI | +0.670 (+0.083) | +0.627 (+0.074) | **+0.648 (+0.060)** |
| Macaque FEF | % TD | −0.342 (−0.041) | −0.382 (−0.055) | **−0.347 (−0.039)** |

Slopes are per 10 percentage points of x. Every 95% CI overlaps every other CI within a row. The
fully non-circular rung is if anything the *strongest* in mouse, and it is reached while decoding
half as many neurons, which biases accuracy — and therefore its correlation with anything — downward.

### 3.2 Specificity is the real exposure

`ladder_forest_{mouse,fef}_{TI,TD}.svg` — correlation with across-context (filled) and
within-context (open, grey) accuracy at each rung, with 95% CIs. Overlapping points mean the index
is not telling across apart from within.

At rung 2 (fully non-circular):

| dataset | x | r(across) | r(within) | Williams t | p |
|---|---|---|---|---|---|
| Mouse PPC | % TI | +0.681 | +0.745 | −1.09 | 0.28 |
| Mouse PPC | % TD | −0.561 | −0.497 | −0.87 | 0.39 |
| Macaque FEF | % TI | +0.648 | +0.735 | −0.57 | 0.58 |
| Macaque FEF | % TD | −0.347 | **+0.251** | **−2.88** | **0.010** |

% TI never separates the two axes, in either species, at any rung — and the point estimate is on the
*within* side. snCCGP is bounded above by within-context tuning strength, so this is expected and it
means **% TI is largely a session signal-strength index**. Mouse % TD does not separate them either.

FEF % TD is the exception and the only clean result here: it predicts across-context accuracy
*negatively* and within-context accuracy *positively*. A sign flip cannot be manufactured by a global
SNR confound. It holds at all three rungs (Williams p = 0.006 / 0.005 / 0.010), i.e. it is not an
artefact of the circular version either.

## 4. What this does and does not license

**Licensed.** "The dial is not an artefact of selecting neurons on the trials we then decode" — now
quotable with the rung-0-vs-rung-2 comparison. "Sessions richer in TD direction neurons in FEF
generalise worse across context while decoding *better* within context" — the double dissociation.

**Not licensed.** "% TI specifically indexes context-invariance." On this evidence it indexes
decodability, which is higher in sessions that also generalise. The version of the claim that is
immune to all of this is the behaviour panel (cell 23, % TI vs task accuracy), because behaviour is
not derived from the spikes at all.

## 5. Limitations / not yet done

1. **Rung 1 → 2 confounds the neuron split with a halving of the population** (median 172 → 86 mouse,
   43 → 22 FEF). The correlation rises anyway, so the confound works against the conclusion —
   conservative, but a size-matched rung (random half of the group, % TI from the whole group) is not
   built. The `neuron_split/fixed_15` rows in `NCD` are the closest existing size control.
2. **The trial split is interleaved, not blocked.** Slow drift, arousal and satiety are shared between
   the index half and the decode half, so a third variable on a timescale longer than a few trials
   survives it intact. A contiguous first-half/second-half split is the stricter test and is not run.
3. **One trial split only** (`seed = 7`). Halving the trials makes snCCGP noisier → regression
   dilution → slopes attenuated. Conservative, but averaging ~10 random splits would tighten it.
4. **No label-shuffle null.** Shuffling choice/hemifield labels within context before computing
   snCCGP would make % TI pure estimator noise; the dial should then vanish. Not run.
5. **No signal-matched control.** Partialling `within_cd` out of the % TI → `across_cd` relationship
   would put a number on §3.2. Only `log n_group` is partialled at present (cell 32).
6. FEF rung-2 n = 21; the % TD result there rests on 21 sessions and 2 monkeys.
