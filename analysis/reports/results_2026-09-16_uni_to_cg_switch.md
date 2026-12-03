# Uni → congruent switch: the TI code carries over, the TD code collapses to chance

**Date:** 2026-09-16
**Notebook:** `analysis/notebooks/Uni_to_CG_transition.ipynb` (11 cells). Earlier, broader scope preserved in `Uni_to_CG_transition_v1_backup.ipynb` + `results_2026-09-16_uni_to_cg_transition.md`.
**Figures / tables:** `figures/uni_to_cg/`
**Cache:** `{BASE_DATA_PATH}/cg_epoch_cache.pkl`, `_uni_to_cg_cache/{switch_timecourse, cg_ceiling}.csv`

> **TL;DR.** Figure 5's structure applied to a stimulus change instead of a rule change, on **Figure 4's group**:
> the lesion-identified Choice class from the uni GLM (8,187 neurons), restricted to the 5,681 (69 %) that are
> also responsive in the CG GLM. Their uni snCCGP splits **TD 22 % / Int 47 % / TI 30 %** at the Figure-4 cuts.
> Carrying a decoder trained on the ending unisensory block across the switch: **TI falls 0.927 → 0.899
> (−0.029, p = 0.006) while TD collapses 0.657 → 0.479 (−0.177, p < 0.001, 88 % of sessions) — to chance.**
> The TD collapse is a genuine transfer failure, not a property of CG trials: the same TD neurons decode CG at
> **0.754** when the decoder is built inside CG (post-switch vs that ceiling, p < 1e-4), while TI lands close to
> its own ceiling (0.899 vs 0.942). And it happens while **behaviour improves** (0.726 → 0.842) — the mirror of
> Figure 5, where behaviour collapsed and the TI code held.

---

## 1. Design

Every session runs a strict three-block cycle **visual → audio → congruent → visual → …**: across all 40
sessions there are 59 visual→audio, 63 audio→CG and 58 CG→visual transitions and **no others**. So a uni → CG
switch is always an **audio → CG** switch, and the exit from CG is always CG → visual. Everything below is
measured from the audio block.

**Group (Figure 4's rule).** The Choice class from the GLM_uni lesion table via `analysis/glm_classes.py`
(FDE > 0.10, mixed margin 0.9) — the same classifier Figures 3 and 4 use — intersected with FDE > 0.1 in the
GLM_CG model. 39 sessions, median 109 neurons per session (min 9).

**Decoder and windows follow Figure 5e exactly** (StandardScaler + LinearSVC, per-trial correctness, 5-trial
bins, per-session averages): for every uni → CG transition the decoder is trained on **all trials of the ending
block's modality except the last 30 before the switch**, then scored on (i) those last 30 trials — held out,
within modality, aligned to the block end — and (ii) the **first 60 CG trials**. TI and TD populations are drawn
unit-count matched, 5 draws each; a session enters the analysis only if it has ≥ 6 of each (33 of 39).

**Added control (not in Figure 5, needed here).** In Figure 5 both sides of the switch are conflict trials, so a
drop can only mean the code changed. Here the trial type itself changes, so each class's **within-CG 5-fold
accuracy** is plotted as a dotted ceiling: a post-switch value at the ceiling means CG simply supports less
decoding; below it means the uni code fails to carry over.

## 2. Results

### 2.1 FDE uni vs FDE CG — `fde_uni_vs_cg_scatter.svg`, `fde_uni_vs_cg.csv`

39 sessions, 60,495 neurons, threshold 0.1 on both axes:

| group | n | % |
|---|---|---|
| Responsive in both | 17,406 | 28.8 |
| Uni-only (silent in CG) | 7,708 | 12.7 |
| CG-recruited (silent in uni) | 6,051 | 10.0 |
| Neither | 29,330 | 48.5 |

The cloud sits above the diagonal — CG FDE exceeds uni FDE for most doubly-responsive neurons, consistent with
CG being the easier, redundant-cue block. Of the 8,187 Choice-class neurons, **5,681 (69 %)** are also
CG-responsive; those are the group used below.

### 2.2 snCCGP of that group, measured in the uni blocks — `snccgp_hist_choice_dual_responsive_uni.svg`

At the Figure-4 global cuts (TI ≥ 0.6435, TD ≤ 0.5001): **TD 1,269 (22 %), Int 2,682 (47 %), TI 1,730 (30 %)**
of 5,681. Close to Figure 4's 25 / 50 / 25 and tilted slightly toward TI — requiring CG-responsiveness on top of
the Choice class keeps the better-generalising neurons. (Dropping the Choice requirement and using all 17,406
doubly-responsive neurons tilts the other way, 29 / 51 / 19, because it admits modality-specific non-choice
neurons; that version is not used.)

### 2.3 Decoding across the switch — `switch_code_vs_behavior_timecourse.svg`, `switch_before_vs_after_TI_TD.svg`, `switch_before_after_stats.csv`

60 audio → CG transitions, 33 sessions with both classes populated.

| population | last 30 before (uni, held out) | first 30 after (CG) | drop | p | sessions dropping | within-CG ceiling | post vs ceiling |
|---|---|---|---|---|---|---|---|
| **TI** | 0.927 | **0.899** | 0.029 | 0.006 | 67 % | 0.942 | p = 0.0003 |
| **TD** | 0.657 | **0.479** | **0.177** | < 0.001 | 88 % | 0.754 | p < 1e-4 |
| behaviour | 0.726 | 0.842 | −0.116 | — | — | — | — |

TD lands at chance (0.479) and stays there across the whole 60-trial window. TI drops by a statistically
detectable but small amount — 6× smaller than TD's — and remains within 0.04 of its own within-CG ceiling.

## 3. Interpretation

1. **The TI code is essentially the same code in both block types.** A decoder built on audio trials reads the
   choice out of CG trials at 0.899, against a 0.942 ceiling for a decoder built inside CG. Adding the second cue
   costs it little.
2. **The TD code does not survive the added cue, and this is not an artefact of CG being different.** TD neurons
   carry a decodable choice signal inside CG (0.754) — they are not silent or noisy there — but the *audio*
   decoder reads them at chance. Their tuning is reorganised, not lost.
3. **Behaviour improves as the TD code collapses.** The animal is 12 points more accurate in the first 30 CG
   trials while the TD readout falls 18 points to chance. Whatever the redundant cue buys the animal is not
   carried by the TD population's audio-trained axis.
4. **Consistency with the earlier transfer analysis** (v1 backup): TD neurons are aligned to one modality and
   reversed to the other, and the TD population in CG follows the animal's behaviourally dominant cue — visual
   for most of these mice. An audio-trained TD decoder tested in CG should therefore read at or below chance,
   which is what happens.

## 4. Caveats

1. **The switch is always audio → CG.** The block cycle admits no visual → CG transition, so the TD collapse is
   measured from the weaker modality and its magnitude is specific to that direction. The mirror transition
   (CG → visual) exists and is not analysed here.
2. TI's drop is significant (p = 0.006) though small; "TI is unaffected" would overstate it. The defensible
   statement is that TI falls by 0.03 and stays near its ceiling while TD falls by 0.18 to chance.
3. n = 33 of 39 sessions carry both classes at ≥ 6 units; the median Choice ∩ CG-responsive count is 109 per
   session but the minimum is 9.
4. Pre- and post-switch trials differ in type and difficulty (CG 0.85 correct vs audio 0.68); the within-CG
   ceiling controls for what that does to decodability, but the halves are not trial-matched.
5. Features are z-scored within context, so a block-level gain change cannot by itself produce the drop.

## 5. Not done
- The CG → visual exit switch (the mirror, and the only other transition type available).
- Splitting the TD class into reversed (snCCGP < 0.45) and unrelated (≈ 0.5) before the switch analysis.
