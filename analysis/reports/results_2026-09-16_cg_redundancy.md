# What happens to TI and TD neurons when a redundant cue is added

**Date:** 2026-09-16
**Notebook:** `analysis/notebooks/Uni_to_CG_redundancy.ipynb` (20 cells, runs in ~15 s with caches)
**Figures / tables:** `figures/uni_to_cg/` — `example_*_three_contexts`, `redundancy_*`, `td_recruitment`, `cd_cosines_three_contexts`, `cd_weights_cg`, `cg_axis_vs_behaviour`
**Cache:** `{BASE_DATA_PATH}/cg_epoch_cache.pkl`, `_uni_to_cg_cache/rd_*.csv`
**Supersedes** the switch time-course analysis (`results_2026-09-16_uni_to_cg_switch.md`) and the broader first pass (`..._uni_to_cg_transition.md`, notebook `Uni_to_CG_transition_v1_backup.ipynb`), both kept on disk.

> **TL;DR.** In the congruent block both cues are present and agree; behaviour improves by +0.153. The choice
> code improves too, but only slightly and for everyone: trial- and unit-matched within-context decoding rises
> from the unisensory mean to CG by **+0.041 for TD, +0.029 for a size-matched random population, +0.015 for TI**,
> and **neither class differs significantly from the random baseline** (TD p = 0.17, TI p = 0.08). So redundancy
> does not selectively boost either class. What it does is **recruit**: TD neurons are single-cue — each is tuned
> in one modality and near chance in the other (own 0.708 vs other 0.611, p = 3e-9, 91 % of sessions) — and in CG
> **both halves are simultaneously informative, each at its own-modality level** (visual-preferring TD: 0.726 in
> CG vs 0.720 in visual, p = 0.74; audio-preferring: 0.671 vs 0.696, p = 0.09). No neuron integrates; twice as
> many are useful at once. The resulting CG population axis is a **weighted blend that leans toward the animal's
> dominant modality**: for TD the CG axis loads 0.380 on the visual axis vs 0.119 on the audio one (asymmetry
> +0.262, p = 8e-5; +0.072 beyond the random baseline, p = 3e-4), and that lean tracks each animal's behavioural
> visual-minus-audio accuracy (r = +0.52, p = 0.0017).

---

## 1. Design

Sessions cycle **visual → audio → congruent → visual → …**. CG presents both cues, agreeing, so the rule is
unchanged and the animal simply gets the answer twice.

**Group.** Figure 4's: the lesion-identified **Choice** class from the uni GLM (`analysis/glm_classes.py`,
FDE > 0.10, mixed margin 0.9) — 8,187 neurons, 37 sessions usable in all three contexts, median 172 per session.
**No congruent-block gate of any kind**, so CG is never used to select neurons. (An earlier version gated on
CG responsiveness; because the CG GLM contains choice predictors, that gate selects on the very thing being
measured. It is dropped.)

**Classes.** TI / TD = top / bottom quartile of the uni snCCGP (visual ↔ audio), computed on **one half of the
uni trials**; every decoder runs on the other half (uni contexts) or on CG trials. 5 trial splits, 5 unit draws.
Preferred modality for the TD split comes from |d′| on the same label half only.

**Matching.** Every context is subsampled to the same number of trials per choice (median 34 trials total per
context), and TI / TD / random populations are count-matched (median 30 units; 22 per half for the TD split).
Decoder: the Figure-3/4 coding-direction decoder, 5-fold CV, features z-scored within context.

## 2. Results

### 2.1 Example neurons — `example_{TI,TD_vis,TD_aud}_three_contexts.svg`

Candidates ranked on the uni blocks only (strong tuning in the preferred modality, weak in the other for TD);
nothing about the CG response enters the ranking. The TI example prefers the same side in all three contexts
(snCCGP 0.93). The visual-preferring TD example (snCCGP 0.24) is strongly tuned in visual, **flat in audio, and
tuned again in congruent** — the single-neuron form of the population result below.

### 2.2 Does the code improve with redundancy? — `redundancy_within_context.svg`, `redundancy_gain.svg`

Within-context decoding, trial- and unit-matched, n = 34 sessions:

| population | visual | audio | CG | gain (CG − mean uni) | p | vs random |
|---|---|---|---|---|---|---|
| TD | 0.713 | 0.689 | 0.742 | **+0.041 ± 0.013** | 0.0014 | +0.013, p = 0.17 |
| random | 0.839 | 0.823 | 0.860 | +0.029 ± 0.008 | 0.0018 | — |
| TI | 0.932 | 0.924 | 0.943 | **+0.015 ± 0.006** | 0.019 | −0.014, p = 0.081 |
| whole group | 0.923 | 0.912 | 0.932 | +0.014 ± 0.007 | 0.055 | — |

Every population decodes better in CG, in ~71 % of sessions. But **no class beats the size-matched random
baseline**, so this is not a class-specific effect — it is consistent with CG trials simply being easier
(0.847 correct vs 0.711 / 0.677). The ordering TD > random > TI is in the predicted direction and TI's deficit
is marginal (p = 0.08, ceiling at 0.94), but neither is significant. **This is a negative result and should be
reported as one.**

### 2.3 Recruitment — `td_recruitment.svg` (the main result)

TD neurons split by preferred modality (from the label half of the uni trials), count-matched, n = 34:

| decoded with | in visual | in audio | in CG |
|---|---|---|---|
| **visual-preferring TD** | **0.720 ± 0.020** | 0.614 ± 0.010 | **0.726 ± 0.019** |
| **audio-preferring TD** | 0.609 ± 0.012 | **0.696 ± 0.017** | **0.671 ± 0.013** |

- **Double dissociation in the unisensory blocks:** own modality 0.708 vs other 0.611, +0.096, p = 2.9e-9, in
  91 % of sessions. In visual the two halves differ by +0.111 (p = 3e-8); in audio by −0.082 (p = 2e-7).
- **Both halves are online in CG:** each is far above its own other-modality level (visual-preferring +0.112,
  p = 9e-8; audio-preferring +0.062, p = 0.0012) and statistically at its **own-modality** level
  (visual-preferring 0.726 vs 0.720, p = 0.74; audio-preferring 0.671 vs 0.696, p = 0.094).

So adding the second cue does not change what any neuron does. It doubles how many are simultaneously useful.
**The population integrates by recruitment, not by single-neuron combination.**

### 2.4 Where the CG choice axis sits — `cd_cosines_three_contexts.svg`, `cd_weights_cg.svg`, `cg_axis_vs_behaviour.svg`

Cosines between the three contexts' coding directions, and the least-squares weights of CD_CG on
(CD_visual, CD_audio), n = 34:

| population | cos vis–aud | cos vis–CG | cos aud–CG | w_vis | w_aud | asymmetry |
|---|---|---|---|---|---|---|
| TD | +0.098 | **+0.394** | **+0.151** | 0.380 | 0.119 | **+0.262**, p = 8e-5 |
| random | +0.546 | +0.639 | +0.563 | 0.479 | 0.289 | +0.189, p = 7e-4 |
| TI | +0.822 | +0.849 | +0.827 | 0.539 | 0.379 | +0.160, p = 0.019 |

TI's three axes are mutually aligned at ~0.82–0.85 — the CG axis is the same axis. TD's visual and audio axes are
nearly orthogonal (0.098, which is what makes them TD), and the CG axis sits **much closer to the visual one**.
That lean exceeds the random baseline for TD (+0.072, p = 3.2e-4) but not for TI (−0.030, p = 0.89), and it
**tracks the animal's behavioural modality dominance**: CD_CG weight asymmetry vs P(correct) visual − audio
r = +0.518 (p = 0.0017, ρ = +0.537); the decoding version (TD-visual − TD-audio in CG) gives r = +0.520
(p = 0.0016).

## 3. Interpretation

1. **Individual neurons do not change.** A TD neuron is tuned when its cue is present; in CG its cue is present,
   so it is tuned, at the same strength as in its own unisensory block.
2. **The population changes by recruitment.** In a unisensory block only half the TD population is informative;
   in CG both halves are. That is a population-level form of multisensory benefit produced entirely by which
   neurons happen to be driven.
3. **But the benefit is not selective.** The measured gain over the unisensory mean is no larger for TD than for
   a random population, so the recruitment story explains the *mechanism*, not a class-specific improvement in
   decodability. The honest summary is "recruitment happens; a class-specific decoding advantage does not follow
   from it at this sample size."
4. **Recruitment is unequal, and the animal's behaviour predicts how.** The CG population axis leans toward the
   dominant modality — the visual half is both larger (1,015 vs 880 neurons at seed 0) and better (0.726 vs
   0.671) — and the size of that lean tracks each animal's behavioural asymmetry. TD neurons in CG therefore
   carry the cue the animal relies on.
5. **TI is unchanged throughout**: same axis, same accuracy, in all three contexts. The abstract choice code and
   the multisensory-invariant code are the same population.

## 4. Caveats

1. §2.2 is a null for the class-specific gain. Do not describe redundancy as helping TD "more" without the
   qualifier that it does not beat the random baseline.
2. CG trials are easier (0.847 vs 0.711 / 0.677) and `outcome ≡ (choice == stimulus)` exactly in this dataset,
   so choice and stimulus are more collinear in CG. Trial counts are matched; difficulty is not. A correct-only
   version in all three contexts is not run.
3. "Preferred modality" is a median split on |d′| computed from half the uni trials; it is honest (the test data
   are disjoint) but it is a noisy label, which attenuates §2.3 rather than inflating it.
4. Animal imbalance: IS-2-1L contributes 14 of 39 sessions and is visual-dominant, which is part of why the
   group-level CG axis leans visual. §2.4's behaviour correlation should be confirmed with a mixed model before
   it is quoted as a population result.
5. Mouse only; there is no congruent analogue in the FEF data.

## 5. Not done
- Mixed-effects version of the §2.4 behaviour correlation.
- Correct-only, difficulty-matched version of §2.2.
- Splitting TD into reversed (snCCGP < 0.45) and unrelated (≈ 0.5) before the recruitment test.
