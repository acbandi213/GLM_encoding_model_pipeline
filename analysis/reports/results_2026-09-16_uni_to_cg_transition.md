# Unisensory → congruent transitions: TD dependence is input-bound, and TD neurons follow the cue the animal uses

**Date:** 2026-09-16
**Notebook:** `analysis/notebooks/Uni_to_CG_transition.ipynb` (14 cells, new)
**Figures / tables:** `figures/uni_to_cg/`
**Cache:** `{BASE_DATA_PATH}/cg_epoch_cache.pkl` (fig3f window for every trial, all three contexts; built once from the 26 GB raw file), `_uni_to_cg_cache/{labels_s*, transfer, dynamics}.csv`

> **TL;DR.** The congruent (CG) block — both cues present, same answer — was used to ask what a TD neuron's
> context dependence is bound to. **Input, not block.** A decoder trained on TD neurons in one unisensory block
> transfers to CG well above chance (visual → CG 0.70, audio → CG 0.58, in 89–100 % of 36 sessions) and TD-only
> populations decode *within* CG at 0.78; a block-bound account predicted chance and an "unstable" account
> predicted weak within-CG tuning. At the single-neuron level TD neurons fall on the **anti-diagonal** of
> visual → CG vs audio → CG transfer (n = 2,047): each one's CG tuning is aligned with one modality and *reversed*
> to the other (own 0.533 vs other 0.479, p = 2e-30; 31 % with a clear one-aligned / one-reversed signature; 46 %
> reversed between the uni blocks by snCCGP < 0.45), while TI neurons sit on the diagonal (0.710 / 0.709). Transfer
> is at full strength in the first 15 trials after every switch — no dynamics, consistent with the cue simply
> being present. **Which modality the TD population follows in CG is set by the animal:** the visual-minus-audio
> transfer asymmetry is TD-specific (TI and random ≈ 0) and tracks the animal's behavioural modality dominance
> (ρ = +0.62, p = 8e-5; visual-dominant mice IS-2-1L / JP-2-1L +0.22, audio-dominant KA-2-00 −0.14). So a mouse
> "context-dependent" choice neuron is a unisensory neuron whose cue is on, and in the congruent block the TD
> population carries the cue the mouse relies on. This also resolves this morning's open question: mouse PPC
> **does** contain reversed choice neurons — roughly half of the TD class — they are simply not visible as a
> below-chance population decoder because reversed and unrelated neurons cancel.

---

## 1. Question

A TD choice neuron's tuning is absent or different in one unisensory context. Is that bound to the **sensory
input** (a TD-visual neuron keeps its tuning whenever the visual cue is present) or to the **block / task set**?
The CG block separates them: under input-bound, TD tuning in CG equals the neuron's own-modality tuning and a
uni decoder transfers from the matching block; under block-bound, TD tuning in CG is a third thing and transfers
from neither; under "unstable", it is weak everywhere. TI neurons transfer from either block under all three.

## 2. Method

Every session cycles through visual (1) / audio (2) / congruent (0) blocks of ~50–90 trials (39 sessions, 7 mice;
CG trials median 93, 1–2 CG blocks; block orders session-specific, both modalities precede CG). The fig3f choice
window is computed for every trial from the raw AVC file and verified trial-for-trial against the Figure-4 cache
(39/39). Choice neurons = the Figure-3 lesion class (8,187). TI / TD = top / bottom snCCGP quartile (visual ↔
audio), pooled over sessions, computed on one half of the uni trials; uni decoders train on the *other* half;
5 seeds × 2 directions. CG trials are never used for labels or uni training. Decoder: the Figure-3 CD decoder,
within-context z-scoring. Populations: TI-only / TD-only / random at n = min(n_TI, n_TD) ≥ 6, and the whole group.

## 3. Results

### 3.1 Behaviour — `behavior_transitions.svg`, `behavior_by_context.svg`
Visual 0.716, audio 0.678, congruent **0.852**; redundancy gain +0.155 ± 0.018 (p = 1e-8, 87 % of sessions).
No dip entering CG; a drop leaving it; and a transient dip at uni → uni modality switches (0.74 → 0.62 in the first
10 trials). CG is the easy block — everything below is a choice ≡ stimulus code.

### 3.2 Class-wise transfer — `transfer_uni_to_cg.svg`, `transfer_within_and_cg_to_uni.svg` (n = 36–37)

| train → test | TD only | random | TI only | whole group |
|---|---|---|---|---|
| visual → CG | **0.702** | 0.843 | 0.915 | 0.892 |
| audio → CG | **0.583** | 0.827 | 0.921 | 0.895 |
| both uni → CG | 0.697 | 0.861 | 0.928 | 0.917 |
| within CG (5-fold) | **0.783** | 0.891 | 0.949 | 0.934 |
| CG → visual | 0.704 | 0.827 | 0.903 | 0.872 |
| CG → audio | 0.576 | 0.803 | 0.904 | 0.871 |
| within visual / audio | 0.739 / 0.715 | 0.868 / 0.851 | 0.939 / 0.934 | 0.926 / 0.916 |

TD-only above chance in CG in 100 % (visual) / 89 % (audio) of sessions. TI transfers completely from either
block. TD transfer is strongly asymmetric: from the visual block it is nearly complete (transfer ratio
(across − .5)/(within − .5) median 0.88), from audio partial (0.47); TI, random and whole-group show no asymmetry.

### 3.3 Per-neuron signature — `signature_scatter.svg`, `signature_hist.svg` (all uni trials for training; CG out of sample)

| class | within vis / aud / CG | vis → CG | aud → CG | own → CG | other → CG |
|---|---|---|---|---|---|
| TD (2,047) | 0.539 / 0.539 / 0.557 | 0.532 | 0.480 | **0.533** | **0.479** |
| Int (4,093) | 0.573 / 0.568 / 0.581 | 0.576 | 0.573 | 0.577 | 0.572 |
| TI (2,047) | 0.730 / 0.713 / 0.712 | 0.710 | 0.710 | 0.710 | 0.709 |

("own" = the modality the neuron is better tuned in.) TD own vs other: paired p = 2e-30. Signature quadrants
(TD): aligned to one modality *and* reversed to the other 31 %; both 7 %; neither 37 %. 46 % of TD neurons have
snCCGP < 0.45 between the uni blocks (reversed); for them own → CG 0.542, other → CG 0.465. The scatter is an X:
TD on the anti-diagonal, TI on the diagonal, Int a mixture. GLM CPI barely predicts the winning modality (ρ = +0.06)
— CPI indexes per-context predictability, not tuning sign.

### 3.4 Dynamics — `dynamics_transfer.svg`
Flat. TI 0.93 and TD 0.69 in the first 15 CG trials and unchanged thereafter; the same leaving CG. Nothing has to
be learned or recognised — the cue is present.

### 3.5 Which modality the TD population follows — `td_modality_asymmetry.svg`, `td_modality_asymmetry.csv`
TD-only visual → CG minus audio → CG: +0.114 ± 0.028 (p = 4e-4), |asym| 0.15; TI −0.007 (n.s.), random +0.012
(n.s.). Per animal: IS-2-1L +0.22 (14 sessions), JP-2-1L +0.22, IS-3-1R +0.10, KO-5-1L +0.01, KO-6-00 −0.07,
KA-2-00 −0.14, KA-1-00 0.00. The asymmetry tracks the animal's behavioural visual-minus-audio accuracy
(Spearman ρ = +0.62, p = 8e-5, n = 35) more than the TD population's own within-block dominance (ρ = +0.46,
p = 0.006). Sign agrees with behaviour in 5 of 7 animals (the two exceptions are near zero on one axis).

## 4. What it means

1. **Mouse "context-dependent" = input-bound.** A TD neuron encodes the choice/stimulus as delivered by one
   modality; when that cue is on — including in CG — its tuning is there, immediately. It is not a block or
   task-set signal, and it is not simply weak.
2. **Mouse PPC has reversed neurons after all.** Roughly half of the TD class flips sign between visual and
   audio and takes one side in CG. This morning's population result (TD-only across-uni accuracy 0.55 ≈ chance,
   vs FEF 0.32) is a cancellation across reversed and unrelated neurons, not an absence of flippers. The species
   difference is one of *degree and organisation* (FEF flippers are the whole class and reverse coherently), not
   of kind.
3. **TD neurons do not integrate.** In CG they follow one cue; TI neurons are the ones whose response is the same
   whichever cue delivers the answer. The abstract choice code and the multisensory-invariant code are the same
   population.
4. **The winning cue is behavioural.** Which modality the TD population carries in CG is the modality the animal
   is better at — a behaviour link with no circularity (behaviour is not derived from the spikes).

## 5. Caveats

- "own / other" is defined post hoc by within-block accuracy; TI and Int show no own/other asymmetry and the
  anti-diagonal is visible in the raw visual → CG vs audio → CG scatter without any selection, so this is not a
  selection artefact — but the *magnitude* of own → CG is mildly inflated by it.
- Animal imbalance: IS-2-1L contributes 14 of 39 sessions and is visual-dominant. §3.5 should be confirmed with a
  mixed model (animal random effect) before it is quoted as a population-level result.
- CG trials are easier (0.85 correct) and within-CG accuracies are a little higher for every class; not
  trial-count matched.
- Single-neuron signatures (§3.3) train on all uni trials and use the all-uni labels — test is CG, so out of
  sample, but training and labels share trials there (the population analysis in §3.2 does not).
- Mouse only; FEF has no congruent analogue.

## 6. Not done / next
- Mixed-effects version of §3.5; a per-animal version of the signature scatter.
- Relate the reversed TD subclass (snCCGP < 0.45) back to Figure 4: does removing *only* reversed TD neurons
  raise across-uni accuracy in mouse the way removing all TD does in FEF?
- Trial-matched within-CG accuracy.
