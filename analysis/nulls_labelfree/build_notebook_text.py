# Interpretation cells of Nulls_labelfree.ipynb, written after the runs of 2026-09-24 (numbers from results/*.csv).

RESULTS_MD = r"""## 4 · Results

Session means; brackets are 95 % ranges of the null session mean (200 surrogates) or bootstrap CIs; p two-sided unless
stated. Task A kept (visual / saccade) unless stated. Mouse n = 35–39 sessions (7 mice), FEF n = 17–26 sessions
(2 monkeys) depending on the statistic.

**A0 — tuning strength.** Relabelling TI / TD by normalised transfer indices keeps the three-point ordering in both
species (across TD / random / TI: mouse 0.606 / 0.780 / 0.819 for the signed d′ ratio and 0.606 / 0.784 / 0.828 for
(snCCGP − 0.5)/(sn_within − 0.5); FEF 0.273 / 0.573 / 0.773 and 0.368 / 0.573 / 0.693; all TI vs random and TD vs random
p < 0.001). The ablation effects shrink, most in the mouse (−TI −0.013 / −0.010, −TD +0.014 / +0.013; FEF −0.099 /
−0.043 and +0.096 / +0.063). At caliper-matched tuning strength (|Δ| ≤ 0.1 d′), TI neurons still transfer better than
their partners — mouse 0.811 vs 0.717 across (+0.094), but also 0.844 vs 0.797 within (+0.047), so about half of the
mouse TI advantage is a general decoding advantage; FEF 0.699 vs 0.427 across (+0.272) with equal within-task accuracy
(0.796 vs 0.794, p = 0.78). TD neurons transfer worse than tuning-matched partners in both species (mouse 0.549 vs
0.719, within 0.726 vs 0.777; FEF 0.346 vs 0.659, within 0.789 vs 0.777, p = 0.19). Plain nearest-neighbour matching
could not reach the tuning strength of mouse TI neurons (mean |d′| 0.99 vs 0.68).

**A2 — nulls.** Calibrated copula correlation ρ: median 0.67 (mouse), 0.27 (FEF). The identity null returns the recorded
data exactly (all 27 per-session statistics, both species).

| | mouse observed | N3 (unstructured) | FEF observed | N3 | N4 (rotation) | N2 (no reversal) FEF |
|---|---|---|---|---|---|---|
| three-point across TD | 0.548 | 0.548 [0.535, 0.561] | 0.321 | 0.356 [0.323, 0.383], p = 0.035 | 0.317 [0.286, 0.345] | 0.644 (p < 0.001) |
| three-point across random | 0.808 | 0.799 [0.794, 0.803] | 0.580 | 0.586 [0.563, 0.611] | 0.590 | 0.731 |
| three-point across TI | 0.908 | 0.899 [0.894, 0.904] | 0.778 | 0.752 [0.726, 0.780] | 0.771 | 0.816 |
| gap TI − random | 0.100 | 0.100 [0.094, 0.106] | 0.198 | 0.166 [0.145, 0.187], p = 0.015 | 0.181 [0.158, 0.200] | 0.084 |
| gap random − TD | 0.260 | 0.251 [0.240, 0.263] | 0.259 | 0.231 [0.205, 0.261] | 0.273 | 0.087 |
| ablation −TI, across | −0.096 | −0.090 [−0.098, −0.083] | −0.203 | −0.143 [−0.167, −0.123], p = 0.005 | −0.168 [−0.184, −0.153], p = 0.005 | −0.065 |
| ablation −TD, across | +0.024 | +0.025 | +0.111 | +0.096 [0.083, 0.114] | +0.113 | +0.013 |
| ablation asymmetry | 0.072 | 0.065 [0.058, 0.071], p = 0.035 | 0.092 | 0.047 [0.024, 0.072], p = 0.005 | 0.055, p = 0.005 | 0.053 |
| neurons reversed (tuned in both) | 7.0 % | 7.5 % [6.1, 9.7] | 26 % | 29 % [21, 37] | 29 % | 0 % |
| population within | 0.922 | 0.939 (p = 0.005) | 0.878 | 0.911 (p = 0.005) | 0.902 | 0.892 |
| population across / cosine | 0.873 / 0.622 | 0.870 / 0.580 | 0.647 / 0.228 | 0.645 / 0.222 | 0.648 / 0.220 | 0.821 / 0.582 |

N1 (one gain per session) and N2 fail on almost every statistic in both species (e.g. mouse TD across 0.69 / 0.74,
0 % reversals). With the roles swapped (task A replaced), N3 departs a little more: mouse random − TD gap 0.260 vs 0.234
and asymmetry 0.072 vs 0.057 (both p = 0.005); FEF TD across 0.321 vs 0.373, −TI ablation −0.203 vs −0.128 (p = 0.005).
N3b (ρ calibrated to the cosine) gives the same picture. P4 — the pooled snCCGP distribution is narrower than N3's
(SD mouse 0.108 vs 0.117, FEF 0.095 vs 0.105; p ≤ 0.005) and right-skewed where N3's is symmetric (skew 0.39 vs 0.08 and
0.20 vs 0.00; p ≤ 0.015); the fraction of neurons above the observed TI cut is slightly lower than N3's (mouse 0.250 vs
0.268, p = 0.005; FEF 0.250 vs 0.272, p = 0.055). The null bands of session means are narrow, so differences of ≤ 0.01
reach p < 0.05; the effect sizes above are the ones to weigh.

**A3 — FEF direction space.** Of TD neurons with reliable preferred directions in both tasks (n = 156), the median
|ΔPD| is 127°, 47 % rotate by more than 135° and 67 % by more than 90°; 15 % have a saccade PD within 30° of vertical
and rotate by less than 90° (TI: median |ΔPD| 22°, 0.5 % > 135°). Their saccade PDs lie mostly near the horizontal
(median |cos PD| 0.77). Across all reliably tuned direction neurons (n = 591) a mixture with a component at 180° fits
better than a single von Mises at 0 (LR = 74, parametric bootstrap p < 0.002; weight at 0 = 0.54, κ 3.4; weight at 180°
0.46, κ 0.5). The N4 rotation null uses the single broad von Mises fitted to the same ΔPD (μ = −4.6°, κ = 0.71).

**A4 — structure beyond the tuning-preserving label null** (statistic = TI targets, same-side TI − same-side TD):
FEF stored coupling weights 0.0124 vs null 0.0023 [−0.0062, 0.0123], one-sided p = 0.03 (16 of 18 sessions positive);
FEF residual-correlation proxy 0.036 vs 0.007 [−0.011, 0.029], p = 0.01; mouse proxy 0.044 vs 0.022 [0.015, 0.030],
p = 0.005. TD targets show no own-class preference beyond the null in FEF (weights −0.0007, null −0.0006); the mouse
proxy shows a small one (0.015 vs 0.001). The mouse proxy agrees only moderately with the stored ΔFDE it stands in for
(within-session ρ = 0.21 over 1,900 TI targets; same sign in 93 % of 29 sessions). ePAIRS: FEF selectivity vectors are
clustered (nearest-neighbour angle 29.6° vs 34.0°, z = 22), mouse vectors barely (4.52° vs 4.63°, z = 3.1); FEF
preferred directions pile up on the horizontal meridian, which by itself makes direction tuning vectors non-Gaussian,
so this is not evidence for discrete categories. Space: FEF TD units sit slightly higher along the shank than TI units
(mixed-effects logistic coefficient −0.18 ± 0.09 per within-probe SD; fixed-session check p = 0.035; KS p = 0.037) — the
orientation of the shank coordinate relative to the cortical surface is not stored, so this cannot test the
FEFsem hypothesis. Mouse TI–TI pairs are slightly closer than a label permutation predicts (z −0.55, p = 0.015); TI–TD
pairs are not (p = 0.43).

**Part B — one task.** Held-out models on task-A features (mouse leave-one-animal-out) rank the pool neurons' snCCGP
well in the mouse (ρ 0.53, AUC TI vs TD 0.88, 39 / 39 sessions) and modestly in FEF (saccade task: AUC 0.63
leave-one-monkey-out, 0.68 leave-one-session-out; pursuit task: 0.50 and 0.66). Beyond |d′_A|, the mouse feature with
the most information is selectivity onset (partial ρ 0.30 / 0.27: preference that appears later in the trial goes with
higher snCCGP), then preference instability over time (−0.19 / −0.21) and error-trial action following (0.10 / 0.05);
same-side coupling adds little (0.03). In FEF, features add almost nothing beyond |d′_A| in the saccade task; in the
pursuit task same-side coupling (0.10–0.13), stability (0.17) and onset (0.12) do. The class pool gives the same picture.
Blind readout at caliper-matched |d′_A| (primary): mouse recovery 0.68 [0.50, 0.81] (visual → audio) and 0.60
[0.40, 0.74] (audio → visual), but the within-task-A recovery is 1.08 and 1.31 — the model mostly finds neurons that
decode better in general; the generalisation-specific part (across − within) is recovered 0.46 [0.12, 0.69] and 0.09
[−0.55, 0.36]. FEF: −0.10 [−0.22, 0.04] (saccade → pursuit) and 0.00 [−0.09, 0.09] (pursuit → saccade) with the
pre-specified cross-monkey model; within-monkey (leave-one-session-out) 0.34 [0.16, 0.52] for pursuit → saccade (13
sessions; saccade → pursuit had too few caliper pairs). Single rules: same-side coupling alone picks mouse neurons that
transfer worse than their tuning-matched partners (recovery −0.26 / −0.22) but recovers 0.19 [0.02, 0.35] in FEF
pursuit → saccade and 0.19–0.28 of the FEF generalisation-specific advantage (p ≈ 0.01); error-trial following in the
mouse 0.19 [−0.09, 0.35] and −0.04. Soft readout: +0.015 / +0.011 across-task accuracy in the mouse (p < 0.001) at
+0.004 within, nothing in FEF. Decoders restricted to the top-k shared residual dimensions of task A transfer better than
random k-dimensional subspaces (mouse +0.07 to +0.14, FEF +0.01 to +0.14) but never better than the unrestricted
decoder."""

VERDICT_MD = r"""## 5 · Verdict per null

'Reproduces' means the observed value lies inside the null's 95 % range (or, for N1 / N2, observed − null is n.s.).
The machine-readable version is the `VERDICT` table in §2.2; this summary weighs effect sizes.

| observation | N1 uniform partial transfer | N2 sign kept | N3 unstructured (ρ to across) | N3b (ρ to cosine) | N4 rotation (FEF) |
|---|---|---|---|---|---|
| three-point across ordering TD < random < TI | partly (ordering, not sizes) | partly | **yes** (mouse sizes within 0.01; FEF TI − random gap too small by 0.03) | yes | **yes** |
| mouse TD at chance, not below | no (0.69) | no (0.74) | **yes** (0.548 vs 0.548) | partly (0.576) | — |
| FEF below-chance TD transfer | no (0.62) | **no (0.64)** | partly (0.356 vs 0.321) | partly | **yes** (0.317) |
| fraction of reversed neurons | no (0 %) | no (0 %) | **yes** (both species) | yes | yes |
| ablation −TI effect | no | no | mouse yes, **FEF no** (−0.14 vs −0.20) | mouse no, FEF no | **no** (−0.17 vs −0.20) |
| ablation asymmetry | no | no | mouse partly, **FEF no** (0.047 vs 0.092) | no | **no** (0.055) |
| population across / cosine | no | no | yes / mouse cosine too low | yes | yes |
| population within-task accuracy | ≈ by calibration (off by 0.003–0.02) | no | **no** (null too high, both species) | no | no |
| snCCGP spread and shape | no | no | **no** (null wider and symmetric) | no | no (null wider, less skewed) |
"""

CLAIMS_MD = r"""## 6 · What this means for the claims

**Heterogeneous rather than uniform transfer — survives.** A population in which every neuron keeps its tuning scaled by
one gain (N1), or in which no neuron reverses (N2), predicts much better TD transfer and no reversed neurons, and fails
on nearly every statistic in both species. The data require neurons that lose, or reverse, their preference to
different degrees.

**The composition result is largely what an unstructured population produces.** An unstructured population whose
task-B tuning is related to task-A tuning by a single correlation, calibrated to the observed population transfer (N3),
reproduces the three-point ordering in both species and, in the mouse, its magnitudes (TD 0.548 vs 0.548, TI − random
0.100 vs 0.100), the −TI ablation effect and the fraction of reversed neurons. The Fig. 4 result that across-task
decoding rises with the TI fraction and falls with the TD fraction therefore does not by itself show organisation;
it follows from heterogeneous transfer plus the quartile selection. In the mouse, N3 does not predict reversals the
data lack: at the calibrated ρ (≈ 0.67) it reverses 7.5 % of tuned neurons against 7.0 % observed, and its TD group
transfers at chance, as the data do.

**FEF below-chance TD transfer beyond N2, N3 and N4 — partly.** It is beyond N2 (0.32 vs 0.64). N3 also produces
below-chance TD transfer; the observed TD are somewhat lower (0.321 vs 0.356, p = 0.035; with roles swapped 0.321 vs
0.373, p = 0.005). N4, a single broad distribution of preferred-direction rotations, reproduces it (0.317). So
below-chance transfer of the TD group is expected once rotations are broad; it does not by itself require a separate
reversing population. The direction-space analysis does support the word "reversed" for most TD neurons: their median
rotation is 127°, 47 % rotate by more than 135°, and only 15 % are near-vertical neurons that crossed the meridian with a
modest rotation; the rotation distribution of all direction neurons has an excess at 180°.

**Organised beyond random — partly, and on specific evidence.** (i) FEF TI neurons matter more for transfer than any null
predicts: removing them costs −0.203 vs −0.143 (N3) and −0.168 (N4), and the ablation asymmetry is twice N3's; at matched
tuning strength FEF TI transfer 0.70 vs 0.43 with equal within-task accuracy. (ii) The shape of the snCCGP distribution
differs from N3 in both species — narrower overall with a longer upper tail (positive skew) — so the tails are not those
of a single Gaussian-copula population; note this is not "more neurons in the TI tail" (slightly fewer exceed the
observed TI cut than under N3). (iii) Within-task decoding is lower than every null predicts in both species, i.e. the
task-B tuning is aligned with the noise more than a random assignment would be. (iv) Coupling: TI targets couple more to
same-side TI than to same-side TD neurons beyond a tuning-preserving label null in the FEF stored weights (at the edge,
p = 0.03) and in residual correlations (FEF p = 0.01, mouse p = 0.005), the mouse only through a proxy that tracks the
stored coupling gain moderately (ρ = 0.21). (v) Anatomy is weak: a small depth-along-probe difference in FEF (p ≈ 0.04)
whose cortical orientation is unknown, and a small TI–TI proximity in the mouse (p = 0.015). Selectivity is clustered in
FEF but this is expected from the horizontal preferred-direction bias and does not indicate discrete TI / TD
categories; in the mouse selectivity is close to category-free. TI / TD remain the tails of a continuous
distribution. The conflict-task result is outside this analysis.

**TI neurons findable from one task — in the mouse, mostly as better decoders; not in FEF across monkeys.** Using only
task-A trials, a model trained on the other mice recovers 0.60–0.68 of the oracle TI advantage over tuning-matched
neurons, but the same neurons are better within task A too (within recovery ≥ 1), and the part specific to
generalisation is recovered 0.46 [0.12, 0.69] (visual → audio) and 0.09 [−0.55, 0.36] (audio → visual). The most useful
single-task signal is the timing of selectivity (later onset). In FEF the pre-specified cross-monkey model recovers
nothing (−0.10, 0.00); within monkey S sessions it recovers 0.34 in one direction, and same-side coupling alone recovers
0.19 of the across-task advantage and about a quarter of the generalisation-specific part. Same-side coupling as a
single-task marker does not work in the mouse (recovery −0.22 to −0.26).

**Negative results, stated plainly.** The three-point / sweep ordering, the mouse ablation effects and the reversal
fraction are reproduced by an unstructured null; below-chance TD transfer in FEF is reproduced by a broad rotation null;
the TI tail is not heavier than the null's; one-task identification of generalising neurons is weak in FEF and, in the
mouse, mostly a general decodability effect. No GLM was refitted: the mouse coupling test rests on a residual-correlation
proxy."""
