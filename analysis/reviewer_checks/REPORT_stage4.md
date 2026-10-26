# Reviewer checks · Stage 4 — rotation surrogate for the index distribution (2026-10-22)

Notebook `stage4_rotation.ipynb` (executed). Tables: `tables/stage4_*.csv`, and `stage4_index_all_rotations.parquet` (every unit's index in every rotation). Figures: `figures/stage4_index_hist_real_vs_rotated.{png,svg}` and `figures/stage4_three_point_real_vs_rotated.{png,svg}`.

**Mode: full, with no reduced design.** One rotation of all 65 sessions, including the full three-point readout, takes about 2 s. I ran 50 rotations per surrogate: 10 splits × 2 directions, 5 draws, 20 % tails cut over sessions, on the v5 data.

**Input.** Each session's choice / direction neurons, z-scored within each task (stated as the reviewer asked).

**Reference.** The real neurons on that same input, i.e. rotation Q = identity. This is the index on recentred activity: its 20 % labels keep 78 % (mouse) and 88 % (macaque) of the paper's TD labels (Stage 1 §4), and its spread is close to the paper's raw index (s.d. 0.110 vs 0.106 mouse, 0.109 vs 0.095 macaque).

**Surrogates.**
- *Full:* Q is a Haar-random rotation over all neurons, the same Q for both tasks.
- *3-D:* a Haar rotation only inside the subspace spanned by the two tasks' coding directions and the task axis.

Both run through the paper's own index, classification and three-point code.

**Empirical P.** The share of rotations at least as far from the surrogate mean as the real value, two-sided, computed as (k + 1)/51. The smallest possible value is 0.0196.

## 1 · Index distribution, real vs rotated (cuts = the real 20 % tails: mouse 0.462 / 0.654, macaque 0.443 / 0.611)

| | real | full rotation, mean [95 %] | P | 3-D rotation, mean [95 %] | P |
|---|---|---|---|---|---|
| **Mouse** (8,187 units) | | | | | |
| ≥ TI cut | 0.200 | 0.129 [0.125, 0.133] | 0.0196 | 0.260 [0.241, 0.276] | 0.0196 |
| ≤ TD cut | 0.200 | 0.194 [0.188, 0.202] | 0.235 | 0.226 [0.213, 0.234] | 0.0196 |
| both tails | 0.400 | 0.323 [0.314, 0.331] | 0.0196 | 0.486 [0.467, 0.504] | 0.0196 |
| below 0.5 | 0.305 | 0.290 [0.283, 0.298] | 0.0196 | 0.302 | 0.57 |
| s.d. | 0.110 | 0.091 [0.090, 0.092] | 0.0196 | 0.121 | 0.0196 |
| excess kurtosis | −0.14 | −0.35 [−0.41, −0.28] | 0.0196 | −0.61 | 0.0196 |
| 5th / 95th pct | 0.392 / 0.748 | 0.405 / 0.700 | 0.0196 / 0.0196 | 0.371 / 0.759 | 0.0196 / 0.0196 |
| **Macaque** (1,123 units) | | | | | |
| ≥ TI cut | 0.200 | 0.204 [0.192, 0.219] | 0.51 | 0.243 [0.225, 0.262] | 0.0196 |
| ≤ TD cut | 0.200 | 0.263 [0.248, 0.282] | 0.0196 | 0.257 [0.231, 0.279] | 0.0196 |
| both tails | 0.401 | 0.468 [0.449, 0.488] | 0.0196 | 0.499 [0.476, 0.527] | 0.0196 |
| below 0.5 | 0.413 | 0.415 | 0.86 | 0.420 | 0.57 |
| s.d. | 0.109 | 0.101 [0.099, 0.102] | 0.0196 | 0.121 | 0.0196 |
| excess kurtosis | +0.39 | −0.75 [−0.87, −0.62] | 0.0196 | −0.37 | 0.0196 |
| 5th / 95th pct | 0.346 / 0.710 | 0.359 / 0.677 | 0.0196 / 0.0196 | 0.320 / 0.722 | 0.0196 / 0.059 |

## 2 · Three-point on rotated units (full rotation; labels from the rotated units on the other trial half)

Across-task accuracy:

| | real TD / random / TI | rotated mean [95 %] TD / random / TI | real TI − random (P vs rotation) | real TD − random (P vs rotation) | rotations with TI > random > TD, both P < 0.05 |
|---|---|---|---|---|---|
| Mouse (35) | 0.502 / 0.738 / 0.850 | 0.531 / 0.725 / 0.843 [TD 0.519–0.541] | +0.113 vs +0.118 (0.14) | −0.235 vs −0.195 (0.0196) | 50/50 |
| Macaque (15) | 0.319 / 0.598 / 0.808 | 0.296 / 0.580 / 0.793 | +0.210 vs +0.213 (0.78) | −0.279 vs −0.284 (0.71) | 50/50 |

The real-neuron three-point on this input matches the paper's: mouse 0.499 / 0.738 / 0.847, macaque 0.318 / 0.597 / 0.803.

## What it means

**Do real neurons sit closer to the shared and task-specific axes than random mixing predicts?**
- **Mouse: yes on the shared side, no on the task-specific side.** 20 % of real neurons sit above the TI cut against 12.9 % of randomly mixed units, about 1.55 times as many (P = 0.0196, outside all 50 rotations). The real distribution is wider (s.d. 0.110 vs 0.091) and has a heavier upper tail (95th percentile 0.748 vs 0.700). Its TD tail is the same as random mixing (20.0 % vs 19.4 %, P = 0.24).
- **Macaque: no.** The TI tail equals random mixing (20.0 % vs 20.4 %, P = 0.51). The TD tail is lighter than random mixing (20.0 % vs 26.3 %): random mixing makes more apparent TD units than the real data has. The real distribution is more peaked with longer extremes (kurtosis +0.39 vs −0.75), so a few units sit far out but fewer sit in the TD tail.

**Which claims does the surrogate reproduce?** The subset effects. TI-only > random > TD-only holds on rotated units in every rotation, at almost the same size. The macaque differences match the real ones (P = 0.78 and 0.71); the mouse TI − random gap matches (P = 0.14), and only the mouse TD deficit is larger in the real data (−0.235 vs −0.195, P = 0.0196).

So the three-point, the sweep and the removal follow from the population's geometry: partly aligned coding directions plus unit-to-unit variation in loadings. They hold for any reliably labelled units, and are not evidence that TI and TD are distinct neuron types.

What the surrogate does *not* reproduce, and what therefore is about single neurons:
- the excess of mouse neurons in the shared (TI) tail;
- in the macaque, the shape of the distribution (more central mass and longer extremes than mixing).

**The 3-D surrogate.** Rotating only within the coding-direction / task-axis subspace gives heavier tails than the real neurons in both species (both-tail share 0.49 / 0.50 vs 0.40 / 0.40). Spreading each unit's loadings at random within the coding subspace makes more extreme units than the data has. In that restricted sense, real neurons are less axis-aligned than a random rotation of the coding subspace. This surrogate also redistributes which units carry the coding signal, so I'd treat it as secondary to the full rotation.

**For the paper:**
1. State that the TI / TD subset effects are a property of the population code's geometry. A random-mixing surrogate reproduces them, so they should not be read as evidence for distinct cell types.
2. Keep "TI / TD as graded tails", which matches the earlier categorical analyses.
3. Add one positive single-neuron claim for the mouse: more neurons sit on the shared axis than random mixing predicts (20 % vs 13 % beyond the TI cut).

**Stop.** Stage 5 (robustness additions) is next.
