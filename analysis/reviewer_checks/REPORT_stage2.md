# Reviewer checks · Stage 2: consistency across tasks or signal strength? (2026-10-22)

Notebook `stage2_strength.ipynb` (executed). Tables `tables/stage2_*.csv` (full precision). Figures `figures/stage2_ratio_hist.{png,svg}` and `figures/stage2_strength_matched_three_point.{png,svg}`.

Every number comes from the full setting on the v5 data: labels `066f0f72`, readouts as Figure 4 (`ed8664c1`). The strength-matched run is `e97d8f16`. The tail-size label tables are `cd7b2b17` (10 %), `da43215a` (20 %) and `f315c07a` (30 %). Session is the unit throughout. Tests are two-sided Wilcoxon signed-rank with exact P.

**Question.** A weakly tuned neuron sits near 0.5 on the index whatever its consistency. Does the TD tail just collect weak neurons and the TI tail strong ones?

**Short answer.** Strength explains part of the index:
- Spearman ρ between the index and within-task accuracy is 0.62 in the mouse and 0.27 in the macaque.
- In the mouse, strength accounts for about 60 % of the TI advantage over random.

Strength does not explain TD:
- Matched for strength, TD-only populations still transfer far worse than random (Δ −0.21 mouse, −0.28 macaque; 1/35 and 0/15 sessions above).
- TI-only still beats strength-matched random (Δ +0.04 mouse, 34/35 sessions; +0.14 macaque, 14/15).

## 1 · Per-neuron transfer ratio, (index − 0.5) / (within − 0.5), neurons with within ≥ 0.55

| | Mouse | Macaque |
|---|---|---|
| neurons kept / all | 5,177 / 8,187 (63 %) | 655 / 1,123 (58 %) |
| clipped at ±1.5 for display | 288 | 3 |
| median ratio: TD / Int / TI | −0.98 / 0.88 / 1.01 | −1.00 / 0.80 / 1.00 |
| Spearman ratio vs within, pooled / median over sessions | 0.115 / 0.105 | 0.051 / 0.067 |
| Spearman index vs within, same neurons, pooled / session median | 0.671 / 0.647 | 0.308 / 0.297 |
| Spearman index vs within, all choice neurons, pooled / session median | 0.617 / 0.598 | 0.271 / 0.232 |

Session medians use sessions with ≥ 10 kept neurons: 37 mouse, 18 macaque.

- **What it shows.** Dividing out a neuron's own strength removes almost all of the index's dependence on it (ρ 0.62 → 0.11 mouse, 0.27 → 0.05 macaque), and the classes still separate on the ratio.
- **Caveat.** The TD medians near −1 are partly selection: TD neurons were picked for a low index, so the median exaggerates how much they reverse. What carries the argument is that the ratio is almost independent of strength.

## 2 · Strength-matched three-point (across-task accuracy)

Each TI or TD draw gets a random partner with the same number of neurons in each quintile of best-task accuracy. Quintiles are taken within the session's choice neurons on the label half.

| | n | TD-only | random, TD-matched | random | random, TI-matched | TI-only |
|---|---|---|---|---|---|---|
| Mouse | 35 | 0.499 | 0.708 | 0.738 | 0.807 | 0.847 |
| Macaque | 15 | 0.318 | 0.594 | 0.597 | 0.658 | 0.803 |

| | TI − TI-matched | P | sessions | TD − TD-matched | P | sessions |
|---|---|---|---|---|---|---|
| Mouse | +0.040 | 2.91e-10 | 34/35 | −0.209 | 1.16e-10 | 1/35 above |
| Macaque | +0.144 | 1.22e-04 | 14/15 | −0.276 | 6.10e-05 | 0/15 above |

How well the matching worked, as mean best-task accuracy (TI vs its match; TD vs its match):
- **Mouse:** 0.748 vs 0.740 (P = 5.8e-10), and 0.620 vs 0.622. A small residual remains in the top quintile.
- **Macaque:** 0.770 vs 0.764 (P = 0.064), and 0.691 vs 0.694 (P = 0.52).

Within-task accuracy of TI-only vs its strength-matched random is 0.883 vs 0.872 (mouse) and 0.859 vs 0.862 (macaque, P = 0.72). So the macaque TI advantage across tasks (+0.144) comes with no within-task advantage at all.

How much of each gap strength explains:
- **TI over random:** strength-matching shrinks it from +0.109 to +0.040 in the mouse (about 60 % strength) and from +0.206 to +0.144 in the macaque (about 30 %).
- **TD below random:** strength-matching barely changes it (−0.239 → −0.209 mouse; −0.279 → −0.276 macaque).

## 3 · Tail size (10 equal-count bins in both species)

| tail | species | n | TD-only | random | TI-only | TI vs random P | TD vs random P | removal −TI vs random (P) | removal −TD vs random (P) |
|---|---|---|---|---|---|---|---|---|---|
| 10 % | Mouse | 28 | 0.475 | 0.713 | 0.861 | 7.45e-09 | 7.45e-09 | −0.047 (1.46e-11) | +0.018 (1.46e-11) |
| 20 % | Mouse | 35 | 0.499 | 0.738 | 0.847 | 5.82e-11 | 1.16e-10 | −0.091 (1.46e-11) | +0.029 (1.46e-11) |
| 30 % | Mouse | 35 | 0.519 | 0.768 | 0.854 | 5.82e-11 | 5.82e-11 | −0.135 (1.46e-11) | +0.039 (1.46e-11) |
| 10 % | Macaque | 8 | 0.299 | 0.598 | 0.820 | 0.0078 | 0.0078 | −0.130 (1.91e-06) | +0.080 (1.91e-06) |
| 20 % | Macaque | 15 | 0.318 | 0.597 | 0.803 | 6.10e-05 | 6.10e-05 | −0.186 (2.86e-06) | +0.104 (2.86e-06) |
| 30 % | Macaque | 17 | 0.330 | 0.599 | 0.779 | 1.53e-05 | 1.53e-05 | −0.221 (9.54e-07) | +0.120 (1.91e-06) |

Removal n = 37 mouse sessions; 20–21 macaque sessions.

The three-point and the removal hold at every tail size. The macaque 20 % row with 10 bins equals the paper's 1-of-5 row exactly. At 10 % only 8 macaque sessions have ≥ 6 TI and ≥ 6 TD neurons.

## 4 · Split-half reliability of the index

Spearman between the two halves of each of the 10 paper splits:

| | sessions | per-session median | pooled | Spearman–Brown (session median) | shuffle null: mean / 95th pct / max | empirical P |
|---|---|---|---|---|---|---|
| Mouse | 39 | 0.520 | 0.539 | 0.684 | 0.001 / 0.026 / 0.035 | 0.0099 |
| Macaque | 21 | 0.588 | 0.601 | 0.741 | 0.001 / 0.070 / 0.098 | 0.0099 |

The empirical P of 0.0099 is the smallest possible with 100 shuffles. The null shuffles choice within each task, redraws the halves and recomputes the index. The index is a reliable neuron property, about as reliable as within-task accuracy in the Gate 1 check (0.60, all mouse neurons).

## 5 · Retained fraction per session (the number for the main text)

(across − 0.5) / (within − 0.5) for the Figure 4h, n populations. Every session's populations have within ≥ 0.55, so the filtered version is identical.

| | n | TD-only | random | TI-only | TI vs random P | TD vs random P | TI vs TD P |
|---|---|---|---|---|---|---|---|
| Mouse | 35 | 0.087 (median 0.056) | 0.718 (0.738) | 0.903 (0.926) | 2.91e-10 | 1.46e-09 | 2.91e-10 |
| Macaque | 15 | −0.531 (−0.597) | 0.333 (0.349) | 0.843 (0.844) | 6.10e-05 | 6.10e-05 | 6.10e-05 |

Suggested text: TI-only populations retain 90 % (mouse) and 84 % (macaque) of their within-task choice signal across tasks, a random population of the same size retains 72 % and 33 %, and TD-only populations retain 9 % and −53 %.

## What it means

TI and TD still differ after strength matching. The TD deficit is almost entirely about consistency: matching strength moves it by ≤ 0.03. The TI advantage is partly strength in the mouse, where about 40 % of it survives matching. It is mostly not strength in the macaque, where 70 % survives and the matched random has the same within-task accuracy.

The index is correlated with strength in the mouse (ρ 0.62) but is reliable (split-half ρ 0.52–0.59 against a null near 0). A strength-normalized version of it (the ratio) still splits the classes.

For the paper:
- report the strength-matched comparison next to Fig. 4h,n;
- report the retained fraction in the main text;
- say that roughly half of the mouse TI advantage reflects stronger tuning.

**Stop.** Stage 3 (pursuit step split, monkey S) is next.
