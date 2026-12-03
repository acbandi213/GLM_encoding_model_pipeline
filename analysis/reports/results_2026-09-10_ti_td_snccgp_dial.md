# The TI / TD dial for partial generalization — one recipe, two species

> **In one paragraph.** With task-invariant (TI) and task-dependent (TD)
> neurons defined by the same per-neuron generalization index in both
> datasets (snCCGP: a decoder of the variable trained in one context and
> tested in the other, one neuron at a time; top and bottom quartiles of the
> variable-encoding group), and with the index and the decoding taken from
> disjoint halves of each session's trials, the same two results hold in mouse
> PPC and macaque FEF. **(1)** TI neurons carry the variable across contexts
> and TD neurons do not: mouse choice 0.90 vs 0.55 (35 sessions), FEF
> hemifield 0.73 vs 0.37 (19 sessions), both p < 1e-5, with within-context
> accuracy high for both classes. **(2)** The share of TI neurons is the
> dial: with every session decoded from the same number of neurons (N = 15),
> across-context accuracy rises with % TI at +0.053 per 10 percentage points
> in the mouse (r = +0.83, p = 3e-10, 37 sessions) and +0.034 per 10 points in
> FEF (r = +0.63, p = 0.002, 22 sessions), and falls with % TD (−0.056 and
> −0.031 per 10 points; r = −0.60 and −0.43). The mouse slope is the same in
> each of the three mice with enough sessions (+0.043 to +0.046 per 10
> points; r = +0.70 to +0.81). The one species difference is what TD means:
> FEF's low tail stays below chance on independent trials (0.44, p = 8e-5,
> reversed tuning), the mouse's returns to chance (0.50, no transferable
> signal).

2026-09-10 · notebook `analysis/notebooks/TI_TD_snCCGP_dial.ipynb` (generated
by `analysis/build_ti_td_snccgp_dial_notebook.py`; ~5 min with caches) ·
figures `figures/ti_td_snccgp_dial/` (`decoding_TI_TD`, `dial_TI_TD`, the z-scored
variants, `snccgp_histograms`, `behavior_vs_dial`; tables `decoding_TI_TD.csv`,
`dial_slopes.csv`, `raw_vs_zscored.csv`, `behavior_vs_dial.csv`) · intermediates
`{BASE_DATA_PATH}/_ti_td_snccgp_dial_cache/`. The exploratory notebook that led
here (CPI axis, fixed-count dial, the mouse DGI and its controls) is
`TI_TD_choice_direction_decoding.ipynb` with its own results doc.

## 1. Question

Akhil (2026-09-10): show, for both datasets and with the same comparison,
the decoding accuracy of the variable (mouse choice; monkey direction as
hemifield) from TI and from TD variable-encoding neurons, and the session's
% TI and % TD versus its across-context accuracy with the fitted slope. The
claim these should test: the proportion of TI versus TD neurons is the dial
that sets partial generalization at the population level.

## 2. Method — identical in both datasets

| | Mouse PPC | Macaque FEF |
|---|---|---|
| variable | choice L vs R, all trials (31% errors) | movement direction as hemifield L vs R, correct trials, 90°/270° excluded |
| neuron group | choice neurons: GLM + lesion class = Choice (8,187 of 25,114 responsive; 15–518 per session, median 172) | direction neurons: GLM movement-epoch tuning defined in both tasks (1,785 of 4,151 QC-passed responsive; 4–200+ per session, median 64) |
| feature per trial | mean activity in the choice window (gate-0 cache) | spike count, movement-locked ±50 ms (WP1 epochs), bilateral probes pooled |
| per-neuron index | snCCGP (`analysis/sn_ccgp.py`, fast threshold decoder; 5-fold within, train-one/test-other across; signed) | same |
| classes | TI = top quartile, TD = bottom quartile of the index, cuts pooled over sessions (mouse TI ≥ 0.644 / TD ≤ 0.49; FEF TI ≥ 0.566 / TD ≤ 0.47) | same |
| decoding | `StandardScaler` + `LinearSVC` (balanced); within = stratified 5-fold per context, across = train one context / test the other; TI and TD unit-count matched (≥ 6, 5 draws) | same |
| dial | % TI, % TD of the group vs across-context accuracy from N = 15 group neurons (10 draws); sessions with < 15 group neurons excluded (mouse 0, FEF 4) | same |
| circularity control | index, classes, percentages from one random half of trials (stratified by context × label); all decoding on the other half; both assignments averaged — **the headline**. Same-trial numbers in the tables for reference | same |
| unit, markers | session; mouse n = 39, FEF n = 26 (circle S, square Y) | |

Split-half reliability of the index over the group: mouse r = 0.64
(8,187 neurons), FEF r = 0.74 (1,785 units).

## 3. Results

### 3a. Decoding from TI and from TD neurons

![decoding](../../figures/ti_td_snccgp_dial/decoding_TI_TD.svg)

Disjoint trials, unit-count matched:

| | mouse choice, within | mouse choice, across | FEF hemifield, within | FEF hemifield, across |
|---|---|---|---|---|
| TI | 0.922 ± 0.011 | **0.898 ± 0.012** | 0.872 ± 0.018 | **0.728 ± 0.018** |
| TD | 0.701 ± 0.018 | **0.545 ± 0.009** (above chance, p = 2e-5) | 0.808 ± 0.021 | **0.372 ± 0.022** (below chance, p = 3e-5) |
| random subset, same n (reference) | 0.831 | 0.779 | 0.817 | 0.583 |
| TI − TD | 0.220 (p = 6e-11) | **0.353 (p = 6e-11)** | 0.063 (p = 4e-5) | **0.356 (p = 4e-6)** |
| sessions | 35 | 35 | 19 | 19 |

Same-trial reference (index and decoding on all trials): mouse TI 0.925 /
TD 0.410 (37 sessions); FEF TI 0.766 / TD 0.319 (18 sessions). The mouse TD
value moves from below chance to just above it when the trials are disjoint;
the FEF TD value stays below chance.

### 3b. The dial

![dial](../../figures/ti_td_snccgp_dial/dial_TI_TD.svg)

Disjoint trials; y = across-context accuracy from N = 15 group neurons on the
decoding half; x from the index half:

| dataset | x | n | slope per 10 pct (± se) | r (p) | Spearman ρ (p) | mean y | x range |
|---|---|---|---|---|---|---|---|
| mouse choice | % TI | 37 | **+0.053 (0.006)** | **+0.83 (3e-10)** | +0.79 (7e-9) | 0.71 | 7–42 |
| mouse choice | % TD | 37 | **−0.056 (0.013)** | **−0.60 (8e-5)** | −0.63 (3e-5) | 0.71 | 15–42 |
| FEF hemifield | % TI | 22 | **+0.034 (0.009)** | **+0.63 (0.002)** | +0.64 (0.001) | 0.58 | 6–35 |
| FEF hemifield | % TD | 22 | **−0.031 (0.015)** | **−0.43 (0.049)** | −0.45 (0.037) | 0.58 | 15–37 |

With y decoded from all of the session's group neurons instead (count not
controlled): mouse % TI r = +0.70, slope +0.071 / 10 pct; % TD r = −0.47; FEF
% TI r = +0.56 (26 sessions), slope +0.057; % TD r = −0.49. Same-trial
versions: mouse % TI r = +0.87, % TD −0.71; FEF % TI r = +0.41 (p = 0.056),
% TD −0.31 (n.s.).

Per animal (disjoint, N = 15): mouse IS-2-1L (13 sessions) % TI r = +0.70,
slope +0.043 / 10 pct; JP-2-1L (6) +0.78, +0.046; KO-5-1L (8) +0.81, +0.046;
% TD r = −0.35, −0.66, −0.65. Monkey S (16 sessions) % TI r = +0.35, slope
+0.024; % TD r = −0.72. Monkey Y (6 sessions with ≥ 15 direction neurons)
% TI r = +0.80, slope +0.038; % TD r = +0.57 (six points; not interpretable).

### 3c. What the low end of the index is, on independent trials

Neurons scoring below 0.45 on the selecting half, scored on the other half:
mouse mean 0.502 (50% below 0.5; session-level 0.507 ± 0.004, 39 sessions,
p = 0.19 vs 0.5); FEF mean 0.444 (77% below 0.5; session-level 0.450 ± 0.010,
25 sessions, p = 8e-5). The high tail (≥ 0.65) replicates in both (0.69,
0.68). FEF's TD neurons are reversed; the mouse's TD neurons carry no
transferable choice signal.


### 3d. Per-context z-scoring (robustness of the recipe to context gain and offset)

![z](../../figures/ti_td_snccgp_dial/dial_TI_TD_zscored.svg)

The raw index sets its threshold on the training context's response scale,
so a neuron whose overall rate changes between contexts with its preference
intact is scored as not transferring. Here every neuron is z-scored within
each context (label-agnostic statistics of the trials in use) before the
index and the decoders run. The index barely changes (Spearman ρ raw vs z:
mouse 0.91, FEF 0.95; class agreement κ 0.74 in both; fraction below 0.5
unchanged, mouse 25%, FEF 40%).

| dataset | variant | TI across | TD across | gap | % TI slope / 10 pct | r (p) | % TD slope | r (p) |
|---|---|---|---|---|---|---|---|---|
| mouse | raw | 0.898 | 0.545 | 0.353 | +0.053 | +0.83 (3e-10) | −0.056 | −0.60 (8e-5) |
| mouse | z-scored | 0.893 | 0.541 | 0.352 | +0.058 | +0.86 (6e-12) | −0.067 | −0.58 (2e-4) |
| FEF | raw | 0.728 | 0.372 | 0.356 | +0.034 | +0.63 (0.002) | −0.031 | −0.43 (0.049) |
| FEF | z-scored | 0.765 | 0.346 | 0.419 | +0.033 | +0.41 (0.060) | −0.041 | −0.35 (0.11) |

The mouse is unchanged. In FEF the class contrast grows (aligned units with a
task-level rate change move into TI, so TI transfers better and the gap
widens to 0.42) while the dial weakens to r = +0.41 (p = 0.06) with the same
slope. The raw recipe stays the headline because it is the same convention
as the population decoders; the z-scored version is the robustness check and
both are reported.

### 3e. The distribution of the index

![hist](../../figures/ti_td_snccgp_dial/snccgp_histograms.svg)

Per neuron (index on all trials): mouse choice neurons median 0.57, 25%
below 0.5; FEF direction neurons median 0.52, 40% below 0.5 — the FEF
distribution sits lower and has the heavier low tail, which §3c showed to be
genuinely reversed. Per session: the session median index and the session's
% TI (the dial's x) both spread more widely in FEF than in the mouse.

### 3f. Does the dial predict the animal's task accuracy? (exploratory)

![beh](../../figures/ti_td_snccgp_dial/behavior_vs_dial.svg)

Task accuracy per session (mouse: fraction correct per context from the
trial table; monkey: correct / total trials per task from the WP0 survey),
against the session's % TI, its across-context accuracy and its
within-context accuracy at N = 15 (`behavior_vs_dial.csv`).

| dataset | predictor | task accuracy (mean of contexts): r (p) | per animal |
|---|---|---|---|
| mouse (37) | % TI | +0.36 (0.028) | +0.24, +0.21, +0.32 |
| mouse | across-context accuracy | +0.39 (0.017) | +0.40, +0.33, +0.35 |
| mouse | within-context accuracy | **+0.46 (0.004)** | |
| mouse | % TD | +0.04 (0.80) | |
| FEF (22) | % TI | +0.63 (0.002), Spearman +0.27 (0.23) | S −0.45, Y +0.25 |
| FEF | across-context accuracy | +0.56 (0.006) | S +0.05, Y +0.56 |
| FEF | within-context accuracy | **+0.73 (1e-4)** | |
| FEF | % TD | −0.08 (0.74) | |

Reading. Behavior tracks how strongly the variable is encoded in the session
(within-context decodability) more than how it generalizes; the % TI
relation is weak in the mouse (driven by the visual context, r = +0.40, not
the audio, +0.07) and in FEF it is a between-monkey difference (Monkey Y has
lower accuracy and fewer TI neurons; within Monkey S the sign is negative).
The dial predicts the code's generalization, not the animal's accuracy.

## 4. Reading

1. **The class contrast is the same in both species and is not
   circular.** On trials the index never saw, TI neurons transfer the
   variable (0.90 / 0.73) and TD neurons do not (0.55 / 0.37), while both
   classes decode well within context (mouse TD 0.70; FEF TD 0.81, nearly
   equal to TI). The FEF gap is the same size as the mouse's (0.36 vs 0.35)
   despite lower absolute accuracies.
2. **The proportion of TI neurons is the dial, in both species, with the
   count held fixed.** Fifteen neurons from a session with 40% TI choice
   neurons transfer at about 0.85; fifteen from a session with 10% TI at
   about 0.65. The slope is consistent across mice (+0.043 to +0.046 per 10
   points) and present in both monkeys for % TI; the % TD side is weaker and
   is carried by Monkey S in FEF.
3. **The species differ in what a TD neuron is.** FEF's TD tail is reversed
   on independent trials; the mouse's is at chance. That is the earlier
   "reversed neurons" claim restated on identical footing: present in FEF,
   absent in mouse PPC choice neurons on all trials.
4. **Caveats that stay.** The index is a threshold decoder on one feature,
   so absolute values differ between calcium window means and spike counts;
   only ranks, contrasts and slopes are compared across species. The FEF
   hemifield collapse is blind to units tuned to 90° / 270° in both tasks
   (they score ~0.5 and land in the middle, never in TI or TD). Sessions with
   fewer than 15 direction neurons (4 of 26, all small-yield) are not in the
   FEF dial. Monkey Y contributes 6 sessions to the dial.
