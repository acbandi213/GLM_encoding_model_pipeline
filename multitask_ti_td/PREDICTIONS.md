# Pre-registered predictions — multitask TI / TD study

Each section is written before the training it predicts and scored afterwards (met / not met / reversed). Scores are added below
the predictions, never by editing them.

---

## Phase 0 — battery validation (written 2026-10-19, before the Phase 0 training runs)

Networks: 10 seeds × {Softplus, ReLU}, 256 units, Yang's 20 tasks + 7 anchor tasks, interleaved training, layout `separate`
(Pursuit and Cat-B answer on a second output ring).

P0.1 Every network of both activations reaches Yang performance ≥ 0.90 on every one of the 27 tasks.
P0.2 The anchor tasks are easy (≥ 0.95 each) and their hemifield choice accuracy is ≥ 0.95.
P0.3 Normalised task-variance clustering finds distinct clusters: best k between 8 and 20 for Softplus (Yang: about 15 for 20
     tasks); ReLU similar.
P0.4 FTV shapes match Yang's Fig. 4 in the network average: DM 1 vs Anti peaks at both ends (disjoint); Dly DM 1 vs DM 1 skewed
     to one side (inclusive); Ctx DM 1 vs Ctx DM 2 has peaks at both ends plus a central peak (disjoint-equal).
P0.5 Cluster lesions are task-family specific: silencing one cluster hurts a subset of tasks and spares the rest.

**Amendment (2026-10-19, ~14:00, before any result of the new runs).** The first Phase 0 runs (Yang's coherences, `p0_*`) plateaued
below 0.90 on the low-coherence DM tasks and DNMS at 10,000 steps (Yang trained 10 million trials; we had 0.64 million). They were
stopped; their 10,000-step read-out is kept as the "Yang's difficulty" reference. The Phase 0 networks scored against P0.1–P0.5 are
now `p0e_*`: the same battery with the reference code's `easy_task` coherences (DM ×10, Dly DM ×2), its DMS / DNMS non-match
offset (≥ 20°, Methods say 10°) and its 100 ms unscored trial start. Predictions P0.1–P0.5 unchanged.

**Scored 2026-10-19 (networks `p0e_*`, 20,000 steps; details in REPORT.md Phase 0).**
- P0.1 **not met**: DNMS < 0.90 in 10 / 10 ReLU (mean 0.85) and 5 / 10 Softplus (mean 0.90) networks; excluding DNMS, 7 / 10 and
  8 / 10 networks are ≥ 0.90 on every task (the rest miss by ≤ 0.06 on a delayed decision or DMS task).
- P0.2 **met**: anchors ≥ 0.965 (Yang rule), right / left choice accuracy ≥ 0.985.
- P0.3 **partly met**: Softplus median best k 18.5 (ReLU 13), but range 9–29 and a flat silhouette curve (0.28–0.30 for k ≥ 8;
  shuffled 0.06–0.14); k chosen among k ≥ 5 (k = 2 often edges out the flat curve).
- P0.4 **met**: DM 1 / Anti disjoint, Ctx DM 1 / 2 disjoint-equal, Dly DM 1 / DM 1 skewed toward Dly DM 1 (weak in Softplus).
- P0.5 **met**: one cluster's lesion hurts a median of 2–3 of 27 tasks by > 0.10.

---

## Q1 — which task relationship makes units reuse the same choice code? (written 2026-10-19, before the shared-output training)

**Networks.** Phase 0 networks (layout `separate`: Pursuit and Cat-B answer on ring B) and new networks with layout `shared`
(everything on ring A); 10 seeds × {Softplus, ReLU} each; easier decision coherences; 20,000 steps.

**Measures, fixed now.**
- Choice = hemifield of the network's response (right / left); trials without a response (no-go) are left out.
- Per unit and task pair: the paper's snCCGP (`analysis/sn_ccgp.py`, fast estimator) between the two tasks; within-task accuracy;
  signed d′ per task; gain-free FTV_d = (d′₁² − d′₂²) / (d′₁² + d′₂²).
- Group = units with within-task accuracy ≥ 0.55 in either task.
- Four classes of group units:
  - one-task: |FTV_d| ≥ 0.5;
  - shared-same: |FTV_d| < 0.5 and d′₁ d′₂ > 0;
  - shared-reversed: |FTV_d| < 0.5 and d′₁ d′₂ < 0;
  - (units outside the group are untuned).
- TI / TD = top / bottom 20 % of snCCGP, pooled over all pairs and networks of one condition, so %TI can differ between pairs.
- Population across-task decoding: the paper's `cd_decode` on all active units; population share = (across − .5) / (within − .5).
- Single-cell share = (mean snCCGP − .5) / (mean within − .5) over group units, with group membership decided on one half of
  the trials and the score taken on the other (the held-out form used for the data).
- Window:
  - Pre-go (last 300 ms before the go cue) for pairs whose two tasks both carry the choice before go.
  - Otherwise the response window (100–400 ms after go). This applies to RT Go / RT Anti, the four match / non-match tasks and
    Pursuit, because their choice is not determined before go.
  - Both windows are reported for every pair as a check.
- Comparisons with data (Q1-F4) use the measured read-out:
  - data trial counts: modality anchor 50 per cell (mouse), movement 150 (FEF), task and effector 80 (human);
  - measurement noise k, calibrated only so the mean within-task accuracy of the held-out-gated units equals the data's (M2
    0.567, PPC 0.600, FEF 0.565, human task 0.542, human effector 0.535; `analysis/transfer_extremes/cache/survival.csv`).

**Predictions** (Akhil's hypothesis from the brief, made concrete). Unless stated, they hold in both activations.

- Q1.1 **Reversed mapping reverses the code.** In the pro / anti pairs (Go–Anti, RT Go–RT Anti, Dly Go–Dly Anti), population
  across-task decoding is below 0.5, and shared-reversed is the largest class among units tuned in both tasks (> 50 % of the
  shared units).
- Q1.2 **A changed input stream gives TI or one-task units, not reversed ones** (Go Mod1–Go Mod2): single-cell share ≥ 0.7,
  population share ≥ 0.8, shared-reversed < 10 % of group units.
- Q1.3 **A changed cognitive operation gives one-task units** (Cat–Match): one-task is the largest class (> 50 % of group units)
  and the single-cell share is below the modality pair's.
  - The shared output pulls the other way here (both tasks answer yes = right, no = left on ring A). I expect the operation to
    win in the pre-go window and the shared output to win in the response window.
- Q1.4 **Effector anchor.**
  - With separate rings (Cat vs Cat-B): single-cell share ≤ 0.4, and ≥ 20 % of the units tuned in both tasks are reversed.
  - With one shared ring: share ≥ 0.9; the two tasks are then identical apart from the rule input, so this is a control.
- Q1.5 **Movement anchor.**
  - With separate rings (Sac vs Pursuit): population across-task decoding < 0.5 (reversed, as in the two-task model's 0.46).
  - With a shared ring: > 0.5. Single-cell share with a shared ring exceeds separate rings by ≥ 0.3.
- Q1.6 **Ordering of the anchors matches the data** (measured read-out, single-cell share): human effector ≥ mouse (M2, PPC) >
  human task > FEF.
  - The model's mapping is: effector (shared ring) ≥ modality > task > movement (separate rings).
  - Spearman ρ between model and data shares over the five data rows ≥ 0.8, with M2 and PPC both mapped to the modality anchor.
  - Note: the separate-ring effector anchor is predicted (Q1.4) to transfer poorly, the opposite of the human effector data
    (share ≈ 1.1). Matching the human effector row would therefore require the human button / saccade responses to behave like a
    shared output.
- Q1.7 **The paper's session law holds over task pairs** (Q1-F5).
  - Over pairs (all networks of a condition), %TI predicts population across-task decoding (Spearman ρ ≥ 0.6).
  - % shared-reversed predicts it negatively (ρ ≤ −0.6).
- Q1.8 **The map does not depend on the activation function.** Spearman ρ between Softplus and ReLU over pairs ≥ 0.7, both for
  the median snCCGP and for population across-task decoding.

**Scored 2026-10-19** (details and numbers in REPORT.md, Q1). Rule added after the first look at the shared networks: a network
is left out of a pair when it performs either task below 0.80 (2 ReLU-shared networks on Match, 3 ReLU-separate on DNMS).
- Q1.1 **not met**: pro / anti across 0.61–0.78, reversed 37–45 % of shared units; partial transfer, not reversal.
- Q1.2 **partly met**: population share 0.89–0.99 (met), single-cell share 0.56–0.59 (not met), reversed 8–12 % (borderline).
- Q1.3 **met**: one-task 63–74 %, share 0.04–0.12 below the modality pair.
- Q1.4 **met**: separate share 0.15–0.22, reversed 23 % / 64 % of shared units; shared 0.96–0.97.
- Q1.5 **partly met**: separate 0.49 (chance, not < 0.5 in substance); shared 0.99; share gap 0.45–0.51.
- Q1.6 **partly met**: rank correlation with the five data rows 0.7 / 0.9 (shared ring), 0.1 / 0.3 (separate); population 1.0
  (shared); magnitudes off for modality (0.6 vs 0.8), task (0.6 vs 0.4), FEF (0.55 or 0.00 vs 0.23).
- Q1.7 **met**: %TI ρ 0.75–0.95, % reversed ρ −0.73 to −0.84.
- Q1.8 **met**: Softplus vs ReLU ρ 0.86–0.92.

---

## Faithful mouse pair and partial pursuit output (written 2026-10-26, before training)

**Why.** Two gaps between the anchors and the real tasks (REPORT, 2026-10-26 critique):
- The mouse visual cue is grating ORIENTATION (0° → left, 90° → right): it has no side. Go Mod1 / Go Mod2 give both tasks a
  location cue and an answer that points at it, plus a task-specific rule unit the mice never get.
- With one shared eye ring Sac / Pursuit transfers far more than FEF (measured read-out 0.95 vs 0.65); with separate rings far less
  (0.50).

**Networks.** ReLU, 10 seeds, 256 units, 20,000 steps, the Fig. 5 settings (`--easy_dm --ref_code`). Battery = the 27 Fig. 5 tasks
(Cat-B answers on ring A, as in Fig. 5) + two new tasks, layout `partial` with pursuit share g ∈ {0.25, 0.5, 0.75}. Endpoints
g = 0 and g = 1 are the existing `p0e_relu_separate` and `q1_relu_shared` networks (27 tasks; caveat: no T-maze tasks, and in
`separate` Cat-B also answers on ring B).
  Amended before training: g = 0 and g = 1 are ALSO trained in the new battery (layout `partial`, so Cat-B on ring A); those
  are the endpoints used for D.1–D.4, and the old networks are kept as a check.
- **T-maze Vis**: a new 32-unit orientation ring (orientation × 2 on the circle), grating 0° or 90°; answer left (180°) for 0°, right
  (0°) for 90°. Only this task uses the ring, so the cue-to-side map is arbitrary.
- **T-maze Aud**: a sound at −90° (left, ring angle 180°) or +90° (right, 0°) on ring mod 2; answer toward it.
- Both: two cue values only, two answers only, Go Mod1 timing (cue on until the end, go at fixation offset), and ONE shared
  "T-maze" rule unit: the task is told only by which cue arrives (the mice switch blocks with no signal but the new cue).
- **Partial pursuit output**: pursuit's target bump is split, a fraction g on ring A (the eye ring every other task uses) and 1 − g on
  its own ring B. Same direction on both; performance from the sum of the two rings. g = 0 is `separate`, g = 1 is `shared`.

**Read-out.** `paper_link`'s measured read-out (data trial counts, measurement noise calibrated only on within-task accuracy:
PPC for the mouse pairs, FEF for Sac / Pursuit), 20 % tails pooled over the 10 networks. Old pair in the same networks = Go Mod1 /
Go Mod2. Data values: PPC across ≈ 0.82–0.87, three-point 0.54 / 0.79 / 0.91; FEF across 0.65, 0.32 / 0.60 / 0.80, 42 % of
snCCGP below 0.5. Baselines (Fig. 5 networks, measured read-out): Go Mod1 / Mod2 full across 0.98, TD-only 0.34, TD units
one-task 77 % / reversed 22 %; Sac / Pursuit full across 0.50 (g = 0) and 0.95 (g = 1), TD-only 0.29 / 0.41.

Predictions:
- F.0 Every network reaches ≥ 0.90 on both T-maze tasks and on Pursuit at every g; the other 26 tasks are no worse than in Fig. 5.
- F.1 **Faithful mouse TD units do not reverse.** TD-only across-task accuracy ≥ 0.45 in the T-maze pair, and ≥ 0.08 above the
  Go Mod1 / Mod2 pair of the same networks.
- F.2 **They are one-task units instead.** Among T-maze TD units, one-task (|FTV_d| ≥ 0.5) ≥ 85 % and reversed ≤ 12 % (Go Mod1 / Mod2:
  77 % / 22 %).
- F.3 **The shared turn still carries transfer.** T-maze full across ≥ 0.85; TI-only ≥ 0.90; snCCGP median within 0.03 of PPC's
  0.57.
- F.4 Alternative I will report if F.1 fails: the reversal is not caused by the cue format; it comes from recurrent training and the
  model's reliability (the noise sweep of ED Fig. 8g already pulls it to ≈ 0.48).
- D.1 **Output overlap is a dial, not a switch.** Sac / Pursuit full across rises monotonically with g (0.50 → 0.95) and crosses
  FEF's 0.65 between g = 0.25 and g = 0.5.
- D.2 TD-only across stays < 0.45 at every g (the reversed tail is set by backward-step trials, not by the output).
- D.3 At the g whose full across is closest to 0.65, the TD-only / random / TI-only three-point is within 0.10 of FEF's
  0.32 / 0.60 / 0.80 on each point.
- D.4 % of snCCGP below 0.5 falls with g (49 % → 22 %). I expect NO single g to match FEF on both across (± 0.05) and % below 0.5
  (± 7 points): the single-unit measures matched `separate` while the population matched neither.

**Scored 2026-10-27** (measured read-out; summary table `results/paper_link/tmaze_partial_summary.csv`; REPORT.md has the details).
- F.0 **met**: T-maze Vis / Aud and Pursuit 1.00 in all 50 networks. Over the other 27 tasks the mean is 0.975–0.982 (Fig. 5: 0.981),
  with 10–16 network-task cells below 0.90 (Fig. 5: 12), on the same matching tasks.
- F.1 **met**: T-maze TD-only 0.45–0.49 (mean 0.48), against Go Mod1 / Mod2 0.33–0.38 in the same networks. That is +0.09 to +0.14 in
  every condition. PPC is 0.54.
- F.2 **partly met**: T-maze TD units are one-task 81–91 % (mean 86 %) and reversed 8–19 % (mean 14 %), against Go Mod1 / Mod2 at 75–84 % /
  15–24 %. Reversed ≤ 12 % holds in only 2 of 5 conditions.
- F.3 **met**: full across 0.99, TI-only ≥ 0.99, snCCGP median 0.59–0.60 (PPC 0.57). Not predicted: −TI removal costs −0.19 to −0.24
  (PPC −0.08; Go Mod1 / Mod2 −0.06 to −0.09).
- D.1 **partly met**: monotonic (0.47 / 0.54 / 0.59 / 0.77 / 0.94 for g = 0 / .25 / .5 / .75 / 1), but it crosses 0.65 between g = 0.5 and
  0.75 (interpolated g ≈ 0.58), not between 0.25 and 0.5.
- D.2 **met**: TD-only 0.31–0.40 at every g.
- D.3 **met**: at g = 0.5 the three-point is 0.35 / 0.54 / 0.76 vs FEF 0.32 / 0.60 / 0.80; g = 0.75 is also within 0.10 (0.38 / 0.62 / 0.85).
- D.4 **falls with g: met** (50 / 48 / 46 / 36 / 22 % below 0.5). **"No single g matches both": not met (reversed).** No trained level
  matches both within tolerance. By interpolation, across hits 0.65 at g ≈ 0.58 and % below 0.5 hits 42 % at g ≈ 0.61, so one g near 0.6
  matches both. The held-out single-cell share (FEF 0.23) points a little higher: 0.25 at g = 0.75, g ≈ 0.73 interpolated.

### F.1 re-scored 2026-10-27 after the matched-noise check (`noise_swap.py`, `results/paper_link/noise_swap/tm_relu_partial_g100.csv`)
- F.1 **fails** once the two pairs get the same noise. The calibration gave the T-maze pair about 10× more absolute noise than Go Mod1 / Mod2
  (median 0.128 vs 0.013 rate units), and that noise, not the cue format, moved T-maze TD-only to 0.48.
  - Same absolute noise: T-maze 0.47 vs Go Mod 0.49 (at ≈ 0.13); at Go Mod's own level (≈ 0.013) T-maze is 0.22–0.29 vs Go Mod 0.33.
  - Same k: T-maze is MORE reversed at every k below 11.25 (k = 0.19: 0.14 vs 0.33; noise-free 0.02 vs 0.18).
- F.4's alternative holds: the reversal is not caused by the cue format.
- F.2's single-cell part survives: at matched noise T-maze TD units are more often one-task (85–92 % vs 73–82 %), but the population
  TD-only readout reverses at least as much.

## Pursuit-output dial on the 27 Fig. 5 tasks (written 2026-10-27, before training)

**Why.** Akhil: Fig. 5 and S8 stay on the 27-task networks and only the pursuit dial goes into S7 g. So that every model panel uses the same
27 tasks, the dial is retrained without the two T-maze tasks (the T-maze pair turned out a null at matched noise).

**Networks.** `pd_relu_partial_g{000,025,050,075,100}`: ReLU, 10 seeds, 20,000 steps, `--easy_dm --ref_code`, layout `partial` with
pursuit share g, the 27 Fig. 5 tasks only (124 inputs, 65 outputs). Checked before training: at g = 1 the rendered training and test trials
are byte-identical to the Fig. 5 networks' (`shared`: f4981c859268 / bc2b0cfc27e5), so g = 1 is the Fig. 5 set-up retrained.

**Read-out.** As for the 29-task dial: provenance, phase0, q1 features + measured (FEF calibration), paper_link monkey_like (Sac / Pursuit).
FEF: across 0.65, three-point 0.32 / 0.60 / 0.80.

Predictions (reference = the 29-task dial, `results/paper_link/tmaze_partial_summary.csv`):
- P.0 Every network ≥ 0.90 on Pursuit and Sac at every g; mean over the 27 tasks 0.97–0.99 (Fig. 5: 0.981).
- P.1 Each g's full across and TD-only / random / TI-only lie within ±0.05 of the 29-task dial
  (across 0.47 / 0.54 / 0.59 / 0.77 / 0.94; three-point 0.31/0.49/0.67, 0.34/0.52/0.72, 0.35/0.54/0.76, 0.38/0.62/0.85, 0.40/0.77/0.92).
- P.2 Full across rises monotonically with g and crosses FEF's 0.65 between g = 0.5 and 0.75.
- P.3 At g = 1 the values are within 0.02 of the Fig. 5 networks (`q1_relu_shared`: across 0.95, 0.41 / 0.76 / 0.92).
- P.4 Between g = 0.5 and 0.75 every FEF three-point value is matched within 0.06 by some g (interpolated).
If P.1 fails, the T-maze tasks changed the dial and S7 g reports the 27-task values with that stated in REPORT.

**Scored 2026-10-27 (after training and read-out; `ed_cache/g_dial.pkl`, `results/phase0/pd_relu_partial_g*/perf.csv`).**
- P.0 PASS. Sac and Pursuit 1.000 in every network at every g; mean over the 27 tasks 0.980–0.985. (As in Fig. 5, DNMS / Match
  sit below 0.90 in most networks; pairs with them are dropped by the usual 0.90 rule, Sac / Pursuit are not affected.)
- P.1 PASS. Largest gap to the 29-task dial 0.022 (TD-only at g = 0.5: 0.328 vs 0.35). Across 0.460 / 0.542 / 0.588 / 0.768 / 0.951;
  three-point 0.30/0.48/0.66, 0.33/0.52/0.72, 0.33/0.54/0.76, 0.37/0.62/0.84, 0.40/0.77/0.92. The T-maze tasks did not change the dial.
- P.2 PASS. Monotonic; 0.588 at g = 0.5, 0.768 at g = 0.75.
- P.3 PASS. g = 1: across 0.951 vs 0.950; 0.404 / 0.767 / 0.922 vs 0.406 / 0.764 / 0.923.
- P.4 PASS. Least-squares best g = 0.62 (residual sum of squares 0.0012): model 0.35 / 0.58 / 0.80 vs FEF 0.32 / 0.60 / 0.80.
  Random meets FEF at g = 0.67, TI-only at 0.63; TD-only is 0.03 above FEF there (it touches FEF only near g = 0.16).
