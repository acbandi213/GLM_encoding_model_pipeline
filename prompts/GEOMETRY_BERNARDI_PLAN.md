# Plan: the TI / TD dial in the Bernardi et al. (2020) framework — one standalone notebook

Written 2026-09-10 after reading Bernardi, Benna, Rigotti, Munuera, Fusi & Salzman,
"The Geometry of Abstraction in the Hippocampus and Prefrontal Cortex", Cell 2020.
Planning only. Read first: `analysis/reports/results_2026-09-10_ti_td_snccgp_dial.md`
(the recipe and the classes), `results_2026-09-10_ti_td_snccgp_conflict.md` (the
conflict sessions), and the memory note on the earlier geometry battery
(`Geometry_battery_CCGP_analysis.ipynb`; two traps: `stim_binary` is wrong for audio
trials, and averaging CCGP over all dichotomies returns 0.5 for every geometry).

## 0. What the notebook is for

Bernardi et al. define a variable as abstract when a linear decoder trained on some
task conditions generalizes to conditions it never saw (CCGP, averaged over all
training splits), test that against a random-geometry null, and characterize the
rest of the geometry with the parallelism score (PS, the cosine between coding
directions obtained from different condition pairs) and the shattering
dimensionality (SD, the mean decodability of all balanced dichotomies). Their central
observation is that real populations have high CCGP for the task variables *and* high
SD, which a purely factorized geometry cannot.

Our results translate directly: across-context decoding is CCGP of the output
variable across one context axis; the FEF axis alignment is a PS; the snCCGP is the
per-neuron term of the PS; reversed neurons are anti-parallel terms. The notebook
states our findings in their vocabulary and tests the one prediction that follows:
**the proportion of TI versus TD neurons is the knob that moves a population along
their CCGP-versus-SD trade-off.** It also does the one thing they did and we have not:
ask whether a *hidden* variable, the rule in the conflict sessions, is abstract in
PPC, and which neurons carry it.

Four deliverables, each one figure in the dial notebook's style:

1. **The trade-off.** Per session, CCGP of the variable against the decodability of
   the context × variable interaction (the XOR dichotomy), both as a function of % TI.
2. **Abstract in absolute terms.** CCGP for each named dichotomy against the
   geometric random model, for the full population and for TI / TD / random
   subpopulations, in both species and in the conflict sessions.
3. **The hidden rule.** In the conflict sessions, CCGP of the rule across choice and
   congruence, in the choice window and in the pre-stimulus window (their key finding
   was context abstract *before* the stimulus), and which class carries it; the full
   35-dichotomy bee-swarm of their Figure 3 for the 8-condition conflict design.
4. **The parallelism score by class**, the ensemble quantity our TI / TD split
   decomposes.

## 1. Designs (conditions) and dichotomies

| dataset | conditions | named dichotomies | notes |
|---|---|---|---|
| mouse unisensory (39 sessions) | context (visual / audio) × choice (L / R) = 4, all trials | choice, context, XOR (context × choice) | the Bernardi-canonical 8-cell design (× stimulus) is infeasible per session: stimulus = choice on correct trials and error cells are sparse (gate 0) |
| FEF (26 sessions, bilateral pooled) | task (saccade / pursuit) × hemifield (L / R) = 4, correct trials | hemifield, task, XOR | 90° / 270° excluded; a second 2 × 2 on 90° vs 270° optional |
| conflict (12 sessions) | rule (visual / audio) × choice (L / R) × congruence (CG / ICG) = 8, all trials | rule (hidden), choice, congruence, and the 32 others (35 balanced dichotomies) | congruent trials inherit the block's rule; minimum trials per cell enforced (see §4) |

For a 2 × 2 design the CCGP of the XOR dichotomy is not independent (it equals one
minus the mean of the other two), so the non-redundant quantities are CCGP(variable),
CCGP(context) and the *cross-validated decodability* of XOR; SD is the mean
decodability over the three dichotomies. For the 8-condition design all 35 CCGPs and
decodabilities are defined.

## 2. Measures (implemented generically for m conditions)

- **Decodability** of a dichotomy: stratified 5-fold cross-validated balanced accuracy
  with trials from all conditions in both train and test (their "traditional
  decoding"). SD = mean over all balanced dichotomies.
- **CCGP** of a dichotomy: train on k conditions per side, test on the held-out
  conditions; average over all choices of training conditions (2 × 2: one per side,
  two splits, i.e. our two across-context directions; 8 conditions: three per side, 16
  splits, as in their Figures 3 and 5).
- **PS**: unit coding vectors between paired conditions across the dichotomy, mean
  cosine over pairs, maximized over pairings (2 × 2: the cosine between the two
  coding directions; 8 conditions: 24 pairings).
- **Nulls.** (a) Shuffle: condition labels permuted across trials, for decodability
  and PS. (b) **Geometric random model**, their null for CCGP: condition centroids
  moved to random isotropic positions with the same total signal variance, each
  condition's noise cloud kept but rotated by permuting neuron labels within the
  condition; 100 draws; a dichotomy is abstract when its CCGP exceeds the null mean by
  2 SD. Run the geometric null for the named dichotomies only (cost, §5).
- **Factorized reference**: the SD expected from a perfectly factorized geometry
  tuned to the observed CCGPs (their Figures 3E / 5E), for the trade-off plot's
  reference line; for a 2 × 2 this is simply XOR decodability at chance.
- Preprocessing as theirs: each neuron z-scored over all trials of the session
  (statistics from the training trials), **not** per context, so context main effects
  are kept; linear SVM with balanced class weights on real simultaneous trials (no
  pseudo-trial resampling: ours are simultaneous populations, which is a strength to
  state).

## 3. Analyses

**A. The trade-off (Figure 1).** Per session and species, at a fixed N of the
variable-encoding neurons (15, as in the dial; sensitivity at 30 and at all): CCGP of
the variable, decodability of XOR, SD. Plot each session in (XOR decodability, CCGP)
space colored by % TI, with the TI-only and TD-only matched subpopulations as the two
extremes, and the factorized reference. Statistics: correlation of % TI with CCGP
(known, positive), with XOR decodability (prediction: negative), with SD (prediction:
flat or weakly negative). Classes and % TI from the index half of the trials, geometry
from the other half (the dial notebook's discipline; reuse its cached index tables).

**B. Abstract in absolute terms (Figure 2).** CCGP of the variable and of the
context / task against the geometric null: full population, TI-only, TD-only, random
matched; both species; the conflict sessions for choice and rule. Report the fraction
of sessions in which each is abstract by their criterion, per class.

**C. The hidden rule (Figure 3).** Conflict sessions, 8-condition design. CCGP of
rule across choice and congruence; in the choice window and in the pre-stimulus
window (baseline frames 0–15, and the previous trial's ITI frames), which requires
adding those windows to the conflict cache; by class (TI / TD / random, matched).
The 35-dichotomy bee-swarm with rule, choice and congruence highlighted, decodability
and CCGP side by side, for the choice window. Prediction written now: choice is
abstract across rule and congruence (known at the population level); congruence,
an explicit variable, is abstract; rule is the open question, and if abstract it is
carried by TD / Int neurons rather than TI (the earlier battery found context CCGP in
the non-generalizing class), which would be a double dissociation in their terms.

**D. PS by class (Figure 4).** The 2 × 2 PS for the variable in both species and in
the conflict sessions, full population and by class; TI positive, TD negative, random
in between; the sign relation to the CCGPs in A.

## 4. Trial and neuron guardrails

Minimum 8 trials per condition in the training set (6 for the 8-condition conflict
cells; sessions failing it are dropped and counted); classes from the dial notebook's
index halves; unit-count matching with five draws; fixed N for cross-session
comparisons because SD grows with N; three mice / two monkeys reported separately;
leave-one-session-out on the headline correlations.

## 5. Deliverables, order, cost

- `analysis/notebooks/TI_TD_geometry_bernardi.ipynb` from
  `analysis/build_ti_td_geometry_notebook.py`, both species plus the conflict sessions;
  figures → `figures/ti_td_geometry/`; results doc; reuses the three existing caches
  (gate-0 epochs, FEF epochs, conflict pairs) and adds the pre-stimulus windows to the
  conflict cache.
- Order: A (the trade-off) → D (PS) → B (absolute nulls) → C (hidden rule, 8
  conditions).
- Cost: no fits. A, B, D on 2 × 2 designs are seconds per session; the geometric
  null (100 draws × 2 dichotomies × 2 splits) about a minute per session; the
  35-dichotomy conflict analysis (35 × 16 splits × 12 sessions, decoding only) a few
  minutes. About a day of coding, under an hour of compute.

## 6. Decisions before coding

1. Fixed N for the session-level geometry: 15 (dial convention) with 30 and all as
   sensitivity (recommended).
2. Run the 8-condition conflict design (recommended yes; it is the only place the
   full Bernardi machinery applies).
3. Add the pre-stimulus and ITI windows to the conflict cache for the hidden-rule
   timing analysis (recommended yes; half an hour).
4. Use real simultaneous trials rather than their pseudo-trial resampling
   (recommended yes, and say why).
