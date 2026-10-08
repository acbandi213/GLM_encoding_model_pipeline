# SUMMARY — networks with built-in TI / TD / mixed units, Stage 1 (2026-10-07)

Pre-registration: `PREDICTIONS.md` (committed 75e790f before training). Report for review: `results/report_lam1/REPORT_lam1.md`.
Tables: `results/tables/` (`summary_conditions.csv` one row per condition; `decode.csv`, `check.csv`, `index.csv`, `behavior.csv`,
`history.csv`, `final.csv` one row per network / set / test; `stats_by_network_type_<pair>_lam1.csv`; `accuracy_8000_trials_lam1.csv`;
`provenance_check.csv`). Figures: `figures/` (a-h) and `results/report_lam1/` (paper-style panels). Reproduce: `README.md`.

## What was run

- 44 conditions x 10 seeds = 440 networks (rate RNN, N = 200, tau 100 ms, dt 20 ms, ReLU, private noise 0.1, Adam 3000 x 128 trials).
  Per task pair: unconstrained; TI-only / mix / TD-only at lambda = 0.3, 1, 3; TD-only at N = 400 (3 lambdas); mix and TI-only with the
  constraint over the whole post-cue window (lambda 1); unconstrained and mix without the context input (lambda 1); monkey-like only:
  every composition with the masked output loss (3 lambdas). Headline comparison = lambda 1 (fixed before training, `configs/grid.yaml`).
- Pilots (not part of the grid): input noise (`results/calibration/noise_pilot*.csv`): mouse-like 4.0 -> unconstrained 0.892; monkey-like
  5.0 / 3.5 -> 0.91 / ~0.90. Lambda (`lambda_pilot_check.csv`, 3 seeds, 2000 iterations, lambda 0.1-10): the manipulation check passes at
  0.1-3 in both pairs and fails at 10 for the mouse-like mix (TD units lose tuning instead of reversing, auditory accuracy falls to 0.83).
- Every network was read with the paper's own pipeline (functions imported from `analysis/`): 800-trial session, decision-window mean rates,
  labels = the network's choice, 10 interleaved label / decode splits x 2 directions, snCCGP per unit, pooled quartile TI / TD labels,
  cd_decode within / across, balanced four-condition XOR / task / choice, removal vs random, size-matched subsets, robustness, silencing.
- Task change during the project (Akhil, 2026-10-07): mouse-like trial = 200 ms pre-cue, cue on 1000 ms until turn onset, response 300 ms,
  decision window -600..-300 ms before turn onset. The first version (500 ms cue + 500 ms delay) was discarded with its pilots; PREDICTIONS.md
  carries the dated amendment.

## Definitions: where this differs from the notebooks

1. The prompt listed an `sn_within >= 0.55` filter among the labelling rules. `Fig4_composition.ipynb` labels TI / TD by pooled quartiles of
   snCCGP over all finite-snCCGP group neurons with no `sn_within` gate; 0.55 appears only as the generalisation-index floor (Fig. 2 / 3) and
   as a histogram gate elsewhere. Here 0.55 defines the **group** (the network has no GLM choice class); the quartile cuts follow the notebook.
2. Quartile cuts are pooled over the 10 networks of a condition (the notebook pools over the sessions of a species).
3. Only the interleaved splits are used; the notebook's blocked split tests drift, which a network does not have.
4. Data values come from the notebooks' pipeline (`analysis/xor_removal/results/sessions.csv`), not from the slides: mouse within 0.922 /
   across 0.873 / XOR 0.636; macaque 0.878 / 0.647 / 0.767 (slides: 0.92 / 0.87 / 0.64 and 0.88 / 0.65 / 0.77 — the same to two decimals).

## Headline result (lambda = 1, 10 networks per type, mean; SEM <= 0.01 unless given)

| | mouse-like within / across / XOR | monkey-like within / across / XOR | task accuracy (8,000 fresh trials) |
|---|---|---|---|
| data | 0.92 / 0.87 / 0.64 | 0.88 / 0.65 / 0.77 | — |
| unconstrained | 0.87 / 0.84 / 0.86 | 0.90 / **0.41** / 0.88 | 0.912 (mouse), 0.884 (monkey) |
| TI-only | 0.86 / 0.86 / **0.52** | 0.89 / 0.88 / **0.68** | 0.878, 0.878 |
| mix | 0.87 / 0.84 / 0.81 | 0.90 / 0.83 / 0.86 | 0.882, 0.880 |
| TD-only | 0.87 / **0.14** / 0.86 | 0.89 / **0.16** / 0.88 | 0.883, 0.882 |

Removal (snCCGP-labelled class removed minus the same number of random group units), mix network vs data:

| | -TI: across | -TI: XOR | -TD: across | -TD: XOR |
|---|---|---|---|---|
| mouse data / mix | -0.096 / -0.093 ± 0.023 | +0.002 / +0.009 | +0.024 / +0.022 | -0.013 / **-0.106** |
| macaque data / mix | -0.204 / -0.185 ± 0.039 | +0.006 / +0.009 | +0.113 / +0.039 | -0.043 / -0.072 |

Manipulation check: 400 / 400 constrained networks pass (TI-pool median snCCGP 0.79-0.84 mouse, 0.65-0.70 monkey; TD-pool 0.34-0.45).

## Predictions (PREDICTIONS.md) — met or not

1. **TI-only: high across, XOR at chance; solves the mouse-like task as well as any network; worse than the mix in the monkey-like task
   with the unused head at zero, fine with the masked loss.** Partly met. Across = within in both pairs (0.86 / 0.88). XOR is at chance
   in the mouse-like pair (0.52) but **0.68 in the monkey-like pair**, and this does not go away with the masked loss (0.69), the post-cue
   constraint window (0.67) or lambda 3 (0.63). The TI penalty does not converge in the monkey-like pair (0.09 vs 0.01 mouse-like): making
   every unit same-sign fights the sign reversal of target position, and the residual per-unit task dependence is decodable as XOR.
   Performance: TI-only is 0.878 vs unconstrained 0.912 in the mouse-like pair (all constrained types are 3 points below the free network
   there; p = 0.0002), and no different from the mix in either pair. The loss variant changes nothing for accuracy (0.876 vs 0.875).
2. **TD-only: XOR high, across at or below chance; learns more slowly than TI-only on the mouse-like pair.** Across / XOR met, strongly
   (across 0.14 / 0.16 — reversal, not chance). Learning speed **not met, reversed**: at matched lambda TI-only is the slowest type
   (trials to criterion, mouse-like, median: TD-only 28,800 vs TI-only 60,800 at lambda 1; 38,400 vs 176,000 at lambda 3; unconstrained
   6,400; mix 19,200). Asymptotic task loss is also higher for TI-only. The constraint, not the composition, slows learning
   (all constrained curves lie below the unconstrained one at every lambda; `figures/c_learning_*.png`).
3. **Mix: both above chance; removal reproduces the data pattern.** Met. Across 0.84 / 0.83, XOR 0.81 / 0.86. Remove TI: across falls
   (-0.09 / -0.19), XOR unchanged (+0.01); remove TD: across rises (+0.02 / +0.04), XOR falls (-0.11 / -0.07). The one quantitative miss:
   the XOR drop on TD removal is 3-8x the data's, because the model's XOR is carried almost entirely by the reversed TD units.
4. **TD units lose tuning in the mouse-like pair and reverse in the monkey-like pair.** Not met: they **reverse in both** (TD-pool snCCGP
   0.36 / 0.40; 73 % / 58 % of TD-pool units below 0.45; only 7 % / 35 % have within-task accuracy < 0.55 in one task). Keeping full
   tuning and flipping its sign costs no information, so gradient descent prefers it. The mouse data's TD profile (tuning absent in the
   other task) is therefore not what an optimised network with both modalities on every unit does; it points to modality-specific input.
5. **Unconstrained: a continuum; lower across and higher XOR in the monkey-like pair than in the mouse-like pair.** Met. A single
   unimodal continuum in the mouse-like pair (18 % below 0.5, as in the data's 18 % gated), bimodal and reversed in the monkey-like pair
   (56 % below 0.5; across 0.41 vs 0.84; XOR 0.88 vs 0.86). The free network builds a task-general choice code only when the two tasks
   share the output; with separate saccade / pursuit heads it reads target position and reverses.
6. **Expected null: no mix advantage over TI-only on the base mouse-like task.** Met for accuracy (0.882 vs 0.878, n.s.); the mix is
   faster to criterion than TI-only (19,200 vs 60,800 trials) but this is the constraint-convergence effect of item 2, not a composition
   advantage (the mix is slower than TD-only and the unconstrained).

## Controls and variants

- **Lambda** (0.3 / 1 / 3): no composition result changes. Mix across rises slightly with lambda (0.83 -> 0.85 mouse, 0.79 -> 0.85
  monkey) and XOR falls (0.84 -> 0.78 mouse). TI-only monkey XOR 0.70 -> 0.63. TD-only unchanged. Lambda 10 (pilot only) breaks the mouse mix.
- **TD-only at N = 400**: identical to N = 200 (across 0.135-0.141, XOR 0.87-0.89, accuracy 0.88) — the TD-only result is not capacity.
- **Masked output loss (monkey-like)**: accuracy unchanged for every type; the unused head is used freely (|unused head| 0.25-0.50 vs
  0.02-0.06); decoding unchanged (TI-only XOR 0.69, mix 0.82 / 0.86, TD-only 0.15 / 0.88). The TI-only XOR is not a routing artefact.
- **Post-cue constraint window**: mouse mix 0.82 / 0.82 (vs 0.84 / 0.81); monkey mix across falls to 0.70; TI-only XOR 0.54 / 0.67.
- **No context input**: mouse-like networks drop to 0.83-0.84 accuracy and never reach criterion; task identity is still decodable from
  the cue channels (0.68-0.76). Monkey-like unaffected (velocity channel identifies the task).
- **Robustness**: input noise x2 gives 0.69-0.72 for every type (no difference). Random silencing: TD-only is the least robust
  (30 % silenced: 0.56 mouse vs 0.64-0.66 for the others; monkey 0.71 vs 0.68-0.79), the unconstrained the most. Silencing the whole TI
  or TD pool of the mix costs the same as silencing the same number of random group units (within 0.03).
- **Size-matched subsets** (n = min(n_TI, n_TD) >= 6; data mouse TI 0.91 / random 0.81 / TD 0.55, macaque 0.78 / 0.58 / 0.32): mix 0.86 /
  0.83 / 0.19 and 0.88 / 0.81 / 0.17; unconstrained 0.86 / 0.83 / 0.36 and 0.79 / 0.42 / 0.20. The model's TD subsets are far more
  reversed than the data's.

## Comparison to the data (figures d, e, b; `user_snccgp_distributions_lam1.png`)

- Ordering of the three measures and both removal dissociations: the mix matches both species; the unconstrained matches the mouse but is
  reversed in the macaque; the pure types match neither.
- Absolute XOR is above the data in every non-TI-only network (0.81-0.88 vs 0.64 / 0.77).
- snCCGP distributions: mouse data = one broad peak (18 % below 0.5), matched in shape by the unconstrained network and not by the
  bimodal mix (two spikes at 0.83 and 0.35, 5 % of units in between). Macaque data = bimodal (38 % below 0.5), matched by the mix
  (40 %, humps at 0.40 / 0.72) and shifted down in the unconstrained (56 %). The two species sit at different points of the f_TI dial,
  and the mouse continuum argues for a graded constraint (per-unit invariance weight) rather than two pools.
- Removal: mouse data (-TI -0.096) matches the mix (-0.093), not the unconstrained (-0.025), although the data's distribution is the
  unconstrained-like continuum: the real continuum concentrates the task-general code in its top quartile more than the free network does.

## Caveats (as required)

- The constraint loss slows learning; "learns faster" claims were only made at matched lambda against the unconstrained curves.
- TD-only at N = 400 reproduces N = 200: no capacity confound.
- TI and TD are imposed pools here; in the data they are tails of a continuum. The labels used for decoding and removal are the data
  pipeline's quartile labels, not the pools. No output calls them cell types or classes.
- Model within-task accuracy depends on the private-noise level (0.1) and is 0.86-0.90, not calibrated to the data's 0.88-0.92.
- 10 networks per type have small variance, so nearly every pairwise Mann-Whitney test is significant; effect sizes are the comparison.

## Incident (resolved)

A CPU training job stopped at the task change left worker processes alive; they finished and overwrote two mouse-like unconstrained
conditions with networks trained on the discarded task version. `provenance_check.csv` (config, task structure and stored-vs-regenerated
session accuracy for all 440 checkpoints) found them; `unconstrained` was retrained and `unconstrained_noctx` re-decoded, all tables and
figures were rebuilt. The headline numbers were unchanged (the compromised sessions had been generated from the correct networks).
Every other checkpoint matches its config and its session.

## Open issues / next

1. Monkey-like TI-only XOR (0.68) is a genuine convergence limit of the constraint in that pair, not routing or window.
2. Mouse-like TD = reversal; the data's loss-of-tuning TD needs modality-specific input (not built).
3. Unconstrained monkey-like network is reversed (0.41) where FEF is 0.65: a shared eye-command readout is the candidate task change.
4. f_TI is 0.5 here; the data suggest ~0.75 (mouse) and ~0.4 (macaque), or a graded per-unit constraint.
5. Stage 2 (conflict / compositional tasks) not started, as instructed. Checkpoints with pool assignments are in
   `results/<pair>/<condition>/seed<k>/model.pt` (`train.load_checkpoint`).

---

# Stage 1 v2 (2026-10-07): identical network types across species, monkey-like task made realistic

Grid: `configs/grid_v2.yaml` → `results_v2/`, figures in `figures/` (v1 and v2.1 figures in `figures/old/`). 4 types x 2 pairs x 10 seeds = 80
networks, lambda = 1 for every constrained network (fixed; never tuned on results). Amendments v2, v2.1, v2.2 in `PREDICTIONS.md`, each
committed before the run it governs. Mouse-like networks are v2.1; monkey-like networks are v2.2 (v2.1 two-head set kept in
`results_v2/_monkey_like_v2.1_twohead`).

## What changed from v1
1. Constraint pins sign and magnitude: per-unit d' targets (TI +1.5 / +1.5, TD +1.5 / −1.5, preferred side balanced within pool) instead
   of the ratio penalties. 2. The task main effect (between-task mean-rate shift, in SD units) is pinned to 0 for every constrained unit
   (v2.1; the pilot showed equal tuning but unequal threshold transfer). 3. Monkey-like decision window 300 ms centred on movement onset
   (15 steps, as the mouse-like window). 4. Monkey-like task (v2.2): a shared eye-direction output that both tasks must drive, plus
   forward / backward pursuit steps 50 / 50 (recorded per trial); noise re-calibrated (5.0 / 4.0).

## Results (10 networks per type; within / across / XOR, full group)

| | mouse-like | monkey-like | data (mouse / macaque) |
|---|---|---|---|
| unconstrained | 0.87 / 0.84 / 0.86 | 0.92 / **0.65** / 0.88 | 0.92 / 0.87 / 0.64 — 0.88 / 0.65 / 0.77 |
| TI-only | 0.85 / 0.85 / 0.52 | 0.90 / 0.90 / 0.52 | |
| mix (100 / 100) | 0.86 / **0.50** / 0.85 | 0.92 / **0.55** / 0.88 | |
| TD-only | 0.86 / 0.14 / 0.86 | 0.89 / 0.11 / 0.89 | |

snCCGP: TI-only medians 0.80 / 0.82, no unit below 0.5 (0 % / 0.2 %); TD-only 0.20 / 0.18, all units below 0.5 (100 % / 99 %); mix pools
0.80 / 0.82 and 0.20 / 0.19. Unconstrained: mouse-like continuum, 19 % below 0.5 (data 18 %); monkey-like mixture, 40 % below 0.5 (data 38 %).
Task accuracy 0.87-0.89 for every type and pair. Manipulation check 60 / 60.

## Acceptance criteria (amendment v2)
1. Species equality: |Δ median| ≤ 0.03 **met** for TI-only (0.020), TD-only (0.016) and both mix pools (0.025 / 0.014); KS ≤ 0.10 **not met**
   (0.31-0.52) — the distributions are so narrow (IQR ≈ 0.025) that a 0.02 shift, which tracks the 0.80 vs 0.83 within-task single-unit
   accuracy, is a large KS. The residual is the limit of pinning d'.
2. TI-only XOR ≤ 0.55 and across ≥ within − 0.03: **met** in both pairs (XOR 0.52 / 0.52).
3. TD-only across ≤ 0.35 and XOR ≥ 0.75: **met** (0.14 / 0.11; 0.86 / 0.89).
4. Mix across ≥ 0.75: **not met** (0.50 / 0.55); XOR ≥ 0.75 met; pools 100 / 100; removal pattern holds (−TI across −0.29 / −0.33,
   −TD across +0.28 / +0.27, −TD XOR −0.02 / −0.13). With equal pool sizes and equal reversed tuning the two pools cancel in the cross-task
   coding direction exactly, so a 50 / 50 mix of equal-strength pools cannot have high across-task decoding. The data's across values
   require TI to outweigh TD (their quartile structure: 25 % TI, 25 % TD, 50 % mostly positive).
5. Manipulation check (TI ≥ 0.60, TD ≤ 0.40): **met**, 60 / 60.
6. Constrained task accuracy within 0.03 of the unconstrained: **met** (0.87-0.89 vs 0.89).

## Amendment v2.2 predictions (monkey-like unconstrained)
- Across rises toward the data: **met**, 0.650 vs data 0.647 (v2.1 two-head task: 0.43).
- Distribution becomes a mixture with a smaller fraction below 0.5: **met**, 40 % (data 38 %; v2.1: 55 %).
- Saccade code transfers to pursuit better on forward than backward steps: **met**, 0.73 vs 0.54 (data 0.75 vs 0.52).
- Constrained types unchanged: **met**.

## Costs and caveats
- Pinning the task main effect removes the task signal from the window: task identity decodes at 0.54-0.65 in constrained networks
  (unconstrained 1.0; data 0.83 / 0.95).
- TD = reversal by definition here; the mouse data's TD neurons lose tuning instead (open issue from v1).
- Unconstrained monkey-like XOR (0.88) is above the data (0.77), as in the mouse-like pair.

## Next
The mix as defined (50 / 50, equal strength) is the wrong object for the "both high" hypothesis; the next run should use unequal pools
(e.g. f_TI = 0.75) and / or a graded continuum of per-unit targets, pre-registered as amendment v3. Then Stage 2.

---

# Stage 1 v3 (2026-10-07): mix 75/25 and graded

Both new mixes have across and XOR above chance in both species (mix 75/25: 0.84 / 0.85 mouse-like, 0.86 / 0.72 monkey-like; graded:
0.75 / 0.71 and 0.77 / 0.70), removal reproduces the data pattern (−TI lowers across, −TD lowers XOR), task accuracy unchanged, and the
graded mix is the only type whose two species' distributions nearly pass the equality test (medians 0.72 / 0.73, KS 0.13). The 50 / 50
mix stays at chance on across. Amendment v3 predictions (a)-(d): all met.

# Stage 2 (2026-10-07): pro / anti remapping, 360 networks (`results_stage2/`, `figures/stage2_*`)

Six Stage 1 types x two task pairs x three protocols (frozen / constrained / released) x 10 seeds; 2000 iterations; anti trials of task 1
never trained (held-out). Pre-registration: PREDICTIONS.md "Stage 2".

| | trained-cell accuracy | trials to criterion (median) | anti, all cells | held-out anti (task 1) |
|---|---|---|---|---|
| every type, every protocol | 0.87-0.88 | 12,600-31,500 | 0.49-0.76 | 0.11-0.64 |

- **P1 (unconstrained learns the remap best): not supported.** Under the constrained protocol the unconstrained network reaches criterion
  first (12,600 trials vs 15,750-22,050), but under release every type reaches it in 12,600 trials and all asymptotes are equal (0.87-0.88).
  The constraint, not the representation, was the handicap (P4's falsifying case).
- **P2 (TI-only worst under frozen): reversed.** Under the frozen protocol TI-only is the best type on anti trials (mouse-like 0.76,
  monkey-like 0.65) and on held-out transfer (0.64 / 0.45); the unconstrained network is 0.68 / 0.53 (anti) and 0.49 / 0.20 (held-out);
  TD-only 0.57 / 0.53 and 0.25 / 0.20. With a single choice direction shared by both tasks, the rule input can invert it through the input
  weights alone and the inversion transfers to the untrained task; task-specific codes do not transfer.
- **P3 (held-out transfer above chance only for shared-code types; TD-only fails): partly.** TD-only fails everywhere (0.11-0.25, i.e. it
  applies the pro mapping). Transfer is above chance only for TI-only under the frozen protocol in the mouse-like pair (0.64); the
  graded mix (0.40 / 0.43 frozen) and unconstrained (0.49 mouse-like frozen) approach chance; everything else stays below 0.5, meaning
  the anti rule learned on task 0 is not applied to task 1. The ordering TI-only > graded > mix 75/25 ≥ unconstrained > mix 50/50 ≈
  TD-only holds in both pairs and all protocols.
- **P4: the falsifying case occurred.** Released TI-only and TD-only match the unconstrained network on trained cells and speed.
- **P5 (pro accuracy unchanged): met**, 0.87-0.89 everywhere.
- The conflict task built first (both cues present, rule selects one) was solved zero-shot by every type (incongruent 0.88-0.93 mouse-like,
  0.81-0.82 monkey-like): Stage 1 with noise on every channel already installs rule-based gating; it is a reported result, not a test.

**Reading.** On the base tasks and on the remap, flexibility is not where the compositions differ: every network learns the anti mapping on
trained cells equally well once free to learn. Where they differ is compositional generalization of a learned operation to the untrained
task, and there the task-general (TI) format wins and the task-specific (TD) format fails, with the mixes and the free network in between
in proportion to their TI weight. The "unconstrained learns best" hypothesis is not supported by this task; the data-aligned statement is
that the shared choice code is what carries a new operation across tasks. Open: a rule-inferred-from-feedback task (Fig. 5 / 6 analogue)
is the remaining Stage 2 test where a reversed TD code could be the asset.

# Stage 2b (2026-10-08): a test the unconstrained network wins, and the task-bound conjunctive mapping

**Shattering dimensionality** (pre-registered; `shattering.py`, `figures/stage2b_shattering.png`). Frozen Stage 2 networks, all 8 pro / anti
cells, 35 balanced dichotomies, paper decoder, 5-fold. Mean accuracy (fraction of dichotomies > 0.75): unconstrained 0.75 (0.49) mouse-like,
0.82 (0.81) monkey-like; graded 0.71 / 0.76; mix 50/50 0.70 / 0.76; mix 75/25 0.69 / 0.75; TI-only 0.68 / 0.73; TD-only 0.66 / 0.72. Ordering as
predicted (unconstrained > graded ≥ mixes > pure), TD-only below TI-only. Restricted to dichotomies orthogonal to task identity the
unconstrained network still leads (0.72 vs 0.70; 0.80 vs 0.76), so the advantage is partly the imposed task-main-effect pin (reported, as
pre-registered) and partly the continuum of mixed selectivity. Under the released protocol all types are equal (0.74-0.77; 0.81-0.83).
Stage 1 four-condition SD: unconstrained 0.91 / 0.93 vs 0.64-0.81 (task identity decodable only in the free network).

**Task-bound conjunctive mapping** (`*_taskanti`: pro in task 0, anti in task 1, no rule input; 360 networks). Every type reaches the same
asymptote (0.90 mouse-like, 0.86 monkey-like) under every protocol: the prediction that TI-only cannot acquire the conjunction was wrong,
because trainable input weights let the context input gate the cue inside the recurrent nonlinearity. The types differ only in speed, and
only when learning is restricted: trials to criterion, monkey-like constrained — unconstrained 6,400 vs TI-only 166,400, TD-only 134,400,
mixes 96,000-131,200; monkey-like frozen — unconstrained 6,400 vs 22,400-38,400; mouse-like constrained — 6,400 vs 12,800-25,600; released —
6,400 for everyone. The unconstrained network is the fastest learner of the conjunction in both species under frozen and constrained
protocols, and the advantage disappears once the constrained types are released.

**Reading across Stage 2.** The free network's representation is the richest (shattering) and it adapts fastest while others are held to
their format, but every composition reaches the same asymptote on every task tried once it may rewire, and compositional transfer of a
learned operation favours the task-general format. "Unconstrained learns best" is true for speed under restriction and for representational
richness, not for what can eventually be learned.

# Stage 3 (2026-10-08): rule inferred from feedback — not learnable at the tested budget

Task and predictions pre-registered (PREDICTIONS.md "Stage 3"; `tasks_stage3.py`, `stage3.py`). Pilot before the grid: unconstrained
networks only, released protocol, 3 seeds, 2000 iterations x 16 episodes x 32 trials (= 1.0 M trials), truncated BPTT every 8 trials,
feedback as a 200 ms pulse at trial start or tonic until the next feedback. Result: no learning in either species or format — mouse-like
stays at the no-memory baseline (0.70-0.73, i.e. follow one modality and ignore feedback) and monkey-like at chance (0.49-0.53, always pro)
from iteration 0 to 2000, with no trend by trial-since-switch. The first grid launch (250 iterations, all types) was stopped for the same
reason; no Stage 3 network is reported. Holding a rule across 12-20 trials of 1.2-1.5 s with tau = 100 ms needs new attractor dynamics that
the Stage 1 networks do not have and that this budget and training scheme do not create. Options recorded (not run): curriculum that fades
the Stage 1 rule cue to zero while feedback is on; full-episode BPTT with a 10x larger budget; an efference-copy input of the previous
response; shorter trials. Decision deferred to Akhil.
