---
name: rnn-phase4-ppc-model
description: "Phase 4 of the RNN subproject — PPC-native network with a BUILT-IN coupling prior (h_i), the design review, and the M4.1 gate protocol"
metadata: 
  node_type: memory
  type: project
  originSessionId: af40c033-a743-4843-9086-fc759448a6c7
---

Phase 4 of the [[rnn-modeling-subproject]] is a strategic PIVOT away from the
emergence bet ([[rnn-coupling-result]]: the emergent LOO coupling slope was
noise-dominated, ≈0 over 6 seeds). Instead of making the coupling architecture
*emerge* from task training, Phase 4 **builds it in** (Okun 2015: population coupling
as a stable intrinsic per-cell attribute) and then perturbs single cells — the
headline deliverable is an in-silico twin of a planned 2P holographic-opto experiment
(Part B). Spec: `RNN_modeling/prompts/CLAUDE_CODE_PHASE4_PROMPT.md`.

**Built this round (2026-07-12):**
- `rnn/model_ppc.py` — `PPCRecurrentNetwork`, a drop-in for `RecurrentNetwork`. One
  structural prior: per-unit coupling scale `h_i` ~ lognormal(σ=0.6), normalized
  mean(h²)=1, scaling recurrent in/out via `W_eff = (diag(h) W_rec diag(h)) ⊙ (1-I)`.
  **HOLLOW diagonal (no autapse)** — this is load-bearing (see B1 below). `W_rec`
  learnable; `h` a frozen buffer (saved in state_dict). Spectral renorm forces
  radius(W_eff)=g every seed. `coupling_mode='homogeneous'` (h=1) = the coupling
  control; `recurrent=False` = FF control.
- `analysis/run_ppc_seeds.py` — driver (reuses the enriched trainer/task/export/GLM
  readout unchanged). Writes `report/ppc_seed_metrics.csv`. Has `--no_train` (frozen
  baseline), `--context_gated 0` (input-geometry control), `--print_tag`.

**M4.1 gate = the one must-pass:** robustly NEGATIVE LOO coupling slope vs |CPI| over
≥8 seeds at N=256, mean±SEM. Single-seed is noise. Climb the minimal-structure ladder
(rung 1 = prior+task only; 2 = route context to low-h periphery; 3 = per-context
penalty on hubs; 4 = readout from hubs), STOP at the lowest rung that works, report
the rung. One N=256 seed ≈ 45–52 min → ≥8 seeds ≈ 7 h (8-core machine, essentially
serial). **Ask before launching that batch.**

**Design review (4-lens adversarial workflow, 22 confirmed findings) — key outcomes:**
- **B1 (real bug, FIXED):** `W_eff[i,i]=h_i²·W_rec[i,i]` — the heavy-tailed h² self-weight
  dominated the spectral radius, so the renorm detuned the genuine OFF-diagonal
  (population) recurrence 0.94→1.31 (1.40×) seed-to-seed — injecting noise into the
  exact statistic M4.1 averages AND confounding inout-vs-homogeneous. Fix = hollow
  diagonal → population radius now pinned to exactly g every seed (verified 12 seeds).
- **Sharpest science risk:** `corr(h,|CPI|)<0` — the leg the spec says "must be earned"
  — is manufacturable by architecture alone (one W_eff shared across contexts +
  context-gated place inputs), zero learning. LOO does NOT touch it (CPI is from the
  base GLM). **Guard: report it as TRAINED-minus-(--no_train baseline), not an absolute
  sign; also check with --context_gated 0.** This is why B2/B3 were added.
- `corr(h, coupling_gain)>0` is near-MECHANICAL (h scales population drive by
  construction; survives LOO) → relabeled a SANITY CHECK, not evidence. The earned leg
  is `corr(h,|CPI|)`; the headline is the multi-seed LOO slope corr(gain,|CPI|).
- Free pre-batch diagnostics now logged per seed: corr(h,strength) [hub-erosion guard,
  want>0], corr(h,fde) ["hubs are mush" disqualifier, want≈0], corr(belief_drive,h)
  [saboteur locator, want≤0]. Cache-integrity: n_streams in readout tag, route_strength
  in model tag. Keep lambda_l1=lambda_act=0 for gate seeds (they penalize the effective
  matrix / fight the prior; l1_recurrent now returns raw W_rec).

**Recommended minimal compute path (from the review):** small PILOT first (≈2 seeds ×
{trained, --no_train, --context_gated 0} + 1 homogeneous smoke at N=256) → go/no-go on
corr(h,|CPI|) being robustly negative AND beating the frozen baseline AND corr(h,fde)≈0
→ only then the remaining ≥6 seeds with sharded LOO. Akhil approved the staged pilot;
it was LAUNCHED 2026-07-12 via `analysis/ppc_pilot.sh` (N=256, ~4 h): seeds 1&2 rung-1
trained+LOO, seeds 1&2 --no_train baseline, seed 1 --context_gated 0, seed 1
homogeneous. Rows → `report/ppc_seed_metrics.csv` + `report/seed_loo.csv`; log
`report/logs/ppc_pilot.log`. GO/NO-GO for the full ≥6-seed batch: trained corr(h,|CPI|)
robustly NEGATIVE, meaningfully beyond the frozen baseline, corr(h,fde)≈0, belief-drive
NOT concentrated at high h. Batch runner: `analysis/ppc_batch.sh <mode> <N> <seeds...>`.
(N=64 smoke at toy scale already showed the untrained net has a negative corr(h,|CPI|) —
the exact built-in-vs-earned confound the baseline must rule out at N=256.)

**PILOT RESULT (2026-07-12) — RUNG 1 IS A NO-GO.** At N=256, rung 1 (built-in prior +
task only) does NOT produce CI-hubs; the densely-coupled hubs become context-DEPENDENT
(the named saboteur). Trained corr(h,|CPI|) = **+0.23 (s1), +0.32 (s2)** — POSITIVE, wrong
sign (want <0). LOO slope = −0.11 / +0.19 → mean ≈0, the same Phase-3 null. The frozen
--no_train baseline is +0.13/+0.08, so training pushes hubs MORE context-dependent (earned
the wrong way). NOT an artifact: corr(h,strength)=+0.78–0.85 (hubs stayed hubs),
corr(h,fde)≈0 (not mush), homogeneous control naive slope −0.04 (flat). context_gated 0 also
+0.21 (turning off gated place fields does NOT fix it → the context signal hubs inherit is
the recurrent/belief structure, not just place fields). Mechanism: hubs couple to a
population whose dominant variance is context-specific → inherit context-dependence.
Fig: report/fig_ppc_pilot_rung1_nogo.png; doc: report/results_2026-07-12_phase4_ppc_design.html.

**RUNG 2 ALSO A NO-GO (2026-07-12).** `--route_context 1` (route reward-history/context inputs
to low-h periphery) WORKED mechanically — corr(belief,h) went −0.1 → **−0.48/−0.52** and
persisted through training — but the alignment did NOT budge: trained corr(h,|CPI|) still
**+0.22/+0.20** (was +0.23/+0.32), LOO slope still +0.20/+0.08. KEY LEARNING across rungs 1&2:
**in this model, population coupling ANTI-aligns with context-invariance** — hubs become
context-DEPENDENT (opposite of the biological CI-backbone), robust to (a) prior alone, (b)
context-gating off, (c) routing belief inputs to periphery. The context-specificity hubs inherit
is baked into the RECURRENT SHARED MODES (hubs ride the population's dominant variance, which is
context-specific in this task), not the belief inputs. To flip it, the invariant DECISION must
become the dominant shared mode → remaining rungs are more built-in: rung 3 (per-context activity
penalty on high-h units, not yet coded) or rung 4 (align choice readout W_out to hubs so they
carry the invariant decision — most principled, directly implements the hypothesis; not yet
coded). Per the Phase-4 spec, Part B perturbation predictions stay genuine regardless of rung.
Fig: report/fig_ppc_pilot_rung2_nogo.png.

**DIAGNOSIS (cached-data, no compute):** hubs' context-dependence is GENUINE not a readout
artifact (corr(h,raw_ctx_modulation)=+0.23/+0.32 ≈ corr(h,|CPI|_GLM)). The trained net put the
CLEAN invariant task-encoders in the LOW-coupling units (corr(stim,|CPI|)=−0.23/−0.39,
corr(choice,|CPI|)=−0.25/−0.38) and left high-h hubs as lower-activity (corr(h,meanact)=−0.23/−0.31),
context-modulated, poor task-encoders. Root cause: the invariant computation was NOT the dominant
collective mode; context was.

**PIVOT (2026-07-13) — Akhil reworked the Phase-4 prompt.** Abandon the built-in h_i prior (demoted
to fallback A4). New M4.1 = an EMERGENT **behavioral-variance-dominance** model: standard N=256
HOMOGENEOUS-connectivity RNN + a rich SELF-GENERATED MOTOR LOOP (network OUTPUTS running speed +
heading → integrates to position; choice is a motor TURN not a bit; outcome post-turn; TRIAL-TO-TRIAL
motor variability so movement dominates single-trial variance, Stringer/Musall regime; context
inference stays required but low-gain). Hypothesis: coupling measures how much a unit rides the
dominant shared modes; make context-invariant behavior dominant → CI neurons encode it & couple, CD
context-specialists couple less → negative slope FALLS OUT (no connectivity prior). New files:
rnn/task_behav.py, rnn/train_behav.py, adapt rnn/model_ppc.py (motor-output head). M4.1 gate =
negative multi-seed LOO slope + A2 mechanistic validations (variance decomp: top PCs behavioral not
context; coupling ∝ behavioral encoding; regressing movement/choice out shrinks CI–CD gap — a shared
falsification Akhil can run in data; encoding-class ordering matches data) + A3 the DOMINANCE SWEEP
(one knob: behavioral gain/variance vs context; slope goes positive→negative monotonically = causal
proof). Mechanism control (Part D) = context-dominated/behavior-stripped net (should FAIL). The h_i
pilot code (model_ppc.py inout mode, run_ppc_seeds.py, ppc_batch.sh) stays as the A4 fallback.

**BEHAVIORAL MODEL BUILT + A2 VALIDATED (2026-07-13).** New files: rnn/task_behav.py
(closed-loop motor T-maze: self-paced position from a speed output, choice=the turn from a
steer output, 4 motor DOFs incl 2 nuisance "spontaneous" movements matching per-trial
variable targets, context low-gain; `behav_gain` = A3 dominance knob), rnn/train_behav.py
(closed-loop TBPTT trainer, movement supervised to variable targets — trains fast, ~0.71
steady acc at N=256), model_ppc.py motor head (motor_readout + step()), readout/export_behav.py
(injects the net's ACTUAL movement into the kinematics), glm_readout.py ReadoutConfig gains
include_velocity (models the movement), analysis/run_behav_seeds.py driver +
analysis/behav_variance_check.py (the A2 gate). Checkpoint: behav_N256_bg1.0_s1.pt.
- **A2 GATE PASSES:** movement (motor+position) explains 53% of population variance at N=256
  (69% at N=96), context 0%, top PCs all movement. The Stringer/Musall regime holds.
- **Coupling mechanism partially confirmed:** coupling gain ANTI-correlates with
  choice/outcome/stim encoding (−0.20..−0.25) → the coupled units are the MOVEMENT encoders,
  not the decision/sensory ones, as hypothesized.
- **BLOCKER — no CD population.** |CPI| is crushed (90th pctile 0.17, max 0.70, CD=0) because
  everything is movement-dominated/context-invariant → the slope is FLAT (+0.05), nothing to
  gradient against. Root cause: navigation/movement/choice are all context-invariant by
  design (correct — the CI backbone), but nothing is left context-DEPENDENT. Fix in flight:
  new `distractor_gain` knob (BehavTaskConfig) — <1 gates the sensory evidence by context so
  modality-specialist units become the CD periphery, while movement stays the CI backbone.
  Testing distractor_gain=0.0 at N=128. Task-realism tradeoff (both-modalities attention vs
  one-modality-per-context) is an open question for Akhil. Logs: report/logs/behav_*.log.

**KEY NEGATIVE FINDING (2026-07-13): movement dominance is NECESSARY BUT NOT SUFFICIENT — the
predicted CI>CD coupling does NOT emerge.** Akhil confirmed the real task is one-modality-per-
context, so distractor_gain=0.0 is faithful (creates a CD population, |CPI| spans [0,1]). But the
coupling slope is ROBUSTLY POSITIVE (CD couples MORE than CI) across EVERYTHING tried:
distractor_gain, behav_gain∈{0,2,4} (efference lever; breaks training >~4), velocity ON vs OFF.
Representative: dg0/bg2 naive slope +0.48–0.53, CDgain~0.35 > CIgain~0.14. The A3 trend LOOKED
promising initially (+0.46→+0.32→+0.11) but that was the position-coupled behav_gain artifact;
the CLEAN decoupled knob does NOT cross zero. Diagnosis (variance decomp on the trained net):
movement dominates (46%), evidence tiny (1.7%), top PCs all movement — yet CD units couple more.
ROOT CAUSE: the CD units are context-gated (all visual-specialists co-active in visual context,
silent in audio) → they form a CO-ACTIVE block = a shared mode that predicts them → they couple,
regardless of movement dominance. Movement being the top variance mode doesn't help because it's
BROADCAST (every unit, incl CD, encodes it → couples everyone) AND the CD block self-couples.
This is the prompt's own A2 "CD orthogonality" caveat biting: CD units must be relatively
ORTHOGONAL to the shared modes to couple less, but a 1-D context-gated evidence makes them a
co-active block. LEADING FIX (not yet built): HIGHER-DIMENSIONAL / heterogeneous sensory evidence
(real grating orientation / audio ripple are high-D) so CD units encode DIVERSE features → not a
co-active block, not a single shared mode → couple less. Also not yet done: LOO on the behavioral
model (all slopes so far are the fast NAIVE proxy; LOO may reduce but is very unlikely to flip
+0.5). PAUSED for Akhil's steer: high-D evidence redesign vs LOO-check-first vs reconsider mechanism.

**HIGH-D SENSORY EVIDENCE WORKS (directionally) — Akhil chose it (2026-07-13).** Added
task-IRRELEVANT sensory feature channels to task_behav.py: `n_stim_features` (K per modality,
default 8) + `stim_feature_gain`, context-gated per-trial random features (a real-grating
analogue: orientation drives choice but phase/contrast vary and are encoded). Units tune to
DIFFERENT features → CD units become diverse/decorrelated instead of a co-active on/off block.
Result at N=128 dg0 bg2: slope +0.53 (1-D) → **+0.265 (K=8)**, CI/CD 52/7 → **28/24** (balanced,
two-sided), CI–CD gap 0.21 → 0.08. Big step in the right direction, still slightly positive.
Pushing harder: more features (K=16) + higher stim_feature_gain + movement dominance; LOO not yet
run (should reduce the CD co-gating residual further). run_behav_seeds.py gained --n_stim_features,
--stim_feature_gain, --no_velocity args. Trajectory looked promising but PLATEAUED positive.

**DEFINITIVE NEGATIVE RESULT (2026-07-13): the behavioral-variance-dominance model does NOT
reproduce CI>CD coupling.** Properly-trained high-D nets (K=8 and K=16, 1000 iters, ~80 responsive):
naive slope +0.27–0.31 AND leakage-corrected **LOO slope +0.30** (CI 0.154 ≤ CD 0.244). CD (sensory/
context specialists) couple MORE than CI (movement backbone) — OPPOSITE to data (−0.27) — ROBUSTLY
across every lever: distractor_gain{0,1}, behav_gain{0,2,3,4}, velocity on/off, high-D evidence
{K8,K16,gain2}, naive AND LOO. (A transient −0.086 was an UNDERTRAINING artifact: a same-tag 20-iter
checkpoint got reloaded, 14 responsive units — the classic few-unit noise trap; the real 1000-iter
number is positive.) A2 premise still HOLDS (movement dominates signal variance 46–53%).

**LEADING INTERPRETATION (needs Akhil):** the coupling readout detects shared trial-to-trial NOISE
fluctuations (recurrent noise xi propagating through W_rec — see export.py docstring), NOT signal
variance. Movement dominating the SIGNAL variance (Stringer/Musall, A2) is NOT the same as movement
dominating the shared-NOISE coupling. The injected recurrent noise is UNIFORM across units, so it
doesn't preferentially couple movement/CI units. Also the ΔFDE metric confound: CI (movement) units
are WELL captured by the base GLM → low coupling gain (little residual); CD (sensory) units are
POORLY captured → high gain. So coupling is fundamentally about recurrent/noise STRUCTURE, which the
built-in h_i prior (A4 fallback) sets DIRECTLY — the emergent signal-variance approach doesn't
control it. STRATEGIC FORK for Akhil: (a) restructure the shared noise so movement/CI units share it
(behavioral shared variability, not uniform noise); (b) return to the h_i / recurrence-structure
approach which directly sets coupling; (c) reconsider. Exhaustively investigated; paused for steer.

**BEHAVIORAL-NOISE FIX ALSO FAILS (Akhil chose it).** Added motor noise (task_behav.input_at perturbs
the motor cmd -> position + efference) so the shared fluctuation is BEHAVIORAL; export with uniform
recurrent noise OFF (run_behav_seeds --behav_noise). Result: behavioral-noise +0.61 ≈ uniform +0.59,
NO improvement. WHY: motor noise is BROADCAST via efference to ALL units -> everyone couples; CD units
get EXTRA coupling from context-gating -> CD>CI persists. META-CONCLUSION (recurring theme of the whole
project): coupling = how much a unit SHARES fluctuations; a BROADCAST/dominant signal couples EVERYONE
and cannot create a CI>CD gradient, while context-gated (CD) units intrinsically co-vary -> couple MORE.
This defeats the emergent behavioral approach across EVERY lever, and the built-in h_i approach ALSO
failed (hubs became CD). BOTH fail to make context-INVARIANT units the MORE-coupled ones — reproducing
CD-less-coupled (r≈−0.27) is genuinely HARD here because context-gated units are intrinsically
co-active. RECOMMENDATION: step back with Akhil on strategy; the negative result is robust/exhaustive.

**READ THE ACTUAL PAPER (Bandi et al., "Dissociable parietal subnetworks…", 2026) — diagnosis of what's
MISSING (2026-07-13).** Paper extracted to scratchpad/paper.txt (35pp). KEY facts:
(1) The coupling METRIC is EXACTLY my global_coupling_loo (top-5 PCs of the rest of the pop, 4 raised-
cosine lag bases/8 frames, LOO, ΔFDE=FDE_net−FDE_base). Global result: coupling ↓ with |CPI|, r=−0.27.
So my metric is FAITHFUL — the problem is NOT the readout.
(2) Coupling by encoding class: outcome 0.094 / choice 0.078 / kinematics 0.075 / mixed 0.078 ≫ visual
0.030 / audio 0.022. DECISION/behavioral neurons couple; SENSORY couple least. My model gets this
BACKWARDS (sensory/CD couple most).
(3) Block finding: CI wire preferentially to CI (CI←CI 0.087 vs CI←CD 0.013); CD←CD 0.063 vs CD←CI 0.019.
CI-coupling ↓|CPI| (r=−0.093), CD-coupling ↑|CPI| (r=+0.239). A dedicated CI subnetwork backbone.
ROOT-CAUSE DIAGNOSIS (workflow synthesis): **INVERTED COVARIANCE GEOMETRY** — in my model the dominant
shared-variance mode of the raw population is the CD/context-gated block, so the top PCs load on CD →
CD couples most. In PPC the dominant shared mode is the context-INVARIANT decision/movement backbone.
WHY: (a) my CD-ness has the wrong GENERATIVE ORIGIN — real CD = sensory neurons whose modality is
PHYSICALLY ABSENT the other context (visual-CD/audio-CD anti-phase, don't form a coherent fast shared
mode); mine = a fast trial-to-trial context block that co-varies. (b) my balanced export INTERLEAVES
contexts trial-by-trial → context is a FAST signal in the coupling PCs, whereas real blocks are ~50+
trials (context is SLOW, doesn't enter the ~0.5s coupling). (c) no CI-aligned dominant shared
fluctuation (real PPC: movement/arousal/state shared variability on decision neurons); my noise is
isotropic/broadcast. (d) no dedicated CI-CI interconnected backbone. FIXES (prioritized, to try):
(1) export with LONG stable context blocks (not interleaved) so context is slow & leaves the coupling;
(2) add a low-D context-INVARIANT shared fluctuation (behavioral/state latent) onto the decision/CI
subset, only partially captured by the base GLM → shared residual on CI; (3) make CD sensory diverse +
absent-modality; (4) assortative CI-CI wiring. Also: measure the BLOCK coupling (block_coupling_loo,
ci_pc vs cd_pc) as the confirmatory test, not just the global slope.

**FIX ① (long blocks) is VOID** — PCA is order-invariant AND the paper CONCATENATES both contexts for
fitting (methods p.18), so trial order doesn't change the coupling PCs. Verified before spending
compute. **CONTEXT-DEMEANING TEST (decisive, high-D dg0 net):** removing each neuron's per-context mean
(the on/off block) from the coupling PCs reduced slope +0.59→+0.45 and CDgain 0.32→0.19 — the
context-block is ~40% of the CD excess but NOT all; a residual +0.45 remains WITHIN-context. MULTI-
FACTOR inversion: (a) context on/off block (~40%, silenced CD units); (b) residual within-context CD
SENSORY co-fluctuation, partly self-inflicted (my high-D nuisance sensory features are UNMODELED in the
base GLM → residual → CD couples); (c) CI/movement units WELL-modeled (velocity ON) → movement PCs
collinear → LOW residual coupling, whereas in DATA kinematics neurons couple HIGH (0.075) via shared
RESIDUAL movement variability my too-deterministic movement doesn't leave. BOTTOM LINE: no single knob
flips the sign; reproducing CD-less-coupled needs the model to genuinely instantiate the paper's
TWO-POPULATION architecture (CI decision/movement backbone sharing RESIDUAL trial-to-trial
fluctuations + CD sensory periphery, idiosyncratic and NOT silenced across contexts). A substantial
build, not a lever. The paper-reading answered Akhil's "what's missing" definitively.
