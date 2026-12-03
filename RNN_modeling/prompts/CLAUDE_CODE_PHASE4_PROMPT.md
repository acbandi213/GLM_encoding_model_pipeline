# Claude Code — Phase 4 (reworked): reproduce CI>CD coupling via behavioral-variance dominance, then the in-silico opto

Work in `RNN_modeling/` (branch `rnn-recurrence-model`). Same rules: core logic in `.py` classes, thin validation notebooks, import the GLM pipeline (never fork), small commits, surface assumptions, **ask before any multi-hour compute batch**, update the results doc each round. Read the earlier `prompts/` docs first.

## The two goals
1. **Reproduce** Akhil's neural findings in a network (the first, load-bearing one is CI>CD coupling — see M4.1).
2. **Perturb the network in ways you can't in the brain** — headline = the in-silico twin of the planned 2P holographic-opto experiment (stimulate a single CI/CD neuron, map its causal influence on the population). This turns the *correlational* coupling finding into a *causal*, testable prediction.

## The mechanistic hypothesis now driving the design (this is the pivot — nail it down)
Population coupling only measures **how much a neuron rides the dominant shared modes of the population**, so the coupling ordering is set by *what those dominant modes encode*. In behaving cortex the dominant shared variance is **context-invariant behavior — movement, choice, outcome — not the task/context variables** (Stringer 2019; Musall 2019: single-trial cortical variance is dominated by richly varied movements). Akhil's own coupling ordering is the smoking gun: **outcome 0.094 / choice 0.078 / kinematics 0.075 ≫ visual 0.030 / audio 0.022** — coupling tracks the behavioral/decision variables and avoids the sensory/context ones.

**Why the prior networks failed:** their hardest computational demand is latent context inference, so the *context/belief* signal became a dominant shared mode and the belief-gated (CD) units coupled — flipping the ordering. The networks were missing the thing that dominates the real population: rich, self-generated movement and a choice that plays out as a big motor event.

**The fix (and it's an emergent, not built-in, one):** make context-invariant behavior the dominant shared variance, as in the brain, and CI>CD coupling should **fall out on its own** — no connectivity prior required. If it does, that's a genuine reproduction and a clean mechanistic story for the paper.

---

## Part A — the behavioral-variance-dominance model (M4.1: the one must-pass gate; everything downstream is blocked on it)

### A1. Architecture (`rnn/model_ppc.py`, `rnn/task_behav.py`, `rnn/train_behav.py`)
- Standard recurrent rate RNN, **N = 256**, **homogeneous connectivity** (no special prior — we are testing pure variance-structure emergence). Latent reward-inferred context. LOO readout as established.
- **The change — a rich, self-generated behavioral/motor loop that dominates variance:**
  - The network **outputs movement** (running speed + view angle/heading) that integrates to position along the corridor — it *drives its own trajectory*, not just receives position as an input.
  - **Choice is a motor event, not a bit:** evidence accumulates over the approach → commitment → a **turn** (large lateral movement) at the T. Choice-related activity ramps and is tied to the turn.
  - **Outcome:** reward + licking represented post-turn (context-invariant).
  - **Trial-to-trial behavioral variability** (motor noise, variable speed/timing/turn dynamics) so movement explains a large, *multidimensional* share of **single-trial** variance — the Stringer/Musall regime. This variability is essential; stereotyped movement won't dominate.
  - **Context/belief inference stays required but low-gain and not broadly broadcast** — a specialized minority signal, as it is in the data.
- All behavioral variables are context-invariant by construction; the intent is that they become the dominant shared modes, CI neurons encode them and couple, and CD neurons (context-specialists) sit off the dominant axis and couple less.

### A2. M4.1 gate — CI>CD coupling AND proof it's the variance mechanism
- **Primary:** a robust **negative LOO coupling-gain-vs-|CPI| slope, mean ± SEM over ≥8 seeds** at N=256. Single-seed values are noise (Phase-3 lesson).
- **Mechanistic validations — these turn a lucky slope into a demonstrated mechanism:**
  - **Variance decomposition:** the top population PCs (dominant shared modes) are context-invariant behavior (movement/choice/outcome), NOT context — report % variance behavioral vs context.
  - **Coupling ∝ behavioral encoding:** a unit's coupling scales with its movement/choice encoding, and **regressing movement/choice out of the population shrinks the CI–CD coupling gap** (the identical test Akhil can run in the data — a shared falsification).
  - **Encoding-class coupling ordering matches the data:** choice/outcome/kinematics high, sensory/context low.
  - **CD orthogonality:** confirm CD units are relatively orthogonal to the behavioral modes (not just mixed-selective movement encoders) — otherwise a broadcast movement signal would couple everyone.

### A3. Headline experiment — the behavioral-variance-dominance sweep
Expose a single **behavioral-dominance knob** (gain/variance of the behavioral signals relative to context). Sweep it and show the coupling slope moves **monotonically from ~0/positive (context-dominated — the old failure mode) to negative (behavior-dominated)**, hitting the biological value when behavior dominates as it does in vivo. **This is the causal proof** that CI>CD coupling is a consequence of behavioral-variance dominance — not an artifact, not built-in. (If the sweep does NOT produce the negative slope, that falsifies the hypothesis — also a real, reportable result.)

### A4. Fallback levers (only if A1–A3 don't land; demote, and document explicitly if used)
- Per-context activity penalty to suppress any residual belief-gated coupled-CD.
- Connectivity heterogeneity (Okun `h_i`) prior — hubs vs sparse units.
- Route context inference more strongly into a low-coupling periphery.

---

## Part B — in-silico single-cell photostimulation (the opto twin; headline downstream, gated on M4.1)
Faithful digital twin of the holographic-opto protocol; the behavior-rich net makes this *more* faithful (the real experiment is during behavior).
- **Stim:** inject a brief depolarizing input to a single unit `i` during the task; calibrate to a realistic near-threshold drive; **sweep strength**; record **sign** (excitation vs suppression — don't assume excitation; real single-cell influence is often suppressive/competitive).
- **Influence:** `influence[i→j] = mean over trials/post-stim ( a_j^stim − a_j^baseline )`, `j≠i` (exclude the stimulated unit + an off-target radius analogue). Build the influence matrix.
- **Test the slide's hypotheses (mean ± SEM over stimulated units and seeds):** CI stim → larger total + larger CI→CI influence; CD stim → influence concentrated on other CD, smaller/narrower. Influence magnitude declines with the stimulated unit's |CPI|.
- **Context-resolved influence:** CI influence context-invariant, CD influence context-specific.
- **The correlational→causal bridge (key analysis):** per unit, compare GLM population coupling (correlational) vs causal influence — does coupling predict influence, and where does it break (riders of a shared mode vs drivers of it)? With the variance-dominance model this becomes concrete: CI units *drive* the dominant behavioral mode, so stimulating them should broadcast.
- **Deliverables:** influence-vs-|CPI| curve + CI/CD influence-block matrix in the exact form the opto experiment will produce; **predicted effect sizes** to power the real experiment.

## Part C — model-only perturbations (secondary; what opto can't easily do)
Lesion the backbone → generalization collapses; sever CD–CD coupling → conflict reorganization breaks; scale down behavioral-mode gain → CI backbone should weaken (ties perturbation to the A3 mechanism); recurrence/coupling knockdown → CI/CD balance shift (VGLUT1 analogue).

## Part D — rigor
- Multi-seed throughout; LOO for coupling; report distributions, never single seeds.
- **Mechanism control (the analogue of the feedforward control):** a **context-dominated / behavior-stripped** network — it should FAIL to show CI>CD coupling (flat/positive slope). If it fails as predicted, that confirms behavioral dominance is the cause.
- Only run Parts B–C on a net that passed Gate A.

---

## Staging (stop and report at each gate)
- **M4.1 — behavioral-variance-dominance model produces robust CI>CD coupling** (Part A): the negative multi-seed LOO slope **plus** the A3 dominance sweep showing variance structure controls it, **plus** the A2 mechanistic validations. **Everything downstream is blocked on this.**
- **M4.2 — in-silico opto → the prediction figure** (Part B).
- **M4.3 — correlational↔causal bridge + context-resolved influence.**
- **M4.4 — model-only perturbations** (Part C).

## Practical
Reuse Phase-3 infrastructure (GLM readout, LOO, sharded compute) where possible, but the task/model needs a real motor loop (task_behav.py). N=256. Update the results doc (question→method→result + figures) each round. Ask before the big multi-seed / sweep / opto batches.

## The mechanistic story this is designed to earn (for the paper)
**CI neurons form the coupled backbone because they carry the behaviorally dominant, context-invariant variables — choice, movement, outcome — that constitute the population's principal shared variance; CD neurons couple less because context is a smaller, specialized signal.** The model demonstrates this causally (the dominance sweep) and predicts the single-cell opto footprint (Part B) that the holographic experiment will test.
