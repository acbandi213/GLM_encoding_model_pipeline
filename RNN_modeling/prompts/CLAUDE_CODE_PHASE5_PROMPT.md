# Claude Code — Phase 5: build the biological two-population PPC network DIRECTLY, then the in-silico perturbation

Work in `RNN_modeling/` (branch `rnn-recurrence-model`). Same rules: core logic in `.py` classes, thin
validation notebooks, **import the GLM pipeline (never fork)**, small commits, surface assumptions, **ask
before any multi-hour compute batch**, update the results doc each round (Akhil wants a readable
question→method→result doc with figures). Read the memory files (`rnn-phase4-ppc-model`,
`rnn-coupling-result`, `rnn-modeling-subproject`) and the prior prompts in `prompts/` first.

---

## The decision that defines this phase

After an exhaustive Phase-4 investigation, **making the CI>CD coupling finding EMERGE does not work** — every
emergent route (behavioral-variance dominance, the Okun `h_i` prior, high-D evidence, behavioral vs uniform
noise) robustly produces the WRONG sign (CD couples MORE than CI; global slope +0.3 to +0.6 vs the data's
−0.27). We read the actual paper and diagnosed exactly why (below).

**Decision (Akhil, this phase): STOP chasing emergence. BUILD the two-population architecture DIRECTLY so the
network HAS the biological coupling structure, reproduce the paper's findings, and then run the PERTURBATION
(in-silico opto) experiment — the headline deliverable. Explore HOW the architecture forms only later.**
This is fully consistent with the original Phase-4 framing: the scientific payoff is the perturbation
prediction (a number the model outputs that can be laid next to the real 2P-opto data), NOT emergence.

---

## The biology to reproduce (Bandi et al., "Dissociable parietal subnetworks support adaptive multimodal decisions")

Paper text extracted to `<scratchpad>/paper.txt` (35 pp; re-extract with `pypdf` from the PDF at
`/Users/akhilbandi/Library/Mobile Documents/com~apple~CloudDocs/Documents/Portfolio/runyan lab/Context Project/Manuscript/Dissociable_parietal_subnetworks_support_adaptive_decisions.pdf`). Key facts to hit:

- **Task:** VR T-maze; **ONE modality per context** (visual: 0°/90° grating → L/R; audio: ripple → L/R).
  Contexts alternate in **long blocks (~50 correct trials, uncued)**; context inferred from feedback.
  ~75% accuracy. Also a **congruent (CG)** multisensory condition (both agree) and a **conflict** condition.
- **Two populations** (from the per-context encoding model + CPI = (FDE_vis−FDE_aud)/(FDE_vis+FDE_aud)):
  **CI** (|CPI|<0.1, context-invariant) and **CD** (|CPI|≥0.8, context-dependent). Responsive = FDE>0.1 in
  ≥1 context (41.5% of neurons).
- **Coupling (Fig 4) — the target finding:** coupling gain = ΔFDE from adding the **top-5 PCs of the rest of
  the population** (each convolved with 4 raised-cosine lag bases / 8 frames ≈0.5 s → 20 predictors),
  leave-one-out. **This is EXACTLY what `readout/glm_readout.py::global_coupling_loo` already does — the
  readout is FAITHFUL, do not change it.** Results to reproduce:
  - Global: coupling gain **declines with |CPI|, Pearson r = −0.27** (n=25,114). Equal across contexts (0.077 vs 0.079).
  - By encoding class: **outcome 0.094, choice 0.078, kinematics 0.075, mixed 0.078 ≫ visual 0.030, audio 0.022**
    (decision/movement couple; sensory couple least).
  - **Block / subnetwork:** CI neurons predicted far better by **other CI** than by CD (**CI←CI 0.087 vs CI←CD
    0.013**; ~61% on the CI side); CD better by CD (CD←CD 0.063 vs CD←CI 0.019). CI-coupling ↓|CPI| (r=−0.093),
    CD-coupling ↑|CPI| (r=+0.239). "A dedicated context-invariant subnetwork where CI neurons wire
    preferentially to one another." → the confirmatory test is `readout/glm_readout.py::block_coupling_loo`
    (CI-source vs CD-source PCs) — USE THE LOO VARIANT (naive fabricates a ~5× dissociation via self-prediction).
- **CI carries cross-context-generalizing choice decoding** (decoder trained in one context works in the other).
- **Multisensory:** congruent evidence selectively **enhances CD** encoding; the coupled CI backbone is
  **unchanged** (coupling 0.078→0.080). **Conflict reorganizes CD identity within a session while the backbone
  is conserved.** (Secondary reproductions; do not block M5.1 on them.)
- **Bilateral PPC inactivation** impairs the decision in all contexts.

## Why emergent models fail — the 3-factor inversion (so you build AROUND it)

Coupling measures **shared RESIDUAL (unmodeled) trial-to-trial fluctuation** (noise correlations beyond the
modeled behavior). In the data that residual is a **decision/movement signal carried by the CI backbone**. In
every emergent RNN it ended up on the CD units instead, for three separable, empirically-verified reasons:
1. **Context on/off block:** context-gated CD units get **silenced (ReLU→0)** in the wrong context → they
   co-vary as one block that dominates the population PCs. (Removing the per-context mean cut the CD excess
   ~40%.) Real CD neurons stay active (different tuning) in both contexts — **do not silence CD units**.
2. **Unmodeled sensory variability:** any sensory feature not in the base GLM leaves a shared residual on CD →
   CD couples. The encoding model must capture the CD sensory drive (or keep CD variability idiosyncratic).
3. **CI/movement modeled away:** deterministic movement is fully captured by the base GLM → CI gets ~no
   residual coupling. The data's CI coupling comes from **residual** decision/movement noise correlations the
   CI backbone shares — the model must give the CI backbone a **shared residual fluctuation** (recurrent noise
   propagating within a densely-interconnected CI subnetwork).

---

## Part A (M5.1) — the two-population network (the gate; everything downstream blocks on it)

Build a network that HAS the architecture, by CONSTRUCTION (assigned, not earned — document it as built-in):

**Architecture (`rnn/model_twopop.py`, `rnn/train_twopop.py` or reuse `train_behav`/`train_enriched`):**
- N = 256, split into a **CI backbone** (~60%) and a **CD periphery** (~40%) — fractions tunable to match data.
- **Structured recurrent connectivity `W_rec` (the load-bearing prior):** **dense, strong CI↔CI**
  (the tightly-coupled backbone), **weak/sparse CI↔CD and CD↔CI**, **moderate CD↔CD**. Enforce the block
  structure with a fixed connectivity mask (learn weights within it). This makes recurrent-noise-driven
  **shared fluctuations concentrate in the CI backbone** → CI couples more → the negative slope BY CONSTRUCTION.
  (This is the earlier `h_i` idea but with the CI/CD role ASSIGNED, and the earlier failure — hubs becoming CD —
  fixed by routing, next bullet.)
- **Route function to the right population:** the **context-invariant decision/choice/movement/outcome** must be
  carried by the CI backbone (read the choice readout `W_out` primarily from CI units; feed reward-history/context
  inputs to CD). **Context-gated SENSORY evidence** feeds the CD periphery. Keep CD units **active across both
  contexts** (baseline + movement drive), only their SENSORY tuning is context-gated — do NOT let them go to 0.
- The coupling source = recurrent noise (keep `recurrent_noise` ON in the export, as established). It will share
  within the dense CI backbone. Ensure the base GLM captures the CD sensory drive so CD residual stays low.

**M5.1 gate — reproduce the coupling finding, multi-seed at N=256 (≥8 seeds, mean±SEM; single-seed is NOISE —
an undertrained few-responsive-unit net gave a spurious −0.086 in Phase 4):**
1. **Global LOO slope corr(coupling_gain, |CPI|) < 0**, target ≈ −0.27 (`global_coupling_loo`, sharded LOO).
2. **Block dissociation:** CI←CI > CI←CD and CD←CD > CD←CI (`block_coupling_loo`, LOO variant).
3. **Encoding-class ordering:** decision/movement (choice/outcome/kinematics) couple > sensory (visual/audio).
4. Healthy CI + CD populations (both modalities), steady-state accuracy ~0.75–0.81, PR/dimensionality sane.
Report which structural choices were needed (this is a built-in reproduction — label it honestly).

## Part B (M5.2) — in-silico single-cell photostimulation (THE HEADLINE, the reason for Phase 5)

Faithful digital twin of the planned 2P holographic-opto experiment (`perturb/photostim.py`):
- **Stim:** during task trials, inject a brief depolarizing input to a single unit i (C1V1 analogue) at a chosen
  epoch. Calibrate to a **moderate/near-threshold** drive; **sweep strength**; record **sign** (excitation vs
  suppression — real single-cell influence is often suppressive/competitive, don't assume excitation).
- **Influence:** `influence[i→j] = mean over trials/post-stim-window (a_j^stim − a_j^baseline)`, all j≠i
  (exclude the stimulated unit; report an off-target radius analogue). Build the full influence matrix.
- **Test the predictions (mean±SEM over stimulated units and seeds):**
  - **CI stim → larger total population influence AND larger CI→CI influence** than CD stim.
  - **CD stim → influence concentrated on other CD (CD→CD > CD→CI), smaller/narrower total.**
  - **Influence magnitude declines with the stimulated unit's |CPI|** (rises with its coupling).
  - **Context-resolved:** CI influence **context-invariant**, CD influence **context-specific**.
- **The correlational→causal bridge (key analysis):** per unit, compare GLM coupling (correlational) vs causal
  influence — does coupling predict influence, and where does it break (riders of a shared mode vs drivers of it)?
- **Deliverables:** an **influence-vs-|CPI| curve** and a **CI/CD influence-block 2×2 matrix in the exact form
  the opto experiment produces** (so real data overlays), plus **predicted effect sizes + variance** so Akhil can
  power the real experiment (how many stims/targets/trials).

## Part C (M5.3, secondary) — model-only perturbations + rigor
- Lesion the CI backbone → predict cross-context generalization collapses, within-context decoding survives.
- Sever CD↔CD coupling → predict conflict reorganization breaks, backbone intact.
- **Coupling-HOMOGENEOUS control** (unstructured W_rec) → should give flat influence-vs-|CPI|, no CI/CD asymmetry.
- Multi-seed throughout; LOO for coupling; report distributions, never single seeds.

## Later (M5.4, deferred) — how does the architecture FORM?
Only after the perturbation deliverable: revisit emergence (does the assortative CI backbone arise from
training pressures / plasticity?). The Phase-4 emergent code (`model_ppc.py` h_i, `task_behav.py`,
`run_ppc_seeds.py`, `run_behav_seeds.py`) is the scaffold for this.

---

## What's already built (REUSE) and the gotchas

**Reuse:**
- `readout/glm_readout.py` — the GLM coupling readout, **verified faithful to the paper**. `global_coupling_loo`
  (global slope), `block_coupling_loo` (CI←CI vs CI←CD, the Fig-4 test), `weak_vs_strong_cd`,
  `hidden_dimensionality`. `ReadoutConfig(include_velocity=...)`. Base model = `GLM_uni`.
- `analysis/loo_sharded.py` (4× faster LOO), `analysis/run_*_seeds.py` drivers, `analysis/*_batch.sh`,
  `readout/export_enriched.py` / `export_behav.py` (roll closed-loop → glm_data_dict), `readout/export_latent.balance_trials`.
- `rnn/model_ppc.py` (has a motor head + the `h_i` hub prior + `step()` for closed loop), `rnn/task_enriched.py`
  (within-trial task), `rnn/task_behav.py` (closed-loop motor task + high-D sensory features + motor noise).

**Gotchas (hard-won):**
- **LOO always** (naive coupling inflates the CI backbone via self-prediction). Report **multi-seed mean±SEM**;
  single-seed/undertrained (few responsive units) slopes are noise.
- **N=256**; one seed end-to-end ≈ 30–52 min; the LOO is the bottleneck → shard it. **Ask before the ≥8-seed batch.**
- Coupling needs **recurrent noise ON** in the export (it's the shared-fluctuation source). Coupling MAGNITUDE is
  directional only (model gains inflated ~0.3 vs data ~0.06–0.09); the anchor is the **sign/slope**.
- Balanced battery (equal context×choice×outcome, ≥16–24 streams) for the readout.
- The paper CONCATENATES contexts for fitting and PCA is order-invariant, so trial order / block length does NOT
  change the coupling PCs — don't waste time on that.
- `results/` is ~GBs, git-ignored. `BASE_DATA_PATH` monkeypatched to `RNN_modeling/results`, `mouse_ID='RNN'`.

## Staging (stop and report at each gate; update the results doc)
- **M5.1** — two-population net reproduces CD<CI coupling (negative global slope + block dissociation + class
  ordering), multi-seed N=256. **The gate; everything blocks on it.**
- **M5.2** — in-silico photostim → the prediction figure (influence-vs-|CPI| + CI/CD 2×2 block matrix + effect sizes).
- **M5.3** — correlational↔causal bridge, context-resolved influence, model-only perturbations, controls.
- **M5.4 (later)** — how the architecture forms.
