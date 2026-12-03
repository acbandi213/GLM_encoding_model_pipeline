# Prompt: a multitask RNN study of task-independent (TI) and task-dependent (TD) choice coding

*(written 2026-10-19 for a fresh Claude Code session; paste this file's path as the first message)*

You are joining a neuroscience paper project (Akhil Bandi, Runyan lab) at the stage of designing its RNN section. Read this whole
file first. It is self-contained, but it points to code and notes you must read before writing anything.

---

## 0. Ground rules (Akhil's standing preferences; do not break these)

**Workspace**
- Work in the repo root `GLM_encoding_model/` in this checkout, **not in a worktree**. Many files you will import are uncommitted:
  - all of `ti_td_network_model/`;
  - `paper_figures/figure_s_rnn.ipynb`;
  - `ti_td_network_model/data_tails20/`.

  A worktree from HEAD would not have them.
- Write only inside the new folder `multitask_ti_td/`. **Do not edit** files in these folders; import from them instead:
  - `ti_td_network_model/`
  - `analysis/`
  - `paper_figures/`
  - `analysis/notebooks/`
- Commit nothing unless Akhil says so.

**Pre-registration.** Before each training run, write the predictions for that question into
`multitask_ti_td/PREDICTIONS.md` as a dated section. Afterwards, score them honestly: met / not met / reversed.

**Gates.** Stop and report to Akhil at each gate below (end of Phase 0, then after each question). He decides which figures to keep.

**Figures**
- Figure code lives **in notebook cells**, one cell per figure, with the plot function defined inside the cell. Modules hold only data,
  training, runners and statistics.
- One notebook per question: `multitask_ti_td/notebooks/Q1_...ipynb` etc.
- Use the paper style: `paper_figures/paper_style.py` (Arial 7 pt, colours `C_TI #1E86B5`, `C_TD #111111`, `C_INT #BBBBBB`,
  `C_RANDOM #D9B449`, task-1 pink `#EC008C`, task-2 green `#006838`).
- Save with an absolute `fig_dir` string and
  `plt.savefig(fig_dir + 'name.svg', bbox_inches='tight', dpi=800, facecolor='white', edgecolor='none')`.
- Panel style:
  - Paired / per-condition panels: a filled mean circle plus small open per-network circles, **no bars**.
  - Δ panels copy the Fig 5 `plot_ablation` look: dots plus mean ± SEM.
  - Look at `paper_figures/figure_s_rnn.ipynb` for the current RNN panel look and reuse its helpers by copying them into cells:
    `net_dots`, `type_axis`, the stacked index histogram, the rank matrix.
- **Intuitive figures first.** Lead every analysis with example units and raw preference scatters before any derived index, and
  explain every plot in plain language.

**Reports**
- Write `multitask_ti_td/REPORT.md` and keep it updated.
- Each figure gets the sequence question → how → result → what it means for the paper.
- No internal test IDs or jargon in decisions given to Akhil; state options as concrete consequences.
- Never test snCCGP against 0.5: the stimulus-preserving null sits slightly above 0.5. Compare against matched random or shuffle nulls.

**Compute**
- Apple M2 Ultra, 24 cores, MPS GPU. Prefer batched seeds on MPS; see `ti_td_network_model/model.py` `BatchedRateRNN` for the
  pattern.
- Time a pilot before any grid.
- Run long jobs in the background.
- Killed joblib/loky jobs can leave workers alive that later overwrite checkpoints. Write a provenance check (config hash +
  regenerated-session accuracy) like `ti_td_network_model/run_all.py` / SUMMARY "Incident".

---

## 1. The paper in one page (what the RNN must add depth to)

**Data**
- **Mouse posterior parietal cortex (PPC):** two-photon, 39 sessions, 7 mice. A VR T-maze where a visual task (grating 0°/90°) and an
  auditory task (ripple ±90°) **share the same left/right turn**. The task switches after 50 correct trials.
- **Macaque FEF:** Neuropixels, 26 sessions, 2 monkeys. Memory-guided saccade and step-ramp pursuit **to the same 8 directions**,
  analysed as left/right hemifield.

**Figures**
- **Fig 2:** the population choice code transfers across tasks partly.
  - Mouse: within 0.90, across 0.82.
  - Macaque: within 0.81, across 0.60.
- **Fig 3:** a Poisson GLM with lesions identifies choice neurons (mouse 33 %, n = 8,187; macaque 27 %, n = 1,123).
- **Fig 4:** each choice neuron gets a **cross-task generalization index**.
  - It is computed as snCCGP (`analysis/sn_ccgp.py`): train a single-neuron nearest-centroid threshold on task 1, test the accuracy on
    task 2 (both directions averaged); labels come from one half of the trials.
  - **TI = top 20 %, TD = bottom 20 %** of the index, pooled over the sessions of a species.
  - %TI in a session predicts across-task decoding (mouse r = 0.66, macaque r = 0.66).
  - %TD predicts it negatively in mouse.
- **Fig 5:**
  - Size-matched TD-only / random / TI-only decoders: mouse 0.54 / 0.79 / 0.91; macaque 0.32 / 0.60 / 0.80.
  - Mixing curves.
  - Removal: −TI lowers across-task decoding; −TD lowers task × choice XOR decoding.
- **Fig 6:** noise correlations. TI neurons couple most with same-preference TI neurons.
- **Supplements**
  - **S4:** %TI predicts task accuracy (mouse r = 0.36, macaque r = 0.69).
  - **S5:** rule switch in an audio-visual conflict task. TI choice codes stay stable across the switch (0.90 → 0.89); TD codes
    degrade (0.71 → 0.60).

**Extra datasets (the transfer extremes)**
- Source: `analysis/transfer_extremes/`, `analysis/notebooks/FigS_transfer_extremes.ipynb`,
  `analysis/reports/results_2026-10-15_transfer_extremes.html`.
- "Share that survives" = (snCCGP − .5) / (within − .5): a held-out, single-cell number that is comparable across datasets.

| population | what changes between the two "tasks" | single-cell share | population share |
|---|---|---|---|
| mouse M2 (2 sessions) | stimulus modality | 0.86 | 0.77 |
| mouse PPC | stimulus modality | 0.78 | 0.88 |
| macaque FEF | movement type (saccade vs pursuit) | 0.23 | 0.39 |
| human MFC (Minxha; pseudopopulation) | task (categorization vs memory) | ≈ 0.4, CI spans 0 | 0.19 |
| human MFC | effector (button vs saccade) | ≈ 1.1 | 1.16 |

These five rows are **the data points the RNN should explain with one principle (Q1).** For the human data's caveats, read
`~/.claude/projects/-Users-akhilbandi-Documents-Portfolio-code-projects-Context-Paper-Code-GLM-encoding-model/memory/human-mfc-minxha-subproject.md`
and `transfer-extremes-m2-human.md`: pseudopopulation only, and `gt` is invalid on categorization trials.

**Read these memory files first** (in the folder above):
- `MEMORY.md` (index)
- `rnn-supp-figure.md`
- `ti-td-network-model-stage1.md`
- `sandbox-ti-td-notebook.md`
- `paper-figures-folder.md`
- `paired-plot-style-no-bars.md`
- `plain-language-decisions.md`
- `intuitive-figures-first.md`
- `paper1-snccgp-gate1.md` (the never-test-against-0.5 rule)
- `selectivity-plane-metric.md` (Akhil rejected replacing snCCGP; keep snCCGP as THE index)

---

## 2. What already exists (the two-task RNN work; reuse it, do not redo it)

**Folder:** `ti_td_network_model/`. Read `SUMMARY.md`, `RNN_SUPP_PLAN.md` (§5–7 are the latest) and `README.md`.

**Model**
- Rate RNN, N = 200, τ = 100 ms, dt = 20 ms, ReLU, private noise 0.1, Adam 3000 × 128 trials.
- `model.py`: `RateRNN`, `BatchedRateRNN`, with unit pools and a `modal_bias` option.
- `train.py`: the **pinned constraint**. It sets each unit's choice d′ in task 1 and task 2 to targets (TI: +1.5 / +1.5; TD: +1.5 / −1.5)
  and pins the task main effect, λ = 1 (fixed). This is the causal manipulation Q3 generalizes.

**Read-out with the paper's own code** (`analysis.py`, functions imported from `analysis/`)
- snCCGP per unit and 20 % tails pooled over 10 networks (`tails20.py`).
- The paper's `cd_decode` for within/across decoding.
- A balanced four-condition decoder for XOR, task and choice.
- Removal vs matched random removal, size-matched subsets, silencing.

**The measured read-out** (`trialmatch.py`). Use this for every model–data comparison.
- Record networks with the data's trial counts: mouse 50, FEF 150 trials per task × choice cell.
- Add independent measurement noise to each unit's trial rates: SD = k × the unit's within-condition SD.
- k is calibrated **only** so the median single-unit within-task accuracy of active units matches the data: mouse 0.589, FEF 0.562,
  giving k = 1.94 / 3.25.
- Never tune k on a decoding result.

**Other analyses**
- `ftv.py`: Yang's FTV and a gain-free version FTV_d = (d′₁² − d′₂²) / (d′₁² + d′₂²), each bias-corrected for trial count. Includes
  model and data functions; data sessions come from the sandbox (`analysis/sandbox/sandbox.py`, `sb.SESS_OF`).
- `dissect.py`: input / context / output / recurrent weights by class.
- `coupling.py`: noise correlations and recurrent weights for TI-same / TI-opp / TD-same / TD-opp / control.
- `rule_switch.py`: zero-shot conflict task.
- `stage2.py`: pro/anti remapping under three protocols — frozen (W_rec fixed), constrained, released.
- `shattering.py`.

**Data reference tables:** `ti_td_network_model/data_tails20/`
- `labels_all.csv`: per-neuron index and class for both datasets.
- `three_point.csv`, `lesions.csv`, `ftv_data.csv`.
- Data within / across / XOR: mouse 0.922 / 0.873 / 0.636; FEF 0.878 / 0.647 / 0.766.

**Key results so far** (the starting point; put these into the new framing)
1. **A free (unconstrained) network reaches the data's mixture by itself.** Under the measured read-out, 19 % / 42 % of units have
   index < 0.5 (data 15 / 37 %).
2. **A shared effector decides the sign of the macaque code.**
   - Separate saccade/pursuit outputs give across-task 0.46 (reversed). One shared eye-direction output gives 0.62 (FEF 0.65).
   - Forward / backward step transfer is 0.67 / 0.55 (FEF 0.75 / 0.52).
3. **Gain-free FTV matches the data.**
   - In both species ~85 % of TD units carry their choice tuning in **one task**; only 11–15 % are tuned in both tasks with
     opposite sign.
   - FEF neurons, TI included, are saccade-dominated.
   - So "mouse TD lose tuning vs macaque TD reverse" is a matter of **degree** (is the weak-task residue opposite?), not a cell type.
4. **Wiring.**
   - TI units sit in a same-preference excitatory recurrent loop and get same-sign input from both tasks' cues.
   - TD units get the other task's cue with **opposite sign** (p < .01) and are inhibited by the loop.
   - Noise correlations follow the Fig 6 ordering.
5. **Causal silencing.** Silencing TI units costs more behaviour than silencing random units (mouse −0.21 vs −0.12, p < .01; macaque
   p = 0.06). Silencing TD units costs less than random.
6. **Trade-off across seven pinned types** (TD-only … TI-only, free).
   - The free network has the best mean rank (robustness, shattering dimensionality, conjunction-learning speed).
   - TI-only is best at transferring a newly learned anti rule to the untrained task.
   - TD-only is worst. All types reach equal asymptotes once their weights are released.
7. **Failures to know about.**
   - Modality-biased input did NOT stop TD reversal.
   - A feedback-inferred rule task (`stage3.py`) was not learnable at 1 M trials.
   - Model XOR decoding sits above the data's.

**Why a new study.** Akhil's critique: "mouse-like / monkey-like" networks look like curve fitting, and the findings feel
incremental. The new section should study **RNNs in general**, trained on a Yang-style battery, analysed with the paper's TI/TD
lens. The mouse and macaque pairs become two *probe pairs* inside a general map.

---

## 3. Yang et al. 2019 — the details you need

Paper: Yang, Joglekar, Song, Newsome & Wang, *Task representations in neural networks trained to perform many cognitive tasks*,
Nat Neurosci 22:297–306. PDF: `/Users/akhilbandi/Downloads/s41593-018-0310-2.pdf`. Read it; the Methods and Supplement have the
equations.

**Architecture**
- Leaky RNN, 256 units, non-negative non-saturating activation (Softplus in the reference network; ReLU also works).
- τ = 100 ms, private noise on every unit. All weights and biases are trained.

**Inputs**
- 1 fixation unit (on = hold; its offset = go).
- Two stimulus modalities, each a ring of 32 units encoding a circular variable (von Mises bumps).
- 20 one-hot rule units.

**Outputs**
- 1 fixation unit (should stay high until the response).
- A ring of 32 response units encoding response direction. Response = population-vector direction.

**Loss and training**
- Mean squared error, with a mask that down-weights the 100 ms grace period after go.
- All tasks randomly interleaved, Adam, plus L1/L2 penalties on rates and weights in sweeps.
- Performance > 90 % on every task.

**The 20 tasks** (families)
- Go, RT Go, Dly Go
- Anti, RT Anti, Dly Anti
- DM 1, DM 2 (decision on modality 1 or 2)
- Ctx DM 1, Ctx DM 2 (both modalities shown, rule says which to use)
- MultSen DM
- Dly DM 1, Dly DM 2, Ctx Dly DM 1, Ctx Dly DM 2, MultSen Dly DM
- DMS, DNMS, DMC, DNMC (delayed match / non-match to sample / category)

**Analyses we borrow**
- **Task variance (TV):** for unit i in task A, the variance of its noise-free response across stimulus conditions, averaged over time.
  - Normalized TV = TV divided by the unit's max over tasks.
  - k-means on normalized TV vectors; choose k by the inter/intra-cluster distance ratio (silhouette); embed with tSNE.
  - **Cluster lesions:** performance change on every task when a cluster is silenced (Fig 2e).
- **Hyperparameter sweep** (Fig 3; 256 networks):
  - activation: Softplus / ReLU / Tanh / ReTanh;
  - architecture: leaky RNN / leaky GRU;
  - initialization: diagonal / random orthogonal;
  - 4 levels of L1 on weights and 4 levels of L1 on rates.

  The activation function dominated: non-saturating functions give clusters, Tanh gives no clusters.
- **FTV** (Fig 4): FTV(A,B) = (TV_A − TV_B) / (TV_A + TV_B), over units active in either task. Five pair-relationship types by the
  shape of the FTV distribution:
  - disjoint (peaks at ±1);
  - inclusive (skewed: one task a subset of the other);
  - mixed (broad, unimodal at 0);
  - disjoint-equal (trimodal: ±1 and a narrow 0 peak);
  - disjoint-mixed.
- **Circuit dissection** (Fig 5, Ctx DM 1 vs 2): FTV splits units into group 1, group 2 and group 12.
  - Groups 1/2 receive tuned input from their own modality, excite themselves and inhibit each other.
  - They receive negative rule input from the other context's rule unit.
  - Both feed group 12, which drives the decision.
- **Compositional task vectors** (Fig 6): a task vector is the population state at the end of the stimulus epoch, averaged over
  stimulus conditions. Go→Dly Go ≈ Anti→Dly Anti, and Ctx DM 1→2 ≈ Ctx Dly DM 1→2 (robust over 20–40 networks after a
  rotation/reflection alignment of the top PCs).
- **Compositional rule inputs** (Fig 7):
  - Anti + (Dly Go − Go) performs Dly Anti; the matching tasks failed.
  - Pre-training on related tasks speeds new-task learning (Fig 7d).
  - A pre-trained network can learn a new task by training **only the rule-input weights** (Fig 7e).
- **Continual learning** (Fig 8): sequential training with intelligent synapses (Zenke, Poole & Ganguli 2017).
  - It protects earlier tasks.
  - It changes the Ctx DM 1/2 FTV from trimodal to broad and unimodal, as do partially plastic networks.
  - The FEF data of Mante et al. 2013 have a broad unimodal FTV, matching **sequentially trained, continual-learning** networks, not
    interleaved ones.

**Implementation**
- The original code is TensorFlow 1 (github.com/gyyang/multitask).
- NeuroGym (`pip install neurogym`; not installed here yet) ships Yang's task collection. Check the current API and the `yang19`
  task names after installing; do not assume them.
- Our trainer, constraint and read-out are PyTorch, so a **PyTorch port of the Yang battery inside `multitask_ti_td/`** is preferred.
  Generate trials from NeuroGym, or reimplement the task logic from the Supplementary Table 1 definitions.

---

## 4. The design change that makes the TI/TD lens work on Yang's tasks

Our index needs a **binary choice per task**: the same two response categories in both tasks of a pair. Yang's responses are
continuous directions. Do both of the following:

- **Analysis sessions use the hemifield.** As in the FEF analysis, label every trial's response as right (−90°…+90°) or left. Draw
  stimulus directions so both hemifields are balanced and no direction sits on the boundary (e.g. directions at ±15°…±165° in steps,
  never 90° / 270°).
- **The generalization index of unit i for pair (A, B)** = the paper's snCCGP between task A trials and task B trials, labels =
  response hemifield.
  - Decision window = the last 300 ms before the go cue (the delay-period / pre-movement analogue of the paper's windows).
  - Run a check with a response-epoch window too.
  - Group = units with within-task single-unit accuracy ≥ 0.55 in either task.
  - TI / TD = top / bottom 20 % within the pair, pooled over the networks of a condition.
- Compute **FTV_d** (gain-free) for the same pair, so every unit has two coordinates: (FTV_d, index).
- Do this for **all task pairs**, then read the networks with the measured read-out (data trial counts plus calibrated measurement
  noise) whenever a number is compared with data.

**Add two kinds of probe tasks to the battery**

*Data-anchor tasks* (the pairs the data measured):

| anchor | what it is | which pair it is |
|---|---|---|
| modality anchor | Go-like response to a modality-1 vs a modality-2 cue, same response ring (Yang's DM 1 / DM 2 are already this pair, minus the decision) | **mouse PPC / M2** |
| movement-type anchor | the same target direction executed as a "saccade" (static target, respond after go) vs a "pursuit" (a moving target, track its motion; port the step-ramp logic from `ti_td_network_model/tasks.py MonkeyLike`) | **macaque FEF** |
| task anchor | the same stimuli, two different cognitive tasks (e.g. category judgement vs match-to-sample on the same inputs) | **human MFC across task** |
| effector anchor | the same task with **two output rings** (two effectors), on separate trials | **human MFC across effector** |

*Structural variants:* the effector anchor and the movement-type anchor trained both with **separate** output rings and with **one
shared** ring. This reproduces and generalizes our shared-effector finding.

Keep Yang's 20 tasks as the background battery. Total ≈ 26–28 tasks.

---

## 5. The four questions

Each question has 4–5 figures. For every figure, the report says what it shows and **what it would mean for the paper if it holds,
or fails**. Akhil will choose which to keep.

### Phase 0 — build and validate (gate before any question)

Train the extended battery: 10 seeds, 256 units, Softplus and ReLU. Reproduce Yang's basics:
- performance > 90 % on every task;
- a normalized-TV clustering map;
- FTV shapes for Anti vs DM 1, Dly DM 1 vs DM 1, Ctx DM 1 vs 2.

Then report the training time per seed batch and the anchor-pair accuracies.

**Figure 0** (sanity, not for the paper): performance per task; the TV cluster map; three FTV examples beside Yang's.

### Q1 — Organization: which relationship between two tasks makes neurons reuse the same choice code?

Hypothesis, from our shared-effector result: a **shared output mapping** makes units TI. A **changed stimulus-to-response mapping**
(Anti) makes them reversed. A **changed input stream alone** (modality) makes them TI-or-one-task. A **changed cognitive operation**
(task anchor) makes them one-task / disjoint. Write these as predictions with expected orderings before training.

- **Q1-F1 — the plane.** For example pairs, every unit plotted at (FTV_d, index), with marginal histograms; TI / Int / TD coloured.
  Four quadrants named: shared-same (TI), shared-reversed, one-task, untuned. Lead with 4–6 example units' condition-mean traces in both
  tasks (intuitive first).
  - *Meaning:* introduces the two-axis description: Yang's "where tuning lives" plus the paper's "is it the same code".
- **Q1-F2 — the map.** A pair × pair matrix (or a sorted bar chart) for all task pairs:
  - % TI, % one-task, % reversed;
  - population across-task decoding (the paper's `cd_decode`).

  Pairs grouped by relationship type (shares output / shares input / shares rule / anti mapping / different operation).
  - *Meaning:* the "transfer grammar": what kind of task relationship predicts single-unit reuse.
- **Q1-F3 — the shared-effector law, generalized.** Separate vs shared output ring for the effector anchor and the movement-type
  anchor: index distributions, % reversed, across-task decoding.
  - *Meaning:* the effector-decides-the-sign result holds beyond one task pair.
- **Q1-F4 — the data on the map.** Single-cell "share that survives" and population share for each anchor pair, against the five data
  rows of §1 (M2, PPC, FEF, human task, human effector). Network: measured read-out. Data: from
  `analysis/transfer_extremes/` and `data_tails20/`.
  - *Meaning:* one organizational principle places four species/areas/manipulations correctly. **This is the headline figure of the
    RNN section if it works.**
- **Q1-F5 — the population consequence.** Across pairs, does % TI predict population across-task decoding? This is the paper's Fig 4
  e/h slope, measured over pairs and networks instead of sessions. Does % reversed predict decoding below chance?
  - *Meaning:* the paper's within-species session effect is an instance of a general network law.

### Q2 — History: does the way tasks are learned set the TI/TD mixture?

Training regimes, on the same battery (anchors included), 10 seeds each:
- interleaved (Yang reference);
- sequential, no protection;
- sequential + intelligent synapses (Zenke 2017, as Yang);
- sequential, partially plastic (only a random fraction of W_rec trainable);
- an animal-like curriculum: the anchor's task 1 to expert, then task 2 added with task 1 interleaved (mice learned visual then
  auditory? Ask Akhil for the real training orders of mice and monkeys before running).

Save checkpoints along training.

- **Q2-F1** — Index and FTV_d distributions for each anchor pair under each regime, with the data distribution overlaid.
  - *Meaning:* does a learning history reproduce a species' mixture better than interleaved training does? Yang found FEF matched the
    continual-learning networks.
- **Q2-F2** — Trajectories over training: % TI, % one-task and % reversed for the anchor pairs, plus task accuracy.
  - *Meaning:* does a TI "backbone" form first, with TD differentiating later, or the reverse?
- **Q2-F3** — Forgetting of task 1 after learning task 2, against the % TI that task 2 inherits.
  - *Meaning:* do shared (TI) codes cause interference or protect earlier tasks?
- **Q2-F4** — Which regime is closest to each dataset: a distance between model and data index/FTV distributions, by regime.
  - *Meaning:* a learning-history prediction per species.
- **Q2-F5** — An optional data check: % TI against training stage. A quick check of mouse sessions found almost none (within-mouse
  Spearman ρ(session order, %TI) ≈ 0.1 over 5 mice; recordings are post-training). Report this as a limitation unless Akhil has
  earlier-training recordings.

### Q3 — Function: what is each format for? (causal; uses our unique manipulation)

Generalize the pinned constraint of `ti_td_network_model/train.py` to the multitask network.
- For a chosen anchor pair (and a pro/anti pair), pin a fraction of group units to TI (+d′ / +d′) or TD (+d′ / −d′, or "one-task"
  +d′ / 0).
- Conditions: free; TI-enriched; TD-enriched (reversed); one-task-enriched; TI-forbidden (penalize same-sign transfer).
- Use the frozen / constrained / released protocols from `stage2.py`.

Tests:
1. **New-task learning from known parts.** Hold out Dly Anti, or a new anchor variant. Measure trials to criterion with all weights
   trainable, and with **only rule-input weights** trainable (Yang Fig 7e).
2. **Zero-shot composition.** Anti + (Dly Go − Go) performs Dly Anti, in each condition (Yang Fig 7b).
3. **Interference.** Pro vs anti, and Ctx DM 1 vs 2 confusion errors.
4. **Sequential forgetting**, as in Q2.
5. **Causal silencing.** Silence the TI or TD units of a pair (vs matched random) in the free network; measure performance on both
   tasks of the pair and on unrelated tasks.

- **Q3-F1** — Composition: the vector arithmetic and the zero-shot rule-input success, by condition. Show the cosine between the
  Go→Dly Go and Anti→Dly Anti vectors, and the composite-rule accuracy.
  - *Meaning:* are shared (TI) codes what makes tasks composable?
- **Q3-F2** — Learning speed for new tasks (full and rule-only learning), by condition.
- **Q3-F3** — Interference and forgetting, by condition.
  - *Meaning:* is TD for separation?
- **Q3-F4** — Silencing TI vs TD vs random in the free network, as a pair × task heat map.
  - *Meaning:* TI units are a shared causal resource, TD units are task-private.
- **Q3-F5** — The trade-off summary. Rank matrix of the conditions over all tests, in the style of
  `paper_figures/figure_s_rnn.ipynb` panel i.
  - *Meaning:* a stability-plasticity trade-off at the single-unit level, and where the free / data-like mixture sits.

### Q4 — Mechanism and universality: what circuit makes a unit TI or TD, and is it universal?

- **Hyperparameter sweep** (Yang Fig 3, trimmed to what is affordable):
  - activation: Softplus / ReLU / Tanh / ReTanh;
  - architecture: leaky RNN / GRU;
  - initialization: diagonal / orthogonal;
  - L1 rate: 2 levels;
  - network size: 128 / 256 / 512;
  - private-noise level.
- **Wiring:** extend `ti_td_network_model/dissect.py` to the battery.
- **Low-rank structure:** SVD of W_rec, and each unit's loading on the shared choice/response mode.
- **Perturbation:** remove the TI same-preference loop (zero those W_rec entries) and see whether TI units stop transferring.

- **Q4-F1** — Does the Q1 map (pair ordering of % TI) survive every hyperparameter setting? Rank correlation of the map across
  settings; the activation function is expected to matter, as in Yang.
  - *Meaning:* the transfer grammar is a property of trained networks, not of one model choice.
- **Q4-F2** — The wiring motif per class, across all pairs:
  - own-cue vs other-cue input sign;
  - rule/context input;
  - recurrent same/opp-preference input;
  - output alignment.
  - *Meaning:* TI = the shared recurrent attractor; TD = input-driven, gated units.
- **Q4-F3** — Low-rank view: TI units load on the shared response mode; TD units load on task-specific input modes.
- **Q4-F4** — Causal mechanism. Cutting the TI loop abolishes transfer while preserving within-task tuning (and vice versa for the TD
  opposite-sign input).
- **Q4-F5** — Noise correlations by class across pairs. The paper's Fig 6 ordering as a consequence of the motif, with the weights
  shown next to the correlations.

---

## 6. Order of work and deliverables

1. **Phase 0** (build, validate, time) → report to Akhil.
2. **Q1** → report.
3. **Q4**, using Q1's networks plus the sweep → report.
4. **Q2** → report.
5. **Q3** → report.

**Per question**
- A notebook `multitask_ti_td/notebooks/Q<n>_<topic>.ipynb`.
- SVGs in `multitask_ti_td/figures/Q<n>/`.
- A section in `REPORT.md`: one paragraph per figure — question, how, result, meaning for the paper, caveats.
- A short "keep / maybe / drop" recommendation at the end.

**Statistics:** 10 networks per condition. Paired Wilcoxon over networks. Report effect sizes; with 10 networks nearly everything is
significant, so magnitudes are the comparison.

**Novelty claims to protect**

| claim | status in the literature (scan 2026-10-17) |
|---|---|
| sign-sensitive single-unit cross-task generalization mapped over many task pairs | not found |
| unit-level format constraints as a causal tool | not found; Masse 2018 and Márton 2022 impose modules, not unit formats |
| the effector deciding transfer vs reversal | not found; Yang 2019 and Tafazoli 2025 report shared motor subspaces only |
| one principle placing PPC / M2 / FEF / human MFC | — |

Already known, so cite rather than claim:
- Abstract codes aid transfer: Johnston & Fusi 2023; Ito 2022; Riveland & Pouget 2024; Driscoll 2024.
- Mixed selectivity gives high shattering dimensionality: Rigotti 2013; Bernardi 2020.
- Rich vs lazy learning: Flesch 2022.
- Activation-function effects: Yang 2019.

The full scan is in `ti_td_network_model/RNN_SUPP_PLAN.md` §2.
