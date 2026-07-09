# PPC recurrence model — results summary (for interpretation & next-steps planning)

> Hand-off note for a fresh reasoning pass. This captures the full state of the
> `RNN_modeling/` subproject: the scientific goal, exactly what was built, all the
> numbers, the non-obvious findings that determine whether the readout is *valid*,
> the open caveats, and candidate next steps. Everything below is validated in
> executed notebooks (01–04) unless flagged otherwise.

---

## 1. Scientific goal

Adapting **Kong et al. (2026, *Neuron*)** — "Recurrent connectivity shapes spatial coding in
hippocampal CA3 subregions" — to a **cross-modal PPC decision task**. Train a recurrent RNN on the
task, read its hidden units through the lab's **existing GLM encoding pipeline** (the *same* analysis
run on the recorded neurons), and use **recurrence as the control variable**. Core predictions to test:

1. **Effective recurrence sets the CI/CD balance** (more recurrence → more context-dependent units, fewer context-invariant).
2. A **backbone (CI) + periphery (CD) coupling motif** emerges from training, including reference-dependence (CI = high *global* coupling; CD = high *within-module* coupling).
3. An **in-silico recurrence knockdown** shifts the population toward CI/stable (a prediction for a future PPC perturbation).

**The real task** (provided by the experimentalist): head-fixed mice, VR T-maze, run down a corridor and
turn L/R at a T. Two contexts: **visual** (grating orientation instructs: 0°=L, 90°=R) and **audio**
(ripple location instructs: −90°=L, +90°=R). The active context **switches after 50 *correct* trials,
uncued** — the mouse must infer the current rule from reward-feedback history. Accuracy is
**near-threshold and matched**: visual 76.1%, audio 74.5% (n=15, n.s.). Matched performance is load-bearing
for the paper's logic (neural differences can't be attributed to one context being easier).

---

## 2. What was built

Two task regimes, both validated through the GLM readout (M2). Core logic in `.py` classes; notebooks
are thin validation drivers. **The GLM pipeline is imported, never forked.**

### Model (shared)
Continuous-time rate RNN (PyTorch), 128 ReLU units:
`h_{t+1} = (1−α)h_t + α·f(W_rec h_t + W_in x_t + b + ξ_t)`, α=0.1, ξ ~ N(0, 0.1²).
Readout `W_out·h → 2 choice logits`. **Recurrence knob = L1 penalty on `W_rec`** (Kong's method;
currently set to 0 = dense). **Feedforward negative control = `W_rec ≡ 0` (frozen)**, everything else identical.

### Regime i — explicit cue (`rnn/task.py`, `rnn/train.py`, notebooks 01–02)
The context is handed to the network via a cue input channel. Open-loop, teacher-forced. This was the
plan's staged starting point. Complete but **superseded** by regime ii for fidelity.

### Regime ii — latent, reward-inferred (`rnn/task_latent.py`, `rnn/train_latent.py`, notebooks 03–04) — **the faithful version**
- **No context cue.** Inputs: `[visual_evidence, audio_evidence, prev_choice, prev_reward, cue(curriculum-only→0), go_pulse, place_field×8]`.
- **Closed-loop:** the network's own (sampled) choice sets `prev_reward = (choice==correct)` fed back next trial. Trained with **truncated BPTT** (detach every 12 trials) + a **cue-annealing curriculum** (explicit cue faded to 0 over the first ~45% of training, so the net transfers from cue-reading to reward-history inference) + a coherence curriculum (easy→threshold).
- **Irrelevant modality = a random-side distractor** (uninformative but present), so context is *not* inferable within a single trial → recurrent inference is required. The distractor is stored as the irrelevant modality's `Audio_Stim`/`Visual_Stim` so the GLM regresses it out.
- **Near-threshold, matched:** coherence calibrated (`coh_scale=0.35`) to ~75% both contexts.
- **Blocks:** train with short blocks (12–22 trials, frequent switches to learn the policy), eval/export with long blocks (60–75 ≈ the real 50-correct criterion; open-loop approximation).
- **Navigation:** a bank of 8 Gaussian **place-field position inputs** + an **auxiliary position-decoding loss** so units carry position-locked temporal structure (see §4/§5 for why this matters).

### Readout (`readout/export.py`, `export_latent.py`, `glm_readout.py`)
Roll the trained net over a balanced/closed-loop battery → inject hidden activity into a `glm_data_dict`
(exact repo schema; movement/events reuse the synthetic 200-frame kinematics, turn at frame 125) →
run the **existing** pipeline: `generate_predictors → stack → save/open (applies Y×10 + Gaussian σ=5, identical to real data)
→ add population-PC coupling predictors → Poisson group-lasso GLM, 3-fold CV (exp link)`.
Then per unit: **FDE per context → CPI = (FDE_vis − FDE_aud)/(FDE_vis + FDE_aud) → CI (|CPI|<0.1) / CD (|CPI|≥0.8)**,
both gated by FDE>0.1; **coupling gain = ΔFDE** between the coupling model and a no-coupling model
(nested comparison; matches the pipeline's own `GLM_uni` vs `GLM_uni_coupling` two-model structure).

---

## 3. Results

### Regime ii (latent) — behaviour [M1], notebook 03 — **all criteria pass**

| metric | recurrent | feedforward (W_rec=0) | real mice |
|---|---|---|---|
| overall accuracy | **0.749** (vis 0.755 / aud 0.742) | 0.687 | 0.761 / 0.745 |
| switch cost (mid − post-switch acc) | **+0.108** | −0.005 (flat) | — |
| context decode from hidden state | **0.86**, early 0.733 → late 0.894 | 0.508 (chance) | — |

The recurrent net learns the reward-inference policy (accuracy climbs *as the cue fades to 0*), shows a
genuine post-switch inference lag, and holds a **decodable context belief that sharpens across a block**.
The feedforward twin **cannot infer context** (belief at chance, flat switch cost) — recurrence is *load-bearing*,
so it is a clean negative control.

### Regime ii (latent) — GLM readout [M2], notebook 04 — **all criteria pass**

| metric | recurrent | feedforward |
|---|---|---|
| responsive units (FDE>0.1) | 45 | 64 |
| CI units (context-invariant) | 16 | 36 |
| **CD units (context-dependent)** | **8** | **0** |
| median coupling gain (ΔFDE) | **0.176** | 0.078 |

**Headline:** the feedforward control yields **zero CD units** (pure position cells, all context-invariant)
and <half the coupling. Only the recurrent net — which holds a context belief — produces context-dependent
coding and coupling. This is the clean recurrence-dependent contrast the whole exercise targeted.

### Regime i (explicit cue) — for reference, notebooks 01–02
- **M1:** recurrent acc 0.932 (switch cost +0.181); feedforward 0.829 (~0). (Ceiling accuracy, not matched to mice.)
- **M2:** recurrent coupling 0.40 > feedforward 0.26, **but CD counts were not a clean contrast** (recurrent 17 CD vs feedforward 17 CD — equal). This "common-input floor" is exactly why regime ii is the scientifically cleaner result.

---

## 4. Non-obvious findings that determine whether the readout is *valid*

These took substantial iteration to discover and are the crux of trusting any future sweep.

1. **The GLM coupling term only isolates recurrence if recurrent NOISE (ξ_t) is ON during export.** With
   noise off, activity is a deterministic function of inputs and the feedforward control shows just as
   much coupling. Coupling = shared trial-to-trial fluctuations that only propagate through `W_rec`.
2. **Any unmodelled input leaks into the coupling term.** The distractor had to be encoded as a stimulus
   so the GLM regresses it out; otherwise it inflated coupling equally in both nets.
3. **Latent units natively encode information as per-trial DC offsets** (measured: **~96% of each unit's
   variance is a per-trial baseline**, modulated by context/choice/belief; only ~4% is within-trial
   temporal structure). The GLM has one intercept per neuron and otherwise only *localized temporal*
   bases (place fields, stimulus-time-locked bumps) — it **structurally cannot express a per-trial DC
   level**. So with a bare position ramp only ~2–4/128 units passed the responsive filter. The
   information was there, in a form the GLM couldn't read.
4. **Fix = give units real within-trial temporal structure** via **place-field navigation** (the GLM's
   *own* position features) — not a new belief regressor. A bare position *input* does not work because
   position is task-irrelevant, so training suppresses it (an unencoded input ≠ a place cell). An
   auxiliary position-decoding loss pushes encoding further.
5. **Readability ↔ CD-signal tradeoff** (position tuning is context-*invariant*, so it inflates CI and
   dilutes CD). Swept data:

   | navigation strength | responsive | CD | coupling |
   |---|---|---|---|
   | gain 1.5, no aux | 33 | 10 | 0.263 |
   | **gain 2, aux 1 (shipped default)** | 45 | 8 | 0.176 |
   | gain 3, aux 2 | 48 | 3 | 0.131 |

   The feedforward control stays at **0 CD** throughout, so the recurrent>feedforward direction always
   holds; only the effect size moves. `place_field_gain` / `lambda_position` are exposed knobs.

---

## 5. Open caveats / things a reviewer would push on

- **CD count is modest (8) and the readout is a *single* recurrence level.** The whole CI/CD-vs-recurrence
  prediction needs the sweep (M3) — one point can't test a monotone relationship.
- **Position vs context coding are in tension in this abstract model.** Real PPC units have BOTH strong
  position tuning AND context modulation (that's the remapping story). Mine trade off. The principled fix
  is **context-gated place fields** (units that are place cells in one context only), which needs a richer
  training pressure than a uniform aux loss.
- **The 50-correct switch is approximated by fixed long blocks** (open-loop) at eval/export; a true
  performance-gated closed-loop switch is not yet implemented.
- **Statistics are single-seed.** Multiple seeds + shuffle/permutation tests (mirroring the paper's figures)
  are needed before quantitative claims.
- **Navigation is abstract** (place-field inputs), not a real corridor/velocity model. The GLM's
  choice-spatial (60 features) and velocity predictors are only partially exercised.
- **No quantitative anchor yet** to the real PPC CI/CD fractions and coupling numbers.

---

## 6. Where things live (repo: `RNN_modeling/` inside the `GLM_encoding_model` repo)

```
rnn/task.py, train.py               regime i (explicit cue)
rnn/task_latent.py, train_latent.py regime ii (latent, closed-loop) + curriculum + aux-position loss
rnn/model.py                        RecurrentNetwork (+ optional aux position head)
readout/export.py, export_latent.py rollout → glm_data_dict
readout/glm_readout.py              wraps the existing GLM pipeline + CPI + coupling
notebooks/01–02                     regime i: behaviour, readout
notebooks/03–04                     regime ii: behaviour, readout   ← the faithful result
configs/latent_network.py           frozen regime-ii config (the one that produced §3 numbers)
results/checkpoints, results/RNN    trained nets + saved GLM outputs
report/                             one-page HTML report + figure PNGs
README.md                           full detail + every design decision
```
The GLM `BASE_DATA_PATH` is monkeypatched to `results/` with fake `mouse_ID='RNN'`; nothing needs a GPU or
the external data drive.

---

## 7. Candidate next steps (not yet done — for you to prioritize/critique)

- **M3 — recurrence sweep (the main event).** Sweep L1 on `W_rec` from dense→sparse (~8–12 log-spaced
  levels) × 5–10 seeds; retrain to plateau at each. Measure CI/CD fractions, coupling gain vs |CPI|,
  and dimensionality (participation ratio / k90) as a function of recurrence. Tests prediction #1 and #2.
  *This is the natural next build — both single-network readouts are validated to sweep.*
- **Reference-dependence test:** global coupling (CI>CD?) vs within-module coupling (CD>CI?) —
  `add_subpop_coupling_predictors` already exists and is wired into `GLMReadout` (CI-net vs CD-net gain).
- **Context-gated place fields** — to get readability AND a strong CD signal simultaneously (resolves the §4/§5 tradeoff).
- **M4 — in-silico recurrence knockdown** (prune/penalize `W_rec` on a dense net, re-run readout → expect shift toward CI).
- **M5 — multisensory / conflict** trials (congruent + conflict); test CD identity reorganization across a conflict switch.
- **Rigor:** multiple seeds + permutation tests; quantitative anchor to the real PPC CI/CD fractions & coupling.
- **True 50-correct closed-loop switch** at eval (currently fixed long blocks).

### Specific questions worth a fresh opinion
1. Is the abstract place-field navigation acceptable, or should navigation be a proper corridor/velocity
   model before the sweep (it changes which units read as CI vs CD)?
2. For the sweep, is the L1-on-`W_rec` knob the right primary axis, or should we also/instead vary an
   Erdős–Rényi connectivity mask `p` or spectral gain `g`?
3. Does the modest CD count (8) mean we're at the *sparse/stable* end of the recurrence axis already
   (dense but L1=0)? Would a higher-gain / denser-effective network give more CD before we even sweep?
4. Is the nested-model coupling gain (vs the canonical per-group `network_pc` lesion) trustworthy enough
   for the sweep, or should we validate a few points against the full lesion?
