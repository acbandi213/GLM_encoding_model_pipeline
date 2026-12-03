# Paper 1 modeling — prompt sequence

**How to run this. Read `RNN_modeling/prompts/PAPER1_CONTEXT.md` first; every prompt references it.**

---

## Why five prompts and not one

This project's characteristic failure is a long autonomous run that produces a confident number nobody can audit. Five phases failed that way, twice through leakage that made a validation "pass" with no signal present.

The decomposition below exists so that **each prompt ends at a decision you make, not a decision Claude Code makes.** Each is a fresh session with the shared context file, so no prompt inherits a long, drifting conversation.

**Order is not arbitrary — it is cheapest-and-most-falsifying first.** Prompt A can kill the headline claim in days without training anything. Everything after it assumes A said GO.

---

## The sequence

| | prompt | needs training? | cost | gate |
|---|---|---|---|---|
| **A** | **Geometry battery on real data** | no | days | **Does CI carry CCGP in the mice, FDE-matched and excluding sensory neurons?** |
| **B** | RNN baseline + the uni → CG → ICG arc | yes | 1–2 wk | Does the model reproduce the arc? Is the CI:CD ratio stable across seeds? |
| **C** | Lesion battery + CCGP attribution | yes | 1–2 wk | **The headline causal result.** |
| **D** | Unit mechanism + readout manipulation | yes | 1–2 wk | Is CD reducible to input wiring? Does one shared readout create CI units? |
| **E** | ICG identity-clamp | yes | 1 wk | Is CD reorganization causally necessary for rule inference? |

**Written so far: A.** B–E are outlined below and should be written *after* their predecessor's gate, so each is informed by what actually happened rather than what I guessed would.

---

## A — Geometry battery on real data ✅ written

`RNN_modeling/prompts/PROMPT_A_geometry_realdata.md`

CCGP, parallelism, shattering dimensionality on the 39 sessions; attributed to CI / CD / intermediate; n-matched **and** FDE-matched; repeated excluding sensory-encoding neurons.

**Runs first because it can say no.** If CI units don't carry CCGP in the mice — or if the effect is explained by CI units simply being better-fit — the model has nothing to explain, and that is worth discovering in days rather than months. It is also a Paper 1 figure either way.

---

## B — RNN baseline and the experimental arc *(write after A)*

**Purpose:** get the model to run the mouse's experiment, and lock the measurement before using it.

Scope:

- Train on unisensory (uncued modality context); GLM readout; confirm CI/CD emerge unimposed.
- **Measure the CI:CD ratio's across-seed SD over 8–10 seeds before treating the 1.05-vs-1.92 gap as a miss.** With ~93 responsive units per run this statistic is noisy, and this project has been burned by exactly that.
- Build the CG and ICG regimes in the task if they don't exist. **Check first — `RNN_modeling/rnn/task*.py` may not support congruent or conflicting trials, in which case this is the real work of prompt B, not the GLM readout.**
- Reproduce the tracked-unit turnover of Figs. 5f and 6d (responsive-in-both / uni-only / CG-only; and the priming/conflict equivalent).
- Report the two known mismatches: the CI:CD ratio and the over-polarization (model 72% at extremes vs real 40%).

**Gate:** the arc must reproduce qualitatively before any lesion result is interpretable. If turnover fractions are wildly off, stop.

---

## C — Lesion battery and CCGP attribution *(write after B)*

**The headline.** L1 lesion CI → CCGP collapses. L2 lesion CD → SD drops, CCGP spared, CG benefit abolished. L3 matched-random control. L4 |CPI| decile dose-response. L5 intermediate units. L6 graded silencing matched to the opto. L7 lesion → retrain.

**The validation worth chasing:** the bilateral opto impaired all contexts with no difference between them (−16.3% visual, −23.3% audio, −19.4% congruent; P = 0.233). If lesioning CI reproduces that context-independent pattern and lesioning CD produces a context-specific one, the model's CI population behaves like what the laser was hitting.

Two requirements: fix the lesion convention up front (clamp to zero vs baseline vs noise) and report the main result under at least two; and **run every lesion on both all-CD and non-sensory-CD.**

---

## D — What sets the balance *(write after B; can run parallel to C)*

**Revised after Wang et al. 2026 (Neuron). Their loss-based geometry manipulation is the right tool and should be adopted directly.**

### D1 — Control the geometry from the loss *(the core experiment)*

Wang et al. add a term `|τ − cos_sim(CD_task1, CD_task2)|` to the training loss: τ = 0 forces orthogonal representations, τ = 1 forces aligned ones. Transplanted to our task, the two CDs are **the choice coding dimension in the visual context and in the audio context**.

- **τ → 1** forces the choice code to be shared across contexts ⇒ drives the population toward **CI**
- **τ → 0** forces it context-specific ⇒ drives toward **CD**

Sweep τ and measure, at each value: the CI:CD ratio, CCGP, SD, and — the payoff — **behavioural performance, cross-context transfer, and learning speed.**

**This answers "what sets the balance" causally rather than by hoping a task statistic shifts it.** It also tests Fig. 1d's two limiting schemes as a manipulation instead of a cartoon: pure-abstract and pure-context-specific become τ = 1 and τ = 0, and we can measure what each costs.

**The question that makes it a result:** does the *unconstrained* network land near the alignment the real data shows (measured in prompt A), and is that value where behaviour is best? If yes, the observed balance is a solution, not a compromise.

### D2 — Subgroup-specific loss *(their Fig. 8C–D, and the better version for us)*

Wang et al. get their strongest result by applying the alignment loss to *some* units and not others — preserving one mechanism while promoting the other — and this beat both global regimes. Our version: apply the alignment loss to a controllable fraction of units, leaving the rest free.

**This lets us sweep the CI:CD ratio directly rather than waiting for it to emerge** — which matters, because the model's ratio is off by ~2× (1.05 vs 1.92) and five phases of trying to move a ratio indirectly have failed. Then: is the mixture better than either extreme? That is the sufficiency argument for the architecture, made causally.

**Methodological advantage worth stating in the paper:** their unit subgroups are defined *by their weights on the coding dimensions themselves*, which is close to circular. Ours are defined by an **independent GLM encoding model**. Say so.

### D3 — Unit mechanism *(cheap, run alongside)*

- **M1 input wiring:** per-unit modality input ratio vs CPI. Low r ⇒ context-dependence is emergent, not inherited. (Prior hint: 31/45 functional-CD units were structurally CI.)
- **M3 readout weight** vs CPI.
- **M5 training trajectory:** when does CI/CD identity crystallize — predictable at init, or learned?
- **Readout manipulation:** one shared choice readout vs two context-gated readouts. Prediction: CI fraction collapses with split readouts. Complements D1 — D1 constrains the *geometry*, this constrains the *reader*.

### D4 — Robustness

Match Wang et al.'s Fig. S9: show the geometry result survives varying L1/L2, dropout, and network size. Given this project's history of results that didn't survive parameter changes, treat this as required rather than optional.

---

## E — ICG identity clamp *(write after B and C)*

Clamp CD units' context preference across the rule switch and ask whether the network can still infer the ICG rule. Fills the limitation the Discussion already names. Either answer is publishable.

Also: run the pipeline on a network whose ground-truth identity is **unchanged** to establish what r the measurement returns when nothing reorganizes — the absolute complement to the real-data split-half ceiling (κ 0.54–0.59 within vs 0.08 cross).

---

## Running notes

- **One prompt per fresh Claude Code session.** Paste the prompt; it will read `RNN_modeling/prompts/PAPER1_CONTEXT.md` itself.
- **Every prompt has internal stop-and-report gates.** Honour them — they exist because long unsupervised runs are how this project has gone wrong.
- **Coupling is Paper 2.** If a prompt drifts toward coupling, stop it.
- **Ask before any run over ~30 min or any multi-seed sweep** (in every prompt already).
- After each prompt, update `RNN_modeling/context/memory/` — including negative results.
</content>
