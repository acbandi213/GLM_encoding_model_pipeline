# Claude Code session kickoff

Paste this (edited for the work package) as the first message of a fresh session.

---

## Template

> You are working on **NHP FEF v2** — adapting a mouse-PPC context-invariance GLM
> framework to macaque FEF Neuropixels data. Project root: `FEF_v2/`.
>
> Read these first, in order, before doing anything:
> 1. `prompts/STANDING_RULES.md` — invariants. Non-negotiable.
> 2. `PLAN.md` — find the section for **WP<N>** and follow it.
> 3. The docs `PLAN.md` cites for that WP.
>
> Your task this session is **WP<N> only**. Do not start the next work package.
> Finish by writing `results/WP<N>_*.md` as a question -> method -> result
> document, and by reporting whether the WP's acceptance criteria passed.
>
> If a decision gate in `PLAN.md` fires, stop at the gate and report — do not
> pick a branch on your own.

---

## Orientation for any session

**The question.** Mouse PPC partially generalizes a decision across sensory
contexts, carried by a mixture of context-invariant (CI) and context-dependent
(CD) neurons, with CI neurons forming a tightly coupled population backbone. Does
macaque FEF do the same, with **movement direction** as the variable that must
generalize and **task** (memory-guided saccade vs step-ramp pursuit) as the
context?

**The two CI/CD axes.**
- Legacy: `CPI = (FDE_sac - FDE_pur)/(FDE_sac + FDE_pur)` from a pooled GLM.
  Measures *predictability*, which in FEF is dominated by firing rate and by
  burst-vs-ramp response shape.
- New: **DGI**, the correlation between the two tasks' mean-centred direction
  tuning curves, noise-corrected by within-task split-half reliability.
  Scale-free, so the rate and baseline confounds are removed by construction.
  Implemented and tested in `fef/readout/tuning.py`.

**Data.** 26 sessions / 52 probes / 87 GB at
`/Volumes/Akhil Data/Akhil/FEF_Data/data`. 16 Monkey S + 10 Monkey Y, **pooled**
(no hold-out — see STANDING_RULES S1). Results to `.../model_results_v2/`.

**Prior work.** `../NHP_FEF/` is the v1 project (`../` before the folder move): mature, heavily validated engineering
and a superseded scientific framing. Port from it (`docs/03_PORT_AUDIT.md`);
do not rewrite `matio.py` or `convert.py`.

**Compute.** Local Mac, CPU. ~56 min per probe-fit; a full 52-probe pass is
~49 h. Validate on the 4-probe subset before any long run (S7).

---

## The five things most likely to go wrong

1. **Trusting a v1 constant.** All 26 files are a new export (`044e…`, not
   `171af…`). Nothing inherited is valid until WP0 passes.
2. **Using `angle` as pursuit direction.** On backward-step trials the target
   *appears* at `angle + 180`. Cross-task comparisons need
   `movement_direction` / ramp direction.
3. **Mismatched balancing between two fits being differenced.** This produced a
   `dFDE_pur` of +0.0183 instead of +0.0029 in v1. Assert the kwargs.
4. **Reading a neuron-level p-value as the result.** The probe is the unit of
   analysis (S2).
5. **Reporting an effect without the rate controls.** Raw r, partial r | log
   rate, and within-rate-decile r — all three, every time (S4).

---

## Work package index

| WP | title | fits? | est. |
|---|---|---|---|
| 0 | Environment and data re-validation | no | 2 h |
| 1 | Epoch extraction and the trial table | no | 4 h |
| 2 | Model-free DGI, all 26 sessions | no | 2 h |
| 3 | Population cross-task direction decoding | no | 4 h |
| 4 | Design matrix rebuild (QC only) | no | 1 h |
| 5 | Predictor ablations + bin-size resolution | DEV8/DEV4 | 50 h |
| 6 | Production base fit, 52 probes | yes | 49 h |
| 7 | Direction lesion: CPI_dir + model-based DGI | yes | 37 h |
| 8 | Base + coupling fits | yes | 56 h |
| 9 | Figure 4d on the new axis | no | 4 h |
| 10 | CI/CD subpopulation coupling | yes | LOO: measure; class sweep **79 h** |
| 11 | Cross-hemisphere coupling | yes | 56 h |
| 12 | Laminar/cell class — **12a** after WP2, **12b** after WP8 | no | 4 h |
| 13 | Figures and results document | no | ongoing |

Core path WP0-WP9 sums to **~216 h ~ 22 nights ~ 4-5 weeks** of overnight runs.

**WP0 -> WP1 -> WP2 -> WP3 (+ WP12a) is week one and needs no GLM.** Between them they
answer whether FEF has a CI/CD mixture at all and whether its direction code
transfers across tasks — the two results that decide whether Phase III onward is
worth the compute.
