# NHP FEF v2 — context generalization in macaque frontal eye fields

Successor to `../` (the original `NHP_FEF` project). Fresh scaffold; the
validated core is ported, the scientific readout is rebuilt.

> **Move me.** This was created inside `NHP_FEF/` only because that is the
> folder connected to the session. It is meant to be a *sibling*:
> `mv "NHP_FEF/FEF_v2" "FEF_v2"` from inside `GLM_encoding_model/`.
>
> **After the move the v1 project is at `../NHP_FEF/`, not `../`.** Docs written
> before the move say `../` when they mean v1 — read those as `../NHP_FEF/`.
> Affected: the port sources in `PLAN.md` WP0, and the v1 references in
> `prompts/KICKOFF.md` and `docs/03_PORT_AUDIT.md`.

---

## The question

Mouse PPC partially generalizes a decision across sensory contexts, and that
partial generalization is carried by a mixture of **context-invariant (CI)** and
**context-dependent (CD)** neurons, with CI neurons forming a tightly coupled
population backbone (Bandi et al.).

Does macaque FEF do the same, with **movement direction** as the variable that
must generalize and **task** (memory-guided saccade vs step-ramp pursuit) as the
context?

## What changed from v1

v1 scored context-invariance from whole-model per-task fit quality:

    CPI = (FDE_saccade - FDE_pursuit) / (FDE_saccade + FDE_pursuit)

That construct asks *"in which task is this neuron better predicted?"* — which in
FEF is dominated by firing rate and by the fact that a saccade burst is
intrinsically easier to predict than a smooth pursuit ramp. It produced a
+0.21 to +0.45 signed-CPI offset, a persistent 1.49x sac-over-pur fit
asymmetry, and a firing-rate confound that dissolved the Figure-4 coupling
slope under every control.

v2 keeps that CPI as a legacy axis and adds a **scale-free** readout that asks
the mouse's actual question: *does this neuron encode direction the same way in
both tasks?* See [`docs/04_READOUTS.md`](docs/04_READOUTS.md).

## Docs

**Start here: [`PLAN.md`](PLAN.md)** — 14 ordered work packages with acceptance
criteria, compute estimates and decision gates. A fresh Claude Code session
starts from [`prompts/KICKOFF.md`](prompts/KICKOFF.md) and must read
[`prompts/STANDING_RULES.md`](prompts/STANDING_RULES.md) first.

| file | contents |
|---|---|
| [`PLAN.md`](PLAN.md) | **the execution plan — work packages in order** |
| [`prompts/STANDING_RULES.md`](prompts/STANDING_RULES.md) | invariants every session must respect |
| [`prompts/KICKOFF.md`](prompts/KICKOFF.md) | how to start a session on any work package |
| [`docs/01_TASKS_AND_VARIABLES.md`](docs/01_TASKS_AND_VARIABLES.md) | the two (three) tasks, and every variable that can drive FEF activity |
| [`docs/02_DATA_LAYOUT.md`](docs/02_DATA_LAYOUT.md) | session inventory, `.mat` schema, the re-export blocker |
| [`docs/03_PORT_AUDIT.md`](docs/03_PORT_AUDIT.md) | what to keep from v1, what to change, what to discard |
| [`docs/04_READOUTS.md`](docs/04_READOUTS.md) | **FDE-CPI + direction-tuning generalization, defined** |
| [`docs/05_PREDICTORS.md`](docs/05_PREDICTORS.md) | the v2 design matrix |
| [`docs/06_COUPLING.md`](docs/06_COUPLING.md) | coupling model + the Figure-4 tests |
| [`docs/07_ROADMAP.md`](docs/07_ROADMAP.md) | ordered plan with decision gates |

## Status

**WP0–WP3c complete, WP4 core complete** — see
`prompts/HANDOFF_2026-08-11.md` (start there). The model-free arc has answered
the generalization question: FEF partially generalizes direction across
saccade/pursuit via a CI/CD mixture whose remapped half *anti*-generalizes;
the shared code is movement-execution-locked. 148 tests pass. Next action:
**WP4e** (design-QC sweep + `results/WP4_design.md`), then WP5→WP6 fits and
the coupling arm.

Scope decisions on record: the monkeys are **not pooled** — Monkey S is the
primary arm (32 probes), Monkey Y a separate replication arm on a different
protocol (PLAN amendment A1 reversed the earlier pooling decision, restoring a
genuine held-out set; STANDING_RULES S1's guards are kept regardless); it is
**48 probes, not 52** (A2); fits run **locally on a Mac**, so the no-GLM
analyses are sequenced first; the mouse-side re-analysis of PPC's Figure-4d
slope under rate control is **out of scope** for this repo and remains a manual
note.
