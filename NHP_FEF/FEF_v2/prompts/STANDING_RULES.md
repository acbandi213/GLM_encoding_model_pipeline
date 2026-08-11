# Standing rules

Read this at the start of **every** work-package session. These are invariants,
not preferences. Several encode failures that already happened once in v1.

---

## S1. Both monkeys are pooled — so these guards replace the hold-out

There is no held-out replication set: all 26 sessions (16 Monkey S + 10 Monkey Y)
enter every analysis. That maximises n and it means **the analysis can overfit
itself**. Four rules substitute for the hold-out:

1. **Pre-register thresholds.** Any threshold that partitions neurons (DGI CI/CD
   cuts, reliability floor, responsiveness gate) is written to
   `THRESHOLDS.json` with a stated derivation rule **before** the analysis that
   consumes it is run. Changing one afterwards requires a dated entry in that
   file saying what changed and why. Never tune a threshold and then report the
   result it produced without saying so.
2. **Leave-one-session-out jackknife on every headline claim.** Report the max
   p-value across the 26 leave-one-out refits, not just the pooled p. v1 did this
   for the subpopulation result (CI max p = 3.8e-05, CD max p = 0.048) and it is
   what makes the CD half honestly reportable as marginal.
3. **Monkey is a factor, always.** Every session-level statistic reports the
   pooled value, the per-monkey values, and a test of the monkey x effect
   interaction. Monkey Y has one target eccentricity and one ramp speed where S
   has two, larger fixation windows, and different target sizes — the animals are
   not exchangeable. If an effect is present in only one monkey, say so in the
   headline, not a footnote.
4. **State the family for any multiple comparison.** If a threshold sweep, a
   predictor sweep, or a per-class breakdown is run, report how many
   comparisons the reported p survived.

## S2. The probe is the unit of analysis, not the neuron

Neurons within a probe are not independent — they share a population, a session,
an animal and a recording. Every headline statistic is computed **per probe**
(52 probes) and summarised as mean +/- SEM across probes, with the neuron-level
number reported as secondary. v1's coupling slope moved from
`-0.126 (p = 0.0066)` at probe level to a neuron-level `-0.069` that looked far
more significant on 2186 neurons — the neuron-level p was measuring pseudo-
replication.

## S3. Hemispheres are fit and reported separately

lFEF and rFEF differ; v1's two statements of *how* they differ contradict each
other (`docs/01_TASKS_AND_VARIABLES.md` §5). Never pool them in a fit. Pool at
the reporting stage only, and always show the split.

## S4. Every effect involving firing rate gets three controls

Firing rate is the confound that dissolved v1's Figure-4d result. Any claim
relating a per-neuron quantity to another per-neuron quantity reports:

- the raw correlation,
- the **partial correlation controlling for log firing rate**,
- the **within-rate-decile** stratified correlation (mean +/- SEM across deciles).

If the three disagree, the effect is a rate effect. Say so.

## S5. Ablation and variant fits must match the production fit's balancing

`equalize_contexts=True`, `balance_key='trial_type'`, and the same seed and split
must be passed by any harness that compares two fits. **Assert it in code**, do
not rely on remembering. Two v1 failures came from this:

- with equalisation off, adding pursuit trials made the pooled fit
  pursuit-dominated and reported `dFDE_pur = +0.0183` instead of the true
  `+0.0029` — an artifact that looked exactly like the hoped-for result;
- `subpop_coupling_gain_loo` defaulted to `balance_key='choice'` while the base
  FDE being subtracted used `trial_type`, differencing two fits scored on
  different test sets.

Also: never run a comparison on a `--trial-step N` subset. Both arms hit the same
balancing cap and the effect vanishes.

## S6. Results go to the server, never to the repo

`RESULTS_DIR = /Volumes/Akhil Data/Akhil/FEF_Data/model_results_v2`. Nothing
heavier than a CSV summary or an SVG lands in the git tree. Long runs are
resumable (`--skip-existing`) and log to `logs/<model_id>/<session>.log`.

## S7. Subset-first, always

Before any run that exceeds ~4 hours, complete the same pipeline end-to-end on
the **4-probe development subset** (`0136a` and one Monkey Y session, both
hemispheres) and check it against the acceptance criteria. A 50-hour run started
on unvalidated code is the most expensive mistake available here.

## S8. Report what was dropped

If a work package caps coverage — top-N units, a probe excluded, a session that
failed to load, a threshold that removed neurons — log the count and the reason
in the results doc. Silent truncation reads as complete coverage.

## S9. Do not re-derive v1's findings

The arc is written down in `docs/`. Build on it. Specifically, do not re-litigate:
retinal slip / target velocity / signed acceleration (all tested, all null), the
drift regressor (0.886 collinear with task), or the go/delay asymmetry (real task
structure). If you think one is wrong, say why in the results doc first.

## S10. Nothing inherited from v1 is trusted until WP0 passes

All 26 files are a **new export** (`044e61186379fd29`); every v1 number was
computed on `171af6ac94149c62`. Unit counts, trial counts, event medians,
thresholds, expected FDEs — all provisional until WP0 reproduces them.

## S11. Write the results doc as you go

Akhil's stated preference: readable **question -> method -> result** documents
with figures, one per round, following the `Figure_4_analysis_plots.ipynb`
conventions. Each work package ends with its section written, not with a promise
to write it.

## S12. Report the same way at every checkpoint

The results doc (S11) is the artifact. **The chat report is separate and has a
fixed shape.** At every checkpoint — a completed work package, a fired gate, or
any decision point that returns to Akhil — close with exactly these three
sections, in this order:

1. **A five-point summary.** Plain language, one point per substantive finding,
   numbers included. Not a list of activities performed — a list of things now
   known that were not known before.
2. **Next steps.** What happens next and in what order, with the compute cost if
   it is non-trivial.
3. **What I need from you.** Every open decision, each with a recommendation and
   the reason for it. If nothing is blocking, say so explicitly rather than
   omitting the section.

Two rules for the summary. **Corrections are mandatory, not optional:** if
anything reported at a previous checkpoint turned out to be wrong, say so in the
summary itself, not in a footnote — WP0.5 corrected two WP0 claims and both
belonged in the headline. And **a null, a failed gate or a dropped scope item is
a summary point**, ranked by consequence like any other. The summary reports what
is true, not what went well.

### The framing, which matters as much as the content

Confirmed by Akhil 2026-08-04 after a long run of detail-only updates left him
asking what the work was even for. **Ground every update in the science before
reporting any number:**

1. **Lead with the question the work serves**, in plain language, not jargon.
   "Do some FEF neurons encode direction the same way whether the eye saccades or
   pursues?" — not "the DGI distribution across the both-tuned bin".
2. **Say why *this* step matters to *that* question.** A data-plumbing WP is not
   self-justifying; state what it protects the conclusion from.
3. **Show where we are in the whole arc** — a compact status table over the work
   packages, so progress is visible without reconstructing it from a transcript.
4. **Frame findings as "what we now know that we didn't"**, ranked by how much
   they change the plan. Not a list of activities performed.
5. **End on the decision** — the gate, the branch, the thing only Akhil can call.

Plain language throughout. Translate every project term the first time it appears
in an update. The test: someone who has not read the transcript should be able to
follow it.
