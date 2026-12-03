# Figure plan — the neuronal basis of partial generalization (mouse PPC + macaque FEF)

Written 2026-09-09, planning session, no code run. Companion to
`PAPER_FIGURES_KICKOFF.md`. Every number quoted here is measured and lives in
an executed notebook or results doc; nothing was re-derived. What was assessed
before writing: the kickoff and `STANDING_RULES.md`; `results/GLM_FIG2_mouse_port.md`,
`results/TI_TD_model_DGI.md`, `results/WP1–WP3c*.md`, `THRESHOLDS.json`,
`PLAN.md` WP8–WP13; the mouse alignment notebook generator
(`analysis/build_fig2h_alignment_notebook.py`); the manuscript folder
(`Main_figures_context_only.ai`, 12 pages, rendered and read page by page;
`Figure_legends_v1`, `Results_v1`, `figure_titles_and_summaries`,
`Supplemental figure plan`, `Abstract_v1`); the memory notes on the mouse
geometry battery, snCCGP gates 0–1 and the split-coupling test; and every
existing figure asset in `figures/` (FEF) and `figures/fig2h_alignment/`,
`figures/geometry/` (mouse). Feasibility of each proposed new analysis was
checked against the data actually on disk (§7 says how).

---

## 0. How to read this document

Each figure section has the same skeleton, in this order: **claim** (one
sentence) → **question** → **knowledge gap** → **planned analyses / panels**
(a table: what is plotted, species, where it comes from, status) → **what we
have done** → **what we need to do** → **statistic that carries the claim** →
**controls a reviewer will ask for** → **how the result supports the claim** →
**other relevant information and risks** → **structure** (layout).

§7 ranks every new analysis by how much it can change the story, with cost.
§8 lists the decisions only Akhil can make, each with a recommendation. §9 maps
the current Illustrator pages onto the plan (keep / move / replace / drop).
§10 sketches the code prompts to spawn, one per figure.

Vocabulary, used consistently:

| term | meaning |
|---|---|
| **variable** | the output-relevant quantity: choice (mouse), movement direction (FEF) |
| **context** | visual vs auditory rule (mouse); saccade vs pursuit task (FEF) |
| **aligned** neuron | encodes the variable with the same tuning in both contexts |
| **reversed** neuron | encodes it in both contexts with the sign flipped (preferred direction ~180° apart; preferred choice swapped) |
| **one-context** neuron | tuned in one context only (the "silent / captured in one context" case) |
| **alignment index** | noise-corrected correlation of the variable's tuning across contexts: the model-free DGI and the movement-epoch model DGI in FEF; the choice DGI in the mouse. +1 aligned, 0 unrelated, −1 reversed |
| **task-dependence, TDI** | (1 − alignment)/2, so 0 = identical, 0.5 = unrelated, 1 = reversed; the x-axis of every continuum panel |
| **CPI / TPI** | the whole-model fit-quality contrast (FDE_ctx1 − FDE_ctx2)/(sum) used in the earlier drafts; tracks which context is easier to fit, not tuning alignment |
| **TI / TD, CI / CD** | the class labels at the registered cuts on the alignment index (FEF: `THRESHOLDS.json → model_dgi_move`); in the mouse, aligned = DGI > 0.8, reversed = DGI < 0 |

---

## 1. The paper in one page

### 1.1 Thesis

Two experiments ask one question. In mouse PPC a left/right choice is reported
by the same turn under a visual or an auditory rule (context on the *input*
side). In macaque FEF a movement direction is reported by a saccade or by
smooth pursuit (context on *both* sides: sensory format and motor
implementation differ). In both, a readout of the variable learned in one
context reads the other above chance and well below the within-context ceiling.
The paper's claim about the basis of this partial generalization: it is a
**population sum over a continuum of single neurons** running from aligned to
reversed. Across-context decoding accuracy falls linearly along that continuum
at the same rate in both species (~0.45 accuracy per unit of task-dependence),
crossing chance near the middle, while within-context accuracy is flat. Where
the mass of a population sits on the continuum sets how far its code
generalizes (mouse median alignment +0.92, FEF +0.54). The two ends are not
two strengths of one thing: aligned neurons carry the abstract variable;
reversed neurons carry the context × variable interaction that keeps the two
contexts separable. Partial generalization is the compromise between
abstraction and separability, and the proportion of reversed neurons is the
dial.

### 1.2 The arc — six figures, one sentence each

1. **Fig 1.** A variable reported by one output under two contexts is carried by population codes that partially generalize, in mouse PPC and macaque FEF alike.
2. **Fig 2.** The neurons that encode the variable in both contexts form a continuum from aligned to reversed tuning; the reversal is real, and the whole-model context-preference index cannot see it.
3. **Fig 3.** Across-context transfer is a linear function of position on the continuum at the same rate in both species; reversed neurons anti-generalize; the population's transfer is the sum of its neurons, and the session's mass on the continuum is the dial.
4. **Fig 4.** The two ends encode different things: aligned neurons follow the output variable itself; reversed neurons follow the input mapping and carry the context × variable interaction that makes contexts separable.
5. **Fig 5.** Both ends appear at movement execution in FEF — the saccade plan is decodable 400 ms early but none of it transfers — whereas in the mouse, where the output is the same act, the aligned code is present [earlier / at the turn] (to be measured).
6. **Fig 6 (conditional).** Aligned neurons are the coupled backbone: their activity is better predicted by the rest of the population, and preferentially by other aligned neurons, at matched rate and fit quality (mouse; FEF if the coupling arm is run). **Conditional because coupling was assigned to the second paper in the July plan and the current "context only" Illustrator file contains no coupling figure** (§8, decision 1).

The recommended shape is therefore **five main figures (1–5) with coupling
held for the second paper**, plus one cheap check (does the mouse backbone
track alignment?) that decides whether a single bridging panel belongs in this
paper's Extended Data. Fig 6 is written out in full below so that the
alternative is costed.

### 1.3 Where the established results live

| result | numbers | where |
|---|---|---|
| Partial generalization, mouse | choice within 0.93 / across 0.73 (legend v1); the gate-0 repaired estimator gives within 0.79 / across 0.68; the current `.ai` shows 0.92 / 0.83 / 0.79 / 0.89 — **three inconsistent sets, see Fig 1** | `Figure_2_analysis_plots.ipynb`; `analysis/reports/results_2026-07-28_snccgp_gate0.html` |
| Partial generalization, FEF | hemifield S→S 0.93, S→P 0.56, P→S 0.70, P→P 0.76 (26 sessions, onset ±50 ms); steady-state S→P 0.70; 8-dir ~0.55 / 0.20 | `WP3_cross_task_decoding_plots.ipynb`, `results/WP3*.md` |
| FEF base GLM valid in the movement epoch | tuning recovery r 0.91 / 0.79; model DGI vs model-free ρ 0.72 (0.83 gated) | `results/GLM_FIG2_mouse_port.md` §1, `FEF_GLM_Figure_2.ipynb` |
| FEF continuum | TI 0.66 vs TD 0.36 (below chance, p 2e-6, 20 sessions), random 0.57; decile r 0.87; across slope −0.46 (model) / −0.52 (model-free); within slope −0.08 | `results/TI_TD_model_DGI.md` §2, §6–7, `FEF_TI_TD_model_DGI.ipynb` |
| Mouse on the same axis | across r −0.80, slope −0.45; outcome flat; 12% reversed; 18,734 usable responsive | `Figure_2h_tuning_alignment_axis.ipynb` (**correct trials only — must be redone**) |
| Mouse 2 × 2 | CI-aligned 0.80, CI-reversed 0.42 (below chance), CD-aligned 0.68 (= random 0.69), CD-reversed 0.50 | same; `TI_TD_model_DGI.md` §8 |
| Classifier comparison (FEF) | gap: model DGI 0.30, model-free 0.32, FDE-CPI 0.07; κ 0.62 / 0.00 | `TI_TD_model_DGI.md` §3 |
| FEF single-unit picture | PD shift CI 12° / CD 155°; DPI U-shaped (45% > +0.7, 19% < −0.7); 73% of task-relevant units tuned in one task only; depth ratio ⊥ DGI (ρ −0.11) | `results/WP1_epoch_extraction.md`, `WP2_dgi.md` |
| FEF timing | saccade plan decodable 0.77 at −400 ms, zero transfer before onset; cross-task peaks +50–100 ms; CI-only / CD-only axis alignment +0.6 / −0.6 at onset | `results/WP3c_findings.md`, `WP3c_time_resolved_generalization.ipynb` |
| FEF axis geometry | cos(CD_sac, CD_pur) +0.24; CI-only +0.67 vs CD-only −0.60 (13/13 probes) | `results/WP3b_coding_direction.md` |
| Tuning-implied decoder (FEF) | implied S→P 0.72 vs measured 0.56; per-probe ρ 0.39; P→S > S→P asymmetry only ~1/3 reproduced | `WP6_GLM_base_plots.ipynb`, `figures/wp6/fig_implied_decoder` |
| Mouse coupling backbone | gain vs \|CPI\| r −0.27; CI-from-CI 0.087 vs CD-source 0.013; CD-from-CD 0.063 vs 0.019; survives the context-split sham (gap 0.056 → 0.042 vs sham 0.047) | `Figure_4_analysis_plots.ipynb`, `Figure_4_extra_analysis_plots.ipynb` |
| Mouse correct→error transfer | CI 0.797 (p 2e-9, 32/34 sessions) vs CD 0.547 n.s. (CPI classes); `sn_transfer` validated per neuron | gate-0 / gate-1 reports; `analysis/sn_ccgp.py` |
| Mouse CCGP double dissociation | CI − CD: choice +0.133, outcome +0.066, stimulus −0.055 n.s., context −0.189; mean over four −0.011 n.s. (CPI classes) | `figures/geometry/geom_fig10_fourvar_grid`, `results_2026-07-27_geometry_battery.html` |

---

## 2. Decisions that apply to every figure

These are the conventions the figures share; several are corrections to what
the current draft does.

1. **Trials.** Mouse: correct *and* incorrect trials everywhere (Akhil,
   2026-09-09). Consequence: choice and stimulus are no longer identical
   within a context, so the alignment index becomes a genuine *choice*
   index, and the Fig 4 input-vs-output test becomes possible. FEF: correct
   trials only (the task has no informative error trials; say so in Methods).
2. **One decoder for both species.** StandardScaler + LinearSVC, class-weight
   balanced; stratified 5-fold within context; train on all trials of one
   context, test on all of the other for across. Threshold and sign fixed on
   the training side; accuracy is **never folded** (below chance is the
   reversal signal). Per-session label-permutation null; in the mouse the
   null preserves the stimulus association (gate-1 rule: never test against a
   nominal 0.5). The current mouse Fig 2g estimator (no CV, test-side
   threshold, folding) is retired.
3. **Per-context normalization.** Each unit z-scored within each context, so
   transfer is about the *pattern*, not the mean rate shift between contexts
   (the FEF burst-vs-ramp shift would otherwise dominate). The unnormalized
   variant goes in Extended Data.
4. **Unit of analysis = session.** Mouse n = 39; FEF n = 26 with the two
   probes of a session pooled into one population (verified identical trial
   tables; a trial truncated on either probe is dropped). Monkeys pooled in
   the panels, circles S / squares Y, and every headline statistic reported
   per monkey with a monkey × effect test (S1.3). Paired Wilcoxon across
   sessions; leave-one-session-out max p on headline claims (S1.2).
5. **Every class comparison is unit-count matched within session, with a
   random-subset control of the same size** (the "CD carries X" lesson from
   the geometry battery: a class claim must beat a random subset). FDE- and
   rate-matched draws in Extended Data.
6. **Windows.** Mouse: choice window = frames 0–105 of the concatenated epochs
   (stimulus onset → pre-turn), outcome window 105–150. FEF: movement onset
   ±50 ms is the headline (it is the epoch the alignment index is defined on);
   pursuit steady state 100–400 ms (transfer 0.70) in Extended Data.
7. **Cuts.** Continuum panels use deciles and need no cut. Class panels use
   the registered secondary cuts (20 sessions) with the primary cuts in
   Extended Data. Species proportions are compared under an **absolute**
   criterion (alignment < 0 = reversed), never under the proportion-matched
   cuts, which reproduce the mouse fractions by construction.
8. **No double dipping.** Wherever a class label enters a decoder, the
   alignment index is computed on trials disjoint from the decoding test
   trials (odd/even split, or the GLM training fold). This control does not
   exist yet in either species (§7, item 4) and a reviewer will ask for it
   first.
9. **Lead with neurons.** Every figure opens with example units or a raw
   preference scatter before any index (standing rule).
10. **Commit first.** Every notebook is uncommitted as of 2026-09-09; commit
    before any figure work so the registered thresholds are tamper-evident.

---

## Figure 1 — Partial generalization of an output-relevant variable across contexts, in mouse PPC and macaque FEF

**Claim.** A linear readout of the output-relevant variable trained in one
context reads the other context above chance and well below the within-context
ceiling, whether the context change is on the input side (mouse) or on both
sides of the task (monkey).

**Question.** When the same variable has to be reported under two contexts, is
its cortical representation shared, context-specific, or something in between —
and is the answer the same when the contexts differ only in their input
(mouse) versus in input and motor implementation (monkey)?

**Knowledge gap.** Partial cross-context generalization has been reported in
single areas, but never with a matched analysis across two species, two
areas, and two placements of the context change. Fig 1 establishes the shared
phenomenon and the shared pipeline that every later figure uses. Its "one new
thing" is the two-species, two-task-structure symmetry of the phenomenon.

**Planned analyses / panels.**

| panel | what is plotted | species | source | status |
|---|---|---|---|---|
| a | Task and recording, mouse: VR T-maze, visual (0°/90° grating) vs auditory (−90°/+90° ripple) contexts → same left/right turn; PPC two-photon, 7 mice / 39 sessions / 60,495 neurons | mouse | `.ai` p1 a,b (merge, shrink) | DONE |
| b | Task and recording, monkey: memory-guided saccade vs step-ramp pursuit, 8 directions, bilateral Neuropixels FEF, 2 monkeys / 26 sessions / 37,331 units | FEF | `.ai` p1 c,d (merge, shrink) | DONE |
| c | Logic of the test (train in context 1 → test in context 2) and three schemes: abstract code (full transfer), context-specific code (no transfer), **a mixture / continuum (partial transfer)** — the third scheme previews the thesis | both | `.ai` p1 g + legend v1 Fig 1d schematic, redrawn with the third scheme | NEW (illustration) |
| d | Mouse: example coding-direction projections (V→V, V→A, A→V, A→A) and per-session within/across choice decoding, 39 sessions | mouse | `.ai` p2 a,c; regenerate with the §2 decoder on all trials | DONE → REDO |
| e | FEF: example-session projections and per-session within/across hemifield decoding (S→S, S→P, P→S, P→P), 26 sessions, S circles / Y squares | FEF | `.ai` p2 e,g (`cd_projection_grid_LR_trials_*`, `cd_accuracy_summary_session`) | DONE (fix label; fix p-values) |
| f | Two species on one plot: per-session within-context accuracy (x) vs across-context accuracy (y), chance and identity lines; every session of both species sits in the gap | both | FEF `WP3_within_vs_cross` exists; mouse version is the same plot from panel d's output | NEW (trivial) |

Extended Data 1 (behavior and decoding variants): mouse accuracy per context
(76.1 / 74.5%, 15 mice) and the PPC inactivation panel; monkey S / Y accuracy
(`.ai` p1 e,f); outcome decoding (`.ai` p2 d); 90° vs 270° and 8-direction
decoding (`.ai` p2 f,h); the steady-state window (0.70); the P→S > S→P
asymmetry with the tuning-implied partial explanation; unnormalized variant;
per-mouse and per-monkey panels (`.ai` p10 e,f).

**What we have done.** All of panels a, b, d, e exist in the Illustrator draft;
the FEF decoding is on 26 sessions with the corrected sign convention (WP3b
review fixed a task-baseline offset that could manufacture below-chance
transfer); the FEF within-vs-across scatter exists at probe level.

**What we need to do.**
- Settle the mouse decoding numbers. The legend says 0.93 / 0.73, the gate-0
  repair of that estimator gives 0.79 / 0.68, and the current `.ai` panel c
  shows 0.92 / 0.83 / 0.79 / 0.89 — a third set whose provenance is not in any
  results doc. Regenerate panel d with the §2 decoder on all trials and use
  those numbers everywhere (Fig 3's continuum uses the same decoder, so the
  two figures agree by construction).
- Regenerate FEF panel e at session level with cross-vs-permutation-null tests
  instead of adjacent-bar p-values, and verify the example-probe label
  (notebook prints `0137a rFEF`, panel says "left FEF").
- Build panel f (both species on one within-vs-across plot).
- Move behavior to ED1 (decision 1 in §8 if Akhil prefers behavior in the main
  figure).

**Statistic that carries the claim.** Per session, paired within vs across
(Wilcoxon; n = 39 mouse, n = 26 FEF) and across vs the session's permutation
null (fraction of sessions above null; FEF: 23/32 Monkey S probes both
directions at 8-way). Reported per monkey. The "partial" claim is the
conjunction: above null *and* below within.

**Controls a reviewer will ask for.** (i) Cross-validation and a training-side
threshold (the retired estimator lacked both). (ii) Balancing: stimulus × choice
balancing is impossible in the mouse (outcome = (choice == stimulus) exactly;
15 trials per cell is met in 2/39 sessions), so state that choice is
class-balanced by weighting and that the choice-vs-stimulus dissociation is
done directly in Fig 4 with error trials. (iii) The FEF task mean shift:
per-context z-scoring removes it; the unnormalized transfer is still above null
(8-way 0.146 vs 0.125). (iv) Window sensitivity in FEF (onset vs steady
state). (v) Monkey Y separately: weak but not null under the hemifield design
(steady-state 0.66). (vi) Number of neurons per session and its relation to
accuracy.

**How the result supports the claim.** It fixes the phenomenon the rest of the
paper explains and shows it does not depend on which side of the task the
context lives on. Panel f is the visual thesis of the paper's first half:
two species, one gap.

**Other relevant information / risks.**
- Decoders differ in absolute accuracy between two-photon and spikes; the
  claim is the *gap*, not the absolute value. Do not compare absolute across
  species in text.
- The FEF asymmetry (P→S − S→P ≈ +0.12–0.14) is real and only partly explained
  by tuning composition (implied +0.019 vs measured +0.062); leading candidate
  is the saccade-only burst population loading the saccade axis. Keep it in ED
  with the honest partial explanation; it is not part of the thesis.
- Gate 0 found that the mouse Fig 2g stored output ran 40 sessions while the
  rest ran 39 (KO-6-00/2026-04-06 dropped); use 39 everywhere.

**Structure.** Double column, two rows. Row 1: a (mouse task + imaging, ~1/3
width), b (monkey tasks + recording, ~1/3), c (logic + three schemes, ~1/3).
Row 2: d (mouse projections 2 × 2 grid + bars), e (FEF projections 2 × 2 grid +
bars), f (within-vs-across scatter, both species, square). Pink/blue for the
two contexts as in the draft; species distinguished by marker, not color.

---

## Figure 2 — Single neurons form a continuum from aligned to reversed encoding of the variable

**Claim.** In both species, neurons that encode the variable in both contexts
range continuously from identical tuning to sign-reversed tuning; the reversal
is stable and strongly tuned within each context, and it is invisible to the
whole-model context-preference index.

**Question.** At the level of single neurons, what does "context-invariant"
versus "context-dependent" actually look like, and is it the same kind of
thing in both species?

**Knowledge gap.** Existing CI/CD taxonomies (including the earlier drafts of
this paper) classify neurons by how well a model predicts them in each context.
That index tracks firing rate and how easy each context is to fit (in FEF it
is unrelated to tuning alignment: identical CPI distributions for aligned,
intermediate and reversed neurons, κ = 0.00; in the mouse it is only weakly
related, ρ = 0.18, because the contexts are matched). The tuning-alignment
axis is the common currency and has not been used to describe either dataset
in a paper. The "one new thing": the reversed class exists as a graded tail in
both species and is *remapping*, not silence.

**Planned analyses / panels.**

| panel | what is plotted | species | source | status |
|---|---|---|---|---|
| a | FEF example units, three rows: same preference / similar gain; same preference / different gain; preference reversed ~180°. Polar tuning in saccade (pink) and pursuit (blue), data solid, GLM prediction dashed | FEF | `figures/glm_figure_2/qc_polar_examples_{A,B,C}.svg` (2 units per row for space) | DONE |
| b | FEF raw preference scatter: preferred direction on saccade trials (x) vs pursuit trials (y), 930 both-tuned units; mass on the diagonal *and* on the anti-diagonal | FEF | `figures/WP2/WP2_pd_scatter.svg`, `paper_style/pd_scatter.svg` | DONE |
| c | FEF alignment-index distribution: model-free DGI (n = 930, median 0.44) and movement-epoch model DGI (n = 1,785, median +0.54), reversed fraction (index < 0) marked; TI/TD cuts as ticks | FEF | `WP2_dgi_distribution`, `wp6/fig_mdgi_distribution_and_binding` | DONE → one paper-style panel |
| d | Mouse example units: aligned, gain-changed (same sign, different magnitude), reversed choice PSTHs per context (right solid, left dashed) | mouse | `fig2h_alignment/mouse_examples_*` has reversed and CD-aligned examples; aligned and gain-changed examples need picking | DONE → REDO (all trials) |
| e | Mouse raw preference scatter: signed choice selectivity in the visual context (x) vs the auditory context (y), one dot per usable neuron; diagonal mass and an anti-diagonal tail | mouse | new — scalar per-context selectivity from the same choice-conditioned means the index is built from | NEW (trivial) |
| f | Mouse choice-alignment distribution (n = 18,734 usable responsive; median +0.92; 12% reversed) with the aligned / reversed criteria marked | mouse | `fig2h_alignment/choice_alignment_index` | DONE → REDO (all trials) |
| g (small) | The whole-model index is blind to alignment: FEF CPI by tuning class (medians +0.29 / +0.29 / +0.23); mouse ρ(\|CPI\|, TDI) = 0.18 and 67% of the CPI-defined CD class is reliably choice-selective in both contexts | both | `glm_figure_2/qc_cpi_sanity`, `choice_alignment_index` panels 2–3 | DONE (recommend ED3, see below) |

Extended Data 2 (index validity): FEF GLM QC (`qc_tuning_recovery`,
`qc_fit_quality`, `qc_threshold`), model vs model-free DGI binding (ρ 0.72,
κ 0.62, 98% agreement on extreme units), uncorrected vs corrected DGI,
reliability floor sweep, rate battery (S4) for the alignment index. Extended
Data 3 (the old index): FEF CPI/TPI panels from `.ai` p3 (n = 4,731; TI 456 /
TD 1,801), classifier comparison (`ti_td_model_dgi/classifier_comparison`),
the mouse CPI panels from `.ai` p3 d–e, the mouse 2 × 2
(`mouse_2x2_decoding`) and the CPI-slope decomposition
(`mouse_cpi_slope_decomposed`).

**What we have done.** FEF: example units in all three rows with GLM
predictions (r 0.87–1.00), the PD scatter, both alignment distributions, the
class-agreement analysis, the CPI-blindness panel. Mouse: the alignment index,
its distribution, the CPI relation, reversed and CD-aligned examples — all on
correct trials only.

**What we need to do.**
- Recompute the mouse alignment index on all trials (choice-conditioned means
  including error trials; same split-half construction, 25 splits, floor 0.2)
  and check what survives: the 12% reversed tail, the median +0.92, and the
  usable count. This gates every later mouse panel.
- Build the mouse raw selectivity scatter (e) and pick aligned and
  gain-changed examples (d).
- Compute the reversed fraction under one absolute criterion (index < 0) in
  both species so the species comparison is honest (FEF is roughly a quarter
  of both-tuned units by the DPI histogram; the exact number is not in any doc).
- Decide whether the CPI-blindness panel is in the main figure (g) or in ED3
  (recommended: ED3 — this paper never published the CPI figure, so the
  alignment axis can simply be the definition, with the comparison as a
  supplement).
- Assemble c as one paper-style panel (currently two working figures).

**Statistic that carries the claim.** (i) The fraction of reversed neurons
under the absolute criterion, with its split-half reliability (every counted
unit clears the 0.2 reliability floor in both contexts, so "reversed" cannot be
noise). (ii) The PD-shift distribution by class in FEF (CI 12°, CD 155°,
median) and its mouse analog (fraction with swapped preferred choice). (iii)
Per session / per probe medians of the alignment index (S2), per monkey, per
mouse.

**Controls a reviewer will ask for.** (i) Reliability floor and the
noise-correction: show the uncorrected index too (the U-shape and both loci are
visible before any correction). (ii) Rate: partial correlation of the index
with log rate and within-rate-decile correlation (FEF: raw pooled r = +0.059,
partial −0.005; the residual is floor-adjacent under-correction, documented in
WP2 Result 4). (iii) Model vs model-free agreement in FEF (ED2). (iv) Is the FEF
reversal an artefact of the pursuit step direction? Fig 4a tests this
directly and converts the objection into a mechanism panel; note here that
Monkey S pools both step directions and still shows clean, tight reversed
tuning (example row C), which a pure target-location artefact could not
produce. (v) Drift: an index computed on early vs late trials within a
session (cheap; ED2).

**How the result supports the claim.** The thesis needs the continuum to exist
as a property of single neurons in both species, to be graded rather than
bimodal, and to be distinct from fit quality. Panels b and e show it raw;
c and f show it as a distribution; g (or ED3) shows why the earlier instrument
missed it.

**Other relevant information / risks.**
- The FEF class fractions at the registered cuts are proportion-matched to the
  mouse CPI fractions *by construction*; never quote them as a species
  comparison. Use the absolute criterion.
- FEF's one-context units are 73% of task-relevant units (2,547 of 3,477).
  The continuum is defined on the both-tuned 27%. Say so in the legend and give
  the one-context population its own place in Fig 3d and ED5 (exclusivity
  axis, power-matched counts); do not let "73%" read as "73% context-dependent".
- In the mouse, the index needs reliable choice selectivity in *both*
  contexts (18,734 of 25,114 responsive); the remainder are the mouse's
  one-context units.
- The mouse reversed fraction may move with all trials in either direction:
  error trials add choice-conditioned variance that is decorrelated from
  stimulus, which will *reduce* apparent reversal for stimulus-bound neurons
  and leave genuine choice-reversal intact. This is not a risk to the thesis;
  it is Fig 4c's measurement arriving early.

**Structure.** Double column, two rows, FEF left column group, mouse right
column group. Row 1: a (FEF examples, 3 rows × 2 units, polar), d (mouse
examples, 3 rows × 2 contexts). Row 2: b (FEF PD scatter, square), c (FEF
distributions, stacked), e (mouse selectivity scatter, square), f (mouse
distribution). g as a narrow strip under row 2 if kept in main.

---

## Figure 3 — Across-context transfer is a linear function of position on the continuum, and the population's transfer is the sum

**Claim.** Across-context decoding accuracy falls linearly with a neuron's
task-dependence at ~0.45 accuracy per unit in both species, crossing chance
near the middle, while within-context accuracy is flat; reversed neurons
transfer below chance; the population's transfer is quantitatively the sum of
its neurons, and a session's mean position on the continuum predicts its
transfer.

**Question.** Does a neuron's position on the continuum predict how much of the
variable it contributes to a readout that must generalize — and is the
population's partial generalization nothing more than the sum of those
contributions?

**Knowledge gap.** The mouse draft showed CI > CD transfer on the CPI classes
(and gate 0 found that comparison unmatched in window and n; matched, the gap is
0.226 not 0.362). Nobody has shown transfer as a *graded, linear* function of
single-neuron alignment, that the slope is the same in two species and areas,
that the within-context accuracy is flat (reversed neurons are as informative
as aligned ones within a context), or that the reversed tail actively
*subtracts* from the population's transfer. The "one new thing": linearity,
identity of slope across species, and sufficiency.

**Planned analyses / panels.**

| panel | what is plotted | species | source | status |
|---|---|---|---|---|
| a | FEF: within- and across-task hemifield accuracy vs model-DGI decile bins (10 units per session per bin); within flat, across linear from below chance to ~0.8 | FEF | `ti_td_model_dgi/decoding_vs_model_dgi`, `continuum_tdi` (90/270 and 8-dir lines to ED4) | DONE |
| b | Mouse: the same on choice-DGI deciles; outcome line flat (specificity) | mouse | `fig2h_alignment/mouse_continuum_tdi` | DONE → REDO (all trials) |
| c | Two species on one axis: across-context accuracy vs TDI, mouse choice and FEF hemifield (model and model-free axes), one line each; fitted slopes −0.45 / −0.46 / −0.52 | both | `fig2h_alignment/two_species_one_axis` | DONE → REDO (mouse line) |
| d | Class bars, across context, unit-count matched with random control: aligned / reversed / **one-context** / random, both species side by side (FEF: TI 0.66, TD 0.36, random 0.57; mouse aligned ~0.80, reversed ~0.42, random 0.69) | both | FEF `summary_model_secondary_hemifield` exists; mouse aligned/reversed bars exist inside the 2 × 2; the one-context class is new in both | DONE → REDO + NEW (one-context arm) |
| e | The population is a sum: across-context accuracy as neurons are added in alignment order (most aligned first) — accuracy peaks before the full population and falls as the reversed tail is added; companion: the tuning-implied decoder (population transfer predicted from single-unit tuning alone; FEF per-probe ρ 0.39) | both | new (cumulative-order decoding); FEF implied decoder exists (`wp6/fig_implied_decoder`), mouse implied decoder new | NEW (cheap) |
| f | The dial: per-session across-context accuracy vs the session's mean alignment (or fraction reversed), both species on one axis; species differ in where their mass sits (mouse median +0.92, FEF +0.54) | both | FEF `ti_td_model_dgi/pct_vs_across` (%TI, r 0.35, p 0.086) exists; mouse alignment version new (the CPI version, r 0.69, is the old Fig 3g) | NEW (cheap) |

Extended Data 4 (continuum controls): 90/270 and 8-direction continua; model-free
axis; primary cuts; FDE-, rate- and reliability-matched draws; the
disjoint-trial classification control (§2 item 8); the steady-state window;
per-monkey and per-mouse lines; the \|CPI\| continuum for comparison (flat in
FEF, 3× shallower in the mouse). Extended Data 5 (one-context units): FEF
exclusivity axis (`WP2_two_axes`), power-matched counts (WP1 Result 4), the
mouse unreliable-in-one-context fraction by \|CPI\| (`mouse_cpi_slope_decomposed`).

**What we have done.** FEF: the decile curves on three targets, the class bars
with random control on 20 sessions (n-matched, 5 draws), the continuum
statistics (linear, no curvature on binary targets, within slope −0.08), the
model-free replication, the %TI-vs-across scatter, the tuning-implied decoder.
Mouse: the decile curves on choice and outcome, the two-species overlay, the
2 × 2 with random control — all correct-trials only.

**What we need to do.**
- Redo every mouse panel on all trials (b, c, d, and the inputs to e, f).
- Add the one-context class to d in both species (FEF: units tuned in one task
  only, from the WP1 flags; mouse: responsive units failing the reliability
  floor in one context). Prediction: across at chance, within above chance —
  the third point of the taxonomy (dilution, not reversal).
- Build e: cumulative-order decoding in both species (sort usable units by
  alignment within session, decode across context from the top-k for
  k = 10 … all, 3 draws of tie-breaking; also the reverse order as a control).
  Build the mouse tuning-implied decoder (per-context choice-conditioned
  means + trial variability → Poisson/Gaussian pseudo-trials → the same
  decoder) so panel e has both species.
- Build f on the alignment axis in both species.
- Run the disjoint-trial classification control (alignment index on odd
  trials, decoding on even trials) for a, b, d in both species. Expect the
  slope to survive; report it in ED4 and cite it in the legend.
- Compute the species × slope interaction (a mixed model of accuracy on
  TDI × species over session × bin) so "same rate" is a test, not a look.

**Statistic that carries the claim.** (i) Slope and r of across-context
accuracy vs TDI over session × bin (FEF r −0.86, slope −0.46; mouse r −0.80,
slope −0.45), quadratic term n.s. (linearity), species × slope interaction
n.s. (same rate). (ii) Within-context slope near zero. (iii) Reversed class
below chance: Wilcoxon vs 0.5 across sessions (FEF p 3.8e-6, n = 20; mouse
p 2e-5, n = 21). (iv) Aligned vs random and reversed vs random, paired.
(v) The cumulative curve's peak location (fraction of neurons at which
across-context accuracy is maximal) < 1 in most sessions. (vi) Session-level
Pearson/Spearman of across accuracy vs mean alignment, per species.

**Controls a reviewer will ask for.** (i) **Circularity**: the alignment index
and the decoder currently see the same trials; the disjoint-trial version is
mandatory. (ii) Unit-count matching, random subset, FDE/rate/reliability
matching (both classes pass the same floor by construction). (iii) Flat
within-context accuracy — this is itself the control that reversed neurons are
not noisy units. (iv) Specificity: outcome decoding is flat on the choice
axis. (v) Both cut arms; model vs model-free axis; window. (vi) Number of
sessions per bin (FEF 6–10 per decile; state it). (vii) The Y arm: TD-heavy
under S cuts; report the curves per monkey.

**How the result supports the claim.** a–c are the quantitative core of the
thesis ("a linear continuum, same rate, chance crossing near the middle");
d makes the three-class taxonomy explicit (above / at / below chance); e turns
"continuum" into "the population is the sum" — the strongest form of "basis";
f is "the proportion is the dial", within species.

**Other relevant information / risks.**
- Be candid in the text that at the single-neuron level "reversed tuning
  transfers below chance" is close to definitional. The content of the figure
  is the *shape* (linear, not a step), the *flat within-context accuracy*, the
  *cross-species identity of slope*, *sufficiency* (e), and the *dial* (f).
  Writing the legend this way pre-empts the obvious objection.
- The FEF x-axis reaches TDI ≈ 0.93 (fully reversed units exist); the mouse
  reaches ≈ 0.8. The slopes are compared over the shared range.
- The FEF %TI-vs-across scatter is weak (r 0.35, p 0.086, 20 sessions);
  the mean-alignment version may be stronger (continuous, no cut) — if not, f
  becomes a mouse-strong / FEF-weak panel and the text must say so.
- Session-level "dial" claims are within-species; cross-species absolute
  accuracies are not comparable (imaging vs spikes).
- The mouse 2 × 2 (CPI × alignment) is the decisive argument that alignment,
  not CPI, predicts transfer (alignment moves it ~3× more). It belongs in ED3
  next to the CPI panels, cited from Fig 2/3 text.

**Structure.** Double column, two rows. Row 1: a (FEF continuum, within |
across), b (mouse continuum, within | across), c (two species, across only,
square). Row 2: d (grouped bars, four classes × two species), e (cumulative
curves, both species, plus an inset of implied vs measured), f (dial scatter,
both species).

---

## Figure 4 — What the two ends encode: aligned neurons follow the output, reversed neurons carry the context × variable interaction

**Claim.** Aligned neurons track the output variable itself — the animal's
choice on error trials, the movement direction regardless of where the target
appeared — whereas reversed neurons follow the input mapping and carry the
context × variable interaction: they are the population's separability signal,
and removing them costs context-given-variable decoding far more than removing
an aligned set of the same size.

**Question.** Is the reversed end of the continuum a by-product (input-driven
neurons that happen to reverse because the task maps the same input onto
opposite outputs) or a feature (an explicit interaction code that keeps the
two contexts apart)? And what are aligned neurons bound to?

**Knowledge gap.** Nothing in either dataset has yet asked what a reversed
neuron encodes. Both datasets contain a natural dissociation that answers it
without new experiments: error trials in the mouse (choice ≠ stimulus), and
the pursuit step direction in the monkey (target appears at the movement
direction on forward-step trials and opposite it on backward-step trials, while
the eye moves toward `angle` in both — verified: median eye − angle 2.0° / 1.4°).
This figure is where the hypotheses of the kickoff §5 (input vs output; gain
vs preference; separability) are tested; its outcome is *not* known.

**Planned analyses / panels.**

| panel | what is plotted | species | source | status |
|---|---|---|---|---|
| a | FEF input-vs-output test by step direction. Top: schematic (forward step: target appears at the movement direction; backward: appears opposite, then ramps toward it). Bottom: per-neuron alignment computed on forward-step pursuit trials (x) vs backward-step trials (y), colored by TI/TD; output-bound neurons sit on the diagonal (aligned in both), input-bound neurons sit at (aligned, reversed) | FEF, Monkey S (16 sessions; era 1 ~50% forward, era 2 ~25%) | new; no fits — epoch tables carry `jump` and `step_direction` per trial | NEW (cheap) |
| b | FEF corollary: fraction reversed in Monkey S on backward-step trials only vs Monkey Y (backward-only protocol, TD-heavy: 28% vs 17.5% under S cuts); and the visual-epoch (50–150 ms after target onset) direction code's transfer per step direction | FEF | new; WP2 VSP matrix (V↔S 0.33, V↔P 0.31) exists pooled over step directions | NEW (cheap) |
| c | Mouse input-vs-output test on error trials: per-neuron correct→error transfer (train on correct trials, test on error trials, label by choice; > null = follows choice, < null = follows stimulus), distributions for aligned vs reversed vs one-context neurons; plus a 2-D map of choice-alignment (x) vs stimulus-alignment (y) per neuron | mouse | new on alignment classes; `sn_transfer` in `analysis/sn_ccgp.py` is validated; population version on CPI classes gave CI 0.797 vs CD 0.547 | NEW (cheap) |
| d | Separability, both species: decode context (mouse) / task (FEF) from the *interaction* — per-context z-scored activity, conditioned on the variable (decode context within each choice / direction, or decode the context × variable parity) — from aligned-only vs reversed-only vs random, unit-count matched; and the loss in interaction decoding when the reversed tail vs an aligned set of equal size is removed from the full population | both | new; the old mouse "CD neurons represent context" panels (`.ai` p5 f,g) are the CPI-class, main-effect version | NEW (cheap) |
| e | Gain vs preference are orthogonal axes and only preference opposes generalization: per-neuron gain change (FEF tuning-depth ratio; mouse selectivity-magnitude ratio) vs alignment (FEF ρ −0.11), and a regression of decile across-accuracy on both axes | both | FEF `WP2_two_axes` exists; mouse new | DONE (FEF) + NEW (mouse); candidate for ED if space |
| f (optional) | Abstraction double dissociation on alignment classes: CCGP of the variable (aligned > reversed) vs CCGP of context (reversed > aligned), FDE- and n-matched; the CPI-class version exists (choice +0.133, context −0.189, mean over four dichotomies n.s.) | mouse (FEF analog: direction vs task) | `figures/geometry/geom_fig10_fourvar_grid` on CPI classes; battery code exists | NEW (moderate; redo on alignment classes) |

**What we have done.** The population-level correct→error test on CPI
classes (CI follows choice, 0.797; CD does not, 0.547 n.s.); the per-neuron
`sn_transfer` estimator, validated end-to-end against choice-type and
stimulus-type synthetic neurons; the FEF verification that the eye moves toward
`angle` under both step directions; the FEF gain-vs-preference orthogonality;
the mouse CCGP double dissociation on CPI classes with the sign-reversal
argument (a global SNR confound cannot flip sign).

**What we need to do.**
- a: compute the movement-epoch alignment index separately on forward- and
  backward-step pursuit trials (saccade curve shared), per Monkey S neuron,
  with the split-half reliability floor applied per subset; plot the scatter;
  classify each TD unit as step-dependent or step-independent; report counts
  and trial numbers per era. Also compute the Monkey S backward-only reversed
  fraction and compare with Monkey Y (b).
- b: recompute the visual↔pursuit and visual↔saccade epoch alignments per
  step direction.
- c: compute a **stimulus-alignment index** alongside the choice-alignment
  index on all trials (same construction, stimulus-conditioned means), and
  `sn_transfer` per neuron; bin by alignment class; use the stimulus-preserving
  permutation null, never nominal 0.5; balance errors by inverse-probability
  weighting (errors are 31.6% and side-biased).
- d: implement the interaction decoder (per-context z-scoring removes the
  context main effect; decode context within each level of the variable, or
  decode parity), unit-count matched with random control and label-permutation
  null within context; the removal analysis on the full population.
- e: mouse gain axis (ratio of selectivity magnitudes across contexts) and the
  two-axis regression in both species.
- f: only if a–d come out cleanly and space allows.

**Statistic that carries the claim.** (i) a: paired forward vs backward
alignment per neuron (sign test), and the fraction of TD units whose reversal
is step-direction-dependent, with a leave-one-session-out range. (ii) c:
`sn_transfer` distribution per class against the permutation null; fraction
of reversed neurons above/below null. (iii) d: aligned vs reversed vs random
interaction decoding (paired Wilcoxon over sessions), and the removal
contrast (reversed-removed vs aligned-removed, paired). (iv) e: partial
regression coefficients of across-accuracy on alignment and on gain.

**Controls a reviewer will ask for.** (i) Trial counts per step direction
(era 2 has ~25% forward: power per neuron; pool eras and report per era).
(ii) Catch-up saccades on pursuit trials (direction-blind in the design;
check that the forward/backward difference is not a catch-up-saccade
difference — the WP1 epoch counts have catch-up timing). (iii) Mouse error
trials are side-biased: IPW and a hard-balanced subset on the ~23 sessions
where feasible. (iv) The interaction decoder must be shown to sit at null for
aligned-only populations by construction (positive control on synthetic
aligned units) and to be unaffected by the context main effect (z-scoring
verified label-free). (v) Reliability floors applied within each trial subset.
(vi) Everything per monkey and per mouse.

**How the result supports the claim.** This is the "what are the two ends"
figure. Whatever the outcome, it replaces the metaphor "reversed = separability"
with a measurement. Outcome branches, written now:
1. FEF reversal input-bound (flips with step direction) and mouse reversal
   output-side (follows choice on errors, reversed): *position on the continuum
   is set by what a neuron is bound to; the interaction is present either way.*
   The paper's interpretation of FEF sitting further toward separability shifts
   from "motor programs must not be confused" to "FEF's reversed tail is
   visually bound"; both are consistent with the thesis, and the plan must not
   pre-commit to the motor-program story in the abstract.
2. Both output-side: *reversed neurons are an explicit context × variable code*
   — the strongest version of the separability claim.
3. Both input-bound: the reversal is inherited from the input mapping; the
   continuum and the sum still hold (Figs 2–3), but the "separability" framing
   weakens to "input-bound neurons are the cost of generalization". Fig 4d
   still measures whether they carry the interaction.
4. Mixed within a species (some TD units step-dependent, others not): report
   the fractions; the continuum has two sources of reversal.

**Other relevant information / risks.**
- Monkey S pools both step directions in every existing FEF analysis. If a
  large fraction of TD units is step-dependent, the pooled pursuit tuning of
  those units is a mixture and the existing DGI underestimates their
  within-subset reversal; the continuum figures should then be re-run per
  step direction (cheap) — a possible strengthening, not a threat.
- Monkey Y's TD-heaviness (all backward step) is a free prediction of the
  input-bound hypothesis; it is also confounded with protocol (single speed,
  single eccentricity, fewer trials), so treat the match as supportive, not
  decisive.
- In the mouse, error trials give ~30–60 trials per context per session;
  per-neuron `sn_transfer` is noisy but the class-level distributions over
  ~2,000 reversed and ~10,000 aligned neurons are well powered; the split-half
  reliability of `sn_transfer` (0.576) is known.
- The old mouse "CD neurons represent context" figure (`.ai` p5) shows
  CD > CI context decoding within every encoding group on CPI classes; that
  result includes one-context silence (a context main effect). Panel d is the
  interaction-only version on alignment classes; expect the effect to be
  reversed-specific and smaller.

**Structure.** Double column, two rows, species as columns. Row 1: a (FEF
schematic + scatter), c (mouse schematic of correct/error logic + distributions
+ 2-D alignment map). Row 2: b (FEF corollary, narrow), d (interaction decoding
bars, both species), e (gain vs preference, both species; or to ED4).

---

## Figure 5 — When the shared and the reversed codes appear

**Claim.** In FEF both ends of the continuum appear only at movement
execution: direction is decodable from the saccade plan 400 ms before the eye
moves, but none of that plan transfers to pursuit, and the aligned and reversed
axes emerge together at movement onset; in mouse PPC, where the output is the
same act, the transferable choice code is present [during the stem / only at
the turn] — to be measured, with either answer informative.

**Question.** Is partial generalization a property of a shared *plan* or of
shared *execution*, and does that depend on whether the context lives on the
input side (mouse) or on both sides (monkey)?

**Knowledge gap.** Cross-context generalization has been treated as static.
FEF shows it is time-locked to execution (a striking, complete result already
in hand). Whether the mouse code transfers earlier — predicted by the
input-side-only context change — is unmeasured. The "one new thing": the timing
of transfer, and a cross-species prediction that follows from where the context
enters the task.

**Planned analyses / panels.**

| panel | what is plotted | species | source | status |
|---|---|---|---|---|
| a | FEF cross-temporal accuracy matrices (train time × test time) for S→S, S→P, P→S, P→P: the saccade planning block reads pursuit at chance; the peri/post-movement block is shared | FEF | `paper_style/cross_temporal_matrices` | DONE |
| b | FEF time-resolved accuracy: within-saccade rises from −400 ms (0.77) to 0.95 at onset; cross-task sits at null until onset, peaks +50–100 ms; steady-state 0.70 marked | FEF | `paper_style/timecourse_accuracy`, `steady_state_check` | DONE |
| c | FEF aligned-only vs reversed-only axis alignment through time (+0.6 / −0.6 at onset, both returning toward 0 by +200 ms) on the model-DGI classes, 20 sessions | FEF | `paper_style/subpop_alignment_time` exists on model-free classes (13 probes) | DONE → REDO on model classes |
| d | Mouse time-resolved within- and across-context choice decoding across the trial (stimulus → delay → turn), all usable neurons | mouse | new; per-frame data exist in the trialized pkl | NEW (cheap) |
| e | Mouse aligned-only vs reversed-only across-context decoding (or axis alignment) through time; when does the reversed tail's anti-transfer appear? | mouse | new | NEW (cheap) |
| f (inset) | Time of first above-null transfer vs first above-null within-context decoding, per session, both species | both | new (from b, d) | NEW (trivial) |

**What we have done.** FEF: everything (WP3c, 48 probes, parallelized,
~7 min), including the Y correction (weak but not null, steady-state 0.66).
Mouse: nothing time-resolved on the alignment classes; the decoder and the
frame-resolved data exist.

**What we need to do.** Re-run the FEF subpopulation alignment on the model-DGI
classes; build the mouse time-resolved decoding (per frame, 25 splits not
needed — use the §2 decoder per frame with a stratified 50/50 split) and the
class-split version; compute the latency statistic.

**Statistic that carries the claim.** Per session, the first bin at which
across-context accuracy exceeds its null vs the first bin at which
within-context accuracy does (paired); in FEF the difference is the whole
planning epoch (~400 ms); in the mouse it is the measurement.

**Controls a reviewer will ask for.** Per-bin nulls (state the family; the
single-window nulls remain the inferential anchor); 50/50 splits (within curves
are ceilings for the split design); reliability floors on pre-onset pursuit
(no pre-movement pursuit signal); per monkey.

**How the result supports the claim.** It says *when* the sum in Fig 3 is
assembled and ties the species difference in continuum position to the task
structure: in FEF the shared code exists only where the two tasks overlap
(execution), consistent with the reversed tail being tied to the input/plan
mismatch; in the mouse the prediction is earlier transfer.

**Other relevant information / risks.** If the mouse code also transfers only
at the turn, the cross-species prediction fails and the figure's second half
becomes "execution-locked in both" — still a result, and the honest one. This
figure is the first candidate to fold into Figs 1/4 under a five-figure
budget (§8, decision 1).

**Structure.** Row 1: a (2 × 2 matrices), b (time courses, two lines + null
band). Row 2: c (FEF class alignment through time), d–e (mouse time courses,
all and by class), f inset.

---

## Figure 6 — Aligned neurons are the coupled backbone, on the alignment axis (conditional)

**Status of this figure.** The July 2026 plan put coupling in a second paper
("Paper 1: encoding across contexts; Paper 2: coupling", with the holographic
stimulation experiment as its causal arm), and `Main_figures_context_only.ai`
has no coupling figure. This section costs the alternative: including a
two-species backbone figure here. Recommendation in §8, decision 1: keep
coupling for Paper 2, run only the cheap mouse check (panel b) now, and decide
on a bridging Extended Data panel after seeing it.

**Claim.** Coupling to the rest of the simultaneously recorded population (the
gain in held-out prediction from adding population activity to the encoding
model) is higher for aligned than for reversed neurons at matched rate and fit
quality, and aligned neurons are preferentially predicted by other aligned
neurons — in mouse PPC (established on the CPI axis, to be shown on the
alignment axis) and in FEF (not yet run).

**Question.** Are the neurons that carry the abstract variable embedded in
shared population dynamics, while the reversed neurons are more input-driven
and peripheral?

**Knowledge gap.** The mouse backbone was found with the CPI, which mixes fit
quality and alignment; whether embedding tracks *alignment* — the property that
matters for transfer — is untested. It has never been tested in a primate
motor area. The FEF v1 history is a warning: the graded coupling-vs-\|CPI\|
slope was a firing-rate artefact (partial r flipped positive; credible-only
subset n.s.), while the class-structured own-source test replicated (CI targets
prefer CI sources +0.0082, 17/19 probes). On the alignment axis the outcome is
open; `PLAN.md` WP9 pre-registers four outcomes including a reportable reversal.

**Planned analyses / panels.**

| panel | what is plotted | species | source | status |
|---|---|---|---|---|
| a | Coupling model schematic (behavioral model + top-5 population PCs, leave-the-target-out) | both | `.ai` mouse Fig 4b (legend v1) | DONE |
| b | Mouse coupling gain vs choice-alignment (decile line) with the rate battery; and aligned vs reversed gain per session, rate- and \|CPI\|-matched | mouse | new analysis on the existing `GLM_uni_coupling` fits + the alignment cache | NEW (cheap) |
| c | Mouse class-specific coupling on alignment classes: gain from aligned-source vs reversed-source, per target class (the own-class 2 × 2) | mouse | the existing subpop-LOO fits use CPI classes; a 2 × 2 (alignment × CPI) breakdown of the existing *targets* is cheap; alignment-defined *sources* need new LOO fits | NEW (cheap partial) / NEW (expensive full) |
| d | FEF coupling gain vs model DGI with the S4 battery, per probe, per monkey | FEF | WP8 fits + WP9 analysis | NEW (expensive: ~52 h compute + leave-one-out PCA implementation) |
| e | FEF own-class preference on TI/TD classes (WP10, source-matched arm) | FEF | WP10 | NEW (expensive; measure on 2 probes first) |
| f | Summary schematic of the thesis: continuum, sum, dial, backbone | both | illustration | NEW |

**What we have done.** Mouse: base and coupling fits for 39 sessions; the
CPI-axis result with the context-split sham control (the CI > CD gap survives
every variant; a small real CD-concentrated context effect closes ~9% of it);
the subpop-LOO on CPI classes. FEF: `COUPLING_EXCLUDE_SELF` flag set but the
leave-one-out PCA is not implemented; no coupling fits on the v2 export; v1
results on the old export documented in `NHP_FEF/RESULTS_coupling_11sessions.md`.

**What we need to do.** b (cheap, first); c partial (cheap); then decide on
the FEF arm (§8, decision 6) and the full mouse alignment-class LOO (decision 7).

**Statistic that carries the claim.** Aligned vs reversed gain per session,
paired, with partial r given log rate and within-rate-decile r (S4 battery),
leave-one-session-out max p; the own-class preference within target (paired
within neuron, so rate is controlled by construction).

**Controls a reviewer will ask for.** Rate (the confound that dissolved v1);
fit quality (FDE matching — reversed neurons are as well fit within context,
Fig 3); the context-split sham (done); cell class and depth in FEF (WP12b: does
the relation survive within narrow- and broad-spiking classes?); leave-one-out
PCA (no self-prediction).

**How the result supports the claim.** It supplies the "why" for the
abstraction end: aligned neurons are the network's shared dynamics, reversed
neurons the periphery. Without FEF this is a mouse-only figure and the
two-species symmetry of the paper breaks at the last step; that is the reason
to run the FEF arm.

**Other relevant information / risks.** The FEF outcome could be flat or
reversed on the DGI axis; PLAN WP9 says how each outcome is reported and that a
reversal is a result, not a failure. If FEF is flat, Fig 6 becomes
"mouse backbone on the alignment axis" with FEF in ED and a sentence in the
Discussion; the thesis of Figs 1–5 does not depend on it.

**Structure.** Row 1: a (schematic), b (mouse gain vs alignment + matched
bars), c (mouse 2 × 2). Row 2: d (FEF gain vs DGI), e (FEF 2 × 2), f (thesis
schematic).

---

## 7. New analyses, ranked by how much they can change the story

Cost is wall-clock on the M2 Ultra with the server mounted; "cheap" = no model
fits. Feasibility was checked: the FEF epoch tables carry `jump` /
`step_direction` per trial (`scripts/wp1_extract_epochs.py` lines 118–149;
Monkey S has both step directions in all 16 sessions); the FEF `TI_TD/` and
`GLM_FIG2/` caches and the mouse `_alignment_axis_cache/` and
`gate0_epoch_cache.pkl` (39 sessions, all trials, error trials included) are on
the mounted server.

| rank | analysis | figures | cost | why it ranks here |
|---|---|---|---|---|
| 1 | **Mouse alignment on all trials**: recompute the choice-alignment index, distribution, continuum, class bars, 2 × 2, reversed fraction | 2, 3 (+ inputs to 4–6) | ~2 h (26 GB load + notebook regeneration; caches invalidated) | Gates every mouse panel; if the reversed tail or the CI-reversed cell does not survive, Figs 2–4 change |
| 2 | **Input-vs-output dissociation**: FEF step-direction split alignment (a, b); mouse stimulus-alignment index + per-neuron correct→error transfer on alignment classes (c) | 4 | FEF ~1 h (no fits); mouse ~2 h | Decides the mechanism framing of the whole paper (Figure 4 outcome branches) and may change how the FEF continuum is computed |
| 3 | **Separability / interaction decoding** from aligned vs reversed vs random, both species, plus the removal contrast | 4d | ~2 h | Turns "reversed = separability" from metaphor into measurement |
| 4 | **Disjoint-trial classification control** (index on odd trials, decode on even) for the continuum and class bars, both species | 3 (ED4) | ~1 h each species | Does not change the story unless it fails; a reviewer will ask for it before anything else |
| 5 | **Population-is-a-sum panels**: cumulative-order decoding (both species); mouse tuning-implied decoder | 3e | ~2 h | Converts "continuum" into "sufficiency" — the strongest form of the basis claim |
| 6 | **One-context class** in the class bars, both species | 3d | ~1 h | Completes the taxonomy (above / at / below chance); pre-empts "what about the 73%" |
| 7 | **The dial on the alignment axis**: per-session across accuracy vs mean alignment, both species | 3f | ~30 min | Replaces the CPI-axis Fig 3g; may be weak in FEF |
| 8 | **Mouse coupling on the alignment axis** (existing fits; S4 battery; matched bars; 2 × 2 target breakdown) | 6b, 6c (or an ED bridge panel if coupling stays in Paper 2) | ~1–2 h | Cheap and decides whether the backbone is an alignment property; run regardless of decision 1 |
| 9 | **Timing**: FEF class alignment through time on model classes; mouse time-resolved decoding, all and by class | 5 | FEF ~10 min; mouse ~2 h | Adds the cross-species prediction; first to fold if figures are cut |
| 10 | **Fig 1 decoder unification** (mouse all trials, CV, signed; FEF label and null tests; within-vs-across scatter both species) | 1 | ~2 h | Removes the three-inconsistent-numbers problem |
| 11 | **Gain vs preference regression** (mouse gain axis; two-axis regression both species) | 4e / ED4 | ~1 h | Closes hypothesis 2 of the kickoff |
| 12 | **Absolute-criterion reversed fraction** in both species, per session | 2c, 2f | ~15 min | Needed for any species-proportion sentence |
| 13 | **FEF coupling arm**: WP8 fits (leave-one-out PCA implementation ~1 day; ~52 h compute + DEV4 pass), WP9 analysis (~4 h), WP10 subpop LOO (measure on 2 probes first) | 6d, 6e — only under decision 1 = "coupling in" | ~3–4 days wall | The only expensive item; makes Fig 6 two-species; outcome open; otherwise Paper 2's first work package |
| 14 | **Mouse alignment-class LOO subpop coupling** (new per-target fits) | 6c full | ~2 days wall (v1 LOO was ~26 s per target; per-target caching, resumable) | Strengthens 6c; the cheap partial version may suffice |
| 15 | **CCGP double dissociation on alignment classes** (battery code exists) | 4f | ~2 h | Optional; only if 4a–d are clean |
| 16 | Per-mouse / per-monkey replication panels of every headline | ED8 | mechanical | Required by the journals, not story-changing |

Recommended order: 10 → 1 → 12 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9 → 11; 13 only
under decision 1 = "coupling in", started in parallel after 2 (its outcome
cannot change the mechanism framing that 2 decides, and the compute is idle
otherwise). 14–16 after the figures are agreed.

---

## 8. Decisions for Akhil (each with a recommendation)

1. **Is coupling in this paper?** The July plan assigned coupling to Paper 2
   and the current Illustrator file has no coupling figure; the kickoff lists
   the mouse backbone among established results and connectivity among the
   open hypotheses. Recommendation: **five main figures (1–5), coupling held
   for Paper 2**, with the cheap mouse coupling-vs-alignment check (§7 item 8)
   run now as a bridge: if the backbone tracks alignment, one Extended Data
   panel and a Discussion sentence point to Paper 2; if it does not, that is
   Paper 2's problem, not this paper's. Reason: the five-figure thesis
   (phenomenon → continuum → linear sum → mechanism → timing) is complete
   without coupling; adding it costs the only expensive compute (FEF WP8–10),
   is the most uncertain result in FEF, and would spend Paper 2's strongest
   card. If Akhil wants the two-species backbone here, Fig 6 as written and
   §7 items 13–14 are the cost, and the FEF arm should start right after the
   Fig 4 tests.
2. **Congruent / incongruent multisensory figures (`.ai` pages 7–9): out of this
   paper.** Recommendation: out, into the multisensory paper (Akhil's own
   instinct in the supplemental plan doc for the opto variants). Reason: they
   are built on the CPI axis that this paper argues is the wrong instrument;
   keeping them would require redoing them on the alignment axis and would
   dilute a tight cross-species thesis.
3. **Mouse Fig 1 decoding numbers.** Recommendation: retire the 0.93 / 0.73
   estimator (no CV, test-side threshold, folding — gate 0) and the unexplained
   0.92 / 0.83 / 0.79 / 0.89 set; use the §2 decoder on all trials and quote
   whatever it gives (expect within ~0.79–0.85, across ~0.68–0.75). Reason: Fig
   3's continuum uses that decoder, so the paper's numbers agree with each
   other.
4. **FEF headline window.** Recommendation: movement onset ±50 ms (the epoch
   the alignment index is defined on; matches the draft), with steady state
   (0.70) in ED1 and a sentence in the text. Reason: comparability between
   Figs 1 and 3 beats the higher number.
5. **Cut arm for class panels.** Recommendation: secondary (headline, 20
   sessions), primary in ED4. Continuum panels need no cut.
6. **Run the FEF coupling arm now?** Recommendation: only if decision 1 puts
   coupling in this paper; then start after the Fig 4 tests (rank 2) are in,
   in parallel with the cheap work. Reason: the compute is otherwise idle for
   ~3 days and the outcome is genuinely open (pre-registered branches exist in
   `PLAN.md` WP9). Cost: ~1 day implementation (leave-one-out PCA) + ~52 h
   compute + a DEV4 pass. If coupling stays in Paper 2, this becomes that
   paper's first work package and nothing here waits on it.
7. **Mouse alignment-class LOO coupling (new fits, ~2 days)?** Recommendation:
   defer; run the cheap target-side 2 × 2 first and decide after seeing 6b.
8. **Mouse alignment index on choice as primary, stimulus as secondary?**
   Recommendation: yes; both computed on all trials; the 2-D map is Fig 4c.
9. **Keep the one-context ("silent") units as a third class in Fig 3d?**
   Recommendation: yes. Reason: it pre-empts the "73%" objection and completes
   the above / at / below chance taxonomy.
10. **Behavior in Fig 1 or ED1?** Recommendation: ED1 (Nature/Science format;
    Fig 1 leads with the phenomenon).
11. **Commit the notebooks now** (all uncommitted since 2026-09-09).
    Recommendation: commit before any of the above so the registered
    thresholds and the current numbers are tamper-evident.

Nothing else is blocking; every analysis in §7 can start on the current data.

---

## 9. What happens to the current Illustrator draft (`Main_figures_context_only.ai`)

| page | current content | disposition |
|---|---|---|
| 1 | Fig 1: mouse task/imaging (a,b), monkey tasks/directions (c), Neuropixels (d), behavior (e,f), representations schematic (g) | a–d and g → **Fig 1 a–c** (compressed; add the third "mixture" scheme); e,f → **ED1** |
| 2 | Fig 2: mouse CD projections (a), balancing/SVM schematic (b), choice (c) and outcome (d) summaries; FEF projections (e), 8-direction (f), hemifield (g), 90/270 (h) | a,c → **Fig 1d** (regenerate, §2 decoder); e,g → **Fig 1e** (fix label, null tests); b,d,f,h → **ED1**; add **Fig 1f** |
| 3 | Fig 3: mouse model comparison (d), CPI (e), TI/TD example fits (f), context decoding vs \|CPI\| (g), decoding vs \|CPI\| (h), CI/CD summaries (i,j); FEF model comparison and TPI histogram (n = 4,731; TI 456 / TD 1,801) | **Replaced by Figs 2–3 on the alignment axis.** The FEF TPI panels are the instrument shown to be blind to alignment (κ = 0.00, gap 0.07 vs 0.30) → **ED3** as the comparison; mouse d–e, h–j → **ED3** (with the 2 × 2); f → Fig 2d style examples |
| 4, 6 | blank | — |
| 5 | "CD neurons across all functional encoding groups represent context": lesion schematic (a), ΔFDE heatmap (b), class counts (c), CPI by class (d), CI/CD example choice neurons (e), context decoding CI vs CD by class, stimulus and choice epochs (f,g) | The separability idea → **Fig 4d** on alignment classes (interaction-only); encoding-group breakdown and heatmap → **ED** (encoding classes are not part of the thesis); e → Fig 2d examples |
| 7–9 | Incongruent (ICG) and congruent (CG) figures | **Out** (decision 2) → multisensory paper |
| 10 | FEF example right FEF projections; Monkey S / Y decoding summaries (e,f); FEF FDE scatter | e,f → **ED1/ED8** (per-monkey); FDE scatter → **ED2** |
| 11 | ΔFDE vs \|CPI\| by class; CG preference index panels; the 60,495-neuron activity raster (b) | CG panels → out; raster → **Fig 1a** inset or ED1 |
| 12 | PPC optogenetic inactivation | **ED1** (with the sentence that PPC is required in both contexts) |
| — | no coupling page in this file | consistent with coupling in Paper 2 (§8, decision 1) |

---

## 10. The code prompts to spawn (one per figure), and what each must contain

Every prompt is self-contained (paths, thresholds to register *before* the
consuming cell runs, acceptance criteria, S11 results doc + S12 chat report),
generates its notebook from a build script (HANDOFF trap 9), writes SVG + PNG
to a per-figure directory, and leads with example units. Suggested set:

| prompt | scope | key inputs | deliverables |
|---|---|---|---|
| P0 `commit_and_freeze` | commit all notebooks; snapshot the numbers quoted in §1.3 | repo state | commit hash recorded in this file |
| P1 `fig1_phenomenon` | §7 item 10: mouse decoder unification on all trials, FEF session-level panel with null tests, two-species within-vs-across scatter, ED1 panels | `gate0_epoch_cache.pkl`, `epochs_binned/`, `WP3b` code | `notebooks/Figure_1_partial_generalization.ipynb` (mouse repo), `figures/figure_1/` |
| P2 `mouse_alignment_all_trials` | §7 items 1, 12, 6, 7, 5 (mouse half), 4 (mouse half), 11 (mouse half); stimulus-alignment index (feeds P4) | `AVC_data_normalized.pkl`, `GLM_uni_results`, `_alignment_axis_cache/` (invalidate) | regenerated `Figure_2h_tuning_alignment_axis.ipynb` → split into `Figure_2_continuum` and `Figure_3_linear_sum` notebooks; `figures/fig2h_alignment/` |
| P3 `fef_fig23_assembly` | FEF halves of Figs 2–3: paper-style c panel, absolute-criterion reversed fraction, one-context class bars, cumulative-order decoding, disjoint-trial control, dial on mean alignment, species × slope test | `TI_TD/` caches, `GLM_FIG2/`, `WP2/dgi_units.csv`, WP1 flags | `notebooks/FEF_Figure_2_3.ipynb`, `figures/paper_fig2_3/`, `results/FIG2_3_fef.md` |
| P4a `fig4_fef_step_direction` | §7 item 2 (FEF): forward/backward alignment, visual-epoch transfer per step direction, S-backward vs Y reversed fraction | `epochs/*.npz` (`jump`, `step_direction`), WP2 DGI code, WP1 epoch counts | `notebooks/FEF_Figure_4_input_output.ipynb`, `results/FIG4_fef_step_direction.md` |
| P4b `fig4_mouse_errors_separability` | §7 items 2 (mouse), 3 (both species' interaction decoding; FEF half needs the binned epochs), 11 (mouse gain axis) | `analysis/sn_ccgp.py`, `gate0_epoch_cache.pkl`, alignment caches from P2 | `analysis/notebooks/Figure_4_mechanism.ipynb`, `figures/figure_4_mechanism/` |
| P5 `fig5_timing` | §7 item 9 | `WP3c_timeresolved.npz`, `scripts/wp3c_timeresolved.py`, mouse frame data | `notebooks/Figure_5_timing.ipynb` in both repos |
| P6a `fig6_mouse_coupling_alignment` | §7 item 8 | `GLM_uni_coupling_results`, subpop-LOO outputs, alignment cache | `analysis/notebooks/Figure_6_coupling_alignment.ipynb` |
| P6b `fef_coupling_wp8_10` | §7 item 13 (only after decision 6) | `PLAN.md` WP8–WP10, `models/GLM_base_coupling.py`, DEV4 subset | `results/WP8–WP10*.md` |
| P7 `extended_data_assembly` | ED1–ED8 from the sources named above; per-mouse / per-monkey replication | all of the above | one ED notebook per repo |

Each prompt should carry the standing rules that bite on that figure
(S1 jackknife, S2 session-level, S4 rate battery, S5 balancing assertions,
S8 dropped counts, sign convention, never-fold, permutation nulls) and the
outcome branches written in this document, so that a null is reported as a
result rather than debugged away.
