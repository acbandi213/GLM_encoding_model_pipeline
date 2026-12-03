# Kickoff: the neuronal basis of partial generalization — figure plan for the paper

Written 2026-09-09 for a fresh session. Self-contained. Read this, then
`prompts/STANDING_RULES.md`, then the two results docs named in §3. Nothing
here requires re-deriving; everything numbered below is measured and lives in
an executed notebook.

## 1. The task for this session

Propose the **main-figure plan for the paper: 5–6 figures, 5–6 panels each**.
Every figure must add one thing the previous figures did not establish; if a
figure only re-plots a known result at higher resolution, cut it. For each
figure give: the claim in one sentence; the panels (what is plotted, which
species, which existing notebook/figure supplies it or what new analysis is
needed); the statistic that carries the claim; and the control that a
reviewer will ask for. Then list the new analyses the plan requires, ranked
by how much they change the story. Do not write code until the plan is
agreed with Akhil.

## 2. The framing we have converged on

**Two experiments, one question.** Mouse PPC (two-photon, 39 sessions,
60,495 neurons): a left/right choice reported by the same turn in the same
maze, instructed by either a visual or an auditory stimulus. The context
change is on the *input* side; the output is identical. Macaque FEF
(Neuropixels, 26 sessions / 48 probes, 37,331 units, two monkeys): a
direction in one of eight, indicated by a target, reported either by a
memory-guided saccade or by smooth pursuit. The context change is on *both*
sides — the sensory format (brief peripheral flash + delay vs a stepping,
moving target) and the motor implementation (ballistic vs smooth) — while the
direction variable runs through both.

**The shared phenomenon.** In both, a decoder trained in one context reads
the other at above chance and well below the within-context ceiling. Mouse
choice: 0.93 within / 0.73 across. FEF hemifield: 0.93 / 0.56 (S→P) and
0.76 / 0.70 (P→S); 8-direction 0.55 / 0.20. Partial generalization of the
output-relevant variable, regardless of which side of the task the context
lives on.

**The claim about its basis (the paper's thesis).** Partial generalization is
a population *sum over a continuum of single neurons*. Each neuron sits
somewhere between "encodes the variable identically in both contexts"
(aligned) and "encodes it with reversed sign" (reversed). Across-context
decoding accuracy falls linearly along that continuum, at the same rate in
both species (~0.45 accuracy per unit of dependence), crossing chance near
the middle; within-context accuracy is nearly flat. The population's transfer
is set by where the mass of its neurons sits on the continuum (mouse median
alignment +0.92, FEF +0.54). The two ends are not two flavors of one thing:
aligned neurons carry the abstract variable; reversed neurons carry the
context × variable interaction that keeps the contexts *separable*. Partial
generalization is the compromise between abstraction and separability, and
the proportion of reversed neurons is the dial. FEF sits further toward
separability, plausibly because a saccade and a pursuit are different motor
programs that must not be confused downstream, whereas the mouse's turn is
the same act in both contexts.

**What "context-invariant / context-dependent" must mean.** The alignment of
a neuron's *tuning for the variable* across contexts — not how well the
neuron is predicted in each context. The whole-model fit-quality index (CPI
in the mouse, TPI in the monkey) is a different quantity: it tracks firing
rate and how easy each context is to fit. In FEF the two are unrelated
(κ = 0.00 between the CPI classes and the tuning classes); in the mouse they
are weakly correlated (ρ = 0.18) because the contexts are matched, which is
why the paper's original CPI figure worked. The tuning-alignment axis is the
common currency, and the GLM supplies it in FEF (model DGI ↔ model-free DGI
ρ = 0.72). In the mouse it is currently model-free because the PPC GLM has
no context × choice term (a pilot refit with one is an open item).

## 3. What is established (with where to find it)

Notebooks are generated from build scripts (edit the script, re-execute;
HANDOFF trap 9). All intermediates are cached; re-execution is minutes, except
the mouse notebook (26 GB data load).

| result | numbers | where |
|---|---|---|
| FEF base GLM is right in the movement epoch | tuning recovery r = 0.91 / 0.79 (sac / pur); model DGI vs model-free ρ = 0.72 (0.83 gated); no invariance bias | `results/GLM_FIG2_mouse_port.md` §1, `notebooks/FEF_GLM_Figure_2.ipynb` |
| Mouse-recipe (FDE-CPI) split in FEF is weak | hemifield across CI 0.60 vs CD 0.53 | same, §2 |
| FDE-CPI is blind to tuning alignment (FEF) | aligned / intermediate / reversed classes have identical CPI (medians +0.29/+0.29/+0.23) | same, §1e |
| TI/TD on the movement-epoch model DGI (FEF) | hemifield across TI 0.66 vs TD 0.36 (TD below chance, p = 2e-6, 20 sessions), random 0.57; 8-dir 0.22 vs 0.09; within ≈ equal | `results/TI_TD_model_DGI.md` §1–2, `notebooks/FEF_TI_TD_model_DGI.ipynb` |
| Classifier comparison (FEF) | across-task gap: model DGI 0.30, model-free DGI 0.32, FDE-CPI 0.07 | same, §3 |
| The continuum is linear (FEF) | across r = −0.86 (model) / −0.92 (model-free), slope ≈ −0.5 per unit; within slope −0.08; no curvature on binary targets | same, §6–7 |
| Mouse on the same axis | across choice r = −0.80, slope −0.45; outcome flat (specificity); on \|CPI\| only r = −0.43 | `analysis/notebooks/Figure_2h_tuning_alignment_axis.ipynb`, `figures/fig2h_alignment/` |
| Mouse 2 × 2 (CPI class × alignment class) | across: CI-aligned 0.80, CI-reversed 0.42 (below chance), CD-aligned 0.68 (= random 0.69), CD-reversed 0.50; alignment moves transfer ~3× more than CPI | same; `results/TI_TD_model_DGI.md` §8 |
| Why "CI" neurons can be reversed | choice predictors carry 8% of their fit (vs 15% for aligned); FDE rides on position/velocity/context kernels; reversal real (below-chance decode) | same |
| Mouse CD class is mostly *not* silent | 67% of \|CPI\| > 0.8 units reliably choice-selective in both contexts; 12% of usable units reversed | same |
| CPI slope in the mouse is carried by reliable units, not silent ones | reliable r = −0.50; unreliable flat | same |
| Class agreement | model-DGI vs model-free classes κ = 0.62 (98% on extreme units); FDE-CPI vs model-free κ = 0.00 | `results/TI_TD_model_DGI.md` §1 |
| Model-free FEF picture (pre-GLM) | CI-only 8-way transfer 0.20 vs CD-only 0.08; axes +0.67 / −0.60; shared code is movement-execution locked, delay-period code does not transfer | `results/WP3_decoding.md`, `WP3b_coding_direction.md`, `WP3c_findings.md` |
| Mouse coupling backbone (published) | CI neurons more strongly coupled to the population (Fig 4) | main repo, `analysis/notebooks/Figure_4_analysis_plots.ipynb` |

## 4. Corrections and standing rules for this session

- **Mouse analyses use correct AND incorrect trials** (Akhil, 2026-09-09).
  The mouse alignment index, the 2 × 2 and the continuum decoding in
  `Figure_2h_tuning_alignment_axis.ipynb` were run on correct trials only
  (they copied the paper's Fig 3h decoder setting). **Redo them with all
  trials before any of those panels go in a figure**, and check whether the
  reversed fraction (12%) and the CI-reversed cell survive. With all trials,
  choice and stimulus are no longer identical within context, which also
  enables the input-bound vs output-bound test (§5).
- Monkeys are pooled (dots = sessions, circle S / square Y); bilateral probes
  form one population per session (verified identical trial tables; a trial
  truncated on either probe is dropped).
- Intuitive figures first: every figure leads with example neurons or raw
  tuning before any index (`memory: intuitive-figures-first`).
- Thresholds live in `THRESHOLDS.json` with their derivation; the model-DGI
  cuts (`model_dgi_move`) were derived by the proportion-matching rule on
  Monkey S; the usability gate was relaxed once after seeing that the first
  gate left 4 decodable probes — recorded in `_history`.
- Every notebook is uncommitted as of 2026-09-09. Commit before building on
  them.
- Sign conventions are load-bearing: below-chance transfer is the reversal
  signal. Never use an accuracy convention that forgives sign flips.
- Report outcomes faithfully: refuted hypotheses stay in the docs (e.g. the
  "CPI slope = silence artefact" hypothesis, refuted in §8).

## 5. Open hypotheses about what sets a neuron's position on the continuum

These are the candidate "neuronal basis" mechanisms. Each is testable with
data in hand; none is established.

1. **Input-bound vs output-bound.** Aligned neurons follow the output
   variable; reversed neurons follow the input, which maps onto opposite
   outputs in the two contexts. Mouse test: on error trials, does a reversed
   neuron's selectivity follow the stimulus or the choice? (Needs all trials —
   see §4.) FEF tests: does the *visual-epoch* direction code transfer between
   tasks the way the movement-epoch code does (WP1 epochs carry both)? On
   Monkey Y's backward-step pursuit trials, does TI tuning follow the step
   position or the movement direction (`step_direction` is in the converter)?
2. **Gain vs preference.** Row-B units (same preference, different gain) are
   aligned on the DGI by construction. Gain modulation and preference
   remapping are orthogonal axes; only the second opposes generalization. A
   figure should show both axes on the same units (tuning-depth ratio from
   WP2 is the gain axis).
3. **Connectivity.** Aligned neurons are embedded in shared recurrent dynamics
   (the mouse's coupled backbone); reversed neurons are more input-driven.
   FEF coupling arm (PLAN WP8–11) not yet run; mouse Fig 4 exists.
4. **Timing.** Is the reversed tail set up during planning or only at
   execution? Time-resolved DGI-decile decoding (WP3c machinery) answers it.
5. **Separability.** If reversed neurons are what keeps contexts separable,
   context decoding should depend on them: removing the reversed tail should
   hurt context decoding more than removing an aligned set of the same size.

## 6. Existing panels to draw from (so the plan reuses rather than rebuilds)

- FEF example units: `figures/glm_figure_2/qc_polar_examples_{A,B,C}.svg`,
  `figures/ti_td_model_dgi/examples_{TI,TD}.svg`; mouse examples:
  `figures/fig2h_alignment/mouse_examples_*.svg`; mouse Fig 2f traces in the
  paper notebook.
- Population transfer: WP3/WP3b figures (`figures/paper_style/`), attached
  decoding figure (e–h) in Akhil's 2026-09-09 message.
- Continuum: `figures/ti_td_model_dgi/continuum_{tdi,tdi_free,abs_tpi}.svg`,
  `figures/fig2h_alignment/mouse_continuum_{tdi,abs_cpi}.svg`,
  `two_species_one_axis.svg`.
- Classes and decoding: `figures/ti_td_model_dgi/summary_*.svg`,
  `fourbars_*.svg`, `classifier_comparison.svg`, `classes_counts_agreement.svg`.
- Mouse point-3: `mouse_2x2_decoding.svg`, `mouse_cpi_slope_decomposed.svg`.
- GLM validity: `figures/glm_figure_2/qc_*.svg`.

## 7. Paths

- FEF repo: `GLM_encoding_model/NHP_FEF/FEF_v2/` (this file's parent);
  results on `/Volumes/Akhil Data/Akhil/FEF_Data/model_results_v2/`
  (`GLM_FIG2/`, `TI_TD/` caches).
- Mouse repo: `GLM_encoding_model/` root; fits on
  `/Volumes/Akhil Data/Akhil/ProcessedData/<mouse>/<date>/GLM_uni_results/`;
  trialized data `../data/AVC_data_normalized.pkl` (26 GB); alignment cache
  `ProcessedData/_alignment_axis_cache/`.
- Generators: `scripts/build_glm_figure2_notebook.py`,
  `scripts/build_ti_td_notebook.py`, `analysis/build_fig2h_alignment_notebook.py`.

## 8. Deliverable for this session

A figure plan document (`prompts/PAPER_FIGURE_PLAN.md`): 5–6 figures × 5–6
panels, each with claim / panels / statistic / control / source-or-new, a
ranked list of new analyses with cost, and the questions that need Akhil's
decision. No code until the plan is agreed.
