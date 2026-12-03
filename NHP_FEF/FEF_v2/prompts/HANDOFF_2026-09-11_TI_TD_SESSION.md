# Handoff — the TI / TD dial session (2026-09-09 → 2026-09-11)

Read this first in a new session, then `STANDING_RULES.md`, `THRESHOLDS.json`, and
the results docs listed in §3. Everything below is UNCOMMITTED on branch
`rnn-recurrence-model` (mouse repo root = `GLM_encoding_model/`; FEF work in
`NHP_FEF/FEF_v2/`). Server data: `BASE_DATA_PATH = /Volumes/Akhil Data/Akhil/ProcessedData`
(the volume dropped once mid-session; reconnect if paths fail); FEF results under
`CFG.RESULTS_DIR` (`fits/`, `epochs/`, `GLM_FIG2/`, `WP2/`).

## 1. What the session established (the story, in order)

The paper (mouse PPC two-photon, macaque FEF Neuropixels; "partial generalization"
of a code across contexts / tasks; Nature/Science target) now rests on ONE recipe
run identically in both species:

1. **GLM → task-responsive → choice (mouse) / direction (FEF) neurons.** Mouse:
   `build_neuron_df` rule (FDE > 0.1, dominant merged lesion group with mixed margin
   0.9, class Choice). FEF: pass_qc & FDE > 0.05 & r_move_sac > .5 & r_move_pur > .5
   & finite model DGI (1,785 units).
2. **snCCGP on those neurons** = per-neuron cross-context generalization (threshold
   readout at the midpoint of class means learned in one context, applied unchanged
   to the other; signed, never folded; `analysis/sn_ccgp.py::_decode_matrix(method='fast')`
   + `_summarise`). No source paper: our single-neuron form of Bernardi et al. 2020
   CCGP; cite that + Britten 1996 choice probability for the within part.
3. **TI / TD = pooled top / bottom QUARTILES of snCCGP within the group**, cuts pooled
   over sessions per index half (per-session quantiles pin % TI by construction —
   a bug made once). Groups deliberately asymmetric (mouse admits one-context choice
   neurons, FEF requires both-task tuning) — stated, not "fixed".
4. **Disjoint-trial discipline everywhere:** halves stratified by context × label
   (× outcome / step), index + classes + percentages on half A, all decoding on half
   B, both assignments averaged (seed 7; half '0' = index on A, decode on B).
5. **Population decoder:** StandardScaler + LinearSVC(C=1, balanced, dual=False);
   stratified 5-fold within; train-one-context / test-other across; balanced
   accuracy; fixed N = 15 for every dial; TI / TD unit-count matched (≥ 6) + random
   control.

Akhil's corrections that must stand: **CPI works in the mouse** (draft Fig 3 h/i/j,
r = −0.71, CI > CD); it fails in FEF because many neurons FLIP preferred direction —
never call CPI "the wrong instrument". Framing: two kinds of context dependence,
**exclusivity** (mouse TD; CPI captures it; at chance on independent trials) vs
**remapping / reversal** (FEF TD; invisible to CPI; below chance on independent
trials; κ(CPI, snCCGP) ≈ 0). Don't interject previous strategies; follow his
instructions and restate the goal.

## 2. Results by notebook (all in the mouse repo, both species)

| notebook (generator) | headline |
|---|---|
| `TI_TD_choice_direction_decoding.ipynb` (`build_ti_td_choice_direction_notebook.py`) — exploratory, Parts 1–7b | CPI / DGI classes first, then the snCCGP idea; mouse CPI vs snCCGP classes κ = 0.04; FEF numbers cross-checked vs `FEF_TI_TD_model_DGI` cache |
| **`TI_TD_snCCGP_dial.ipynb`** (`build_ti_td_snccgp_dial_notebook.py`) — THE minimal unified notebook | TI vs TD across: mouse 0.898 / 0.545 (35 sess), FEF 0.728 / 0.372 (19); **% TI dial: mouse +0.053 / 10 pct, r = +0.83 (every mouse); FEF +0.034, r = +0.63**; FEF low tail reversed on independent trials (0.444), mouse at chance (0.502). Z-scoring: mouse unchanged, FEF gap 0.36 → 0.42 but dial r 0.63 → 0.41 (raw stays headline). Behavior tracks within-context decodability more than % TI. Schematics `figures/ti_td_snccgp_dial/schematic_snCCGP{,_single}.svg` (`analysis/plot_snccgp_schematic*.py`; single = 5.2 × 3.0 in) |
| `TI_TD_input_output_binding.ipynb` (`build_ti_td_input_output_notebook.py`; plan `FEF_v2/prompts/INPUT_OUTPUT_BINDING_PLAN.md`) | FEF saccade code transfers to pursuit on FORWARD-step trials 0.75, BACKWARD-step 0.52 (chance) → population transfer is bound to the target side; TD reversal is genuine on both step directions (movement remapping); mouse TI code choice-bound (errors 0.87 vs correct 0.94); per-neuron mouse calls underpowered. Rashbass step: target at the fovea at pursuit onset on backward trials → position-bound units read chance, not reversal. **Akhil did not follow this notebook — explain it plainly when he returns to it.** |
| `TI_TD_snCCGP_conflict.ipynb` (`build_ti_td_snccgp_conflict_notebook.py`; plan `prompts/ICG_SNCCGP_PLAN.md`) | Choice code transfers across rule blocks 0.93 (TI 0.92 / TD 0.63, P = 0.001, 12 pairs); TD not stimulus-bound; dial holds under conflict (+0.051 / 10 pct, r = +0.78); same neurons priming → conflict snCCGP r = 0.51 (698 neurons, 9/9 pairs; CPI gave 0.01 in draft Fig 6i) → generalization is a stable neuron property; % TI unchanged 27.8 → 24.9; no within-block dynamics because rule-following is 48 → 51% |
| **`TI_TD_geometry_bernardi.ipynb`** (`build_ti_td_geometry_notebook.py`; plan `prompts/GEOMETRY_BERNARDI_PLAN.md`; all four decisions taken: N = 15 + 30 + all, 8-condition conflict design, pre-stimulus windows, real trials) | In Bernardi's vocabulary: % TI → CCGP r = +0.80 / +0.51 / +0.91 (mouse / FEF / conflict, N = 15); PS by class TI +0.81 / +0.50 / +0.86 vs TD +0.15 / −0.32 / +0.33 (FEF TD negative = remapping; mouse ≈ 0 = exclusivity). **NO CCGP-vs-SD trade-off across neurons:** XOR decodability flat in % TI (r +0.08 / +0.36 / +0.19 ns), SD flat or rises, TI-only has HIGHER SD than TD-only in all three (0.75 / 0.68, 0.84 / 0.80, 0.70 / 0.61). Classes differ in WHAT they abstract: context / task CCGP belongs to TD (mouse 0.67 vs 0.55, FEF 0.71 vs 0.66). Geometric-null pooled tests: variable above null in all datasets and every TI-only population; FEF TD-only BELOW its null (z −1.0). **Hidden rule NOT abstract in PPC:** rule CCGP 0.47 choice window (0/12 sessions; choice 0.83, 12/12), 0.54 pre-stimulus (3/12), no class carries it; **held-out-block control** (4 sessions with ≥ 2 blocks per rule) sends the rule readout BELOW chance (0.44–0.47 vs 0.55–0.57 mixed-block; all neurons 0.30) = slow drift, consistent with rule-following 48–51%. Congruence decodable but CCGP below chance (cue-configuration code, not a category) |

Docs: `analysis/reports/results_2026-09-10_{ti_td_choice_direction, ti_td_snccgp_dial, input_output_binding, ti_td_snccgp_conflict, ti_td_geometry_bernardi}.md`.
Figures: `figures/ti_td_{choice_direction, snccgp_dial, input_output, snccgp_conflict, geometry}/` (SVG only).
Caches (server): `ProcessedData/_ti_td_{choice_direction, snccgp_dial, input_output, snccgp_conflict, geometry}_cache/`
(dial index CSVs: cols sid, col, half ∈ {'0','1','all'}, snCCGP, sn_within — read `half` as str; conflict `pairs_epochs.pkl` = per-trial choice-window features for all 12 pairs incl. rule / is_conflict / block_id; geometry cache adds `conflict_prestim_windows.pkl` and the 2 × 2 / 8-condition CSVs).
Plan for the paper: `FEF_v2/prompts/PAPER_FIGURE_PLAN.md` (2026-09-09; five figures + conditional coupling Fig 6 → Paper 2) — **needs re-orientation** to the CPI correction and the unified dial.
Legends for Akhil's assembled figure (panels a–h) and the novelty assessment were given in chat (not filed).

## 3. Standing conventions (Akhil's rules, all sessions)

- **Plotting:** rcParams block as in `Figure_3_analysis_plots.ipynb` (Arial; spines right/top off; label sizes 7; figure.dpi 800); absolute `fig_dir` string; every plot cell ends with `plt.savefig(fig_dir + 'name.svg', bbox_inches='tight', facecolor='white', edgecolor='none')`; SVG only; no save() helper; bars drawn from the axis floor (`bottom=`) when ylim > 0; lighten colours instead of alpha (some renderers drop alpha). Plots must be as intuitive as the dial notebook's (bars with within faint / across solid; scatter with slope, r, p, n; session dots; per-animal markers).
- **Intuitive figures first;** explain every plot in plain language; results doc every round (question → method → result, S12 shape: one-paragraph summary, question, data/method table, results by part with figures, what it adds, caveats).
- Results to the server (`RESULTS_DIR` / `BASE_DATA_PATH`); thresholds registered in `FEF_v2/THRESHOLDS.json` before use (`snccgp_binding` registered this session); session as the unit; per-animal reporting; leave-one-session-out on headline correlations.
- Notebook = generator script (`analysis/build_*.py` → `analysis/notebooks/*.ipynb`), executed with `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=14400`; long runs in the background with a file monitor (zsh: use `find`, not globs on possibly-empty dirs). Preview SVGs with `fitz` (drops multi-line tick labels and alpha — renderer quirk, the SVG is fine).

## 4. Traps learned this session (do not repeat)

- Per-session quantile cuts pin % TI / % TD → always GLOBAL cuts pooled over sessions per index half.
- Same-trial TD "below chance" (0.395 / 0.466) is circularity; disjoint halves give TD ≈ chance in the mouse. Never test snCCGP against 0.5 (stimulus-preserving null 0.5065 / 0.5176).
- Fixed N must be equal across species (FEF min group = 4 → N = 15, 22 / 26 sessions); decoding cache file names must include the class proportions.
- gate-0 cache keys are 'mouse/date' (`sid.replace('_', '/', 1)`); FEF probe key = `session.replace('kendra_scrappy_', '') + '_' + probe`; bilateral probes pooled with a COL map; FEF ctx ∈ {1, 2}; hemifield RIGHT = {7, 0, 1}, LEFT = {3, 4, 5}.
- Mouse features are previous-trial normalized (drift-robust); conflict pre-stimulus windows are RAW dF/F (normalization would cancel tonic signals) → any pre-stimulus / block-structured context claim needs the held-out-block control.
- Bernardi's strict all-four-splits 2 × 2 CCGP is dragged below chance by the diagonal training pairs when a main effect dominates (FEF hemifield 0.41 vs 0.58 same-context; mouse TI context 0.34 vs 0.55) → headline = same-context splits, `ccgp4` in tables. Mean CCGP over all 35 dichotomies = 0.500 exactly. Per-session geometric-null 2 SD bar is stringent at N = 15 (0.70–0.79) → quote pooled tests.
- Convention refactor once left `save(fig, name)` calls → NameError; check every plot cell after a refactor. Rashbass backward step ≠ reversal (target at fovea).

## 5. Open items (in rough priority)

1. **Commit everything** (all notebooks, generators, docs, figures, THRESHOLDS.json, the FEF_v2 TI/TD model-DGI notebook) — tamper-evident registrations.
2. **Re-orient `PAPER_FIGURE_PLAN.md`** around the CPI correction and the unified dial (Fig 3 = the dial notebook; Fig 4 = binding + conflict; the geometry notebook = supplementary "in Bernardi's terms"); unify the mouse Fig-2 decoding numbers on one CV'd LinearSVC setting.
3. **FEF steady-state pursuit window (100–400 ms; binned epochs exist):** target on the movement side for both step directions → backward-step transfer should recover if position-bound. Also split-half calibration of the FEF DGI classes.
4. **Explain the binding notebook plainly** to Akhil when he returns to it.
5. Mouse alignment / 2 × 2 / continuum must be redone on ALL trials (correct-only was used) before any panel; Fig 3f's CI/CD arms were never window- or n-matched.
6. Coupling stays in Paper 2 (only the cheap mouse coupling-vs-alignment check if at all).
7. A dataset with within-session rule ADOPTION is where the hidden-rule / dial-movement questions can be answered; these sessions cannot.
