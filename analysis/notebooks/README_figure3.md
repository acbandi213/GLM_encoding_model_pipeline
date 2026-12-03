# Updated Figure 3 — README

Notebook: `analysis/notebooks/Updated_Figure_3.ipynb`. Environment: `runyan_lab_alignment`; needs the
mouse data drive (`ProcessedData`) and the FEF data drive (`model_results_v2`). Runs in about 3 min.
Shared classifier: `analysis/glm_classes.py` (also imported by `Updated_Figure_4.ipynb`).

## What the figure says

Figure 2 showed a population axis that transfers partly across contexts and whose weights correlate
only partly between contexts. Figure 3 asks which neurons carry which variable, with a per-neuron GLM:
responsiveness (FDE), fit quality on trial averages, and lesion-based classes. The choice class (mouse)
and the direction class (macaque) are the neuron groups Figure 4 uses.

## The classification rule (`glm_classes.classify`)

1. Unique contribution of each predictor group = full-model FDE − lesioned-model FDE, clipped at 0.
2. Raw groups summed into merged classes:
   * mouse: Kinematics (position, velocity), Audio (audio context, audio stim), Visual (visual context,
     visual stim), Choice (choice × position, turn onset), Outcome.
   * FEF: Direction (direction shared, direction task-diff, sustained × direction, catch-up ×
     direction), Movement (movement onset, go, sustained, delay), Kinematics (eye position, eye
     velocity, catch-up saccade), Target (target, stimulus offset, target jump), Context, Reward.
3. Dominant class = argmax; "Mixed" if the runner-up reaches 90% of the dominant; "unclassified" below
   the responsiveness threshold (mouse FDE > 0.10, FEF FDE > 0.05; `RESP_THR` in the setup cell).
4. Figure 4 group = choice / direction class, responsive, QC-passing (`glm_classes.group_neurons`).

Mouse model: unisensory fits with the full lesion set (`GLM_uni_results`, 39 registry sessions).
FEF model: base fits, 48 probes, 16 lesioned groups.

## FEF group change (2026-09-14)

Figure 4 previously defined FEF direction neurons by tuning recovery (QC, FDE > 0.05, model tuning r > 0.5
in both tasks). It now uses the lesion Direction class, the same rule as the mouse. The two overlap only
41% (Jaccard 0.18), but every Figure 4 FEF headline holds under the lesion class at FDE > 0.05 (TI vs TD
across 0.74 / 0.39; %TI dial slope +0.037 per 10 pct, r 0.56; CD dial r 0.61). At FDE > 0.10 the FEF
sample shrinks to 17 sessions with ≥ 15 neurons and the SVM dial loses significance, which is why the
FEF threshold stays at 0.05. Check script and table: `NHP_FEF/FEF_v2/results/fig4_fef_group_check.*`.

## Headline numbers (primary thresholds)

| | Mouse PPC | Macaque FEF |
|---|---|---|
| neurons (sessions / units, animals) | 60,495 (39 / 39, 7) | 37,331 (26 / 48, 2) |
| % responsive | 41.5 | 29.1 (34.9 of QC-passing) |
| median FDE / trial-avg R², responsive | 0.19 / 0.42 | 0.10 / 0.70 |
| classes (% of responsive) | Choice 33, Kinematics 28, Outcome 21, Mixed 8, Visual 7, Audio 4 | Context 42, Direction 27, Movement 15, Mixed 8, Kinematics 6, Target 1 |
| choice / direction class per session (mean ± SEM) | 31.4 ± 2.3% | 25.2 ± 1.9% (per probe) |
| Figure 4 group size | 8,187 | 1,123 |
| panel h: class decodes within / across (15 neurons) | 0.80 / 0.72, generalization index 0.77 | 0.78 / 0.57, index 0.26 |
| panel h: the same for neurons outside the class | 0.75 / 0.67 (both p < 0.001) | 0.69 / 0.55 (within p < 0.001, across p = 0.37) |
| relative CD weight of the class (supplement) | 1.39 | 2.13 |
| panel i examples (invariant / dependent) | IS-2-1L 2025-03-13 n1051 (snCCGP 0.88) / 2025-03-12 n617 (0.59) | 0139a rFEF n508 (0.80) / 0144a rFEF n48 (0.25) |

Panel i reads Figure 4's cached snCCGP tables (`_ti_td_snccgp_dial_cache/{mouse,fef}_raw_index.csv`), so Figure 4 must have been run first.

Points to state in the text: (1) in FEF the task-context predictor is the largest single class, it
absorbs block-level rate differences between saccade and pursuit; (2) in the mouse the visual and
auditory stimulus classes carry as much choice-axis weight as the choice class (relative weight 1.48 /
1.34 vs 1.39), because choice equals the instructed stimulus on correct trials; in FEF the direction
class stands alone (2.13 vs ≤ 1.5 for the rest).

## Panel h — class decoding

Size-matched subsets (`DEC_N` = 15 neurons, `DEC_DRAWS` = 10 random draws averaged) of every class, plus
"non-class" (responsive neurons outside the choice / direction class) and "random" (any responsive
neuron), decoded with Figure 2's primary convention: within context by 5-fold CV, across context with
the axis, threshold and sign frozen in the train context. FEF is restricted to WP1 QC units; probes use
Figure 2's trial gates and are averaged to sessions. A class needs 15 neurons in a session to contribute
and 5 sessions to get a bar, so FEF Target, Reward and Kinematics drop out.

The result: in both species the choice / direction class decodes its variable best within context
(mouse 0.80 vs 0.70–0.78 for every other class, all p ≤ 0.012; FEF 0.78 vs 0.66–0.73, p ≤ 0.001 against
Movement, Context, non-class and random). Across contexts the species part company: the mouse choice
class keeps most of it (0.72, index 0.77, above every other class), while the FEF direction class falls
to 0.57 and is not distinguishable from the non-class pool (0.55, p = 0.37) or from random (p = 0.96).
That is Figure 2's species difference localised to a labelled group of neurons, and it is the reason
Figure 4 goes inside the class: the class average hides neurons that generalize and neurons that reverse.

## Panel a schematic

The hand-drawn mouse Figure 1 schematic has no code in the repo; the panel is rebuilt in matplotlib on the
same four-column layout, following the FEF script `wp4_glm_schematic.py`. Left-column traces are
stylised (not data); the right column is real held-out data from the example choice / direction neuron.

## Example selection

Main figure (panel c and the schematic's right column): choice (mouse) and direction (FEF) neurons only,
three per species, chosen by rule from the top decile of fit quality: among responsive, QC-passing class
members whose choice / direction groups supply ≥ 70% of their unique ΔFDE (`EXAMPLE_MIN_CLASS_FRAC`),
the neurons whose held-out trial-averaged R² is closest to the 95th, 90th and 85th percentile of the
class (`EXAMPLE_R2_PCTLS`). FEF examples are drawn from Monkey S (`EXAMPLE_ANIMAL`). Panel d shows the
full R² distribution per class so the examples can be placed. Chosen: mouse IS-2-1L 2025-03-26 n1035
(R² 0.81), 2025-04-09 n1357 (0.77), 2025-04-08 n445 (0.73); FEF 0136a rFEF n61 (0.92), 0143a rFEF n196
(0.90), 0158a rFEF n1412 (0.88). The purity criterion shrinks the pools to 2,276 mouse and 93 FEF neurons.

Supplement (`figS3_examples_typical_*.svg`): one *typical* neuron per class, the responsive QC-passing
neuron whose FDE is closest to the class's 75th percentile (`EXAMPLE_PCTL`). FEF Context neurons have
per-context FDE 0 by construction (the predictor is constant within a task).

Mouse traces are the GLM target (scaled, smoothed dF/F) trialised on the Figure 2 axis; FEF traces are
counts and predicted rate in 40 ms bins aligned to the movement onset recovered from the design's
movement kernel.

## File map (`figures/updated_figure_3/`)

| file | content |
|---|---|
| `fig3_a_{mouse,fef}.svg` | model schematics in the layout of the mouse Figure 1 / `NHP_FEF/FEF_v2/scripts/wp4_glm_schematic.py`: stylised behavioural variables grouped by basis, raised-cosine bases, weights → Σ, and 10 s of held-out observed vs model activity of the panel-c choice / direction example with per-context FDE (FEF: held-out trials concatenated, observed rate smoothed σ = 2 bins) |
| `fig3_b_*.svg` | FDE distribution with threshold, % responsive per animal |
| `fig3_c_*.svg` | three choice / direction example neurons with fits |
| `fig3_d_*.svg` | fit quality by class |
| `fig3_e_*.svg` | lesion ΔFDE heatmap |
| `fig3_f_*.svg` | class fractions per animal |
| `fig3_h_class_decoding_{mouse,fef,both}.svg`, `.csv` | what each class decodes, within and across context (size-matched subsets of 15 neurons, Figure 2 decoder) |
| `fig3_i_examples_TI_TD_{mouse,fef,both}.svg` | one context-invariant and one context-dependent choice / direction neuron per species, picked from Figure 4's snCCGP cache (95th / 5th percentile among class neurons with single-neuron within accuracy ≥ 0.7) |
| `figS3_cd_weight_share_both.svg`, `figS3_cd_weight_by_class_*.svg` | the class's share of the Figure 2 CD weight (supplement) |
| `figS3_subset_size_sweep.svg`, `.csv` | panel h repeated for subsets of 8 to 30 neurons |
| `figS3_cpi_*.svg` | CPI and CI / CD (supplement) |
| `figS3_examples_typical_*.svg` | one typical neuron per class with its fit |
| `figS3_fef_gate_vs_lesion.svg` | lesion class of the earlier FEF tuning gate |
| `figS3_threshold_sensitivity.svg/.csv` | class fractions vs threshold |
| `fig3_per_neuron_{mouse,fef}.csv`, `fig3_per_session.csv`, `fig3_per_animal.csv`, `fig3_summary_numbers.csv` | tables |
