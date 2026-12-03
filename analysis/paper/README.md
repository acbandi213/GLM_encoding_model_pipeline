# Paper figure notebooks

One notebook per figure of the current layout (`Paper_figures_reframe`, 6 main + 5 supplement), in
`analysis/notebooks/`. Each cell block is one panel, in figure order, under a header like
`## Fig3 g, h · snCCGP histogram …` that names the output file(s).

| notebook | figure | shared setup |
|---|---|---|
| `Fig1_tasks_behavior` | 1 e, f (a–d, g are Illustrator schematics) | — |
| `Fig2_population_generalization` | 2 a–h | `setup_fig2.py` |
| `Fig3_graded_invariance` | 3 a–c · 3 d–j | `setup_glm.py` · `setup_population.py` |
| `Fig4_composition` | 4 a–f | `setup_population.py` |
| `Fig5_coupling` | 5 a–f (ΔFDE, noise correlation, coupling weight; mouse + monkey) | `setup_coupling.py` |
| `Fig6_rule_switch` | 6 b–g (a is a schematic) | `setup_switch.py` |
| `Fig7_choice_xor_task_lesions` | 7 c–f (a, b are schematics): choice within / across, XOR and task from all choice neurons; random / TI / Int / TD lesions as change and as raw accuracy; task-type controls. Figure number provisional | `setup_population.py` |
| `FigS1_population_generalization_supp` | S1 (time-resolved, FEF 90°/270°, 8-direction SVM) | `setup_fig2.py` |
| `FigS2_glm_encoding_model` | S2 (schematics, responsiveness, example fits) | `setup_glm.py` |
| `FigS3_composition_controls` | S3 (% TD dial, % TI vs behaviour, within-task controls) | `setup_population.py` |
| `FigS4_rule_switch_supp` | S4 (uni vs conflict snCCGP, conflict-only neurons; supplement to Figure 6) | `setup_switch.py` |
| `FigS5_coupling_supp` | S5 (coupling scatters, graded index, controls; supplement to Figure 5) | `setup_coupling.py` |

## How it fits together

* **Shared setup scripts** (`analysis/paper/setup_*.py`) hold everything more than one figure needs: loaders, the
  neuron population, TI / Int / TD labels, decoders, plot style. A notebook's first cell defines `fig_dir` and runs
  them with `%run -i ../paper/setup_x.py`, so the names land in the notebook exactly as when those cells sat at the
  top of the working notebook. **`setup_population.py` is the only place that decides who is a choice / direction
  neuron and who is TI / TD** (Figures 3, 4, S3); it prints and asserts the neuron-accounting table
  (`figures/supplement/neuron_accounting_species_step_count.csv`).
* **Outputs** go to `figures/paper/<Fig>/` under content-based names (`snccgp_hist_neurons_cls_fef.svg`, not
  `fig3_h.svg`), so a panel keeps its file when the layout changes.
* **`PANEL_MANIFEST.csv`** maps figure + panel letter → panel id → notebook → output file → the working-notebook
  cell it came from, with a verification status. **When the layout changes: edit the letters in the manifest and move
  the cell block; the code and file names stay.**
* **Caches** are the ones the working notebooks built (`{BASE_DATA_PATH}/_ti_td_snccgp_dial_cache`,
  `_updated_figure5_v2_cache`, …), so numbers are identical and most notebooks run in seconds to minutes.

## Verifying

    python analysis/paper/verify_against_reference.py

compares every SVG (all text in the panel: labels, n, slope, r, p; and the number of drawn paths) and CSV in
`figures/paper/` with the file the working notebook produced, writes `VERIFICATION.csv` and fills the manifest's
`status` column.

## Provenance

`build_paper_notebooks.py` assembled the notebooks on 2026-09-20 by transplanting cells verbatim from
`Updated_Figure_2–5`, `Figure_1_analysis_plots` and FEF_v2 `WP3_cross_task_decoding_plots` (now in
`analysis/notebooks/old/`). Its `EDITS` block lists the only changes: repo root resolved from the script path,
`fig_dir` supplied by the notebook, content-based output names, `cd_decode`/`pstr` of the GLM notebook renamed
`class_cd_decode`/`pstr_glm` (they collided with the snCCGP helpers inside Fig3), the `THRESHOLDS.json` write-back
dropped from the Figure-5 setup, and the Figure-5 working dict `E` built before the cells that use it. The Fig*
notebooks are now the working copies — edit them directly; re-running the builder would overwrite them.

Notebooks are committed without outputs (`strip_nb_outputs.py`, see its docstring for the one-time git config).
