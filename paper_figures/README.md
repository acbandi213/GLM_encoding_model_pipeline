# paper_figures

One standalone notebook per figure of the current draft (`Generalization_main_figures_v4.ai`, `Generalization_supp_figures_v4.ai`,
2026-10-21), one cell per panel, the plotting function defined inside the cell so a panel can be changed on its own. Mouse and monkey
versions of the same panel share one cell (the function is called once per species). Nothing in `analysis/notebooks/` or
`analysis/paper/` was changed: every notebook `%run`s the existing setup script for its data and keeps only the plotting code here.

| notebook | panels from code | data / setup | runtime (cached) |
|---|---|---|---|
| `00_data_build.ipynb` | none: builds the aligned mouse data store every figure reads (`windows.py` defines every window) | `neural_activity_windows_dff.npz`, trial tables → `ProcessedData/_paper_data_store/` | ~5 min |
| `figure_1.ipynb` | none (a–d are schematics) | — | — |
| `figure_2.ipynb` | c–j | `analysis/paper/setup_fig2.py` | ~10 min |
| `figure_3.ipynb` | c–g | `setup_glm.py` + `setup_population.py`; GLM refits cached in `analysis/notebooks/example_neurons_cache/` | ~15 min |
| `figure_4.ipynb` | e–j, k–p (a–d schematics) | `analysis/sandbox/sandbox.py` on `setup_population.py`, **full** setting | minutes once the cache exists |
| `figure_5.ipynb` | b–g (multitask RNN; a is a schematic) | stored multitask-RNN results in `multitask_ti_td/results/q1/q1_relu_shared/` (no training) | ~15 s |
| `figure_s1.ipynb` | a–g (mouse d′ computed in the notebook, not on the page) | `analysis/behavior_supp/metrics.py` | ~1 min |
| `figure_s2.ipynb` | a–h | `setup_fig2.py` (time-resolved, population-size, error-trial and task-axis decoders recomputed) | ~15 min |
| `figure_s3.ipynb` | a–j (mouse a–e, monkey f–j) | `setup_glm.py` | ~15 min |
| `figure_s4.ipynb` | a–l (mouse a–f, monkey g–l) | same sandbox cache and the same sessions as Figure 4; d, j = `sb.td_pref_task` (TD-only decoder, preferred vs non-preferred task) | minutes |
| `figure_s5.ipynb` | b, c (a is a schematic) | same sandbox cache and the same sessions as Figure 4 (lesions) | ~30 min first run |
| `figure_s6.ipynb` | b–e (a is a schematic) | `setup_switch.py` (decoders cached in `_updated_figure5_v2_cache`) | ~2 min |
| `figure_s7.ipynb` | a–h (RNN 1, supplement to Figure 5: robustness) | `multitask_ti_td/ed_compute.py` → `multitask_ti_td/ed_cache/` (no training; ~15 min CPU + ~3 min GPU if the cache is missing) | ~1 min (cached) |
| `figure_s8.ipynb` | a–f (RNN 2: what TI / TD units do; a–f were i–n of the single-page v4 figure) | same cache as Figure S7 | ~1 min (cached) |

**Extra figures** (not supplementary figures and not in Supplementary Table 1; each keeps its notebook, its `figures/<name>/` folder,
its layout and its own `tables/<name>.csv`):

| notebook | panels from code | data / setup | runtime (cached) |
|---|---|---|---|
| `extra_noise_correlations.ipynb` (v4 Figure S6) | a, b | `setup_coupling.py` + `ti_td_noise_corr.py` (residuals of the stored GLMs, nothing fitted) | ~10 min first run |
| `extra_analysis_windows.ipynb` (v5 Figure S9) | a–e (new in v5: the mouse result in every analysis window) | sandbox on `setup_population.py`, one cache per window, **full** setting | ~1 h first run |
| `extra_pursuit_step.ipynb` (Figure S10) | b–g (a is a schematic; new: monkey forward- vs backward-step pursuit trials, monkey S) | `setup_step.py` on the sandbox, **full** setting; cached in `ProcessedData/_paper_step_cache/` | ~20 min first run |
| `extra_cross_species_index.ipynb` (new, not numbered) | a–e (mouse and monkey choice neurons pooled on one index; TI / TD = top / bottom 20 % of the pooled neurons, applied to each species; a controls panel is kept in the notebook but not on the page) | `analysis/sandbox/shared_index.py` on the Figure 4 sandbox label cache, **full** setting; layout written by hand (no .ai page) | minutes once the Figure 4 cache exists |

**Numbering (2026-10-26).** Supplementary figures are S1 behaviour, S2 population decoding, S3 GLM, S4 within-task readouts,
S5 lesion readouts, S6 conflict task (v4 S7), S7 RNN 1 and S8 RNN 2 (v4 S8 split: a–h robustness, i–n → a–f what the units do).
v4 S6 (noise correlations), S9 and S10 are now the extra figures below. Panel names in Supplementary Table 1 follow the new numbering;
`tables/build_supp_table.py` maps them back onto v1's numbering for its P-value cross-check. The v4 .ai and the legend .docx still use the
old numbering until they are updated.

**v4 → v5 (2026-10-22): one mouse window.** Until v4 the mouse index and every Figure 3/4/S4–S7 readout averaged `fig3f` (trial frames
0–59 + the 2 s before turn onset + ~1 s after it), while Figure 2 and the text used −2 to −1 s before turn onset. From v5 every mouse
analysis uses **−2 to −1 s before turn onset** (`windows.PAPER_WINDOW = 'pre_2_1'`), built once by `00_data_build.ipynb`. The setup scripts
(`setup_population.py`, `setup_switch.py`, `ti_td_noise_corr.py`, the sandbox) take the window as a setting whose default is still the legacy
`fig3f`, so old caches keep their names (sandbox full setting: labels `21d052f8` / readouts `447cc4c5` = v4; `066f0f72` / `ed8664c1` = v5).
Figures 1, 2, S1–S3 and every monkey number are unchanged. The v4 outputs of the rerun figures are in `figures/old/v4_fig3f_window/`.
`extra_analysis_windows` (new) shows the mouse result in seven windows; Figure S7 g is re-targeted to the new data values without rerunning a network
(`ed_compute.panel_g_retarget`).

**Full-page figures.** The last cell of each notebook calls `figure_layout.assemble('<figure>')`, which places the panel SVGs on a
612 × 792 pt page laid out like the v4 .ai page (`layouts/<figure>.json`, extracted once by `layouts/extract_layouts.py` and editable by
hand), draws the panel letters and section dividers, and leaves a dashed box where an Illustrator schematic goes (or embeds
`<schematic_dir>/<letter>.svg`). Output: `figures/<figure>/<figure>_full.svg`, text kept as text. A panel is drawn at the .ai's scale
unless that is within ±12 % of 1.0 (Figure S4 comes out at ~0.85 because its .ai slots are narrower than the notebook panels); panels
drawn at their .ai size (below) are always placed 1:1.

**Panels at their .ai size (2026-10-26).** A converted figure draws every panel at its printed size. `layouts/extract_layouts.py --axes
<figure>` finds each panel's plot areas on the .ai page and writes them, with a canvas (plot areas + 34 / 10 / 16 / 24 pt left / right / top /
bottom; Figure 4 used 30 / 8 / 8 / 22; per-panel `"margins"` in the JSON or `CANVAS_MARGINS` override it), into the layout JSON. Run it on
the *old* panel SVGs: it maps the notebook's axes onto the page with the old placement and lets the .ai win wherever the .ai shows a plot area
(a left and a bottom axis line meeting in a corner), carrying a changed height / width to the other axes of the same row / column. Already
converted panels are left alone (delete their `"axes"` to redo one). In the notebook, either build the figure with
`fig, ax = panel_fig('<figure>', '<letter>')` (Figure 4), or keep the existing subplot code and call `fit_panel(fig, '<figure>', '<letter>')`
just before `savefig` (every other figure): it resizes the figure to the canvas and moves the axes onto the .ai plot areas (matched in reading
order; figure-level text and lines move with them). Either way, save **without** `bbox_inches='tight'`; `assemble` places these `"fixed"`
parts at scale 1.0. Text sizes come from the type scale in `paper_style.py` (`FS_TICK` 5, `FS_LABEL` 6, `FS_TITLE` 6, `FS_LEGEND` 5,
`FS_ANNOT` 5 pt; nothing below `FS_MIN` = 5 pt, math-text subscripts included), ticks 2.5 pt × 0.6 pt, axis lines 0.6 pt, math text in Arial;
every setup cell calls `apply_style()` after its setup script (the setups set their own rcParams). `python check_figures.py <figure>
[--render]` checks a figure's panels: scale, canvas size, plot areas vs the .ai (± 1 pt), text size and font, tick / spine widths, text
running into a neighbouring panel or a panel letter; `--render` writes `figures/<figure>/check/<figure>_vs_ai.png` (.ai page | assembled page).

A panel made of several SVGs (Figure 5 b, S6 e) has a slot per part (`"axes"` / `"canvas"` on the part): `fit_panel(fig, figure, letter,
part=<index or piece of the file name>)`. Plot areas the corner finder cannot see (pies, axes without spines, hidden backgrounds) are set
by hand with `extract_layouts.set_axes(figure, letter, rects, part=None, margins=None)`; Figure 3 c, Figure 5 c, S3 and S6 e were set that
way. S3 a, f (the GLM schematic) are drawn straight in page pt over their .ai content box (`panel_fig` + one axes with 1 unit = 1 pt).

Converted: every figure with an .ai page (Figures 2–5, S1–S6, extra_noise_correlations) except Figure 5 b's example column, which keeps its tight bbox (no axes to
place). Type scale only (layout unchanged): S7 and S8 (each one whole-page SVG drawn by the notebook in mm, layout written by
`extract_layouts.whole_layout`), extra_analysis_windows and extra_pursuit_step (no .ai page).
Matched to the .ai page on 2026-10-26 (the .ai had dropped them): no threshold line / % correct text in Figure 2 d, h; no section
headers in the RNN figures; no title on S3 e, j; S3 c, h laid out tasks × neurons; S6 e has Train / Test titles.

**v3 → v4 (2026-10-22).** v3 Figures 4 and 5 merged into `figure_4` (v3 5 g, k lesions → `figure_s5`); `figure_rnn` → `figure_5`;
v3 Figure 6 → `figure_s6`; v3 S5 → `figure_s7`; `figure_s_rnn_multitask` → `figure_s8`; S1, S3 and S4 relettered; S4 c, i are new.
The v3 notebooks are in `old/` and the v3 outputs in `figures/old/`.

Outputs: `figures/figure_<n>/fig<n>_<panel>_<content>_<species>.svg`, SVG only, saved at `dpi=800`, text kept as text. (`setup_glm.py` also drops its
`per_neuron_*.csv` tables into the Figure 3 and S3 folders.) Run a notebook from this folder, or headless:

    cd paper_figures && jupyter nbconvert --to notebook --execute figure_2.ipynb --output /tmp/figure_2_run.ipynb

## Colours (`paper_style.py`)

`from paper_style import *` after the setup script. Task 1 (mouse visual, monkey saccade) is pink `TASK1 = #EC008C`, task 2
(audio, pursuit) green `TASK2 = #006838`, everywhere including the Figure S3 schematics (the old code had audio in blue).
Left / Right choices are matplotlib `blue` / `red` (`C_LEFT`, `C_RIGHT`); TI / TD / Int `#1E86B5` / `#111111` / `#BBBBBB`
(`CLS_COL`); random draws `#D9B449`; the conflict task `#F26522`. The .ai files are CMYK documents, so the same colours read
back there as `#EB098D`, `#0E6938`, `#ED1C24`, `#2E3192`: those are CMYK round trips of the values above, not different colours.

## Where the panels differ from the v4 .ai

* **Figures 4, S4, S5 run at the full setting** (10 trial splits, 5 / 10 draws per population, 50 per random lesion; sandbox
  settings hash `447cc4c5`). The .ai panels were drawn from the sandbox's fast mode (2 splits, hash `188d546b`), so the printed
  slopes, r and p values shift slightly (e.g. Figure 4 f: slope −0.137, r = −0.61 instead of −0.123, −0.55). Class sizes are the
  same (TD / TI = bottom / top 20 %: 1,638 / 1,638 mouse, 225 / 225 monkey).
* **Figure S4 a, g**: at the full setting the mouse % TD vs within-task slope is −0.085 (r = −0.46, p = 0.005; .ai −0.068, −0.36,
  0.028) and the monkey one +0.033 (r = 0.30, p = 0.18; .ai +0.041, 0.36, 0.11); the other S4 panels move by ≤ 0.005.
* **Figures 4, S4 and S5: one session set, floor of 4 (2026-11-10).** Every decoding panel of the three figures uses the sessions that enter
  the three-point panels, i.e. at least 4 TI and 4 TD neurons on a trial half (`min_units=4`, was 6; `sb.common_sessions`): 35 mouse
  and 18 monkey sessions (15 S + 3 Y; at a floor of 6 the monkey set was 15 with a single monkey Y session). The histograms (Fig. 4 e, k)
  still show every choice neuron. The numbers quoted in the two bullets above are from before this change (floor 6, no common set).
  Figure S5 went from 37 mouse / 21 monkey sessions to the same 35 / 18 (all lesion effects keep sign and significance).
  figure_s3 / extra_analysis_windows still use `min_units=6`.
* **Figure S4 c, i, d, j (reorganised 2026-11-10).** The behaviour panels (% TI vs behavioural accuracy, old c / i) are removed; the
  within-task three-point panels moved from d / j to c / i; d / j are new: the TD-only decoder scored separately in the TD neurons'
  preferred and non-preferred task. Preferred task of a TD neuron = the task with its higher cross-validated single-neuron choice
  accuracy on the label half of the trials (ties → larger |d′|); all TD neurons sharing a preferred task form one decoder on the
  other half. The .ai page still has the old c / i / d / j panels.
* **Figure S6 and extra_noise_correlations use the 20 % tails** (bottom / top 20 % of the index), the same definition as Figures 4, S4 and S5.
  extra_noise_correlations shows noise correlations for both species (`<species>_five_tails20.pkl`, no fitting). Figure S6 uses the switch decoders
  recomputed into `_updated_figure5_v2_cache/tails20/`.
* **Figure S5 b, c**: the lesion panel is drawn with only random / TI / TD and only within, across, XOR.
* **Figure S3 b, g**: the FEF counts are the QC-passing units (11,878 fitted, 35 % responsive); the .ai still shows the pre-QC
  numbers (37,331, 29 %). The per-session task-1 vs task-2 FDE scatter was rebuilt from the per-neuron tables (mean FDE of the
  responsive neurons per session, paired test over sessions; mouse p = 0.161 vs 0.163 in the .ai).
* **Figure S3 a, f** schematics colour the audio / pursuit context green instead of blue.
* **Figure 3 d, f**: the first column is titled "Neural activity"; **e, g** columns are titled "Neuron 1–4".
* **Figure S6 c**: the legend is omitted (as in the .ai); the class counts are printed.
