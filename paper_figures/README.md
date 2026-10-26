# paper_figures

One standalone notebook per figure of the current draft (`Generalization_main_figures_v4.ai`, `Generalization_supp_figures_v4.ai`,
2026-10-21), one cell per panel, the plotting function defined inside the cell so a panel can be changed on its own. Mouse and macaque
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
| `figure_s1.ipynb` | a–h | `analysis/behavior_supp/metrics.py` | ~1 min |
| `figure_s2.ipynb` | a–h | `setup_fig2.py` (time-resolved, population-size, error-trial and task-axis decoders recomputed) | ~15 min |
| `figure_s3.ipynb` | a–j (mouse a–e, macaque f–j) | `setup_glm.py` | ~15 min |
| `figure_s4.ipynb` | a–l (mouse a–f, macaque g–l) | same sandbox cache as Figure 4; c, i add `analysis/behavior_supp/metrics.py` | minutes |
| `figure_s5.ipynb` | b, c (a is a schematic) | same sandbox cache as Figure 4 (lesions) | ~30 min first run |
| `figure_s6.ipynb` | a, b | `setup_coupling.py` + `ti_td_noise_corr.py` (residuals of the stored GLMs, nothing fitted) | ~10 min first run |
| `figure_s7.ipynb` | b–e (a is a schematic) | `setup_switch.py` (decoders cached in `_updated_figure5_v2_cache`) | ~2 min |
| `figure_s8.ipynb` | a–n (supplement to Figure 5: robustness, what TI / TD units do) | `multitask_ti_td/ed_compute.py` → `multitask_ti_td/ed_cache/` (no training; ~15 min CPU + ~3 min GPU if the cache is missing) | ~1 min (cached) |
| `figure_s9.ipynb` | a–e (new in v5: the mouse result in every analysis window) | sandbox on `setup_population.py`, one cache per window, **full** setting | ~1 h first run |
| `figure_s10.ipynb` | b–g (a is a schematic; new: macaque forward- vs backward-step pursuit trials, monkey S) | `setup_step.py` on the sandbox, **full** setting; cached in `ProcessedData/_paper_step_cache/` | ~20 min first run |

**v4 → v5 (2026-10-22): one mouse window.** Until v4 the mouse index and every Figure 3/4/S4–S7 readout averaged `fig3f` (trial frames
0–59 + the 2 s before turn onset + ~1 s after it), while Figure 2 and the text used −2 to −1 s before turn onset. From v5 every mouse
analysis uses **−2 to −1 s before turn onset** (`windows.PAPER_WINDOW = 'pre_2_1'`), built once by `00_data_build.ipynb`. The setup scripts
(`setup_population.py`, `setup_switch.py`, `ti_td_noise_corr.py`, the sandbox) take the window as a setting whose default is still the legacy
`fig3f`, so old caches keep their names (sandbox full setting: labels `21d052f8` / readouts `447cc4c5` = v4; `066f0f72` / `ed8664c1` = v5).
Figures 1, 2, S1–S3 and every macaque number are unchanged. The v4 outputs of the rerun figures are in `figures/old/v4_fig3f_window/`.
Figure S9 (new) shows the mouse result in seven windows; Figure S8 g is re-targeted to the new data values without rerunning a network
(`ed_compute.panel_g_retarget`).

**Full-page figures.** The last cell of each notebook calls `figure_layout.assemble('<figure>')`, which places the panel SVGs on a
612 × 792 pt page laid out like the v4 .ai page (`layouts/<figure>.json`, extracted once by `layouts/extract_layouts.py` and editable by
hand), draws the panel letters and section dividers, and leaves a dashed box where an Illustrator schematic goes (or embeds
`<schematic_dir>/<letter>.svg`). Output: `figures/<figure>/<figure>_full.svg`, text kept as text. A panel is drawn at the .ai's scale
unless that is within ±12 % of 1.0; Figures 4 and S4 come out at ~0.85 because their .ai slots are narrower than the notebook panels.

**v3 → v4 (2026-10-22).** v3 Figures 4 and 5 merged into `figure_4` (v3 5 g, k lesions → `figure_s5`); `figure_rnn` → `figure_5`;
v3 Figure 6 → `figure_s6`; v3 S5 → `figure_s7`; `figure_s_rnn_multitask` → `figure_s8`; S1, S3 and S4 relettered; S4 c, i are new.
The v3 notebooks are in `old/` and the v3 outputs in `figures/old/`.

Outputs: `figures/figure_<n>/fig<n>_<panel>_<content>_<species>.svg`, SVG only, saved at `dpi=800`, text kept as text. (`setup_glm.py` also drops its
`per_neuron_*.csv` tables into the Figure 3 and S3 folders.) Run a notebook from this folder, or headless:

    cd paper_figures && jupyter nbconvert --to notebook --execute figure_2.ipynb --output /tmp/figure_2_run.ipynb

## Colours (`paper_style.py`)

`from paper_style import *` after the setup script. Task 1 (mouse visual, macaque saccade) is pink `TASK1 = #EC008C`, task 2
(audio, pursuit) green `TASK2 = #006838`, everywhere including the Figure S3 schematics (the old code had audio in blue).
Left / Right choices are matplotlib `blue` / `red` (`C_LEFT`, `C_RIGHT`); TI / TD / Int `#1E86B5` / `#111111` / `#BBBBBB`
(`CLS_COL`); random draws `#D9B449`; the conflict task `#F26522`. The .ai files are CMYK documents, so the same colours read
back there as `#EB098D`, `#0E6938`, `#ED1C24`, `#2E3192`: those are CMYK round trips of the values above, not different colours.

## Where the panels differ from the v4 .ai

* **Figures 4, S4, S5 run at the full setting** (10 trial splits, 5 / 10 draws per population, 50 per random lesion; sandbox
  settings hash `447cc4c5`). The .ai panels were drawn from the sandbox's fast mode (2 splits, hash `188d546b`), so the printed
  slopes, r and p values shift slightly (e.g. Figure 4 f: slope −0.137, r = −0.61 instead of −0.123, −0.55). Class sizes are the
  same (TD / TI = bottom / top 20 %: 1,638 / 1,638 mouse, 225 / 225 macaque).
* **Figure S4 a, g**: at the full setting the mouse % TD vs within-task slope is −0.085 (r = −0.46, p = 0.005; .ai −0.068, −0.36,
  0.028) and the macaque one +0.033 (r = 0.30, p = 0.18; .ai +0.041, 0.36, 0.11); the other S4 panels move by ≤ 0.005.
* **Figure S4 c, i** (new): behavioural accuracy = % correct averaged over the two tasks from `analysis/behavior_supp/metrics.py`
  (identical to `setup_population`'s `BEH`); % TI over every choice neuron with labels from all trials (`x_from='all'`). Mouse
  r = +0.41, p = 0.009 (n = 39); macaque r = +0.50, p = 0.009 (n = 26). The .ai values (+0.36 / +0.69) came from the old fast-mode
  fixed-size subsets; `x_from='half'` (the held-out neuron-half % TI of panels a / b) gives +0.39 / +0.65.
* **Figures S6 and S7 use the 20 % tails** (bottom / top 20 % of the index), the same definition as Figures 4, S4 and S5. Figure S6
  shows noise correlations for both species (`<species>_five_tails20.pkl`, no fitting). Figure S7 uses the switch decoders
  recomputed into `_updated_figure5_v2_cache/tails20/`.
* **Figure S5 b, c**: the lesion panel is drawn with only random / TI / TD and only within, across, XOR.
* **Figure S3 b, g**: the FEF counts are the QC-passing units (11,878 fitted, 35 % responsive); the .ai still shows the pre-QC
  numbers (37,331, 29 %). The per-session task-1 vs task-2 FDE scatter was rebuilt from the per-neuron tables (mean FDE of the
  responsive neurons per session, paired test over sessions; mouse p = 0.161 vs 0.163 in the .ai).
* **Figure S3 a, f** schematics colour the audio / pursuit context green instead of blue.
* **Figure 3 d, f**: the first column is titled "Neural activity"; **e, g** columns are titled "Neuron 1–4".
* **Figure S7 c**: the legend is omitted (as in the .ai); the class counts are printed.
