# Mouse window moved to −2 to −1 s before turn onset (v5, 2026-10-22)

Every mouse analysis — the index, the TI / Int / TD labels and every readout — now uses −2 to −1 s before turn onset. That is the Fig. 2 window, and the one the text describes. Figs 1, 2, S1–S3 and every macaque number are unchanged; the macaque numbers came out identical in the rerun.

Nothing is committed. The v4 outputs of the rerun figures are in `paper_figures/figures/old/v4_fig3f_window/` (panels and statistics tables).

## What was built
- **`paper_figures/windows.py`** is the only definition of a window:
  - `PAPER_WINDOW = 'pre_2_1'`;
  - `LEGACY_WINDOW = 'fig3f'`;
  - five more windows for the grid.
- **`paper_figures/00_data_build.ipynb`** writes `ProcessedData/_paper_data_store/`:
  - the 39 unisensory sessions in every window, plus running speed;
  - the 12 conflict pairs in the paper window;
  - a manifest.

  It checks that the legacy window reproduces `gate0_epoch_cache.pkl` and `pairs_epochs.pkl` exactly (0 difference in all 39 sessions and all 24 recordings).
- **Window setting.** `setup_population.py`, `setup_switch.py`, `ti_td_noise_corr.py` and `sandbox.py` take the window as a setting.
  - The default stays `fig3f`, so every old cache keeps its name. Sandbox hashes: `21d052f8` / `447cc4c5` = v4, `066f0f72` / `ed8664c1` = v5.
  - The sandbox refuses to run if `settings(window=)` and `init(window=)` disagree.
- **Paper notebooks.** `figure_3`, `4`, `s4`, `s5`, `s6` and `s7` pass `PAPER_WINDOW`.
- **Fig. S8 g** is re-targeted to the new data values with the same network sweep; no network is rerun (`ed_compute.panel_g_retarget`).
- **New `figure_s9.ipynb`** (ED 9) shows the mouse result in 7 windows.
- **Full-page SVGs.** Every notebook now ends with `figure_layout.assemble('<figure>')`, which writes `figures/<figure>/<figure>_full.svg`.

## What changed in the numbers (mouse; full setting)

| result | v4 (`fig3f`) | v5 (−2 to −1 s) | significance |
|---|---|---|---|
| Fig. 4h across-task TD / random / TI | 0.539 / 0.790 / 0.905 | **0.499 / 0.738 / 0.847** | unchanged (all P ≤ 1.2e-10) |
| Fig. 4f % TD vs across | −0.137 / 10 %, r = −0.61 | −0.111 / 10 %, r = −0.55, P = 4.3e-4 | unchanged |
| Fig. 4g % TI vs across | +0.090 / 10 %, r = +0.69 | +0.081 / 10 %, r = +0.68 | unchanged |
| Fig. 4i,j sweep slopes | −0.020 / +0.022 per 10 % | −0.019 / +0.020 | unchanged |
| ED 5 removal, across: −TI / −TD vs random | −0.076 / +0.019 | −0.091 / +0.029 | unchanged (both larger) |
| ED 5 removal, XOR: −TD vs random | −0.014 | −0.014 | unchanged |
| **ED 4a % TD vs within-task** | r = −0.46, P = 0.0045 | **r = −0.29, P = 0.079** | **now not significant** |
| **ED 4c % TI vs behavioural accuracy** | r = +0.41, P = 0.0089 | **r = +0.11, P = 0.49** | **now not significant** |
| ED 6a TI targets: TI same vs TD same / control | 0.128 vs 0.036 / 0.012 | 0.082 vs 0.034 / 0.010 | unchanged |
| **ED 6a TD targets: TD same vs TI same** | 0.034 vs 0.040 (TI same larger), P = 0.0087 | **0.050 vs 0.037 (TD same larger), P = 0.0029** | **still significant, direction reversed** |
| ED 7c uni index vs conflict index | ρ = 0.53 | ρ = 0.42 | unchanged |
| ED 7d frozen decoder TI vs TD (both directions) | P = 0.0156 (7 pairs) | P = 0.0078 (8 pairs) | unchanged |
| ED 7e TI before vs after switch | P = 0.47 | P = 0.078 | ns, but closer |

Two further changes:
- **The TD-only readout is now exactly at chance** (0.499). The mouse TD story becomes "does not transfer", not "barely transfers". Any text that quotes 0.54 needs updating (S8 g now prints 0.50).
- **Neuron sets change.** Only 42 % of the v4 TD neurons are TD in v5 (49 % of TI; index ρ = 0.42). Example neurons (Fig. 3e), the noise-correlation sets and the switch-figure sets are different neurons now.

## ED 9 (new): the result in every window (39 sessions, full setting)

| window | TD-only | random | TI-only | TD retained | running alone, across |
|---|---|---|---|---|---|
| cue (+1 to +3.8 s after trial start) | 0.525 | 0.604 | 0.683 | 0.20 | 0.741 |
| v1–v4 (`fig3f`) | 0.539 | 0.790 | 0.905 | 0.29 | 0.879 |
| −3 to 0 s | 0.513 | 0.793 | 0.902 | 0.16 | 0.952 |
| **−2 to −1 s (paper)** | **0.499** | **0.738** | **0.847** | **0.09** | **0.927** |
| 1 s before turn entry | 0.504 | 0.712 | 0.821 | 0.15 | 0.895 |
| −1 to 0 s | 0.522 | 0.838 | 0.932 | 0.20 | 0.968 |
| 0 to +1 s after arrival | 0.567 | 0.862 | 0.950 | 0.37 | 0.821 |

TI > random > TD holds in every window (all P ≤ 1.9e-9, n = 34–35). The population of all choice neurons decodes the choice across tasks at 0.830 in the paper window. **Lateral running speed alone gives 0.927 there**, and running beats the neurons in every window before arrival. The window change does not address that reviewer risk. It needs a running-regressed or running-matched readout (planned for Stage 5).

## Layout notes
- **Figs 4 and S4** panels are placed at about 0.85 scale, because the v4 .ai slots are narrower than the notebook panels; their fonts end up around 6 pt. Either shrink the notebook `PANEL_SIZE` or widen the slots in `layouts/figure_4.json`.
- **Fig. 3 c:** the stacked donuts run over the Mouse divider. The notebook draws them vertically; the .ai has room for less.
- **S3 a–c, e–h** do not match the .ai design (scales 0.29–0.77). The notebook layout of those panels needs changing.
- **Fig. 1** is placeholders only. **Fig. S9** uses a hand layout (`layouts/figure_s9.json`) until it has an .ai page.
