# Mouse window: how to fix it and what it means for the paper (pilot, 2026-10-22)

Notebook: `window_pilot.ipynb`. Module: `window_pilot.py`. Tables: `tables/window_pilot_*.csv`. Figures: `figures/window_pilot_timeline.png` and `figures/window_pilot_three_point.png`.

**Pilot scope.** 7 sessions, one per mouse, 1,122 choice neurons, 2 splits × 2 directions, 5 draws per subset. Read the direction of the effects, not the P values: with n = 7, the smallest possible Wilcoxon P is 0.016.

**Validation.** With the paper's labels on `fig3f`, the pilot reproduces the cached full-setting three-point rows exactly (max diff 1e-16).

## 1 · What is wrong, in one paragraph

Three things are wrong:
- **The index window.** The mouse index and the Fig. 3/4/S4–S7 readouts average one window, `fig3f`. It holds the first 3.8 s of the trial (cue and stem), the 2 s before the mouse reaches the end of the arm (the turn included), and about 1 s after it.
- **What the paper says.** The text says "2 to 1 s before turn onset", which is the Fig. 2 window.
- **Two smaller faults.** The post piece is locked to trial end, not to ITI start, so it is off by up to 1.5 s on about half the trials. On a quarter of trials the trial-start piece and the pre-turn piece overlap, so those frames are counted twice.

The windows are also defined in at least five places:

| where | what it defines |
|---|---|
| `sn_ccgp.WINDOWS` | the index windows |
| `gate0_snccgp/code/extend_cache.py` | the windows written into `gate0_epoch_cache.pkl` |
| `setup_fig2.EPOCHS_MOUSE` / `premove` | the Fig. 2 window |
| the conflict-pairs `WINDOW` | the S7 uni and conflict window |
| `behavior_supp/ti_td_trial.WINDOWS` | the trial-behaviour windows |

## 2 · Stress test: does the result depend on the window?

Same index, same 20 % tails, same readout. Only the frames averaged change. Labels and readout use the same window. Across-task accuracy, mean of 7 sessions (6 for the two short turn windows):

| window | TD-only | random | TI-only | TI > random | TD < random | TD retained | TI retained |
|---|---|---|---|---|---|---|---|
| `fig3f` (paper) | 0.555 | 0.717 | 0.857 | 7/7 | 7/7 | 0.58 | 0.91 |
| `fig3f`, post piece fixed | 0.557 | 0.726 | 0.856 | 7/7 | 7/7 | 0.57 | 0.91 |
| −2 to −1 s (Fig. 2 window) | 0.520 | 0.688 | 0.780 | 7/7 | 7/7 | 0.10 | 0.85 |
| 1 s before turn entry | 0.514 | 0.638 | 0.728 | 7/7 | 7/7 | 0.06 | 0.85 |
| −3 to 0 s | 0.554 | 0.727 | 0.855 | 7/7 | 6/7 | 0.30 | 0.89 |
| −1 to 0 s (the turn) | 0.515 | 0.793 | 0.903 | 6/6 | 6/6 | 0.14 | 0.90 |
| 0 to +1 s after arrival | 0.529 | 0.827 | 0.916 | 6/6 | 6/6 | 0.24 | 0.89 |
| cue (+1 to +3.8 s after trial start) | 0.564 | 0.592 | 0.643 | 7/7 | 7/7 | (within ≈ 0.62, ratio unstable) | 0.84 |

What the stress test shows:

1. **The ordering TI > random > TD survives every window, in every session.** Fixing the misaligned post piece changes nothing: the index correlates 0.999 with the paper's.
2. **TD transfer falls toward chance in the decision windows.** TD neurons retain about 0.06–0.10 of their within-task signal there, against 0.58 in `fig3f`. TI keep about 0.85. So in the decision window the TD result gets *cleaner*, not weaker. Part of the TD transfer under `fig3f` came from the trial-start and post-arrival frames.
3. **The neurons labelled TI and TD change with the window.** Only 39 % of `fig3f` TD neurons stay TD in the −2 to −1 s window, and 49 % of TI stay TI (chance 20 %). Index correlation with `fig3f`: ρ = 0.45 (0.32 for the window before turn entry). The index is not less reliable in the decision window: split-half ρ is 0.44 there, equal to `fig3f`'s. The cue window is the exception, at 0.17.
4. **Mixing windows weakens the separation without reversing it.** `fig3f` labels with readout at −2 to −1 s give 0.60 / 0.68 / 0.75. Labels from before turn entry with a `fig3f` readout leave TD level with random (4/7 sessions).
5. **Running is the larger reviewer risk.** Lateral running speed alone decodes the choice across tasks *better* than all choice neurons together in every window up to arrival:
   - −2 to −1 s: running 0.877, neurons 0.776.
   - Before turn entry: running 0.841, neurons 0.727.
   - `fig3f`: running 0.839, neurons 0.828.

   This repeats the Fig. 2 running control (memory: little survives regressing running out). Changing the window does not fix it.

## 3 · Ways to fix it, and what each costs

| option | what changes | consequence for the paper |
|---|---|---|
| **A. Decision window everywhere (−2 to −1 s, the Fig. 2 window)** | index, labels and every mouse readout move to the window the text already describes | Text is right as written. Fig. 3/4/S4/S5/S6/S7 mouse panels and the Fig. 5/S8 mouse targets rerun. From the pilot: same ordering, lower TI accuracy (0.78 vs 0.86), TD near chance. TI/TD membership changes for about half the neurons, so example neurons and the noise-correlation sets change. |
| **B. Turn-entry-locked window (1 s before the mouse starts to turn)** | as A, aligned trial by trial to turn entry | The cleanest "before the movement" claim, but still with a running confound (0.84). Clipped on trials with early turns. Weakest signal (within 0.69–0.77). Needs a per-trial event (y ≥ 500) that is not used anywhere else in the paper yet. |
| **C. Keep `fig3f`, fix the post piece, rewrite the text** | describe it as the whole trial: cue, approach, turn and the first second after arrival | No rerun. But a reviewer will ask why a "decision" index includes 1 s after the outcome. Fig. 2 and Figs 3–4 then use different windows, and that has to be said. |
| **D. Report a window grid** | main text on A (or C), ED panel with the table above for all windows | Answers "does it depend on the window" in advance. Cheap once the window matrices exist. |

**Recommendation: A + D.** Main figures move to the −2 to −1 s window, matching Fig. 2 and the text. An ED panel shows the window grid with `fig3f` as one row. The running question (Stage 5 or its own stage) needs a running-regressed or running-matched readout regardless of the option chosen.

## 4 · Your idea: one data-build notebook in `paper_figures/`

Yes. That is the structural fix, and it removes the five copies. Sketch:

- **`paper_figures/windows.py`** — the only place a window is named:
  - mouse: `trial_start`, `cue`, `pre_2_1`, `pre_entry`, `turn`, `post_arrival`, and `fig3f_legacy` (kept so old numbers reproduce);
  - macaque: `move_pm50`, `premove`.

  Each is defined from events, not array positions.
- **`paper_figures/figure_0_data.ipynb`** — builds once, from the raw per-trial data:
  - per-trial events: trial start, cue onset, turn entry, arrival (ITI start), trial end;
  - event-locked activity and running, NaN where a frame does not exist (no edge padding);
  - one versioned store plus a manifest.

  Built-in checks:
  - `fig3f_legacy` equals the current `gate0_epoch_cache` matrix bit for bit;
  - no frame is used twice in one window;
  - counts of clipped or short trials per window.
- **Wiring.** Every setup script (`setup_population`, `setup_fig2`, `setup_switch`, `ti_td_noise_corr`, the sandbox) takes its window from `windows.py`. The window name joins the sandbox settings hash, so old caches stay valid under `fig3f_legacy`.
- **One thing to check first.** The stored epochs keep only the 45 frames before arrival and the last 74 frames of the trial, so early-trial or turn-entry-locked windows longer than about 2.9 s need the full-length trials (`glm_data_dict.pkl.gz`). I have not opened those yet.

Cost:
- about 5–15 s per session to extract (the pilot did 7 sessions in under a minute);
- a full sandbox rerun of Figs 4/S4/S5 at the full setting (minutes for labels, longer for the 50-draw removals);
- the S7 conflict pairs rebuilt from the same store.
