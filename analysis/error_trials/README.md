# Do TI neurons encode the action and TD neurons the cue?

Mouse PPC (39 sessions, 7 mice), with an FEF analog. Run 2026-10-04. Notebook: `analysis/notebooks/TI_TD_error_trials.ipynb`.
Data and counts: `INVENTORY.md`; runtimes and seeds: `RUNLOG.md`; tables: `results/`; figures: `figures/`.

## Method

A turn decoder (the pipeline's coding-direction rule) is trained on correct trials, where cue side and turn coincide, and
tested on error trials, where they differ; predictions are scored against the turn. TI / TD labels come from the label
half of each of the paper's 10 interleaved splits (both directions) and all decoding uses the other half. Readers: TI,
TD, random, tuning-matched to TI and to TD (all n = min(n_TI, n_TD) neurons, 50 draws), and all choice neurons. Correct
trials are balanced by turn (20 subsamples); error-trial accuracy is balanced over the two turn sides and pooled over
splits. A session × task needs ≥ 5 error trials per turn side. Action index = (error accuracy − 0.5) / (correct accuracy − 0.5).

## Results (mean of tasks, 28 sessions; within task)

| reader | correct trials | error trials | action index [95% CI] |
|---|---|---|---|
| TI | 0.933 | 0.868 | 0.85 [0.71, 0.94] |
| matched to TI | 0.854 | 0.731 | 0.65 [0.46, 0.80] |
| random | 0.840 | 0.734 | 0.69 [0.50, 0.80] |
| matched to TD | 0.753 | 0.641 | 0.56 [0.34, 0.72] |
| TD | 0.718 | 0.558 | 0.27 [−0.08, 0.50] |
| all choice neurons | 0.934 | 0.805 | 0.71 [0.51, 0.83] |

| comparison | visual (17) | audio (21) | mean (28) |
|---|---|---|---|
| TI, error − correct | −0.082, p = 0.013 | −0.073, p = 2e-4 | −0.065 [−0.124, −0.026], p = 2e-4 |
| TD error accuracy vs 0.5 | 0.490, p = 0.82 | 0.587, p = 0.04 | 0.558 [0.487, 0.626], p = 0.03 |
| TD − matched-to-TD, error accuracy | −0.093, p < 1e-4 | −0.074, p < 1e-4 | −0.082 [−0.105, −0.055], 28/28 sessions |
| TI − TD, error accuracy | +0.354 | +0.276 | +0.310 [+0.252, +0.372], 28/28 sessions |

- **Across task** (trained on the other task): TI 0.918 → 0.876 on error trials (index 0.90); TD 0.553 → 0.544 (near
  chance already on correct trials).
- **Per neuron:** the action index rises with snCCGP (within-session ρ = +0.14 [+0.10, +0.17], 33 of 34 sessions); TI tail
  +0.80, intermediate +0.26, TD tail −0.01 (visual −0.14, p = 0.001; audio +0.04).
- **Controls:** correct trials matched to the error trials in trials-since-switch (15 sessions): TI 0.805, TD 0.571,
  matched-to-TD 0.618. Labels from correct trials only: TI 0.835, TD 0.593, matched-to-TD 0.700. Disagreement between
  TI and TD readers: P(error) 0.55 vs 0.24 on agreement (shuffle p = 0.001), but 0.59 vs 0.26 with the matched-to-TD
  reader in place of TD. Running speed is higher on error trials (69.8 vs 66.4, p < 1e-4); with speed-matched correct
  trials (15 sessions, mostly audio): TI 0.825, TD 0.590, matched-to-TD 0.636, the same as unmatched on those sessions
  (0.831, 0.595, 0.657); there the TD and matched-to-TD action indices do not differ (0.56 vs 0.67, p = 0.68).
- **FEF** (17 sessions; saccade → pursuit): retained fraction TI 0.37, matched-to-TD 0.28, random 0.12, matched-to-TI
  −0.20, TD −0.33 (pursuit accuracy 0.368).

![a](figures/a_correct_vs_error.png)
![b](figures/b_action_index.png)
![d](figures/d_neuron_index_vs_snccgp.png)

## Interpretation

- **TI neurons encode the action:** supported. Their turn readout survives on error trials within and across tasks.
  TI accuracy is still 0.065 lower on error trials, so a lapse contribution cannot be excluded.
- **TD neurons:** on error trials TD activity follows neither the turn nor the cue side (TI 0.868, TD 0.558). A purely
  cue-driven account (below 0.5 in both tasks) is not supported. The modality-gated-action pattern (audio above 0.5,
  visual at 0.5) matches in sign but the audio effect is small and not robust across mice. "Weak / absent" is ruled out
  because tuning-matched neurons retain more in every session. The data are most consistent with a mixture of turn and
  cue-side signals in the TD tail, with the cue-side component larger in the visual task.
- **Limits:** few error trials (10 sessions enter both tasks); the matched controls keep 15 sessions, mostly audio, where
  the TD-specific loss is not established in index terms.
