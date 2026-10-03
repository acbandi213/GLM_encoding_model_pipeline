# Inventory — TI / TD profile (Phase 0)

Written 2026-10-03 on the laptop (16 GB), data read from `/Volumes/Akhil Data`. Paths are relative to
`GLM_encoding_model/`. Items that differ from the task prompt are collected in section 6.

## 1. Lesion outputs — stored, no refit needed

| | mouse PPC | macaque FEF |
|---|---|---|
| per-neuron ΔFDE per group | `<mouse>/<date>/GLM_uni_results/glm_uni_lesion_all.pkl` → `delta_frac_dev[group]` (also one `glm_uni_lesion_<group>.pkl` per group) | `model_results_v2/fits/<probe>/GLM_base_results/glm_base_lesion_<group>.pkl` → `delta_frac_dev` |
| full-model FDE per neuron | `glm_uni_full.pkl` → `test_frac_dev` | `glm_base_full.pkl` → `test_frac_dev` |
| loaded by | `analysis/paper/setup_population.py` → `mdf` | same script → `LES` (`analysis/glm_classes.load_fef_table`) |

ΔFDE = held-out FDE of the full model − FDE of the model refitted without the group. The values are raw (can be
negative). `analysis/ti_td_profile/lib/store.py` copies them for every fitted neuron into
`~/scratch/ti_td_profile/store/neurons_<species>.parquet` together with the all-trial snCCGP and the TI / Int / TD class.

## 2. Predictor groups and simplified labels

| label | mouse groups | FEF groups |
|---|---|---|
| choice / direction (the paper's class) | `choice_spatial`, `turn_onset` | `direction_shared`, `direction_diff`, `sustained_direction`, `catchup_direction` |
| stimulus | `visual_stim`, `audio_stim` (reported separately and summed) | `target` |
| task / context | `visual_context`, `audio_context` | `context` |
| outcome | `outcome` | `reward` |
| kinematics | `velocity` (running) + `position_only` (the paper's Kinematics class); `velocity` also reported alone | `eye_position`, `eye_velocity` |
| events | none: `turn_onset` is choice-specific (separate left-turn and right-turn kernels) and is part of the choice class | `movement`, `go`, `catchup_saccade` |
| other (FEF) | — | `sustained`, `delay`, `stim_offset`, `jump` |

**How the stimulus predictors are coded.**

- Mouse `visual_stim` / `audio_stim`: **identity / side**, contrast coded (`core/predictor_builder.py`): position
  kernels with sign + for one stimulus and − for the other (visual 0° vs 90°; auditory left vs right). Their ΔFDE can
  carry cue identity.
- Mouse `visual_context` / `audio_context`: position kernels active on every trial of that modality, from stimulus
  onset on. They are "a stimulus of this modality is present" as much as "task"; the two cannot be separated in
  unisensory blocks. There is no constant task term in the mouse model.
- FEF `target`: **presence only** — six target-onset kernels, identical on every trial whatever the target location
  (`NHP_FEF/FEF_v2/fef/design/predictors.py`). Its ΔFDE cannot carry cue identity. Target location is carried by the
  target-locked half of `direction_shared` / `direction_diff`, i.e. inside the direction class, and differs from
  movement direction only on backward-step pursuit trials.
- FEF `context`: task indicator (sum coded) as a constant, × target-onset kernels and × movement-onset kernels.
- `jump` is dropped for Monkey Y (degenerate); its ΔFDE is treated as 0 there.

## 3. Trial-level responses and windows

| | mouse | FEF |
|---|---|---|
| decode window | `fig3f`: trial frames 0–60 and 75–120 of the 179-frame trial (`analysis/sn_ccgp.py: WINDOWS`), dF/F minus the previous trial's last 15 frames; from `gate0_epoch_cache.pkl` (epoch means, 309 MB for all sessions) | spike count −50..+50 ms around movement onset (`counts_saccade` / `counts_pursuit` in `model_results_v2/epochs/*.npz`) |
| pre-stimulus window | **extractable** from `<mouse>/<date>/stim_locked_windows.npz` (raw dF/F, ±2 s around stimulus onset): trial start → stimulus onset, median 10 frames (0.67 s). 97.5% of trials have a valid window. A −1..0 s window is kept as sensitivity | **stored**: `counts_baseline`, −100..0 ms before target onset |

The stim-locked array (trials × 61 frames × neurons, about 0.4 GB per session) is the only trial × neuron × time array
this analysis loads; it is read one session at a time while the local store is built and then freed.

## 4. Task labels and block structure

Task per trial: mouse `context` (1 visual, 2 audio); FEF `trial_context` (1 saccade, 2 pursuit). Blocks: mouse
`block_id` in `stim_locked_trials.csv`, FEF `trial_block`. Per session in `results/block_structure.csv`.

- Mouse: 39 sessions, median 215 pipeline trials, 2–11 task blocks (median 4); 20 sessions have at least two blocks
  of each task.
- FEF: 26 sessions, median 1,080 trials; 23 sessions are one saccade block followed by one pursuit block; 2 sessions
  have at least two blocks of each task.

## 5. FEF catch-up saccades (for Item 4)

**Per-trial catch-up saccade times and directions are not stored as event lists.** The converter
(`NHP_FEF/FEF_v2/fef/io/convert.py`) produces `events['catchup_saccades']`, `['catchup_dirs']`, `['catchup_amps']` per
trial, but the saved `model_results_v2/stacked/<probe>.pkl` holds only the design matrix (the `catchup_saccade` and
`catchup_direction` kernel columns) and the epochs files hold no catch-up fields. Item 4 needs the converter re-run on
the raw `.mat` session files (about 30 s per probe by the stored `t_convert_s`, 48 probes, reading raw data from the
server) to write an event table.

## 6. Where the data differ from the prompt

1. **Mouse decode window** is `fig3f`, not −2..−1 s before the turn (that is the Figure 2 window). `fig3f` produced the
   TI / TD labels and the gate numbers, so it is used here. It includes the stimulus epoch (cue on).
2. **No local scratch from the earlier runs exists on the laptop**; the session store was rebuilt from the server
   (10 min) with the builders of `analysis/reuse_separation/lib/data.py`.
3. **FEF stimulus = target onset** carries no location (section 2).
4. **Mouse "events"** has no unsigned group (section 2).
5. **FEF is mostly Monkey S**: sessions with enough TI and TD neurons are 15 S + 3 Y at n = 5 and 12 S + 0 Y at n = 10.
6. **Item 1 uses the all-trial snCCGP** and the audited all-trial cuts; it involves no decoder. Item 2 uses label-half
   labels and decode-half decoding throughout.
