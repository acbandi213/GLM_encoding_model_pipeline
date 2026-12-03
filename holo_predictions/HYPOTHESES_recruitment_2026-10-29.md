# Recruitment pilot: hypotheses stated before any result (2026-10-29)

This file is written and hashed before `run_recruitment.py` runs. It is never edited afterwards; later changes go in a new dated file. Only the networks' stored recurrent weights had been looked at when it was written (REPORT.md, "what the wiring suggests"); no stimulation response of a non-targeted unit had been computed.

## Question

When 10 TI units are excited, which of the other units respond, and how? In particular, are other TI units recruited rather than TD units?

## Design

**Networks and trials.**
- `tm_relu_partial_g100`, 10 networks, T-maze Vis / T-maze Aud.
- Settings: ceiling (stored labels) and ~71 % (noise setting, choice-balanced labels).
- 400 test trials per task (the Phase 2 test trials).
- Every stimulated trial is compared with its unstimulated twin (same stimulus and noise), so each response is a causal difference with no sampling noise from unmatched trials.

**Stimulation.**
- Ensembles of 10 units: TI-R, TI-L, TD-R, TD-L, Int-R, Int-L, random-R, random-L, 10 draws each.
- Drawn by their preference in the visual task; the same ensemble is excited in each task on separate trials.
- Excitation at 4 and 16 within-condition SD, in the last 300 ms before go.

**Response of a non-targeted unit.** Its mean rate change over trials, divided by its within-condition SD of window-mean rate on unstimulated trials (z units), measured in two windows:
- during the pulse;
- in the 100 ms after it.

**Responder groups.**
- The responder's label (TI / Int / TD / non-choice), each in the same setting's labels.
- Its preference relative to the ensemble (same or opposite), using the preference in the task where stimulation is delivered.

**Control.** The same responder groups when a random choice ensemble of the same preference and dose is excited. "Recruitment specific to TI stimulation" means TI ensembles do it more than random ensembles.

**Replication unit.** The network. A pattern counts in this pilot if its sign is the same in at least 9 of 10 networks. A pilot on one network set is not a final prediction.

## Hypotheses and what each predicts for a TI-R (or TI-L) ensemble

| | other TI, same preference | TI, opposite preference | TD units | further signature |
|---|---|---|---|---|
| H1 backbone amplification | rise, more than TD-same | fall | small | larger than under random stimulation |
| H2 push-pull | about 0 | fall, \|TI-opp\| > \|TI-same\| | small | |
| H3 like suppresses like | fall | rise or about 0 | | |
| H4 influence, not identity | | | | responder label and preference add little once the direct weight from the ensemble is in the model (small gain in R² over weights alone) |
| H5 shared input, not coupling | | | | noise correlation with the ensemble is high for TI-same, but predicts the response poorly once weights are in the model |
| H6 task-gated | Δ keeps its sign across tasks | | Δ flips sign between tasks more often than for TI responders; Δ_visual vs Δ_auditory correlates less for TD | |

These are not mutually exclusive. For example, H2 and H6 can both hold.

## What would surprise us

The direct weights (all negative on average; TI → TI same −0.014 or +0.013, opposite −0.043 or −0.080) lean toward H2. A clear H1 would therefore mean that network dynamics (thresholds, indirect paths) reverse the sign of what the direct weights suggest. A clear H3 would mean that broad inhibition dominates even same-preference partners.

## Analyses fixed in advance

1. **Recruitment grid.** Mean z-response by responder label × relative preference, for TI, TD and random ensembles, at each dose, setting and task (per network, then mean ± s.e.m. over networks).
2. **Contrasts.**
   - TI-same minus TD-same, under TI stimulation compared with under random stimulation (difference of differences).
   - TI-opposite under TI stimulation.
   - TI-same under TI stimulation.
3. **Regression across non-targeted active units, per network.** z-response on:
   - (a) the summed direct weight from the ensemble;
   - (b) the noise correlation with the ensemble's mean activity (unstimulated trials, residuals after removing condition means);
   - (c) responder label × relative preference.

   Report the gain in R² from (b) and from (c) over (a).
4. **Task gating.** For each responder, its response with stimulation in the visual task against in the auditory task (same ensemble):
   - the fraction of units that flip sign, by responder label;
   - the correlation, by label.
