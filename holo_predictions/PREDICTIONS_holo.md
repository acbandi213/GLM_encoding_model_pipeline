# Model predictions for the holographic stimulation experiment

**Date:** 2026-10-30
**Status: FROZEN 2026-10-30, approved by Akhil.** The sha256 of this file is in `PREDICTIONS_holo.sha256`. This file is never edited again. Later additions go in a new dated file.

**Model:** the paper's trained multitask recurrent networks, read-only, stimulated in memory.

| network set | task pair | networks |
|---|---|---|
| T-maze ReLU (`tm_relu_partial_g100`), closest to the experiment | T-maze visual / T-maze auditory | 10 |
| Go Mod ReLU (`q1_relu_shared`), the main Fig. 5 networks | Go Mod1 / Go Mod2 | 10 |
| Go Mod Softplus (`q1_softplus_shared`) | Go Mod1 / Go Mod2 | 10 |

Evidence: `REPORT.md`; `report_recruitment_2026-10-29.html`, `report_replication_2026-10-29.html`, `report_phase4_2026-10-29.html`. The hypotheses and plans were hashed before their runs: `HYPOTHESES_recruitment_2026-10-29.md` with addenda 1–2, `PLAN_phase4_2026-10-29.md`.

---

## 1 · Scope: what these predictions cover

- **Stimulation:** excitation of 10 neurons of one choice preference, delivered in the decision window. In the model this is the last 300 ms before go; in the mouse, the matching window is 2–1 s before turn onset.
- **Behavioural state:** about 71 % correct, reached in the model with extra noise on the stimulus inputs at test time. No network was retrained.
- **Labels:** TI / TD = the top and bottom 20 % of the cross-task index among choice neurons, measured at the same accuracy level, with left and right choices weighted equally, on trials not used for testing.
- **Ensembles:** 10 units drawn from the 15 most TI-like (or TD-like) units of one choice preference in that network.

**Status words.**
- **Robust:** same sign in at least 9 of 10 networks in each of the three network sets and in both tasks, at 16 SD.
- **Model-dependent:** the mean has the same sign in all three sets, but at least one set or task falls below 9 of 10 networks. The effect may be absent in the data without contradicting the model as a whole.

Statistics are Wilcoxon signed-rank tests across networks (n = 10). P = 0.002 is the floor with 10 networks.

**Dose in experimental units.** "16 SD" is an input current. What the experiment can match is its effect on the targeted cells, at about 71 % correct (median over ensembles):

| dose | targeted TI cells' rate change, in units of their own trial-to-trial SD | … as a multiple of their own left–right difference |
|---|---|---|
| 4 SD | 0.4–0.7 | 0.7–1.4 |
| 16 SD | 2.5–4.7 | 4.6–10 |

**The predictions below are for the 16 SD range: a targeted cell moves by about 2.5–5 trial-to-trial SDs.** At the 4 SD range the signs are the same, but effects are about 5–10× smaller and need thousands of trials.

---

## 2 · How each prediction is tested in the data

This procedure applies to every neural prediction below.

1. **Labels.** Compute the TI / TD labels and each neuron's choice preference before looking at any stimulated trial, from unstimulated trials only. Weight left and right choices equally. Define preference separately in each task.
2. **Neurons analysed.** Non-targeted neurons only. Also exclude neurons within the off-target distance of any targeted neuron (the distance is to be set by the lab; the model has no space).
3. **Response.** For each neuron, in the stimulation window: activity divided by its trial-to-trial SD on unstimulated trials (within task × stimulus × choice). A group's signal on a trial is the mean over its neurons.
4. **Effect.** Stimulated minus unstimulated trials, computed within each cue side and then averaged over sides. Do not condition on choice, because stimulation changes it.
5. **Sign convention.** "Same" or "opposite" preference is relative to the targeted ensemble's preference in the task being stimulated.
6. **Statistic.** Wilcoxon signed-rank test across ensembles or sessions on the group effect. Report animal counts. Do not test the index itself against 0.5.
7. **Trial counts** are stimulated trials per task for 80 % power at two-sided α = 0.05, with an equal number of unstimulated trials, for one ensemble at the 16 SD range. They come from the emulated measured read-out (unpaired arms, no added measurement noise, because model neurons already decode the choice less well than PPC cells). Values are the range of network-set medians across tasks; individual networks vary widely.

---

## 3 · Robust predictions

Each row of effect sizes is at 16 SD and ~71 % correct: mean ± s.e.m. over 10 networks, both tasks pooled, in model rate units (T-maze ReLU / Go Mod ReLU / Go Mod Softplus). "z" is the same effect in the units of step 3 above, from the measured read-out.

### R1 · Exciting TI neurons suppresses TI neurons of the opposite preference

- **Quantity:** response of non-targeted, opposite-preference TI neurons to TI-ensemble stimulation.
- **Predicted sign:** negative.
- **Size:** −0.058 ± 0.008 / −0.056 ± 0.003 / −0.077 ± 0.005 (P = 0.002 each). z = −0.15 to −0.26.
- **Consistency:** 10 of 10 networks in every set, both tasks, at both 4 and 16 SD.
- **Trials:** 53–184. **This is the recommended primary readout.**

### R2 · Exciting TI neurons suppresses TD neurons, whichever preference they have

- **Quantity:** response of non-targeted TD neurons, separately for same and opposite preference.
- **Predicted sign:** negative for both. In particular, TD neurons that share the targeted ensemble's preference are suppressed, not recruited.
- **Size, same preference:** −0.025 ± 0.002 / −0.015 ± 0.002 / −0.015 ± 0.003 (P ≤ 0.004). z = −0.08 to −0.16.
- **Size, opposite preference:** mean by task −0.012 to −0.029. z = −0.075 to −0.13.
- **Consistency:** 9–10 of 10 networks in every set and task at 16 SD (one 8 of 10 at 4 SD for each group).
- **Trials:** same preference 73–520; opposite preference 152–453.

### R3 · Exciting TI neurons suppresses opposite-preference intermediate neurons and non-choice neurons

- **Quantity:** response of non-targeted intermediate neurons of opposite preference, and of active non-choice neurons.
- **Predicted sign:** negative.
- **Size:** intermediate, opposite preference: −0.027 to −0.035 by task, 10 of 10 networks everywhere, z = −0.11 to −0.17. Non-choice: −0.006 to −0.015, 9–10 of 10 networks.
- **Trials:** intermediate, opposite preference, 21–75 (the group is larger, about 30–38 neurons per field of view in the model). Not computed for non-choice neurons.
- **Note:** same-preference intermediate neurons are **not** part of this prediction. Their response is small and its sign differs across sets.

### R4 · TI-over-TD recruitment is stronger for TI ensembles than for random choice ensembles

- **Quantity:** (same-preference TI minus same-preference TD) on TI-stimulated trials, minus the same quantity on trials stimulating a random choice ensemble of the same preference and size.
- **Predicted sign:** positive.
- **Size:** +0.048 ± 0.010 / +0.018 ± 0.004 / +0.027 ± 0.006 (P ≤ 0.004). z = +0.04 to +0.25.
- **Consistency:** 9–10 of 10 networks in every set and task, at both doses.
- **Trials:** 145–4,048. Needs pooling over sessions, or pooling the two tasks (N1).

### R5 · TI ensembles bias choice toward their preference, in both tasks

- **Quantity:** change in P(choice toward the ensemble's preference, defined in one task), stimulated minus unstimulated, in each task.
- **Predicted sign:** positive in both tasks.
- **Size:** +0.162 / +0.170 (T-maze), +0.186 / +0.145 (Go Mod ReLU), +0.171 / +0.146 (Go Mod Softplus), per task.
- **Consistency:** 10 of 10 networks in every set and task, at both doses. 96–100 % of individual TI ensembles push both tasks the same way.
- **Compared with other ensembles:** TI exceeds random ensembles by +0.094 to +0.110 (10 of 10 networks, P = 0.002) and TD ensembles by +0.140 to +0.152 (10 of 10, P = 0.002).
- **Trials:** not computed for this contrast.
- **Note:** this is the expected and least informative prediction, since these neurons carry the choice in both tasks. M3 is the informative version.

---

## 4 · Model-dependent predictions

### M1 · Exciting TI neurons recruits other TI neurons of the same preference

- **Quantity:** response of non-targeted, same-preference TI neurons to TI-ensemble stimulation.
- **Predicted sign:** positive.
- **Size:** +0.047 ± 0.013 / +0.026 ± 0.009 / +0.035 ± 0.008 (P = 0.002, 0.010, 0.004). z = +0.05 to +0.15.
- **Why model-dependent:** 8 of 10 networks in one task of Go Mod ReLU; 9–10 elsewhere. The sign held in the mean of every set.
- **Trials:** 209–2,617. After removing the targeted cells, only 3–5 such neurons remain per network, so per-session detection is unlikely. Plan to pool sessions and tasks.
- **Reading a result:** the direct weights alone pointed to push-pull without clear recruitment, so a positive result would support recruitment through network dynamics. A null result at the required trial count would argue against that, but not against R1–R4.

### M2 · TI-over-TD recruitment exceeds that of an ensemble with the same network influence

- **Quantity:** as R4, with the control ensemble matched to the TI ensemble for network influence within ±10 %. On test trials the matched controls had 96–102 % of the TI ensembles' influence, by network.
- **Predicted sign:** positive.
- **Size:** +0.027 ± 0.007 / +0.007 ± 0.004 / +0.026 ± 0.006 (P = 0.004, 0.232, 0.004).
- **Why model-dependent:** not significant in the main ReLU networks (7 of 10 networks in each task).
- **Trials:** 667–4,907.
- **Reading a result:** this is the direct test of "identity or influence". A positive result means TI identity adds to influence. A null result means the specificity in R4 may be explained by how strongly the ensemble drives the network. The three network sets themselves differ on this, so either outcome can occur within this family of models.

### M3 · TI ensembles bias choice more than influence-matched ensembles

- **Quantity:** R5 for TI ensembles minus R5 for influence-matched random ensembles, over the same draws.
- **Predicted sign:** positive.
- **Size:** +0.031 ± 0.011 / +0.064 ± 0.013 / +0.061 ± 0.012 (P = 0.027, 0.004, 0.002).
- **Why model-dependent:** 7–8 of 10 networks in the T-maze set.
- **Important:** influence-matched random ensembles alone move choice substantially (+0.079 to +0.124, 10 of 10 networks), which is 59–79 % of the TI effect. **Influence alone accounts for about two-thirds of the TI advantage over ordinary random ensembles in the T-maze set, and about a third in the Go Mod sets** (TI minus random +0.094 to +0.110; TI minus influence-matched +0.031 to +0.064).
- **Trials:** 717–5,723.

### M4 · TI ensembles have more network influence than random ensembles

- **Quantity:** summed absolute response of all non-targeted active neurons, per ensemble.
- **Predicted sign:** TI > random, TI > TD.
- **Size:** TI / random ratio 1.39 / 1.16 / 1.47; TI / TD ratio 1.46 / 1.23 / 1.76.
- **Why model-dependent:** 8 of 10 networks for TI vs random in Go Mod ReLU; 9–10 of 10 elsewhere.
- **Trials:** not computed.

---

## 5 · Predicted absences

"The model predicts no difference between …"

### N1 · No difference between tasks in which neurons respond

- **Quantity:** for one ensemble, each non-targeted neuron's response with stimulation in one task against the other.
- **Prediction:** nearly the same response in both tasks. Across responders of TI ensembles, correlation 0.95–0.98 (TI responders) and 0.90–0.96 (TD responders); 1.5–2.1 % of TI and 3.2–4.5 % of TD responders flip sign.
- **Status:** robust in all three sets.
- **Test:** the same correlation and flip fraction, computed against a null from split trials of one task, because measurement noise alone lowers both.
- **Consequence:** the two tasks can be pooled for recruitment analyses.
- **Limit:** these pairs have related tasks. Pairs with a reversed stimulus–response mapping were not tested.

### N2 · TI stimulation does not suppress same-preference TI neurons

- The "like suppresses like" outcome is not predicted (see M1). This is listed separately because Chettih & Harvey 2019 found it in V1. A clear suppression of same-preference TI neurons would contradict the model in all three sets.

### N3 · TD ensembles do not bias the two tasks in opposite directions

- **Quantity:** R5 for TD ensembles, in the task used for selection and the other task.
- **Prediction:** a small mean effect in both tasks (+0.001 to +0.027, 4–8 of 10 networks positive), with the same sign in the two tasks in 80–86 % of ensembles. Opposite-direction bias is not predicted, even though TD neurons lose or reverse their preference across tasks.
- **Status:** model-dependent; effects are near zero.

### N4 · Pre-stimulation noise correlation predicts group responses but not individual neurons

- **Group level, robust:** with the targeted ensemble, same-preference TI neurons correlate +0.25 to +0.29 and opposite-preference TI neurons −0.13 to −0.19, and their responses have the matching signs.
- **Single-neuron level:** noise correlation explains about 6 % of response variance across neurons (R² 0.06–0.07 at ~71 % correct), and no more than 2 % beyond the direct weights.
- **Test:** across non-targeted neurons, R² of the response on noise correlation measured on unstimulated trials.

---

## 6 · Exploratory (not frozen as predictions)

Reported so that they are on record, but not claimed.

- **TI / TD labels depend on difficulty.** In the model, the index is reliable at each accuracy level (split-half ρ 0.72–0.86 in the noise setting) but only partly the same across levels (corrected ρ 0.58–0.71 between ceiling and ~71 %). A mouse neuron's label might therefore shift between easy and hard sessions. The cause has not been established, and the stimulus noise setting has no exact experimental counterpart.
- **Weak stimulation at ceiling** nudged the decision variable slightly against the ensemble's preference. Seen in the T-maze pilot only; not replicated.
- **Direct weights** reproduced about 60 % of same-preference TI recruitment in the T-maze set; not replicated.

---

## 7 · Not covered by this file

- **Other stimulation windows:** the cue period (first 300 ms) and the whole maze run were never simulated for these contrasts. The predictions do not transfer to them automatically.
- **Inhibition / silencing:** not run for these contrasts.
- **The remaining task pairs:** the full set of 351 pairs, Sac / Pursuit, and reversed-mapping pairs.
- **Fixed-point (Jacobian) confirmation** of the context-dependent influence analysis.
- **Ceiling-level behaviour:** at ceiling, results differ across network sets. For example, TI stimulation moves choices in the ReLU sets but not in the Softplus set, where the specificity contrast is also about zero. Since mice perform at about 70 %, these are not offered as predictions.

**Not modelled, and expected to raise trial counts:** calcium indicator dynamics, neuropil, off-target (bystander) stimulation, slow drift, unequal opsin expression. The networks also do not obey Dale's law, which Sourmpis et al. 2026 show can matter for perturbation predictions. The trial counts are therefore lower bounds, except that a real field of view may hold more neurons per group.

---

## 8 · Approval

Before freezing, Akhil was asked three things, and replied "Yes, freeze it":

1. Is stimulation delivered in the decision window?
2. Do targeted cells typically move by about 2.5–5 trial-to-trial SDs (the 16 SD range)?
3. Does anything in sections 3–5 need removing or rewording?
