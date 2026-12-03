# Holographic stimulation predictions: report

## Gate 0 (Phase 1), 2026-10-29

All of Phase 1 ran in 17 min on CPU (8 threads) over the three runs: `q1_relu_shared`, `q1_softplus_shared` and `tm_relu_partial_g100`. Outputs are in `results/phase1/`. No stimulation results exist yet; Phase 2 waits for Akhil.

### Checks

| check | ReLU | Softplus | T-maze ReLU | rule |
|---|---|---|---|---|
| checkpoint provenance (stored hash and fingerprint) | pass, max diff 0 | pass, max diff 0 | pass, max diff 0 | as in `train.provenance_check` |
| 1 · chaining with I = 0, noise off, 200 trials × every task | max error 0 | 0 | 0 | < 1e-5 |
| 2 · originals untouched after +1 SD, −1 SD and silencing | identical hashes | identical | identical | bit-identical to a fresh load |
| 3 · task performance vs stored `perf.csv` (same trials, new noise) | largest task-mean diff 0.0035 | 0.0025 | 0.005 | stop if > 0.03 |
| pilot: one network, one pair, 200 trials per task | 0.10 s | 0.17 s | 0.14 s | — |
| guard | pass | | | 0 files changed outside `holo_predictions/` |

- **Check 3 detail:** across all 830 network × task rows, none differs by more than 3 SE. One T-maze-run row differs by 0.055 at 200 trials, which is within its sampling error.
- **Bad network in the T-maze run:** one network reaches 0.916 on Sac at ceiling. Every other network × task in the matched-difficulty set is at 1.0.

### Check 4: dose units

**Question.** What does "1 SD" of stimulation current mean, and how much does it change the stimulated units' rates?

**How.**
- One task per run, in the decision window (last 300 ms before go): the first task of the headline pair (Go Mod1 in ReLU and Softplus, T-maze Vis in the T-maze run). 240 trials, ceiling setting.
- Two SD definitions, computed per unit:
  - **across**: the SD over all trials of the unit's window-mean total input. This includes left/right tuning.
  - **within**: the SD at each 20 ms step of the total input around its task × stimulus × own-choice cell mean, pooled over trials and steps.
- In each network, 10 units with each stored label (TI, Int, TD, non-choice) were pulsed with +1 SD.
- Only the stimulated units' rates were read out (median over units; full table in `dose_summary_<run>.csv`).

**Result.**

| run | label | across SD | within SD | rate change at 1 within-SD | as fraction of the unit's own choice selectivity |
|---|---|---|---|---|---|
| ReLU | TI | 1.09 | 0.188 | 0.037 | 0.14 |
| | TD | 0.68 | 0.186 | 0.006 | 0.36 |
| | Int | 0.91 | 0.189 | 0.010 | 0.41 |
| Softplus | TI | 2.28 | 0.215 | 0.013 | 0.09 |
| | TD | 1.01 | 0.217 | 0.003 | 0.22 |
| T-maze | TI | 0.43 | 0.179 | 0.032 | 0.46 |
| | TD | 0.21 | 0.179 | 0.004 | 1.47 |
| | Int | 0.15 | 0.181 | 0.008 | 1.69 |

**What it means.**
- **The within SD is the same for every unit**, about 0.18–0.22.
  - It is essentially the network's private noise floor: √(2/α)·σ_rec = 0.158 per step, plus input noise and noise passed through the recurrent weights.
  - So "d within-SD" is, in practice, one absolute current for all units, and tuning no longer sets the dose. The across SD is 4–11× larger in the 27-task runs and largest for TI units.
- **The same current moves TI units 4–9× more than TD units.** Many TD units sit near the ReLU threshold. Matching current is therefore not the same as matching how strongly the targeted cells are driven.
- **1 within-SD is a weak pulse.** It shifts TI rates by only 9–46 % of their own left/right difference. Holography usually drives cells well beyond their natural selectivity, so the dose grid probably needs to reach 8–16 SD, or be set by evoked rate change.

### Matched difficulty (P8)

**How.**
- Extra noise is added to the stimulus input rings at test time only.
- Its SD is set per network and task (doubling, then 12 bisection steps on 512 trials) for 0.71 own-choice accuracy.
- Results are then checked on 1,024 fresh trials.

**Result.**
- **Accuracy hits the target on average.** The mean over networks is 0.70–0.72 in every task (ReLU, Softplus, T-maze; T-maze Vis 0.710, T-maze Aud 0.715). Individual networks range 0.64–0.77, so only 1–5 of 10 networks per task land inside 0.70–0.72.
- **The noise needed is large.** Its median SD per step is 0.5–2.8, against a stimulus bump peak of 0.8.
- **Label agreement collapses.** The TI/TD index was recomputed on 480 independent label trials per task:

| pair | setting | Spearman ρ with stored index | stored TI still TI | stored TD still TD |
|---|---|---|---|---|
| Go Mod1/Mod2 ReLU | ceiling | 0.89 | 0.96 | 0.83 |
| | matched | 0.29 | 0.01 | 0.24 |
| T-maze Vis/Aud | ceiling | 0.93 | 0.94 | 0.82 |
| | matched | 0.33 | 0.02 | 0.28 |

  (Softplus is the same: 0.997 → 0.41 for ρ.)

**What it means.**
- At ceiling, fresh trials reproduce the stored labels well.
- With stimulus noise strong enough to bring accuracy to 71 %, unit choice signals shrink and their ranking is mostly lost. Almost no unit clears the stored TI cut.
- Ensembles must therefore be picked with the stored (ceiling) labels in both settings. The prompt already requires that.
- Whether the matched setting is a fair stand-in for the mouse is a separate question. Other ways to make the task harder might keep the labels better:
  - lowering stimulus contrast (scaling, not noise);
  - adding noise only to the task-relevant ring;
  - raising the private recurrent noise.

### Matched difficulty by lower contrast (follow-up, same day)

**Question.** Does lowering the stimulus contrast, instead of adding noise, give a fairer off-ceiling setting that keeps the TI/TD labels?

**How.** Same procedure as above, with the stimulus input rings scaled down instead of noise added. The scale is set per network and task by geometric bisection. Outputs are the `*_contrast` files and `summary_difficulty_contrast.json`; the 12.5 min run passed the guard.

**Result.**

| | noise | contrast |
|---|---|---|
| mean accuracy per task | 0.70–0.72 | 0.70–0.72 |
| per-network range | 0.64–0.77 | 0.67–0.76 |
| networks inside 0.70–0.72 per task | 1–5 of 10 | 1–8 of 10 (mostly 4–7) |
| Yang's response rule still correct | 0.17–0.40 | 0.53–0.69 |
| spread (SD) of the fresh index over choice units, Go Mod pair (ceiling 0.108) | 0.060 | 0.156 |
| Spearman ρ with the stored index | 0.29–0.41 | 0.04–0.25 |
| stored TI still TI | 0.01–0.22 | 0.16–0.44 |

The contrast scale needed is about 0.15–0.34 for most tasks and about 0.07–0.09 for Pursuit.

**What it means.**
- **Contrast is the better difficulty setting.** Calibration is tighter, and the network still produces a well-formed response, whereas noise mostly destroys the response bump.
- **Contrast keeps the unit choice signal.** Within-task single-unit accuracy stays at about 0.60 and the index spread does not shrink.
- **Contrast does not keep the labels.** Units still carry choice, but which ones transfer across tasks reorganises at low contrast.
- **Caveat.** Under noise, part of the label loss is plain signal loss: the index compresses. Under contrast it is not, which points to real reorganisation, but a split-half reliability check of the matched-setting index is needed to rule out estimation noise.
- **Consequence for the experiment.** The lab picks TI neurons from a mouse performing at about 70 %. The model's counterpart is therefore labels measured in the matched setting, on their own label trials, and not the stored ceiling labels.

### Split-half reliability of the labels (follow-up, same day)

**Question.** At about 71 % accuracy, is the TI/TD ranking just noisier than at ceiling, or is it a different ranking?

**How.** `run_reliability.py`; 3.4 min; guard passed.
- 960 new label trials per task in each setting (seed base 204000, separate from every other trial set), split into interleaved halves of 480, the stored label count.
- Per network and pair:
  - Spearman ρ between halves in the same setting (the reliability);
  - ρ between the ceiling index and the matched index, on opposite halves;
  - that cross-setting ρ divided by √(reliability × reliability). This is about 1 if the ranking is the same and only noisier.
- TI/TD = 20/80 % cuts pooled over the 10 networks within each pair, setting and half.
- Results are medians over networks; tables are in `results/reliability/`.

**Result.**

| pair (run) | reliability: ceiling | contrast | noise | ceiling vs contrast, corrected for reliability | ceiling vs noise, corrected |
|---|---|---|---|---|---|
| Go Mod1/Mod2 (ReLU) | 0.88 | 0.80 | 0.67 | 0.22 | 0.56 |
| Sac/Pursuit (ReLU) | 0.90 | 0.77 | 0.71 | 0.34 | 0.43 |
| Go Mod1/Mod2 (Softplus) | 0.96 | 0.94 | 0.83 | 0.15 | 0.56 |
| Sac/Pursuit (Softplus) | 0.91 | 0.86 | 0.72 | 0.13 | 0.42 |
| T-maze Vis/Aud (T-maze run) | 0.89 | 0.81 | 0.65 | 0.44 | 0.42 |
| Go Mod1/Mod2 (T-maze run) | 0.89 | 0.79 | 0.71 | 0.14 | 0.56 |

- **Same setting, two halves:** TI units stay TI 0.64–0.94 of the time (chance 0.17–0.21). TD units at low contrast stay TD 0.60–0.85 of the time.
- **Ceiling vs low contrast:** TI retention is 0.14–0.40 against a chance level of 0.12–0.18. For the T-maze pair it is 0.21 against 0.16.

**What it means.**
- **The low-contrast labels are reliable.** A half of the trials reproduces the other half almost as well as at ceiling.
- **They are a different ranking.** Even after correcting for noise, the ceiling and low-contrast indices correlate only 0.13–0.44. The units that keep their choice preference across tasks when the stimulus is strong are largely not the ones that do so when it is weak.
- **Why this could happen.** At ceiling, choice equals the stimulus. At 71 %, a third of the choices are errors, so the index also picks up choice signals that do not follow the stimulus.
- **For the experiment.** The mice are labelled at about 70 %, so the model analogue is labels measured in the matched (low-contrast) setting.
- **A testable prediction.** TI/TD identity in PPC could depend on stimulus strength or difficulty. A neuron labelled TI in an easy session need not be TI in a hard one.
- **This deviates from PROMPT.md**, which assumes stored labels.

### Caveat found after the reliability check: side bias at low contrast

Akhil chose labels measured at low contrast for the ~71 % simulations. Counting the ensemble pools under those labels then exposed a confound.

**At low contrast, almost every network leans strongly to one side.**
- Across the matched label trials, P(right choice) is about 0.2 or about 0.8 in 17–25 of 20–30 network-pairs (median |P(right) − 0.5| = 0.28).
- With input noise the median is 0.09–0.11, and at ceiling it is exactly 0.5.
- So at low contrast the networks reach 71 % mainly by defaulting to one side when the evidence is weak.

**This undermines the low-contrast labels.**
- The index is plain accuracy, and plain accuracy is biased when the two choices are unequal in number.
- The TI units then prefer mostly the minority side of their network. In the T-maze pair, a typical network has about 8 TI units preferring left and about 1 preferring right; the two networks that lean left have the reverse.
- A consistent per-network bias would make the index reproducible within a setting and different across settings. That is exactly the "reorganisation" reported above.
- **So the reorganisation result is not trustworthy until it is recomputed with an index that balances left and right choices.**

**Consequences.**
- Single-preference 10-unit ensembles mostly cannot be drawn from these labels: in the T-maze pair, 6–8 of 10 networks have fewer than 10 TI units of a given preference.
- The 80/20 lean is also unlike mice performing at about 70 %.
- The label choice is on hold. `lib/labels.load_matched_labels` exists but nothing uses it.

### Choice-balanced reliability re-check (follow-up, same day)

**Question.** Does the reorganisation survive when the index scores the left and right accuracies equally, so that a network's lean cannot shift it?

**How.** The same 960 trials per task as before (seed base 204000), with every accuracy in the index (within-task, cross-task and the 0.55 group gate) scored as the mean of the left and right accuracies. Run with `run_reliability.py --balanced`; outputs in `results/reliability_balanced/`; guard passed. At ceiling, the balanced and plain index are identical (choices are 50/50).

**Result** (medians over networks).

| pair (run) | split-half: ceiling | contrast | noise | ceiling vs contrast, corrected for reliability | ceiling vs noise, corrected |
|---|---|---|---|---|---|
| Go Mod1/Mod2 (ReLU) | 0.89 | 0.75 | 0.72 | 0.19 | 0.60 |
| Sac/Pursuit (ReLU) | 0.90 | 0.70 | 0.77 | 0.55 | 0.59 |
| Go Mod1/Mod2 (Softplus) | 0.97 | 0.93 | 0.86 | 0.22 | 0.59 |
| Sac/Pursuit (Softplus) | 0.94 | 0.84 | 0.78 | 0.34 | 0.62 |
| T-maze Vis/Aud (T-maze run) | 0.92 | 0.91 | 0.75 | 0.57 | 0.58 |
| Go Mod1/Mod2 (T-maze run) | 0.90 | 0.70 | 0.73 | 0.13 | 0.61 |

**Choices and pools.**

| setting | median \|P(right) − 0.5\| | TI units preferring the network's less-chosen side | networks with < 10 TI units of one preference, T-maze pair |
|---|---|---|---|
| ceiling | 0.01–0.02 | 0.49–0.52 | 3–4 of 10 |
| noise | 0.05–0.15 | 0.45–0.53 | 3–4 |
| contrast | 0.28–0.30 | 0.47–0.54 | 6–7 |

Pools here use cuts pooled over the 10 networks of the pair. The run-wide stored cuts gave the T-maze pair 25–37 TI units per preference.

**What it means.**
- **Balancing fixes the lopsided TI preferences.** With plain accuracy, TI units piled onto the network's less-chosen side. With balanced scoring, half of the TI units prefer each side.
- **The reorganisation survives balancing,** so it is not a scoring artefact.
  - Corrected ceiling-vs-contrast agreement is 0.13–0.57, and 0.57 for the T-maze pair.
  - Corrected ceiling-vs-noise agreement is 0.58–0.62.
  - Off ceiling, the TI/TD ranking is reliable but only partly the same as at ceiling.
- **The contrast setting still has the 80/20 behavioural lean.**
  - Each network gets to 71 % largely by defaulting to one side, which is unlike a mouse performing at 70 %.
  - The noise setting reaches 71 % with nearly even choices.
  - Its poor score on Yang's direction rule only means the response direction is imprecise. The left/right choice the experiment measures is unaffected.
- **Pools are thin off ceiling.** In the T-maze pair, 3–7 of 10 networks lack 10 TI units of one preference. Those networks drop out of single-preference ensembles.

### Decisions recorded

- Ensemble size 10 only (Akhil). At 10 the T-maze pair lacks Int units in 5–8 networks, TD-R units in 2–3 and non-choice active units in most networks (14 in all). Those networks drop out of that ensemble kind.
- TI/TD cuts: pooled over all eligible pairs and networks of the run, as in Fig. 5 (Akhil). The T-maze run's cuts are 0.474 / 0.632.
- Cue epoch: the first 300 ms after cue onset (Akhil). The full cue runs to trial end and would cover the response read-out.
- Dose SD: within one condition (Akhil).
- Off-ceiling setting: extra input noise on the stimulus rings (Akhil, after the balanced re-check). The low-contrast setting is kept on disk but not used.
- Labels (Akhil):
  - Ceiling simulations use the stored labels.
  - ~71 % simulations use choice-balanced labels measured in the noise setting: `run_labels.py` → `results/labels/matched_noise_balanced_<run>.csv`, loaded by `lib.labels.load_matched_labels`.
  - The label trials are the Phase 1 trials (480 per task, seed base 203000).
  - Cuts are 20/80 % pooled over the 10 networks of each pair. In the T-maze pair that is TI ≥ 0.569 and TD ≤ 0.461; the index range is narrower than at ceiling.
  - Choice lean in this setting: median |P(right) − 0.5| = 0.06–0.13.
- Ensembles (Akhil; `lib/ensembles.py`).
  - **Rule:** in each network, for each choice preference (sign of d′ in the stimulated task), draw 10 units from the 15 most TI-like or TD-like choice-group units. Mixed ensembles take 5 + 5.
  - **Controls:**
    - intermediate: the 15 units of that preference nearest the middle of the cut band;
    - random: any choice-group unit of that preference;
    - non-choice: active units outside the choice group.
  - **Why the top-15 rule.** Under the ~71 % labels a network has only about 9–12 tail units per preference, so the 20 % tail alone cannot supply 20 different draws.
  - **Check on the headline pairs.** Every kind exists in all 10 networks, except non-choice at ceiling in the T-maze pair, where networks have a median of 1.5 active non-choice units; that control is unavailable there.
  - **Fraction of drawn TI/TD units inside the 20 % tail:** 0.80–1.00 at ceiling and 0.56–0.84 at ~71 %.
  - **Mean index of TI / intermediate / TD / random ensembles:**
    - T-maze at ceiling: 0.90 / 0.56 / 0.33 / 0.64;
    - T-maze at ~71 %: 0.59 / 0.53 / 0.45 / 0.52.
    - At ~71 % the TI and TD ensembles differ much less in index, so expect smaller TI-vs-TD contrasts there.
- Gate 0 protocol (Akhil):
  - excitation is the headline, with inhibition secondary;
  - stimulation in both tasks;
  - TI or TD ensembles targeted;
  - many trials (power analysis up to 800 per condition);
  - both behaviour and non-targeted neurons measured;
  - an accuracy target of about 0.70.

## Phase 2 pilot: T-maze pair, one network set (2026-10-29)

`run_phase2.py --out phase2_pilot`; figures in `notebooks/holo_predictions.ipynb` and `figures/pilot_*.svg`; guard passed.

**Setup.**
- Network set: `tm_relu_partial_g100`, 10 networks.
- Ensembles: drawn by their choice preference in the visual task; all 11 kinds × 20 draws.
- Stimulation: excitation in the last 300 ms before go, at 1, 4 and 16 within-condition SD (the same absolute current in both settings), in each task on its own 400 test trials.
- Settings: ceiling and ~71 % (noise).
- Comparison: every stimulated trial against its unstimulated twin.
- Timing: 2,520 stimulated runs (each covering all 10 networks) at 1.10 s each on CPU, 48 min in all.

**Result: the ~71 % setting.** Signed ΔP(choice toward the ensemble's preference), mean ± s.e.m. over 10 networks (20 draws averaged within a network):

| dose | TI | random | intermediate | TD |
|---|---|---|---|---|
| 1 SD, visual / auditory | 0.005 / 0.005 | 0.002 / 0.003 | 0.001 / 0.001 | 0.001 / 0.001 |
| 4 SD | 0.018 ± 0.004 / 0.027 ± 0.003 | 0.007 / 0.011 | 0.002 / 0.006 | 0.005 / 0.004 |
| 16 SD | 0.162 ± 0.026 / 0.168 ± 0.019 | 0.061 ± 0.011 / 0.068 ± 0.010 | 0.024 / 0.036 | 0.023 ± 0.024 / 0.024 ± 0.014 |

- TI is positive in 9–10 of 10 networks at every dose.
- TD at 16 SD is positive in 7–9 of 10 networks, with one network clearly negative (−0.17 visual).

**Result: across tasks.** The same TI ensembles push both tasks toward their visual-task preference (the top-right quadrant of `pilot_cross_task_scatter.svg`). TD ensembles move the other task little, and sometimes move their own task the wrong way.

**Result: ceiling.**
- Choices do not move at 1–4 SD.
- At 16 SD, TI ensembles flip 0.21–0.29 of choices toward their preference and random ensembles 0.06–0.09 (10 of 10 networks each).
- At 1–4 SD, exciting a TI or random ensemble shifts the decision variable slightly *against* its preference in 9–10 of 10 networks. The shift is about 1–2 % of the decision variable's range. TD and intermediate ensembles show no consistent sign.

**What it means (pilot, one network set; not yet a robust prediction).**
- Off ceiling, a 10-unit TI ensemble biases choice toward its preference in both tasks. It is 2.5× stronger than a random choice ensemble of the same size and dose, and about 7× stronger than TD or intermediate ensembles.
- This needs the ReLU and Softplus Go Mod replications and the influence-matched controls (Phase 3) before it is called a prediction.
- The small opposite-sign shift at ceiling looks like network compensation at low drive, possibly the "like suppresses like" seen by Chettih & Harvey 2019. It is worth following in the influence maps.

**Bug found and fixed.** The pilot's "rate change as a fraction of selectivity" column took a per-unit median of signed fractions. That mixed right- and left-preferring units and blew up on near-zero selectivities, so it is not usable. `run_phase2.py` now records the ensemble mean rate change divided by its mean |selectivity|. Nothing else used the column.

**Cost of the full grid.**
- At 1.1 s per run, the T-maze pair alone would take about 12 h for: 2 settings × 2 draw tasks × 2 stimulated tasks × 3 epochs × 5 doses × 11 kinds × 20 draws, excitation only. The cue and whole-trial epochs start earlier, so each of their runs costs about 2× more.
- Ways to reduce it:
  - fewer draws (10);
  - doses that matter: nothing moves below 4 SD at ceiling;
  - MPS instead of CPU (not yet timed).

## Recruitment pilot (2026-10-29)

- **Design and hypotheses:** `HYPOTHESES_recruitment_2026-10-29.md` (hashed before the run) and addendum 1 (raw rate change as the primary measure).
- **Runner and outputs:** `run_recruitment.py` → `results/recruitment_pilot/` (640 stimulated runs, 12 min, guard passed).
- **Analysis code:** `lib/recruitment.py`.
- **Figures:** notebook section R and `figures/recruit_*.svg`.
- **Full write-up:** `report_recruitment_2026-10-29.html`.

**Result at ~71 % correct, 16 SD, T-maze networks.** Exciting 10 TI units:

| non-stimulated group | Δ rate, visual / auditory task | networks with this sign |
|---|---|---|
| other TI, same preference | +0.041 / +0.053 | 10/10 |
| TI, opposite preference | −0.052 / −0.064 | 10/10 |
| TD, same preference | −0.031 / −0.019 | 10/10 |
| TD, opposite preference | −0.018 / −0.030 | 10/10 |

- **Specific to TI stimulation:** the specificity contrast (TI-same minus TD-same, TI stimulation minus random) is +0.050 / +0.047, in 10 of 10 networks.
- **Verdicts:**
  - H1 (backbone amplification) and H2 (push-pull) both hold.
  - H3 (like suppresses like) is rejected.
  - H6 (task-gated) is rejected: response correlation across tasks 0.93–0.95.
  - H5 (shared input, not coupling) is rejected at the group level. Per unit, noise correlation explains only 5–9 % of the response.
  - H4: the responder's label adds ≤ 0.02 R² over the direct weights.
- **Exploratory:** the direct weights reproduce about 60 % of the TI-same recruitment; the rest comes from the network.
- **Ceiling:** recruitment is broader there; intermediate units are excited strongly.
- **Still needed:** replication in the Go Mod networks, influence matching, and conversion to measured units.

## Replication and influence-matched controls (2026-10-29)

- **Plan:** `HYPOTHESES_recruitment_2026-10-29_addendum2.md` (hashed before the runs).
- **Runners and outputs:**
  - `run_influence_match.py` → `results/influence_match/<run>/`;
  - `run_recruitment.py --extra-ensembles …` → `results/recruitment_v2/<run>/`.
- **Size:** three network sets, 2,856 stimulated runs; guard passed.
- **Figures and write-up:** notebook section V, `figures/replication_*.svg`, `report_replication_2026-10-29.html`.

**Robust** (≥ 9/10 networks in all three sets, both tasks, ~71 % correct, 16 SD):
- TI stimulation suppresses opposite-preference TI units (−0.05 to −0.08);
- it suppresses same-preference TD units (−0.013 to −0.031);
- its TI-over-TD recruitment beats a random choice ensemble's (+0.016 to +0.050).

**Model-dependent:**
- recruitment of same-preference TI units (+0.026 to +0.053; 8/10 networks in one Go Mod ReLU cell);
- specificity against influence-matched random controls: T-maze +0.025 to +0.028, Softplus +0.025 to +0.027, Go Mod ReLU +0.007 to +0.008 (7/10).

**Also replicated:**
- no task gating (r 0.90–0.98);
- a noise-correlation backbone (TI-same +0.25 to +0.29) that weakly predicts single-unit responses (R² ≈ 0.06).

**Influence.** At ~71 %, TI ensembles have 20–45 % more network influence than random ensembles; most TD ensembles cannot be matched to them (24–70 % matched).

**Fixed before this analysis:** `lib/recruitment.prepare` took responder preferences from the wrong task for non-T-maze pairs. T-maze numbers are unchanged and were reproduced exactly.

## Phase 4: measured read-out and trials needed (2026-10-29)

- **Plan:** `PLAN_phase4_2026-10-29.md` (hashed).
- **Code and outputs:** `run_phase4.py` and `lib/power.py` → `results/phase4/`.
- **Figures and write-up:** notebook section P, `figures/phase4_*.svg`, `report_phase4_2026-10-29.html`. Guard passed.

**Measurement noise.** At ~71 % correct, the model units already decode the choice worse than PPC cells (0.54–0.56 vs 0.60), so the recalibrated k = 0 in all three sets. The stored ceiling k is reported as a pessimistic bound.

**Trials per arm for 80 % power, 16 SD** (median over networks; task 1 / task 2):

| contrast | T-maze ReLU | Go Mod ReLU | Go Mod Softplus |
|---|---|---|---|
| opposite-preference TI ↓ | 53 / 83 | 111 / 150 | 147 / 184 |
| same-preference TD ↓ | 73 / 245 | 272 / 520 | 160 / 142 |
| specificity vs random | 145 / 1,965 | 612 / 4,048 | 1,417 / 1,381 |
| same-preference TI ↑ | 209 / 920 | 2,266 / 1,434 | 2,617 / 2,096 |
| specificity vs influence-matched | 667 / 870 | 2,196 / 2,519 | 2,035 / 4,907 |
| choice, TI vs influence-matched random | 717–5,723 across sets and tasks | | |

**At 4 SD,** every contrast needs thousands of trials.

## Gate 3: predictions draft (2026-10-30)

`PREDICTIONS_holo.md` is drafted and awaiting Akhil's approval. It is not hashed.

Checks made while drafting that update earlier statements:
- **TI vs influence-matched ensembles, choice.** Influence-matched random ensembles produce 59–79 % of the TI choice effect (+0.079 to +0.124, 10 of 10 networks). TI still exceeds them (+0.031 to +0.064), but only 7–8 of 10 networks in the T-maze set. The pilot's "about 2.5× a random ensemble" compares with unmatched ensembles only; against matched ensembles TI is about 1.3–1.7×.
- **Match quality on test trials.** Matched random ensembles had 96–102 % of the TI ensembles' influence, by network, as addendum 2 required.
- **Dose in experimental units.** At ~71 % correct, 16 SD moves targeted TI cells by 2.5–4.7 of their trial-to-trial SDs (4.6–10× their left–right difference); 4 SD by 0.4–0.7 SDs (0.7–1.4×).
- **Labels across settings.** The choice-balanced table above left out Sac / Pursuit in the T-maze run (ceiling vs noise, corrected ρ 0.71), so the full range is 0.58–0.71.

## Gate 3: predictions frozen (2026-10-30)

`PREDICTIONS_holo.md` was approved by Akhil and frozen; see `PREDICTIONS_holo.sha256`.

The first frozen version stated that no stimulation data had been looked at. That had not been confirmed, so it was removed and the file rehashed within minutes, before anything relied on the hash. The file therefore makes no statement about whether stimulation data had been seen.

**Data status at the freeze.** Akhil confirmed after the freeze that no stimulation data had been seen; see `NOTE_2026-10-30_data_status_at_freeze.md`. The frozen file itself is unchanged.
