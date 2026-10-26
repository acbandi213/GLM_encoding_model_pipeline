# Reviewer checks — summary of all stages (2026-10-22 to 2026-10-26)

An independent review of the Nature draft raised six analysis questions; five came from the reviewer and one (the mouse analysis window)
was added by Akhil. This document goes through them one by one:

1. the question;
2. what we did;
3. the result;
4. what it means for the paper.

Every number is from the **full setting** of the paper's own code (10 trial splits × 2 directions, 5 draws per subset, 50 random removals)
on the **v5 data**: the mouse window is −2 to −1 s before turn onset, the macaque window ±50 ms around movement onset. The session is the
unit of analysis. Tests are two-sided Wilcoxon signed-rank with exact P.

The detailed reports, with every table, are `REPORT_stage0.md` … `REPORT_stage5.md` and `REPORT_window_pilot.md` in this folder. The
notebooks (`stage*.ipynb`) are executed and saved with outputs.

**Ground rules.**
- Nothing that existed was overwritten.
- New behaviour was added as flags on the existing functions. Each flag's default reproduces the old tables byte for byte, and this was
  checked.
- Old caches keep their names.

---

## At a glance

| # | reviewer question (short) | answer | consequence for the paper |
|---|---|---|---|
| 6 | Which time window does the mouse index use? | Not the decision window: it averaged most of the trial, including the turn and 1 s after it | **All mouse analyses moved to −2 to −1 s (v5)**; new ED Fig. S9 shows every window |
| 1 | Does transfer survive if preprocessing is frozen on the source task? | Yes, in both species; no significance call changes | Add as a robustness statement; the macaque drop is larger (−0.04 to −0.07) |
| 2 | Does the index measure consistency or just strength? | Both. The TD deficit is consistency; about half of the mouse TI advantage is strength | Report the strength-matched comparison and the retained fraction |
| 3 | Is the macaque TD reversal a backward-step pursuit artefact? | Partly. The *reversal* is a backward-step effect; the *lack of transfer* is not | **New ED Fig. S10**; reword "TD reverse" → "TD do not transfer, and reverse on backward steps" |
| 4 | Would random mixing of neurons give the same index distribution and subset effects? | It gives the same subset effects; only the mouse excess of TI neurons is beyond random mixing | Present TI / TD subset effects as a property of population geometry, not of cell types |
| 5 | Robust per animal, to block structure, choice imbalance, within monkey? | Yes. Blocked halves shrink the mouse effects by ~¼–⅓; the macaque % TD trend reverses between monkeys | Per-animal panel, hierarchical CIs, note on Fig. 4l |

A risk that came up along the way and is not yet addressed: **mouse running speed alone decodes the choice across tasks better than the
neurons do** in every window before the end of the arm (see §6).

---

## 6 (first, because it changed everything after it) · Which time window does the mouse index use?

**Question.** The paper says the index and the readouts use "the decision window, 2 to 1 s before turn onset". Is that true?

**What we did.**
- Traced the window in the code (Stage 0).
- Rebuilt it from the raw imaging epochs, checking that it reproduced the stored matrices exactly.
- Ran a 7-session pilot of the result in nine different windows.
- Then moved every mouse analysis to the paper's stated window: a new data-build notebook in `paper_figures/`, one window definition in
  `paper_figures/windows.py`, and Figures 3, 4 and S4–S8 rerun.
- Built ED Fig. S9 with the result in seven windows.

**Result.**
- **The old window was not the decision window.** The index and the Fig. 3–4 readouts averaged 105 frames:
  - the first 3.8 s of the trial (cue and early stem);
  - the 2 s before the mouse reaches the end of the arm;
  - about 1 s after it.

  Only 15 of the 105 frames were in the stated 2–1 s window. One piece was also mis-aligned: it was locked to the trial end, not to arrival.
  Fig. 2 alone used the correct window.
- **In the corrected window (v5), the main result holds:**

  | | TD-only | random | TI-only |
  |---|---|---|---|
  | across-task accuracy, v5 | 0.499 | 0.738 | 0.847 |
  | v4 | 0.539 | 0.790 | 0.905 |

  All comparisons are P ≤ 1.2e-10.
- **TD-only is now exactly at chance:** "does not transfer", rather than "barely transfers".
- **The ordering holds in all seven windows** of ED S9 (P ≤ 1.9e-9 in each).
- **What changed in significance or direction:**
  - ED 4a (% TD vs within-task accuracy) is now n.s. (r −0.46 → −0.29, P = 0.079);
  - ED 4c (% TI vs behaviour) is now n.s. (r +0.41 → +0.11, P = 0.49);
  - ED 6a: TD neurons now couple more to other TD neurons than to TI neurons. This is the reverse direction, still significant
    (P = 0.0029).
- **The labels depend on the window.** Only 42 % of the old TD neurons are TD in v5, and 49 % of the old TI neurons are TI, so example
  neurons and neuron sets changed. Macaque numbers are unchanged.

**What it means.**
- The text now matches the analysis.
- The core claim is not an artefact of averaging over the turn or the outcome period.
- TI / TD membership is a property of a neuron *in a given epoch*, not a fixed identity across the trial. The text should not imply that
  the same neurons are TI throughout the trial.
- Two ED correlations that used to be significant no longer are and should be removed or softened.

---

## 1 · Does transfer survive frozen preprocessing?

**Question.** In every readout the target task was z-scored with its own mean and s.d. Would transfer survive if the whole mapping from
activity to prediction were fixed on the source task?

**What we did.** We added two readout options:
- *zsrc:* each neuron's mean and s.d. come from the source task's training trials only and are applied unchanged to the target task. There
  is no recentring of the target task. Within task, the statistics are estimated inside each training fold.
- *raw:* activity as stored, with no scaling at all.

We reran Fig. 2 (with its own pipeline), the Fig. 4h,n three-point and the ED 5 removal under both. We also recomputed the index on
per-task-recentred activity.

**Result.**

| across-task accuracy | paper (per-task z-score) | zsrc | raw |
|---|---|---|---|
| Fig. 2, all choice neurons, mouse | 0.829 | 0.813 | 0.792 |
| Fig. 2, macaque | 0.630 | 0.589 | 0.564 |
| Fig. 4h mouse TD / random / TI | 0.499 / 0.738 / 0.847 | 0.498 / 0.731 / 0.863 | 0.496 / 0.693 / 0.825 |
| Fig. 4n macaque TD / random / TI | 0.318 / 0.597 / 0.803 | 0.341 / 0.586 / 0.784 | 0.382 / 0.575 / 0.744 |

- Across-task accuracy stays above chance everywhere (macaque raw: P = 4.4e-5).
- The ordering TI > random > TD holds everywhere.
- The removal effects keep their signs and significance.
- **No significance call changed** in Fig. 2, Fig. 4h,n or ED 5.
- Removing each neuron's per-task baseline before computing the index leaves 78 % (mouse) and 88 % (macaque) of TD neurons in the TD tail.

**What it means.**
- Partial transfer is not created by recentring the target task.
- In the mouse, freezing costs almost nothing (−0.017, P = 0.06). In the macaque it costs 0.04–0.07, but transfer remains.
- Most TD neurons are not just neurons whose baseline shifts between tasks.

Detail: `REPORT_stage1.md`.

---

## 2 · Consistency across tasks, or signal strength?

**Question.** A weakly tuned neuron has an index near 0.5 whatever its consistency. Does the TD tail just collect weak neurons and the TI
tail strong ones?

**What we did.** Five analyses:
1. A per-neuron "transfer ratio", (index − 0.5) / (within − 0.5), which divides out the neuron's own strength.
2. TI-only and TD-only populations compared with random populations matched to them, neuron for neuron, in within-task strength.
3. Tail sizes of 10 / 20 / 30 %.
4. Split-half reliability of the index against a label-shuffle null.
5. The share of within-task signal that transfers, per session.

**Result.**
- **Strength-matched comparison** (the direct test):

  | across-task accuracy | TD-only | random matched to TD | random | random matched to TI | TI-only |
  |---|---|---|---|---|---|
  | Mouse (35) | 0.499 | 0.708 | 0.738 | 0.807 | 0.847 |
  | Macaque (15) | 0.318 | 0.594 | 0.597 | 0.658 | 0.803 |

  - **TD vs its matched random:** −0.21 in the mouse (1/35 sessions above) and −0.28 in the macaque (0/15). Matching for strength
    barely changes the TD gap.
  - **TI vs its matched random:** +0.04 in the mouse (34/35 sessions) and +0.14 in the macaque (14/15). About 60 % of the mouse TI
    advantage, and about 30 % of the macaque one, is stronger tuning.
- **The index correlates with strength** (Spearman 0.62 mouse, 0.27 macaque). The strength-normalized ratio removes that (0.11 / 0.05) and
  still separates the classes.
- **The index is reliable:** split-half ρ = 0.52 (mouse) and 0.59 (macaque), against a null near 0.
- **Every effect holds** at 10, 20 and 30 % tails.
- **Share of the within-task signal that transfers:**

  | | TI-only | random | TD-only |
  |---|---|---|---|
  | Mouse | 90 % | 72 % | 9 % |
  | Macaque | 84 % | 33 % | −53 % |

**What it means.**
- The TD deficit is about consistency, not weak tuning.
- The TI advantage is partly strength, especially in the mouse. The paper should say so and show the strength-matched comparison.
- The retained fraction is the clearest single number for the main text.

Detail: `REPORT_stage2.md`.

---

## 3 · Is the macaque TD reversal a backward-step pursuit artefact?

**Question.** On backward-step pursuit trials the target first appears on the side opposite to the eye movement. A unit that codes the
target's side would then look reversed between saccade and pursuit. Does the reversal disappear on forward-step trials?

**What we did.**
- Took monkey S (16 sessions; monkey Y has backward steps only).
- Balanced movement directions and trial counts between step conditions.
- Computed every unit's index, and the Fig. 4n TD-only / random / TI-only readouts, separately on forward-step and on backward-step
  pursuit trials.
- Used the GLM step term as an extra check.
- **Made this ED Fig. S10** (`paper_figures/figure_s10.ipynb`), at Akhil's request.

**Result.**

| across-task accuracy (14 sessions) | TD-only | random | TI-only |
|---|---|---|---|
| forward step | 0.479 | 0.689 | 0.881 |
| backward step | 0.278 | 0.503 | 0.692 |

- On forward steps TD-only is at chance (P = 0.71 vs 0.5). On backward steps it is below 0.5 in 13/14 sessions. The *reversal* is a
  backward-step effect.
- On forward steps TD-only is still far below random (P = 6.1e-4). The *lack of transfer* is not a target-position effect.
- Backward steps hurt every population, not only TD:
  - random falls to chance;
  - TI-only loses 0.19;
  - TI units' index drops too (16/16 sessions).
- Among the paper's TD units:
  - 37 % are reversed on both step directions (movement-related);
  - 24 % follow the target's side (consistent forward, reversed backward). This pattern is equally common among TI units (23 %).
- The GLM step term is tiny and identical for TI and TD units (P = 0.39). It codes forward vs backward only, so it cannot test this idea.

**What it means.**
- The macaque Fig. 4 numbers pool both step directions and are dominated by backward trials: era-2 sessions have three times more backward
  than forward steps. The paper should say so and show S10.
- "FEF TD units reverse" should become "FEF TD units do not transfer; on backward-step trials, where target and movement are on opposite
  sides, they reverse".
- The mouse and the macaque then tell the same story: TD units do not transfer.

Detail: `REPORT_stage3.md`; figure `paper_figures/figure_s10.ipynb`.

---

## 4 · Would random mixing of neurons reproduce the result?

**Question.** Does a surrogate population with the same geometry, but random single-neuron mixing, give the same index distribution and the
same TI / TD subset effects? If it does, the tails say nothing about single neurons.

**What we did.**
- Per session, multiplied the (per-task z-scored) activity of all choice neurons by a random rotation, the same for both tasks.
- The rotation keeps every population readout and the alignment of the two tasks' coding directions, and destroys which neuron is which.
- Ran 50 rotations of every session through the paper's own index, class and three-point code.
- Ran a second surrogate that rotates only inside the 3-D coding / task subspace.

**Result.**

| | real | rotated (mean of 50) | P |
|---|---|---|---|
| Mouse, share beyond the TI cut | 20.0 % | 12.9 % | 0.0196 |
| Mouse, share beyond the TD cut | 20.0 % | 19.4 % | 0.24 |
| Macaque, beyond the TI cut | 20.0 % | 20.4 % | 0.51 |
| Macaque, beyond the TD cut | 20.0 % | 26.3 % | 0.0196 |

P = 0.0196 is the smallest possible with 50 rotations (outside every rotation).

- **TI-only > random > TD-only on the rotated units** in 50/50 rotations, at nearly the same size:

  | | real | rotated | P |
  |---|---|---|---|
  | Mouse TI − random | +0.113 | +0.118 | 0.14 |
  | Mouse TD − random | −0.235 | −0.195 | 0.0196 |
  | Macaque TI − random | +0.210 | +0.213 | 0.78 |
  | Macaque TD − random | −0.279 | −0.284 | 0.71 |

- The 3-D-subspace surrogate gives *heavier* tails than the data (about 49 % vs 40 % in the two tails).

**What it means.**
- The subset effects (three-point, sweep, removal) follow from the population geometry: partly aligned coding directions plus
  unit-to-unit variation. Any reliably labelled units show them, so they are **not evidence for distinct TI and TD cell types**. That is
  consistent with the paper's "graded tails" framing, which should be kept.
- The one single-neuron result beyond random mixing: in the mouse, more neurons than expected sit on the shared (TI) side (20 % vs 13 %).
- The macaque shows no excess in either tail.

Detail: `REPORT_stage4.md`.

---

## 5 · Robustness: per animal, block structure, choice imbalance, within monkey

**Question.** Do the main effects hold per animal, when labels and readouts come from different parts of the session, with balanced
accuracy, and within each monkey?

**What we did.**
- Ran the three-point per animal.
- Ran the composition correlation within each monkey, plus a partial correlation controlling for monkey.
- Ran a hierarchical bootstrap over mice: resample mice, then sessions within each mouse.
- Reran with *blocked* trial halves: the first half of each task's trials in time labels the neurons, the second half is read out, and the
  reverse.
- Scored every readout with *balanced* accuracy.
- Redrew ED 1a without the 55 % display floor.

**Result.**
- **Per animal:** TI-only > random > TD-only in all 9 animals (35/35 mouse sessions for TI > random; 14/14 monkey S sessions).
  Monkey Y contributes one session.
- **Within monkey:**
  - % TI predicts transfer in both monkeys (S r = +0.55, Y r = +0.74; controlling for monkey, r = +0.54, P = 0.011).
  - % TD is strongly negative in S (r = −0.71) but positive in Y (r = +0.79, P = 0.06, n = 6). The pooled Fig. 4l null (r = −0.32) mixes
    the two; controlling for monkey gives r = −0.58, P = 0.006.
- **Hierarchical bootstrap:** the 95 % intervals widen by about 1.2–2 times, and none reaches zero. Examples: TI − random [0.082, 0.130];
  TD − random [−0.301, −0.174].
- **Blocked halves:** every effect stays significant.
  - Mouse TD-only rises from 0.499 to 0.554.
  - The mouse composition r shrink: % TI 0.68 → 0.44, % TD −0.55 → −0.39.
  - The macaque is essentially unchanged.
- **Balanced accuracy:** differs from plain accuracy by at most 0.007 and changes nothing. Macaque choices are balanced by design; mouse
  choice proportions span 0.21–0.84 in single sessions, but midpoint thresholds absorb that.
- **ED 1a raw:** visual 71.6 %, audio 67.8 %, P = 0.35. Same conclusion; the unfloored panel is saved.

**What it means.**
- The effects are not carried by one animal, by slow drift within a session, or by unequal choices.
- Some of the mouse effect *size* comes from labels and readouts sharing slow drift. Blocked halves give a more conservative estimate, worth
  reporting.
- The Fig. 4l legend should say that the two monkeys show opposite % TD trends.

Detail: `REPORT_stage5.md`.

---

## The risk that remains: running

ED Fig. S9b compares running speed with the neurons:

| across-task accuracy, mouse | lateral running speed alone | all choice neurons |
|---|---|---|
| paper window (−2 to −1 s) | 0.927 | 0.830 |

Running beats the neurons in every window before the mouse reaches the end of the arm. This repeats the earlier Fig. 2 running control,
where little of the neural decoding survived regressing running out. None of the reviewer checks address it, and a reviewer could argue
that the shared "choice" code is a shared movement code. It needs its own analysis, for example readouts with running regressed out or on
running-matched trials, before resubmission.

## What changed in the code and figures

**Figures:**
- `paper_figures/`: v5 window everywhere (`windows.py`, `00_data_build.ipynb`).
- New ED Fig. **S9** (the result in seven windows) and **S10** (forward vs backward pursuit steps).
- Every figure notebook ends by writing a full-page SVG laid out like the .ai page.

**Sandbox flags** (each off by default and out of the cache hash):
- `norm='zsrc'`, frozen preprocessing (Stage 1);
- `match='wmax5'`, strength-matched random draws (Stage 2);
- `e['decode_mask']`, restricting the readout trials (Stage 3);
- `halves='blocked'` (Stage 5; also fixes the old bug that the sandbox ignored the blocked mode);
- `metric='balanced'` (Stage 5).

**`setup_fig2.py`:** frozen conventions and the balanced metric.

All defaults were verified byte-identical to the cached tables.
