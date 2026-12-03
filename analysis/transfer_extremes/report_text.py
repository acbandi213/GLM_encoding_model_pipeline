"""Result paragraphs shared by the notebook (build_notebook.py) and the HTML report (build_report.py).
Written from the executed numbers of 2026-10-15 (M2 = IS-2-1L 04-10 + JP-2-1L 08-25); update together with the cache."""

RESULTS = {
    'single': r"""### What §3 shows

**M2 single cells keep most of their preference, about as much as PPC cells.**
* The M2 histogram sits right of chance: mean 0.563 [0.541, 0.590] vs a null of 0.500. PPC's mean is 0.578, and M2's
  is a little lower only because M2 cells are a little more weakly tuned (within-task accuracy 0.59 vs 0.61).
* Corrected for tuning, the share of single-cell accuracy that survives the switch is:

  | population | share that survives [95 % CI] |
  |---|---|
  | M2 | 0.86 [0.64, 0.99] |
  | PPC, same two mice | 0.70 [0.61, 0.78] |
  | PPC, all | 0.78 [0.74, 0.82] |
  | FEF | 0.23 [0.17, 0.28] |

* With two sessions, M2 cannot be called more invariant than PPC: the CIs overlap.

**Human choice cells do not keep their preference across tasks; across effectors, the same cells keep it fully.**
* The task histograms are centred near chance: dACC 0.519, preSMA 0.516, both CIs including 0.500. They are not
  left-shifted, so the cells do not reverse their preference; they mostly fail to carry it over.
* Share across task: dACC 0.36, preSMA 0.42. The CIs run from below 0 to about 0.87, because on held-out trials human
  choice cells decode choice at only 0.54, which leaves very little accuracy to divide.
* The same cells across effector: preSMA 1.06 [0.83, 1.55], dACC 1.16 (CI too wide to use).
* 83 % of these choice neurons keep their preference across effector vs 64 % across task, against 50 % by chance.

**Meaning.** Minxha's dissociation is visible cell by cell: effector carries over, task barely. M2 sits at the
invariant end together with PPC.""",

    'population': r"""### What §4 shows

**M2 population: transfer as good as PPC, not better.**

| population | within | across | share that survives | share at 100 cells |
|---|---:|---:|---:|---:|
| M2 (both sessions: 0.76, 0.77) | 0.83 | 0.75 | 0.77 | 0.77 |
| PPC, same two mice | 0.95 | 0.87 | 0.81 | 0.74 |
| PPC, all | 0.93 | 0.88 | 0.88 | 0.82 |
| FEF | 0.89 | 0.65 | 0.39 | 0.29 |

**Human MFC population: weak transfer across task, full transfer across effector.**
* Across task, MFC drops from 0.74 within to 0.55 across (null 0.50, p = 0.025), a share of 0.19:
  * dACC 0.66 → 0.57 (share 0.46)
  * preSMA 0.74 → 0.55 (share 0.20)
* Across effector, across-decoding is at least as good as within in every region: MFC 0.73 → 0.77, a share of 1.16.
* The paper's decoder (each task z-scored on its own) gives the same across-task number as NB2's decoder (0.546 vs
  0.547). The weak transfer is therefore not caused by a task-wide offset in firing.""",

    'summary': r"""### What §5 shows

**Across all eight populations, the single-cell share predicts the population share (rank correlation 0.90).**
* Human cells across effector are at full transfer on both measures.
* M2 and PPC are high (0.7–0.9).
* FEF and human cells across task are low (0.2–0.4).
* The points lie near the diagonal: how much each cell keeps of its preference sets how much the population code
  carries over.

**What this means for the figure.**
* **(a) M2.** In these two sessions M2 is at the invariant end, but it cannot be told apart from PPC: about 77–86 %
  survives in M2 vs 70–88 % in PPC. The defensible claim is that M2 carries over as well as the best PPC data, not that
  it carries over fully or better than PPC.
* **(b) Human MFC.** Across task, transfer is weak and the choice-neuron histogram is centred, not left-shifted. Across
  effector, the same cells and the population carry over fully. This gives the clearest within-dataset demonstration
  that the single-cell measure tracks population transfer.

**Caveats to state.**
1. **The two M2 sessions were chosen after seeing the data.** They are the sessions with a choice code in both contexts,
   and that choice favours transfer. The three dropped sessions transfer much less (population share 0.29–0.47, §6).
   Either record more M2 sessions or state the selection rule plainly.
2. **M2 is two sessions in two mice.**
3. **The human single-cell task shares have CIs spanning 0 to about 0.9.** The human result rests on the population
   numbers and on the task vs effector contrast in the same cells.
4. **Human population ranges are spread over rotations** (which trial blocks train and which test), not
   participant-level CIs.""",
}
