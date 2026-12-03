"""Writes analysis/reports/results_2026-10-15_transfer_extremes.html — a self-contained report (figures inlined as SVG).

    python analysis/transfer_extremes/build_report.py

Reads the SVGs the notebook saved (figures/paper/FigS_transfer_extremes/) and the cached tables; text from report_text.py
plus the framing below. Re-run after re-executing the notebook.
"""
import os
import re

import markdown
import pandas as pd

from analysis.transfer_extremes.report_text import RESULTS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
FIG = os.path.join(ROOT, 'figures', 'paper', 'FigS_transfer_extremes')
OUT = os.path.join(ROOT, 'analysis', 'reports', 'results_2026-10-15_transfer_extremes.html')
CACHE = os.path.join(HERE, 'cache')


def svg(name, width=None):
    s = open(os.path.join(FIG, name + '.svg')).read()
    s = re.sub(r'<\?xml[^>]*\?>', '', s)
    s = re.sub(r'<!DOCTYPE[^>]*>', '', s)
    if width:
        s = re.sub(r'<svg ', f'<svg style="width:{width};height:auto" ', s, count=1)
    return f'<div class="fig">{s}</div>'


def md(text):
    return markdown.markdown(text, extensions=['tables'])


SURV = pd.read_csv(os.path.join(CACHE, 'survival.csv')).set_index('set')

top = r"""
# The two ends of the transfer range: mouse M2 and human MFC

*2026-10-15 · notebook `analysis/notebooks/FigS_transfer_extremes.ipynb` · code `analysis/transfer_extremes/`*

## Answer in five lines

1. **Mouse M2 (two sessions: IS-2-1L 04-10, JP-2-1L 08-25).** Single choice cells keep about 86 % of their choice
   accuracy when the context switches, and the population code keeps about 77 %. That is the invariant end of the
   range, but **level with PPC (70–88 %), not above it.**
2. **Human MFC (Minxha).**
   * Across task, the population keeps about 19 % (dACC 46 %, preSMA 20 %).
   * The single-cell snCCGP histogram is **centred at chance, not shifted left**: cells mostly fail to carry their
     preference over, they do not reverse it.
3. **The same human cells across effector** (button vs eye) keep about 100 %, at both the single-cell and the
   population level. This is Minxha's dissociation, now visible cell by cell.
4. **Across all eight populations** (M2, PPC, PPC same mice, FEF, dACC / preSMA × task / effector), the single-cell
   share predicts the population share (rank correlation 0.90).
5. **Main caveat:** the two M2 sessions were picked after seeing the data. The three dropped ones transfer much less.

## What was asked

The paper shows mouse PPC and macaque FEF carry their choice code only partly between task contexts, with single choice
neurons on a continuum from task-invariant (TI) to task-dependent (TD). The question here is what the two ends look
like:
* **(a)** mouse secondary motor cortex (M2), expected to carry over fully;
* **(b)** human medial frontal cortex (Minxha et al. 2020), where choice is reported not to carry over between
  categorisation and memory tasks, only between button and eye answers.

## How (the same steps for every dataset)

1. **Choice neurons, one rule, no encoding model.** In each task, a cell's weight on the choice decoder (the difference
   between the two choices' mean z-scored activity) must beat 1,000 label shuffles (p < 0.0253 in either task).
2. **snCCGP per choice neuron** with the paper's estimator. Train a one-cell threshold on one task, test it on the
   other, and score as balanced accuracy. Chance is 0.5: the shuffle-null centre is 0.500 in every dataset.
3. **Share that survives** = (snCCGP − 0.5) / (within-task accuracy − 0.5).
   * Why: a cell's snCCGP cannot exceed its own within-task accuracy, and human cells decode choice at only about
     0.56. Raw histograms therefore cannot be compared across datasets; the share can.
   * Held out: cells are picked on half of the trials and scored on the other half, over 10 halvings in both
     directions.
4. **Population decoding** with the paper's coding-direction decoder on all cells (no selection), within vs across task.
   * Animals: per session.
   * Human: NB2's pseudopopulation, 12 block rotations, with a 200-permutation null.
   * Every population is also decoded from 100-cell draws, to match size.

**Data:**
* **M2:** two sessions, 2,595 ROIs.
* **PPC:** the paper's 39 sessions, 60,495 ROIs; the same two mice's 4 PPC sessions are the direct comparison.
* **FEF:** 26 sessions, 11,878 QC-passed units.
* **Human:** 27 sessions, 13 participants; dACC 254 and preSMA 351 neurons, reply-aligned window (−1, 0.5] s.
"""

examples = """
## What the cells look like

Top row of each figure: the strongly tuned choice cell that keeps its preference best. Bottom row: the one that keeps
it worst.

**Left, M2.** Left vs right choices in the visual and audio contexts. The bottom cell flips its preference between
contexts.

**Right, human.** Yes vs no answers in the categorisation and memory tasks.
"""

single_figs = """
## 1 · Single choice neurons

**Left.** snCCGP histograms (density, shared axes). The dashed line is the shuffle null (0.500); the triangle and bar
are the mean with its 95 % CI. Black outlines show the paper's GLM group (PPC, FEF) or the same mice's PPC (M2 panel).

**Right.** The share that survives (held-out, 95 % CI); the dotted line marks full carry-over. Below it: the same human
cells across task (x) vs across effector (y).
"""

pop_figs = """
## 2 · Whole populations

All cells, the paper's coding-direction decoder, balanced accuracy.

**Top.** Animals, per session: open circles are sessions, filled circles the mean ± SEM.

**Bottom.** Human pseudopopulation: mean ± SD over 12 rotations. The grey band is the 95 % range of the label-shuffle
null.
"""

summary_fig = """
## 3 · Everything on one plot

* **x:** the single-cell share that survives.
* **y:** the population share that survives, from 100-cell draws.
* **Bars:**
  * Animals: session-bootstrap CIs. M2's two sessions are drawn as small dots.
  * Human: the range over rotations.
"""

files = """
## Where things are

* **Notebook:** `analysis/notebooks/FigS_transfer_extremes.ipynb`. All figure code lives in its cells, and it runs top to
  bottom in about 2 minutes from the caches.
* **Code:** `analysis/transfer_extremes/`
  * `data_m2.py`: the M2 loader, an exact copy of the PPC cache builder; it has a regression test.
  * `data_animals.py`: PPC and FEF through the paper's own setup, with writes redirected.
  * `data_human.py`, `gate.py`, `index.py`, `decode.py`.
  * `run.py`: run with `python -m analysis.transfer_extremes.run all`.
* **Figures:** `figures/paper/FigS_transfer_extremes/*.svg`.
* **Checks that pass:**
  * The M2 loader reproduces `gate0_epoch_cache.pkl` exactly.
  * The paper's GLM-group snCCGP is reproduced cell for cell (PPC 0.577, FEF 0.520).
  * The balanced decoder equals the paper's `cd_decode` on balanced data.
  * NB2's human numbers are reproduced (0.740 / 0.547 / 0.782).
* **Nothing is committed**, and no paper notebook or paper cache was changed.
"""

CSS = """
body{font-family:-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif;max-width:980px;margin:32px auto;padding:0 16px;
color:#1d1d1f;background:#fff;line-height:1.5;font-size:15px}
h1{font-size:26px;margin-bottom:4px} h2{font-size:20px;margin-top:36px;border-bottom:1px solid #e5e5e5;padding-bottom:4px}
h3{font-size:16px;margin-top:22px} table{border-collapse:collapse;margin:10px 0;font-size:14px}
td,th{border:1px solid #ddd;padding:4px 10px;text-align:left} th{background:#f5f5f7} code{background:#f2f2f2;padding:1px 4px;border-radius:3px;font-size:13px}
.fig{display:inline-block;vertical-align:top;margin:6px 12px 6px 0} .row{display:flex;flex-wrap:wrap;align-items:flex-start;gap:8px}
.fig svg{max-width:100%}
"""

html = ['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        '<title>Transfer extremes report</title>', f'<style>{CSS}</style></head><body>',
        md(top), md(examples),
        '<div class="row">', svg('example_neurons_m2', '330px'), svg('example_neurons_human_mfc', '330px'), '</div>',
        md(single_figs),
        '<div class="row">', svg('snccgp_density_all_datasets', '230px'),
        '<div>', svg('single_cell_share_survives', '380px'), svg('human_task_vs_effector_snccgp', '230px'), '</div></div>',
        md(RESULTS['single']),
        md(pop_figs), svg('population_within_across_animals', '620px'), svg('population_within_across_human', '420px'),
        md(RESULTS['population']),
        md(summary_fig), svg('summary_single_cell_vs_population', '330px'),
        md(RESULTS['summary'].replace('§6', 'notebook §6').replace('§3b', 'section 1').replace('(§5)', '')),
        md(files), '</body></html>']
os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, 'w').write('\n'.join(html))
print('wrote', OUT, f'{os.path.getsize(OUT) / 1e6:.1f} MB')
