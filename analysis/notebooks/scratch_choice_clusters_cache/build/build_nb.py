"""Assemble analysis/notebooks/scratch_choice_clusters.ipynb from the cell files in ./cells (code) and the markdown below."""
import os, json, nbformat as nbf
SP = os.path.dirname(os.path.abspath(__file__)); ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
code = lambda f: nbf.v4.new_code_cell(open(os.path.join(SP, 'cells', f)).read().rstrip('\n'))
md = lambda s: nbf.v4.new_markdown_cell(s.strip('\n'))
ref = json.load(open(os.path.join(ROOT, 'analysis/notebooks/scratch_Fig4_fixed_cuts.ipynb')))['metadata']

cells = [md('''
# Scratch — clustering choice neurons on their left / right response in each task (activity version)

**Question.** Today a neuron's behaviour across tasks is one number (snCCGP) cut into quartiles (TI / TD). Could we instead describe every
choice neuron by four numbers — its response on left and on right choices in task 1 and in task 2 — and let unsupervised clustering find
the groups: neurons that keep their preferred side, neurons that flip it, and neurons that are active but not selective?

**How.** Activity only (no GLM weights): the paper's decoding window, the paper's choice neurons, the paper's trial split.
The four numbers are computed on one half of the trials; groups are found with k-means; everything used to judge the groups
(same group again? decoding?) comes from the other half.

**Short answer** (details and numbers at the end).
1. The four numbers are reliable, and the picture is the one seen before: the mouse is one cloud stretched along "same side in both tasks",
   the macaque is dominated by saccade selectivity.
2. k-means does **not** return keep / flip / unselective. It splits neurons by how strongly selective and how active they are.
   No flip group appears at any number of groups from 2 to 8.
3. The groups are not separated clusters, and what they are depends on whether the two activity-level numbers are included.
4. The one selective group ("keeps side" in the mouse) decodes like TI. Nothing reproduces the macaque TD result (below-chance transfer).

Nothing in the paper notebooks or caches is changed: tables go to `analysis/notebooks/scratch_choice_clusters_cache/`, figures to `figures/scratch/choice_clusters/`.
'''),
nbf.v4.new_code_cell('''# ── output folder, then the shared setup (loaders, populations, snCCGP index, decoder, style) ──
import os
fig_dir = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/figures/scratch/choice_clusters/'
os.makedirs(fig_dir, exist_ok=True)
%run -i ../paper/setup_population.py
rcParams['figure.dpi'] = 200   # inline preview only; the saved panels are SVG'''),
md('''
## Step 1 — four numbers per neuron

For every choice neuron and each trial half: the mean response on **left** and on **right** choices in **task 1** and in **task 2**
(mouse: visual, audio; macaque: saccade, pursuit).

- Each task's two numbers are divided by the neuron's trial-to-trial SD in that task, so *right minus left* is that task's selectivity (d′)
  and neurons with large and small signals are on one scale.
- Macaque: the spike count in the 100 ms before target onset is subtracted first, so the level is a response above baseline.
  The mouse signal is already referenced to the pre-trial baseline.
- Trial halves are the paper's default split (random, balanced within task × side). Sessions with fewer than 8 trials in any task × side
  cell of a half are left out.

The same four numbers can be read as two **selectivities** (right minus left, one per task) and two **levels** (average of left and right, one per task).
'''),
code('c02_features.py'),
md('''
## Step 2 — look before clustering

**Example neurons.** One neuron per type, chosen on trial half A and drawn from half B. If the half-B bars do not show the pattern in the
panel title, that neuron's pattern on half A did not repeat.

**The selectivity plane.** Top row: selectivity in task 1 against selectivity in task 2, one dot per neuron. Bottom row: the same dots
with left / right folded out, so that a neuron preferring left in both tasks and one preferring right in both land on the same point.
In the folded plane "keeps side" is up, "flips side" is down, and neurons selective in one task only sit to the right or left.
'''),
code('c03_look.py'),
md('''
## Step 3 — cluster

**The four numbers as they are** (first figure): k-means with 4 groups. The groups come out as mirror pairs (prefers left / prefers right)
and as activity levels, which is why left / right is folded out for the main version.

**Folded version** (tables, then figures): k-means on *task bias*, *agreement*, *level in task 1*, *level in task 2*. Groups are numbered
from the strongest selectivity down and named from where their centre sits. "Weakly selective" means the group's centre is close to the
middle of the folded plane; the tables give the actual mean selectivity.

The last block repeats the clustering on the two selectivity numbers alone, to show how much the groups depend on including the levels.
'''),
code('c04_cluster.py'),
code('c05_groups_plots.py'),
md('''
### Are these separated clusters?

k-means always returns groups, also in a smooth cloud. Two checks:

- **One-cloud surrogates.** Populations with exactly the data's spread of each of the four numbers and the same correlations, but drawn as
  one smooth cloud. If the data's groups are no better separated (silhouette) than the surrogates', the groups are slices of a continuum.
- **Made-up populations.** One with four discrete types planted (keeps side, task 1 only, task 2 only, flips side), one with none, both
  with the data's size, spread and trial noise. This tests the method itself: does it find types when they are there?
'''),
code('c06_surrogate.py'),
md('''
## Step 4 — judge the groups

Each number is shown next to today's snCCGP quartiles.

- **Same group on the other half.** Groups are defined on half A; every neuron is described again on half B and given to the nearest
  half-A group. The black line is what chance would give (the group's share of all neurons).
- **Group size per session**, and how the groups divide by animal.
- **The wanted types by rule** (for reference, not clustering): outside the radius that trial noise alone reaches 95% of the time, the
  quarter of the folded plane a neuron sits in.
'''),
code('c07_judge.py'),
md('''
**Pilot decoding on held-out trials.** Groups from one trial half; choice decoded on the other half with the paper's coding-direction
decoder, within a task and across tasks; 6 neurons, 20 draws, both directions of the split. Open circle = within task, filled = across tasks.
The three populations right of the line are the references: snCCGP TD, random choice neurons, snCCGP TI, defined on the same half.
'''),
code('c08_decode.py'),
md('''
## What the pilot shows

Numbers are from the run of 2026-10-12: 7,554 of 8,187 mouse neurons (three sessions with too few trials per half left out) in 36 sessions;
1,118 of 1,123 macaque neurons (five units with no trial-to-trial variation in a half left out) in 26 sessions.

**1. The four numbers are well measured.** The same number computed on the two trial halves correlates 0.83 (mouse selectivity),
0.89–0.97 (macaque selectivity) and 0.88–0.94 (levels).

**2. k-means splits by strength and activity level, not by type.**
- Mouse, 3 groups: *keeps side* 20%; *weakly selective, more active* 41%; *weakly selective, less active* 39%.
- Macaque, 3 groups: *saccade only* 18%; *weakly selective* 69%; and a 13% group whose firing drops below baseline around the saccade
  without a side preference (labelled *weakly selective, less active*).
- No "flips side" group at any number of groups from 2 to 8, in either species.
- On the four numbers without folding, the groups are mirror pairs (prefers left / prefers right) plus activity levels.

**3. These are not separated clusters.**
- Separation (silhouette) is 0.20–0.36. The macaque is inside the range of its one-cloud surrogates at every number of groups. The mouse
  is at the edge of its range at 2–5 groups (never more than 0.003 outside) and above it at 6–8 groups (0.21–0.22 against 0.18).
- The grouping changes when the two level numbers are left out: overlap between the two versions is 0.15–0.22 (1 = same groups).
- The method check was only partly passed. On a made-up population with four planted types, k-means on the selectivity pair recovered
  them as well as the correct rule could (0.31 against 0.34 mouse-like, 0.62 against 0.62 macaque-like; 1 = perfect), but including the
  two level numbers halved that (0.17, 0.34), and the silhouette comparison did not tell the planted-type population from the one without
  types. So the silhouette result above says "no strong clusters", not "no types"; and with about 25 trials per side in a half, even the
  correct rule sorts single mouse neurons into types poorly.

**4. The groups are repeatable, because strength and level are.** Agreement between the two trial halves beyond chance: mouse 0.68
(3 groups) and 0.59 (4 groups) against 0.35 for snCCGP quartiles; macaque 0.80 against 0.59. Mouse groups also differ by animal
(*keeps side* is 2% to 14% of an animal's neurons; *more active* 14% to 48%), so part of the level split is between animals.

**5. Decoding.** Mouse *keeps side* decodes like TI (within 0.85, across 0.82; TI 0.84, 0.81). The weakly selective groups sit below random
(0.66 within, 0.60–0.63 across; random 0.72, 0.67) and above TD across tasks (0.53). Macaque *saccade only*: 0.83 within, 0.69 across
(TI 0.82, 0.75), usable in 13 of 26 sessions. No macaque group goes below chance across tasks the way TD does (0.38): the neurons
that flip are spread over the k-means groups.

**6. The wanted types, drawn by rule.** Mouse: keeps side 29%, one task only 17%, flips side 3% (203 neurons), not selective 51%.
Only 19% of mouse flippers and 29–34% of one-task neurons get the same label on the other half. Macaque: saccade only 44%, keeps side 12%,
flips side 8% (95 neurons, 49% repeat, at least 6 in 9 of 26 sessions), pursuit only 6%, not selective 30%.

**What this means.**
- Unsupervised clustering on these four numbers does not deliver keep / flip / unselective groups. It delivers "strongly and consistently
  selective" against "weakly selective", with the weak neurons split by activity level.
- It is no less circular than snCCGP: the four numbers contain the same information, and the fix in both cases is defining groups on one
  trial half and testing on the other.
- What it does give: a *keeps side* group that is more repeatable than the TI quartile and decodes the same, and an "active but weakly
  selective" group (mouse 41%).
- What it loses: the macaque reversal that the bottom of snCCGP captures.
- Not tested here: GLM weights (the stored mouse model has no per-task choice weights), other windows, more than one trial split, and
  whether k-means would isolate a type as rare as 3–8% of neurons.
'''),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={k: ref[k] for k in ('kernelspec', 'language_info') if k in ref})
out = os.path.join(ROOT, 'analysis/notebooks/scratch_choice_clusters.ipynb'); nbf.write(nb, out); print('wrote', out, len(cells), 'cells')
