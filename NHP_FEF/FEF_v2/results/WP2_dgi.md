# WP2 — Model-free DGI across all 26 sessions

> **Seen directly, before any index** ("The data, seen directly" below): FEF
> neurons split into two visible kinds — units whose direction tuning curves
> superimpose across saccade and pursuit, and units tuned in both tasks whose
> preference flips ~180°. The preferred-direction scatter shows dots
> concentrated on BOTH the diagonal and the anti-diagonal, and the Direction
> Preference Index (cos of the PD difference) is U-shaped: **45% > +0.7, 19%
> < −0.7**. Everything below quantifies this picture.
>
> **FEF has a real CI/CD mixture on direction tuning — GATE B does not fire**
> (34.5% of both-tuned units above the 0.7 invariance bar, against the 85%
> "no mixture" trigger; unreachable under any population choice, max 41%).
> Median noise-corrected DGI is **0.44** in Monkey S: direction tuning
> **partially** generalizes from saccade to pursuit, the mouse-PPC situation
> the project set out to test.
>
> **The low-DGI tail is remapped, not noisy**: units classified CD shift their
> preferred direction by a median **155°** between tasks (CI units: 12°), while
> passing the same reliability floor in both tasks — the FEF analogue of mouse
> Fig 2d's reversed tuning.
>
> **The acceptance criterion FAILED as registered** (15/32 Monkey S probes
> inside |r| < 0.10, bar = 28). The mandated inspection finds **two causes,
> honestly split**: the bound is unattainable at these per-probe n (a perfect
> estimator passes with probability 0.0007), *plus* a small reliability-mediated
> |r| inflation — the observed 15 sits at the 6th percentile of the true-r=0
> null, not comfortably inside it. The mediation vanishes under the reliability
> partial and at floor 0.5. Result 4; a replacement bound is proposed, **not
> adopted — Akhil's call**.
>
> **GATE A (provisional): DGI and v1 |CPI| DISSOCIATE** — probe-level ρ =
> −0.16 against an agreement bar of |ρ| ≥ 0.6; leave-one-session-out range
> [−0.23, −0.07]; no defensible convention or filter choice approaches the bar.
> Binding re-test at WP6 against new-export CPI.
>
> **Corrections made during this WP after an adversarial verification pass**
> (6 independent reviewers; every headline number reproduced exactly from the
> raw CSVs): (i) the monkey-difference test first reported was unit-level
> pseudo-replication — at the probe level (S2) it is **p = 0.31, not
> p = 0.016**, and the "monkeys differ" claim is downgraded accordingly;
> (ii) 86 pursuit-only units with divergent depth ratio were initially dropped
> from the exclusivity median (1.69 → **1.97** when counted); (iii) the
> THRESHOLDS.json changelog's first wording overclaimed pre-registration of the
> cut *values* — corrected in place; the *rule* was registered 2026-08-04,
> before any FEF DGI existed, and nothing was altered after inspection.

2026-08-10 · 26 sessions / 48 probes · no fits · ~7 min of compute total.
Scripts: `wp2_dgi.py`, `wp2_analysis.py`, `wp2_vsp.py`,
`wp2_acceptance_diagnosis.py`, `wp2_figures.py`.
Data out: `model_results_v2/WP2/dgi_units.csv` (37,331 units),
`WP2/dgi_classes.csv`, `WP2/vsp_units.csv`;
repo: `results/WP2_dgi_summary.csv`, `WP2_analysis_summary.json`,
`WP2_acceptance_diagnosis.json`, `WP2_vsp_summary.json`,
`WP2_acceptance_rate_battery.csv`; `THRESHOLDS.json` (cuts filled, changelog
entries 2026-08-10).

---

## The question

**Does an FEF neuron encode movement direction the same way whether the eye
saccades to the target or pursues it?** This is the mouse question
transplanted: mouse PPC carries a decision across sensory contexts with a
mixture of context-invariant (CI) and context-dependent (CD) neurons. v1 tried
to answer it with CPI, a whole-model fit-quality contrast that turned out to
track firing rate. WP2 answers it with **DGI** — the correlation between a
neuron's two direction-tuning curves, corrected for how reliably each curve is
measured — which is immune to rate and baseline by construction. Everything
downstream (decoding classes in WP3, the coupling arm in WP8–WP11) consumes
this partition, so WP2 also decides whether the rest of the project has an
object of study at all (GATE B).

## Method

Per probe, one movement-locked spike-count array: the saccade epoch [−50,+50]
ms on saccade trials, the pursuit epoch [−50,+50] ms on pursuit trials —
physically matched windows around movement onset. Directions are the eight 45°
movement directions (`trial_movement_direction`, the measured eye direction —
**not** `step_direction`; WP1 Result 1). Truncated trials are dropped by the
exact per-probe rule. `dgi_with_noise_ceiling` runs 50 within-direction
half-splits: within-task split-half reliabilities and opposite-half cross-task
correlations, Fisher-averaged, with

    DGI_corrected = cross / sqrt(rel_sac × rel_pur)

Units below the registered reliability floor (0.2, either task) are NaN, not
zero. All thresholds were read from `THRESHOLDS.json`; `fef/config.py`'s DGI
constants were not touched.

**The DGI sample** is pass-QC & both-tuned & usable: **930 units (881 Monkey S,
49 Monkey Y)**. A consistency check fell out for free: all 930 of WP1's
both-tuned units clear the reliability floor — the WP1 tuning gate is strictly
harder than the floor, so the floor deletes nobody from the both-tuned bin.
Per the two-axes registration (A7), DGI is only the **remapping** axis; the
**exclusivity** axis (`tuning_depth_ratio`) is reported alongside in Result 3
and covers the 2,547 one-task-only units DGI structurally cannot see.

**Verification.** Before this document was finalized, the full stack was
adversarially reviewed by six independent agents (cut derivation, acceptance +
null machinery, VSP estimator routing, GATE A, blind numeric reproduction,
standing-rules audit). Every published number reproduced exactly (cuts to 6 dp,
battery rows to 5e-5, GATE A ρ to 6 dp); the estimator routing and quantile
directions are confirmed correct. The defects found were reporting-compliance
failures, all fixed and disclosed in the headline corrections block and below.

---

## The data, seen directly — start here

*(Added at Akhil's instruction, 2026-08-10, now a standing rule: every analysis
leads with example units and raw-preference plots, each explained, before any
derived index.)*

### Example neurons

![example units](../figures/WP2/WP2_example_units.svg)

**What this plot shows.** Each panel is one neuron. The x-axis is the direction
the eye actually moved (8 directions); the y-axis is that neuron's firing rate
in the 100 ms around movement onset, averaged over trials (shading = SEM).
Pink = saccade trials, blue = pursuit trials. If a neuron encodes direction
the same way in both tasks, the two curves peak in the same place.

**What it says.** Three visibly different phenomena, in three rows.
**Row A — same preference, similar amplitude:** the curves genuinely
superimpose (e.g. 0136a unit 263: both tasks peak at ~112° at ~39 Hz). This
full form of invariance is **rare** — of ~100 high-quality same-preference
units, only 18% also match modulation depth (0.7–1.4×). **Row B — same
preference, different gain:** the peaks align but pursuit tuning is far
shallower (0145a unit 201: same ~103° preference, 147 vs 38 Hz peaks). This
is the **common** form of "same tuning" — 77% of same-preference units are
pursuit-shallower (median depth ratio 0.41), the single-unit face of the
population-wide pursuit power deficit *plus* genuine gain modulation.
**Row C — preference flips:** strongly tuned in both tasks with preference
~180° apart (0141a unit 707: 22° vs 231°; the curves are mirror images).
These are not noisy units — every example fires 25–145 Hz at peak with tight
SEMs. Preference and gain are separate axes, and the indices below respect
that split: DGI/DPI measure *preference/shape* and deliberately ignore gain
(so rows A and B both score high); the tuning-depth ratio (Result 3) measures
the gain axis (where rows A and B separate). An earlier version of this
figure mixed rows A and B under "the curves overlap" — Akhil's catch;
corrected 2026-08-10.

### The preference scatter

![PD scatter](../figures/WP2/WP2_pd_scatter.svg)

**What this plot shows.** Every both-tuned neuron (n = 930) is one dot:
x = its preferred direction measured on saccade trials, y = the same neuron's
preferred direction on pursuit trials. Direction is circular, so the plot
wraps: a dot at (350°, 10°) is *close* to the diagonal, and the "same
preference" locus is the green diagonal plus its wrapped copies in the
corners; the "opposite preference" locus is the two dashed red lines offset
by 180°.

**What it says.** The dots are not a homogeneous cloud around the diagonal —
they concentrate on **both** loci. There is a dense diagonal band (same
preference in both tasks) *and* a clearly populated anti-diagonal band
(preference flips ~180°). This is the mixture, visible with no correction, no
threshold and no model. The colors mark the registered classification for
reference — green CI dots hug the diagonal, red CD dots hug the anti-diagonal
— showing the derived classes correspond to the visible structure rather than
creating it.

### The Direction Preference Index

![DPI](../figures/WP2/WP2_dpi.svg)

**What this plot shows.** Reading the scatter into one number per neuron, in
three steps. Step 1: the angle between each neuron's two preferred directions
(0° = identical, 180° = opposite). Step 2: its cosine, the **Direction
Preference Index**: DPI = cos(PD_sac − PD_pur), so +1 means same preference,
0 orthogonal, −1 opposite. Step 3: DPI plotted against the registered
noise-corrected DGI as a sanity check.

**What it says.** The angle histogram is bimodal — a big peak near 0° and a
second peak near 180° — and the DPI distribution is correspondingly
**U-shaped: 45% of neurons above +0.7, 19% below −0.7**, with a minority in
between. FEF neurons mostly either keep their direction preference across
saccade and pursuit or reverse it; few are merely unrelated. And the simple
index agrees with the registered metric (Spearman ρ = 0.89), so everything
below that uses DGI (which additionally uses full curve shape and corrects
for measurement reliability) is the same structure seen here, not an artifact
of the fancier machinery.

---

## Result 1 — There is a mixture: GATE B does not fire

![DGI distribution](../figures/WP2/WP2_dgi_distribution.svg)

The corrected-DGI distribution is broad, right-shifted, and continuous: median
**0.44** (S units), far from either pole. Against the pre-registered GATE B
trigger (>85% of usable units above DGI = 0.7 ⇒ "no mixture, cancel the
coupling arm"):

| population | fraction > 0.7 |
|---|---|
| DGI sample, Monkey S | **0.345** |
| DGI sample, pooled | 0.339 |
| DGI sample, Monkey Y | 0.224 |
| sensitivity: all usable QC units, any bin | 0.289 |

**GATE B does not fire under any population choice.** FEF's direction code is
*partially* abstract across oculomotor mode: there is a genuine mixture to
partition, and the coupling arm keeps its object of study.

Probe-level first (S2): mean of per-probe median DGI is **0.457 ± 0.047 SEM**
across the 32 Monkey S probes. The Monkey Y probe-level figure (0.177 ± 0.172,
11 probes) is **fragile by construction** — 7 of its 11 probes have < 6
both-tuned units and 4 are single-unit "medians" — so the Y unit-level median
(**0.321**, n = 49) must be quoted alongside it. Hemispheres (S3): lFEF
0.42 ± 0.07 vs rFEF 0.49 ± 0.06 — no meaningful asymmetry on this readout.
Leave-one-session-out (S1.2): the S median stays in [0.429, 0.466] and the
GATE B fraction in [0.335, 0.353] — no single session carries the result.

**The monkey factor (S1.3), correctly tested.** At the probe level — the
project's registered unit of analysis — the S–Y difference is **not
significant** (Mann-Whitney on 32 vs 11 probe medians, p = 0.31). The
unit-level test (p = 0.016, 881 vs 49) is reported as secondary and is
pseudo-replicated; the first draft of this document led with it, which was
exactly the v1 error S2 documents, and is corrected here. The
monkey × hemisphere interaction (difference-in-differences on probe medians,
session-permutation null) is also n.s. (p = 0.23). What remains true: Y *trends*
lower everywhere it can be measured, most visibly in the VSP matrix (Result 5).

## Result 2 — The registered cuts land at meaningful absolute values

The cuts were derived by the pre-registered proportion-matching rule — the DGI
quantiles that reproduce the mouse's CI/Int/CD fractions — on Monkey S
(n = 881) and applied to Y unchanged. Provenance, honestly: the **rule and
targets** were registered 2026-08-04 before any FEF DGI existed; the S-only
derivation-population choice was embodied in the code that first computed the
quantiles, so its output was seen the moment it ran — there was no earlier
artifact fixing that choice, and the changelog now says so plainly. The values
are deterministic given rule + population (independently re-derived to 6 dp)
and nothing was altered after inspection.

| arm | targets (CI/Int/CD) | ci_thresh | cd_thresh | achieved on S | on Y (same cuts) |
|---|---|---|---|---|---|
| **primary** (manuscript-matched) | 26.4 / 59.8 / 13.8 | **+0.816** | **−0.507** | 26.5 / 59.7 / 13.9 | 16.3 / 53.1 / 30.6 |
| **secondary** (v1-matched) | 62.8 / 19.7 / 17.5 | **+0.177** | **−0.381** | 62.8 / 19.6 / 17.6 | 51.0 / 12.2 / 36.7 |

Two things are informative beyond the (matched-by-construction) proportions.
First, **where the cuts land**: the primary CI class is units with DGI ≥ 0.82 —
near-identical tuning across tasks in absolute terms — and the primary CD class
is DGI ≤ −0.51, genuinely **anti-correlated** tuning, not merely weak. The
partition is not slicing noise around zero. Second, **Y under S cuts is
CD-heavy** (30.6% vs 13.9%). That comparison is session-fragile at n = 49 —
LOSO over Y sessions moves the Y CD fraction across **[0.244, 0.379]**
(dropping `Ya_250619_s412` alone removes 20 of the 49 units) — but its lower
edge stays well above S's 13.9%, so the qualitative claim survives the
jackknife while the exact figure should not be quoted without the range.

Per the rule registered with the primary cut, probes with < 6 CI or < 6 CD
units are excluded from per-probe class statistics. The consequence, split by
monkey (S8): **21 of 32 Monkey S probes and all 11 Monkey Y probes are
excluded under the primary arm — every one of the 11 survivors is Monkey S**
(secondary arm: 30 of 43 excluded, 13 survive). Per-probe class statistics in
WP9–WP11 will therefore rest on 11 probes under the primary cuts; designs that
pool with a session jackknife should be preferred. This was the registered
risk ("~5 CI per probe"), now quantified.

## Result 3 — Two kinds of dependence, and the low-DGI tail is remapped

![two axes](../figures/WP2/WP2_two_axes.svg)

DGI (remapping) and the tuning-depth ratio (exclusivity) are close to
orthogonal among both-tuned units (ρ = −0.11; significant at n = 930 but tiny
in magnitude): knowing a unit's tuning-shape similarity tells you almost
nothing about its cross-task gain change.

The exclusivity axis, with the divergent units **counted** (S8 — the first
draft dropped them from the summary JSON; corrected):

| bin | n | median ratio (w/ divergent) | finite-only | probe-level mean of medians | per-monkey medians (S / Y) |
|---|---|---|---|---|---|
| saccade-only | 1,451 | 0.24 | 0.24 | 0.25 ± 0.02 (45 probes) | 0.21 / 0.40 |
| both-tuned | 930 | 0.47 | 0.47 | 0.64 ± 0.08 (34) | 0.46 / 1.14 |
| pursuit-only | 1,096 | **1.97** | 1.69 | 2.47 ± 0.34 (43) | 1.99 / 1.75 |

**86 pursuit-only units have zero saccade-epoch depth** — a mathematically
divergent ratio, i.e. the most pursuit-exclusive units in the dataset. They are
included in the with-divergent median (np.median handles +inf), which moves
pursuit-only from 1.69 to 1.97; the mirror-image 23 saccade-only units with
ratio 0 were always included, so the treatment is now symmetric. Note the
per-monkey split exposes a real difference the pooled number hides: Y's
saccade-only units are half as saccade-exclusive as S's (0.40 vs 0.21).

Power caveat, restated from the registration: every exclusivity count is
exposed to pursuit's power deficit; WP1's spike-count matching shrinks the
saccade-only excess by 41% (+355 → +208 units), and **no exclusivity count
here should be interpreted without that matched companion**. Any "CD fraction"
quoted from WP2 must name its components: the remapping CD (Result 2, 13.9% of
both-tuned under the primary arm) and the exclusivity population (2,547
one-task-only units) are different phenomena on different denominators.

![PD shift](../figures/WP2/WP2_pd_shift.svg)

The PD-shift histogram splits cleanly by class: **CI median 12°, Int 65°, CD
155°**. Part of this is definitional — an anti-correlated tuning curve cannot
have an aligned preferred direction — but the substantive alternative it rules
out is *noise*: low-DGI units might have been merely unreliable. They are not.
Every unit here clears the 0.2 reliability floor in both tasks; the CD class
has stable, well-measured tuning in each task **pointing the other way** — the
FEF analogue of the mouse's remapped CD cells (Fig 2d), and the phenomenon the
registered taxonomy insists is distinct from one-task exclusivity.

## Result 4 — Acceptance: FAILS as registered; two causes, honestly split

**Criterion, restated per the A2 amendment pattern** (the handoff requires this
restatement to be explicit): the original "|r(DGI_corrected, log rate)| < 0.10
in ≥ 45 of 52 probes" becomes **≥ 28 of 32 Monkey S probes, Monkey Y reported
separately**. Population: usable QC units within each probe (all bins; median
81 units/probe on S), log₁₀ mean epoch rate. The narrower both-tuned-only
variant fails harder (10/32) for the expected reason: smaller per-probe n.

**Observed: 15 of 32 S probes (7 of 16 Y). The registered criterion FAILS.**

![acceptance](../figures/WP2/WP2_acceptance_rate.svg)

PLAN's instruction on failure is to inspect the reliability floor before
interpreting anything. The inspection (`WP2_acceptance_diagnosis.json`)
separates two coexisting causes:

1. **The bound is unattainable at these per-probe n.** Under a true correlation
   of exactly zero, per-probe sampling noise alone (SE ≈ 1/√n) puts the
   expected pass count at **19.6/32** — and the probability of reaching the
   registered 28 is **0.0007**. Passing with 87.5% probability per probe needs
   **n ≈ 236**; the largest probe has 178. Even a perfect estimator fails this
   bound on this dataset. It is the same class of error as WP1's first
   acceptance criterion: a bar calibrated without a null.
2. **A small, real, reliability-mediated inflation on top.** The observed 15
   sits at the **6th percentile** of the true-r=0 null (P(≤15) = 0.060) — at
   its edge, not comfortably inside — and costs roughly 4–5 probes beyond
   cause 1. Its source is identified: raw pooled r = +0.059 (p = 6e-4), and
   the decile means **do rise** with rate (S-only 0.12 → 0.29, trend
   p = 0.005). But the entire relation is carried by the correction's own
   inputs: partial r given the two reliabilities = **−0.005 (p = 0.78;
   S-only −0.0005, p = 0.98)**, within-decile r = −0.001 ± 0.014, and the
   floor sweep drives it monotonically to zero — r = +0.070 (floor 0.2) →
   +0.054 (0.3) → +0.025 (0.4) → **−0.003 (0.5)** — while raw, uncorrected
   DGI sits at r = +0.118. So the residual is **under-correction near the
   reliability floor** (higher-rate units have better-measured curves), not a
   rate dependence of the quantity itself. "No rate dependence" is claimed
   here only with that qualifier attached.

   ![floor sweep](../figures/WP2/WP2_floor_sweep.svg)

**Verdict.** The equivalence bound fails *as registered* and that is reported
as a failure (S12). The estimator is doing its job — the correction removes
the raw rate relation and the remainder is localized to floor-adjacent
reliabilities — but the bound was uncalibrated against per-probe sampling
noise. **A replacement is proposed, not adopted**: "observed pass count within
the true-r=0 null's 95% band AND pooled reliability-partial |r| < 0.05",
pre-registerable for WP6/WP7's model-based DGI before that analysis runs.
Adopting it is Akhil's decision; no number in this document depends on it.

Families (S1.4): the acceptance was tested once, on the registered population.
The floor sweep reports 4 uncorrected p-values and the GATE A probe-size
sensitivity 3; both are diagnostics supporting null/failed verdicts, not
positive claims, and no conclusion rests on any single member surviving
correction.

## Result 5 — The VSP matrix: partial generalization everywhere, and a monkey split

![VSP matrix](../figures/WP2/WP2_vsp_matrix.svg)

Estimator routing as registered — **visual↔saccade shares trials and uses
`dgi_between_epochs`** (one shared split, cross terms from opposite halves
only; independent splits would inflate the cross term *toward* invariance),
the two cross-task pairs use `dgi_with_noise_ceiling` on disjoint trial sets.
Probe-level first (S2; probes with ≥ 5 usable QC units), unit-level medians
secondary:

| pair | Monkey S probe-level | Monkey Y probe-level | S unit-level | Y unit-level |
|---|---|---|---|---|
| visual ↔ saccade | **0.327 ± 0.040** | 0.284 ± 0.079 | 0.375 (n = 2922) | 0.370 (n = 602) |
| saccade ↔ pursuit | **0.292 ± 0.035** | 0.095 ± 0.050 | 0.303 (n = 2840) | 0.089 (n = 563) |
| visual ↔ pursuit | **0.312 ± 0.031** | 0.056 ± 0.067 | 0.303 (n = 2514) | 0.067 (n = 434) |

In Monkey S every off-diagonal sits in a narrow ~0.29–0.33 band (probe-level):
the direction code generalizes *partially and to a similar degree*
within-task-across-epoch and across-task. Monkey Y reproduces the within-task
number (V↔S 0.28–0.37) while its cross-task terms collapse toward zero — a
selective loss of *cross-task* generalization rather than overall signal
quality (Y's V↔S pair proves its tuning curves are measurable). This is the
strongest form of the S–Y contrast and it survives probe-level treatment; a
formal monkey × pair interaction test belongs to WP3's decoding design, where
the Y arm has more power. Note the scope difference from Result 1: this matrix
pools all usable QC units, so its S↔P entries sit below the both-tuned
sample's 0.44 — the both-tuned bin is the better-generalizing subset, as the
inclusion logic predicts.

## Result 6 — GATE A (provisional): DGI and v1 CPI dissociate

![GATE A](../figures/WP2/WP2_gate_a.svg)

On the 22 probes of the 11 sessions v1 fit: Spearman ρ between probe-median DGI
and probe-median v1 |CPI| (credible units) = **−0.155, p = 0.49** (agreement
means *negative* ρ here — high DGI is invariant, high |CPI| dependent — so the
registered bar "rank corr > 0.6" translates to ρ ≤ −0.6; Spearman's monotone
invariance makes any sign/rescaling convention equivalent). Robustness:
leave-one-session-out ρ ∈ **[−0.227, −0.066]**; probes with ≥ 10 both-tuned
units, ρ = −0.33; ≥ 20, ρ = −0.23. The bar is never approached.

Class proportions on the same sessions, with the filter dependence disclosed:
under v1's credible filter, v1 CI 44.2% / CD 11.7% vs DGI primary 26.9% /
13.8% and secondary 65.9% / 16.9% — CI gaps 17–22 pp, CD gaps 2–5 pp. **The
apparent CD agreement is a property of the credible filter**, which removes
78% of v1's CD labels (691 of 886); counting all labelled units instead gives
v1 CD 37.6%, a ~24 pp gap. The proportion criterion therefore fails under
either accounting, and — a registered-design honesty note — the DGI side of
this comparison is quantile-pinned to the mouse proportions, so the proportion
test mostly asks whether *v1's value cuts* match the mouse reference; the rank
correlation is the informative half of the gate, and it fails decisively.

**Answer recorded: DISSOCIATE.** Per PLAN this changes emphasis, not
continuation: DGI is the axis WP9–WP11 are built on, with CPI reported
alongside as the contrast. The gate is **provisional by construction** — v1's
CPI lives on the old export, which S10 forbids trusting — and the binding
re-test against new-export CPI is a mandatory step of WP6. **No WP10 branch
decision is taken here.**

---

## Dropped / counted (S8)

- **0 probes skipped** by the ≥16-trials-per-task guard; all 48 ran. 0 usable
  QC units with NaN DGI.
- **5 Monkey Y probes have zero both-tuned units** (`Ya_250506_s390|lFEF`,
  `Ya_250514_s394|lFEF`, `Ya_250515_s395|rFEF`, `Ya_250520_s397|lFEF`,
  `Ya_250522_s399|rFEF`); 7 of the 11 remaining Y probes have < 6.
- **Primary-arm probe exclusion: 21 of 32 S probes and 11 of 11 Y probes**
  (< 6 CI or < 6 CD); all 11 survivors are Monkey S. Secondary arm: 30 of 43.
- **86 pursuit-only units** with divergent depth ratio, now counted in the
  with-divergent median (Result 3); 23 mirror-image saccade-only units with
  ratio 0 were always counted.
- Units missing a rate or a finite DGI are excluded per probe and counted in
  `WP2_acceptance_rate_battery.csv` (n column).
- **The FEF_v2 tree is not yet under git** — no registration claim in this
  project has a tamper-evident timestamp; the session transcripts are
  currently the only ordering evidence. Flagged for an immediate commit.

## Acceptance & gates, in one place

| check | registered bar | observed | verdict |
|---|---|---|---|
| rate-immunity equivalence | \|r\| < 0.10 in ≥ 28/32 S probes | 15/32 (null expects 19.6; P(≥28 \| r=0) = 0.0007) | **FAIL as registered; bound unattainable + small reliability-mediated inflation; estimator itself rate-clean under partial/decile/floor controls** |
| GATE A (provisional) | agree if \|ρ\| ≥ 0.6 and proportions within 10 pp | ρ = −0.16 (LOSO [−0.23, −0.07]); CI gap 17–22 pp | **DISSOCIATE** (binding re-test at WP6) |
| GATE B | fire if > 85% of usable units DGI > 0.7 | 34.5% (S) | **does not fire — mixture confirmed** |

## Next

WP3 (population cross-task decoding; consumes `dgi_classes.csv`), then the GLM
arm (WP4–WP6) whose WP6 CPI re-runs GATE A bindingly. The acceptance-bound
replacement (Result 4) awaits Akhil's decision before WP7 reuses the criterion.
Commit the FEF_v2 tree to git so registrations become tamper-evident.
