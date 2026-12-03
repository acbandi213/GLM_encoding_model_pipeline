# Osako et al. 2026 → Context Paper: full brainstorm

Companion to `pseudopopulation_decoding_plan.md`. That file is the implementation plan for
the first notebook (pseudopopulation classifiers); this file is the complete map of *every*
analytical method in Osako et al. (Nat Neurosci 2026, s41593-026-02410-0, "Reusable modular
architecture enables flexible cognitive operations…") onto our data, organized around what
each one would do for **our paper's argument**.

---

## 1. Their goal vs. our goal

**Their claim structure.** Mice doing a DMS-dr task must run the *same computations*
(stimulus processing, memory maintenance) at *different times on different content*. They show:
(a) a stimulus subspace reused across Stim 1 / Stim 2 / passive listening ("representational
reuse"); (b) a memory subspace in mPFC that holds stimulus memory in Delay 1 and choice memory
in Delay 2 ("computational reuse"); (c) subspace sharing correlates with behavioral
performance across sessions; (d) the subspaces are carried by *discrete neuron clusters*
(ePAIRS + GMM), not random mixed selectivity; (e) data-constrained RNN lesions show the
clusters are computationally modular.

**Our claim structure (as I understand it — please correct).** Mice perform an audiovisual
context task (congruent ctx 0; visual-rule ctx 1; audio-rule ctx 2; rule uncued/blocked;
conflict trials physically identical across rules). The paper asks how PPC represents choice,
stimulus, and rule across sensory contexts: single neurons fall into Context-Invariant /
Context-Exclusive / Context-Dependent selectivity classes (Fig 2); a session-wise coding
direction for choice partially generalizes across contexts (Fig 2 CD analysis); the GLM shows
"rule-dependence" is a gain/state phenomenon rather than explicit context coding (Fig 6b work).
The core question is the same shape as theirs: **is there one reusable choice computation
that both contexts engage, or context-specific circuits — and which neurons carry it?**

That symmetry is the opportunity: nearly every tool they built to argue "reuse + modularity"
transfers to arguing "cross-context reuse + which neuron classes support it."

---

## 2. The full method inventory, mapped to our data

Ordered by expected value to our paper, not by their figure order.

### Tier 1 — directly strengthens existing claims

**2.1 Pseudopopulation logistic-regression classifiers (their Figs 2a,b, 3c,f)** — *scheduled;
see plan file.* Time-resolved + cross-temporal + cross-context decoding of choice/stimulus/
outcome from all ~62.5k neurons pooled across 40 sessions. Upgrades the session-wise CD bars
with a population-level, statistically clean version, and adds the temporal-generalization
matrix that CD cannot give.

**2.2 ePAIRS test + GMM clustering of response profiles (their Fig 4).**
The single highest-value *new* addition. Our CI/CE/CD classification currently uses hand-set
geometric thresholds on the (SI_visual, SI_audio) plane — a reviewer will ask whether these
are real categories or arbitrary cuts on a continuum. Their answer to exactly this criticism:
- Build a response vector per neuron: trial-averaged activity for each condition × epoch
  (theirs: 4 trial types × 4 epochs = 16 features; ours: e.g. {ctx1,ctx2,ctx0} × {left,right}
  × {stim, pre-choice, outcome epochs} = 18 features, z-scored per neuron).
- **ePAIRS**: median angle to k=3 nearest neighbors vs. a covariance-matched multivariate
  Gaussian null; Wilcoxon rank-sum on the two angle distributions. Significant → neurons
  genuinely cluster; n.s. → continuum (either result is publishable and shapes the framing).
  Their control: the effect disappears using pre-stimulus activity — we should replicate that
  control (pre-trial frames).
- **GMM with BIC** (diagonal covariance, many replicates) for data-driven cluster count +
  t-SNE visualization + within- vs between-cluster activity correlation.
- Then ask: do data-driven clusters recover the CI/CE/CD axes, or a different organization?
  Either way the categories stop being arbitrary.
- Bonus we can do better than them: they validated clusters with *noise correlations*
  (ED Fig 8b–e) from limited simultaneous data. We have hundreds–thousands of simultaneous
  neurons per session — within-cluster vs between-cluster noise correlations (and their
  timecourse) are a much stronger "these are real functional assemblies" argument in our hands.
- Their controls worth copying: clusters not explained by cell type or anatomical depth
  (ED Fig 8f–h) → ours: not explained by session, mouse, or field-of-view position.

**2.3 Subspace angle vs. behavior, across sessions (their Fig 3e,h — the money plot).**
They compute the angle between condition coding directions *per session* (unit-normalized
condition-difference vectors — mathematically what our CD analysis already produces) and
correlate it with behavioral performance (Spearman + permutation test). mPFC memory-subspace
sharing predicted performance (ρ = −0.59); stimulus-subspace sharing did not — that
dissociation is what makes the reuse claim causal-ish rather than decorative.
Ours: per session, angle between visual-context choice CD and audio-context choice CD, vs:
- overall session accuracy (their exact analog);
- **per-session conflict strategy index** (we already have this from the Fig 6b work, where
  session RPI ↔ strategy ρ = −0.56) — e.g. do sessions with more-shared choice axes show
  more modality-general behavior? This wires the decoding story directly into the
  rule/strategy story and would be unique to our paper.
- Their timecourse variant (ED Fig 5g): correlation between angle and performance computed
  at each timepoint, showing *when* in the trial sharing matters.

### Tier 2 — new supporting analyses, moderate effort

**2.4 Cluster → subspace contribution (their Fig 5c–f).**
Once clusters exist (2.2) and classifiers exist (2.1): (a) timecourse of absolute classifier
weights per cluster (which class carries the cross-context decoder — presumably CI neurons,
but *showing* it closes the loop between Fig 2's single-neuron classes and the population
claim); (b) **cluster-dropping**: Δaccuracy = accuracy(all) − accuracy(without cluster), with
bootstrap + Holm–Bonferroni. Prediction with teeth: dropping Context-Invariant neurons should
kill *cross*-context transfer while leaving *within*-context decoding largely intact
(CE neurons can carry within); dropping CD neurons should matter little for transfer or even
help. That asymmetry would be a headline panel.

**2.5 Geometry of conditions in the choice subspace (their Fig 3i,j + ED Fig 6).**
Project condition centroids ({ctx × choice}, and conflict trial types where present) into a
2–3 PC space computed from choice-epoch activity. Their point: one decision boundary
separates choice in both epochs → reusable readout. Ours: does one boundary separate
left/right in both contexts? Plus their **coding-direction cosine similarity** with
trial-resampling (10× per unique trial, 100 repeats) as the summary statistic, and the
time-evolution version (project through the trial) to show when context geometries align.
This complements the CCGP work already in `Geometry_battery_CCGP_analysis.ipynb` — same
question, different (more visual) evidence style.

**2.6 Behavioral logistic-regression GLM (their ED Fig 1e,f).**
Predict choice from current stimuli + previous 1–3 trials (correctness, stimulus, choice,
outcome type), elastic-net, cross-validated, model comparison in CV-bits/trial
(full vs current-only vs history-only). For them it was a control ("mice use the current
stimulus"). For us it is *load-bearing*: the rule is uncued, so rule inference must come from
trial history — a history-only vs current-only comparison, run separately on congruent vs
conflict trials (and per strategy group), quantifies the evidence channel the animal actually
uses. Directly supports the "internally inferred state" framing of the rule analysis, with
per-mouse fits.

**2.7 Choice/stimulus dissociation controls (their ED Fig 5d,e).**
They reran the shared-subspace decoding restricted to one Stim-1 tone (so the memory content
differs while choice is matched) and separated choice from motor action by timing. Ours:
- restrict to one visual stimulus (or one audio stimulus) and decode choice — breaks the
  stimulus–choice coupling within the unisensory correct-trial set;
- conflict trials (physically identical across rules) as the ultimate stimulus-matched
  test-bed where available;
- error-trial generalization (already in the plan);
- their "action vs choice" timing control maps to our turn-onset alignment (decode choice
  from pre-turn frames only vs post-turn — separates decision from movement execution).

**2.8 Split-half cross-validated state-space distances (their ED Fig 3).**
PCA on 50% of trials, project the held-out 50%, Euclidean distance between condition
trajectories (first 3 or 10 PCs), 100 resamples, shuffled-label null. A clean
population-level "is there any context/choice signal, when" figure that doesn't require
classifier machinery — good as a first population panel and a robustness cross-check on the
decoders. (Their passive-vs-task use of it maps to our congruent-vs-conflict or
task-vs-VACANT comparisons.)

### Tier 3 — bigger lifts / follow-on work

**2.9 Task-specificity of the shared subspace (their passive block, ED Figs 4d–f, 5h,i).**
Their sharpest dissociation: the *stimulus* subspace generalized to passive listening, the
*memory/choice* subspace did not → memory reuse is task-engaged computation, not stimulus
physics. Our analogs, in order of availability: (a) congruent context as a third
generalization target (cheap, in the planned notebook); (b) **cross-task transfer** to the
VACANT dataset if it has matched stimuli without the context task demands — train choice/
stimulus decoders in ICG, test in VACANT (the GLM cross-task infrastructure from the Fig 6b
work already aligns these datasets). If stimulus decoding transfers but choice/rule structure
does not, that is the same task-specificity argument, and it reuses machinery we already have.

**2.10 Single-neuron reuse correlation (their ED Fig 2).**
Scatter/correlation of a neuron's selectivity in one condition-epoch vs another (they showed
SI(Stim1 in Delay1) correlates with SI(choice in Delay2) in mPFC only). Ours: SI(choice in
visual ctx) vs SI(choice in audio ctx) — this is exactly the Fig 2 vis_sel/aud_sel scatter —
but add their statistical treatment (permutation-tested r, marginal histograms with
significant-neuron fractions per quadrant) and the epoch-resolved version (stim epoch vs
choice epoch vs outcome epoch), which we have not done. Low effort; makes Fig 2 more rigorous.

**2.11 Training-history / geometry-bias analysis (their ED Fig 7).**
They explained *which direction* the shared geometry points by training history (pre-training
pairings bias the alignment; alignment correlates with pre-training performance, ρ = 0.65).
Ours: per-session cosine similarity between context choice-CDs vs training variables
(days of training, order of context introduction, early-training modality bias if records
exist) and vs the per-session strategy index. If per-mouse strategy (follow-vision vs
follow-audition) predicts which context's axis dominates the shared subspace, that's a
mechanistic origin story for the strategy heterogeneity we already documented.

**2.12 Data-constrained RNN with cluster lesions (their Fig 6 + ED Fig 9).**
Train a rate RNN whose units are constrained to reproduce PSTHs of our recorded neurons
(they used sigmoid units, Δt = 20 ms, loss = output + rate matching), then silence the
CI / CE / CD clusters (or the GMM clusters from 2.2) in specific epochs and contexts, plus
their two refinements: *activity patching* (overwrite a cluster's activity with another trial
type's — within- vs between-category) and *connection silencing* (zero specific cluster→cluster
weights). Predictions: silencing CI cluster impairs both contexts; CE clusters impair only
their context; CD silencing tests whether opposing selectivity is functional or epiphenomenal.
This is a paper-scale addition (weeks, PyTorch), the natural "mechanism" section if the
reviewers want more than description — flagging it as the long-term option, not for now.

### Not worth porting

- Their optogenetics/histology/spike-sorting methods (modality-specific).
- Their linear encoding model (Supp Fig 3) — our GLM already exceeds it.
- fitclinear/MATLAB specifics — sklearn equivalents already planned.

---

## 3. How this assembles into the paper

A coherent arc using their template, in our vocabulary:

1. **Behavior**: mice solve the task from current stimuli + inferred rule; history GLM (2.6)
   quantifies the inference channel.
2. **Single neurons**: CI/CE/CD selectivity classes; made rigorous by reuse correlations
   (2.10) and *validated as real clusters* by ePAIRS/GMM + noise correlations (2.2).
3. **Population**: a choice subspace decodable in both contexts (2.1, 2.8), partially shared
   (angles, geometry, 2.5), with the shared component carried by the CI cluster
   (weights + cluster-dropping, 2.4).
4. **Behavioral relevance**: subspace sharing predicts session performance and strategy
   (2.3, 2.11).
5. **Specificity**: sharing is task-engaged, not stimulus-driven (2.7 controls, 2.9
   cross-task), and rule acts as gain/state (existing Fig 6b) rather than an explicit axis.
6. **(Optional) Mechanism**: RNN cluster lesions (2.12).

## 4. Questions — ANSWERED by Akhil (2026-08-20)

1. **New figure**: the pseudopopulation notebook is a new figure —
   `Figure_8_pseudopopulation_decoding.ipynb`, figures to `figures/figure_8/`.
2. **PPC only**: no second region; drop the region-comparison device.
3. **No conflict trials in AVC**: conflict (ICG) is a different dataset. In this notebook,
   the stimulus↔choice dissociation (2.7) uses single-stimulus subsets + error-trial
   generalization; conflict-based versions belong to future ICG analyses.
4. **VACANT = ICG + CG** (conflict + congruent trials) — not a passive block. So 2.9 has no
   passive analog; the within-dataset generalization target is congruent ctx 0, and any
   cross-task test would be AVC↔ICG transfer (different tasks) rather than task-vs-passive.
5. **Priorities agreed**: after the scheduled notebook → 2.2 (ePAIRS/GMM clustering), then
   2.3 (subspace angle vs behavior/strategy).
