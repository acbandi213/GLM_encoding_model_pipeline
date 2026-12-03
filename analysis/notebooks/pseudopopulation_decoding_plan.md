# Pseudopopulation logistic-regression decoding — plan

Adapting the classifier framework from Osako et al. 2026 (*Nat Neurosci*, "Reusable modular
architecture…", s41593-026-02410-0) to the AVC imaging dataset. Target: a new notebook
(`Pseudopopulation_decoding.ipynb`) + a helpers module (`pseudopop_helpers.py`).

---

## 1. What the paper actually does (Methods, "Classification analysis")

- **Pseudopopulation**: all neurons pooled across sessions/mice as if simultaneously recorded.
  Inclusion: sessions >65% correct; neurons with ≥40 trials per condition; correct trials only.
- **Pseudotrials**: for each neuron independently, randomly draw trials from the target
  condition. Conditions balanced in train and test; to decorrelate stimulus and choice they
  sample equally from the sub-conditions (e.g. lick trials drawn 20/20 from L–L and H–H).
- **Classifier**: logistic regression, L2 (λ = 1/20 in `fitclinear`), on z-scored firing rates.
  10-fold CV; the whole resample→fit→test procedure repeated 100×. Chance = 0.5.
- **Time-resolved**: 50-ms sliding windows → accuracy vs time (their Fig 2a).
- **Cross-temporal**: train at time t, test at all t′ → temporal generalization matrix (Fig 2b).
- **Cross-condition**: train on condition A / epoch A pseudotrials, test on held-out
  condition B / epoch B pseudotrials — this is their "representational reuse" test (Fig 3c,f).
- **Subspace angle**: θ = cos⁻¹(w₁·w₂ / |w₁||w₂|) between classifier weight vectors from two
  conditions; null from classifiers trained on shuffled-label data (Fig 2c, 3d,g).
- **Stats**: bootstrap on the resampling distribution of CV accuracy vs chance; angle vs
  shuffled-label null.

## 2. Our data (verified from Figure_2_analysis_plots.ipynb)

- `AVC_data_dff.pkl` / `AVC_data_normalized.pkl`: **40 sessions**, each
  `{dff_data | normalized_activity: (trials × 150 frames × neurons), task_df, session_id, mouse_id, date}`.
  ~62,500 neurons pooled — two orders of magnitude more than the paper (515 mPFC / 241 PPC).
- `task_df` columns used so far: `context` (0 = Congruent, 1 = Visual, 2 = Audio),
  `choice` (0 = Left, 1 = Right), `outcome` (0/1), `Visual_Stim` (0.0/90.0), `Audio_Stim` (0.0/1.0).
- Epochs (concatenation used throughout Fig 2): stim (0–60), pre-choice (75–105), ITI (105–150)
  → 135-frame trials; turn onset at concatenated frame 90; ~15 frames/s.
- Existing session-wise coding-direction (CD) analysis already does within/cross-context choice
  and outcome decoding per session — the pseudopopulation analysis is the pooled,
  classifier-based upgrade of that, and lets us include the many sessions/neurons at once.

**Task caveats to respect** (from prior verification of this dataset): the rule/context is
never explicitly cued (blocked), and on conflict trials compliance is ~chance with per-session
modality strategies. So (a) "context" decoding on anything but physically identical stimuli is
stimulus decoding in disguise, and (b) choice and relevant stimulus are deterministically
coupled on correct unisensory trials — the confound the paper's L–L/H–H balancing addressed.

## 3. Key design decisions (recommendations)

| Decision | Recommendation | Why |
|---|---|---|
| Activity source | `normalized_activity` (already z-scored pipeline used by CD analysis) | matches paper's z-scored input; keep `dff_data` path as an option |
| Time resolution | per-frame or 3-frame (~200 ms) bins on the 135-frame concatenated trial | ~15 fps ≈ paper's 50-ms windows scaled to imaging |
| Fixed windows | stim = frames 30–60, choice = 75–105 (pre-turn), outcome = 105–135 | mirror CD-analysis frame ranges |
| Pseudotrial counts | ~20 per sub-condition (per stim×choice×context cell), set by the audit in §4.1 | paper used 20; audit decides final number |
| Neuron inclusion | neuron's session has ≥ the required trial count in every condition of the analysis; optional behavioral criterion per session/context | paper's ≥40-trials rule, adapted |
| Neuron subsampling | fit on random subsets of N neurons (default N = 1000) per resample, not all 62k at once; sweep N for a neuron-dropping curve | 62k features vs ~100 pseudotrials is degenerate; subsampling gives error bars + a capacity curve for free |
| Classifier | sklearn `Pipeline(StandardScaler(), LogisticRegression(penalty='l2', C=1))`; check robustness at C ∈ {0.1, 1, 10} | paper: λ choice didn't matter; verify same here |
| Resampling | 100 repeats of {sample neurons, sample pseudotrials, stratified 10-fold CV}; joblib-parallel; cache results to a pickle like `fig6b_cache/` | paper's 100×; caching keeps the notebook re-runnable |
| Chance / stats | shuffled-label pseudotrials through the identical pipeline; bootstrap P from resample distribution | paper's bootstrap test |

## 4. Notebook outline

### 4.1 Trial-count audit (do first — everything else keys off this)
Table per session: trials in each context × stimulus × choice × outcome cell.
Decide: minimum trials per cell, which sessions/neurons survive, whether congruent (ctx 0)
has enough error trials to be usable. Print the final pseudopopulation size.

### 4.2 Pseudopopulation builder (`pseudopop_helpers.py`)
- `build_pseudotrials(data_list, condition_spec, n_per_cell, window, rng)` →
  `X (pseudotrials × neurons), y` for a fixed window, or `(pseudotrials × frames × neurons)`
  for time-resolved. Condition spec is a dict of task_df filters per class, with sub-condition
  balancing (e.g. class "Right" drawn equally from visual-context and audio-context Right trials
  when contexts are pooled).
- `decode(X, y, ...)` → CV accuracy; `decode_timecourse`, `decode_cross_temporal`,
  `decode_cross_condition(train_spec, test_spec)`; `classifier_angle(w1, w2)`.
- Sanity checks in-notebook: shuffled labels → 0.5; tiny-N decoding ≈ single-neuron SI.

### 4.3 Time-resolved decoding (paper Fig 2a analog)
Accuracy vs time (135-frame concatenated axis) for:
- **Choice** (L vs R), within visual context, within audio context, and pooled.
- **Relevant stimulus** (Visual_Stim in ctx 1; Audio_Stim in ctx 2).
- **Outcome** (correct vs error), expect it to rise after turn onset.
Shuffle band + bootstrap CI. Expect choice info to emerge during stim/pre-choice epoch.

### 4.4 Cross-temporal generalization (Fig 2b analog)
Train at frame t, test at frame t′ → matrix per variable/context. Question: is the choice code
stable from stimulus epoch through turn (a single reused subspace) or dynamic (rotating code)?
This is the analysis the session-wise CD approach can't do cleanly.

### 4.5 Cross-context generalization (Fig 3 analog — the headline analysis)
- Train choice classifier on visual-context pseudotrials, test on held-out audio-context
  pseudotrials (and A→V, and both → congruent). Compare within- vs cross-context accuracy.
- Same for outcome.
- This is the pseudopopulation version of the existing CD V→A/A→V bars — direct comparison
  panel: session-wise CD accuracies vs pseudopopulation classifier accuracies.

### 4.6 Subspace angles + who carries the weights
- Angle between visual-context and audio-context choice classifiers (fixed windows and vs
  time), against the shuffled-label null — "is there one choice axis or two?"
- Map classifier weights onto the Context-Invariant / Context-Exclusive / Context-Dependent
  single-neuron classes from Fig 2: weight-mass per class, and re-decode after ablating each
  class from the pseudopopulation (drop columns, refit). Links the population claim to the
  single-neuron story.

### 4.7 Controls
- **Stimulus↔choice confound**: train choice decoder on correct trials, test on **error trials**
  — does the prediction follow the choice or the stimulus? (Paper balanced L–L/H–H; error-trial
  generalization is our cleaner equivalent since unisensory correct trials fully couple the two.)
- **Neuron-dropping curve**: accuracy vs N neurons (e.g. 50…5000), within and cross-context.
- **Leave-one-session-out / per-mouse**: rebuild pseudopopulation excluding each session (or
  mouse) to show pooled results aren't driven by one animal.
- **Regularization sweep** (C ∈ {0.1, 1, 10}) to echo the paper's "λ didn't matter".

### 4.8 Figure export
Match house style (Arial 7 pt, no top/right spines, dpi 800, SVG to
`GLM_encoding_model/figures/figure_2/` or a new `figure_2b/`).

## 5. Open questions — ANSWERED by Akhil (2026-08-20)

1. **This is a NEW figure**: name the notebook `Figure_8_pseudopopulation_decoding.ipynb`
   and export figures to `GLM_encoding_model/figures/figure_8/`.
2. **PPC only** — the AVC dataset is a single region; no region-comparison panels.
3. **AVC contains NO conflict trials** (conflict = the separate ICG dataset). ctx 1/2 are
   unisensory context blocks. The conflict-trial controls live in future ICG work, not this
   notebook; the stimulus↔choice dissociation here relies on single-stimulus subsets and
   error-trial generalization.
4. **VACANT = ICG + CG** (conflict + congruent trials), not a passive block — so there is no
   passive analog inside this dataset; congruent (ctx 0) is the third generalization target.
5. Per-session behavioral inclusion criterion: still audit-determined — report per-context
   accuracy in §4.1 and pick a threshold (default: none, unless the audit shows outlier
   sessions; note whatever is chosen).
