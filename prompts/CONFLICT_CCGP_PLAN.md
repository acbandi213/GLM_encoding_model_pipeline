# Plan: Bernardi-style abstraction (CCGP / PS / SD) in the conflict task, with priming-defined TI / TD classes

Written 2026-09-15 for a fresh session. Self-contained: everything a new session needs is named here.
Planning only; nothing run.

## 0. Read first

| what | where |
|---|---|
| the estimators (CCGP, parallelism, shattering, geometric null, same-context splits) | `analysis/build_ti_td_geometry_notebook.py` — functions `_clf`, `zscore_all`, `balanced_dichotomies`, `cv_balanced`, `fit_score`, `decodability`, `ccgp(X, cond, dich, k, splits)`, `parallelism`, `geometric_null`, `shuffle_null_ps`, `geom_2x2`; the 8-condition conflict section `cond8`, `conflict8_job`, `abstract_count`, `lobo_job` (leave-one-block-out rule decoder) |
| the 8-condition machinery (epoch and previous-trial designs) | `analysis/build_ti_td_geometry_8cond_notebook.py` — `dich_of`, `ccgp_splits(X, cond, dich, k=3)`, `geometric_null`, `geom8` |
| what those notebooks already found on the conflict sessions | `analysis/reports/results_2026-09-10_ti_td_geometry_bernardi.md`, `results_2026-09-11_ti_td_geometry_8cond.md` |
| the conflict data and the priming-defined classes | `analysis/build_updated_figure5_notebook.py` (Figure 5 v3): the data cell that builds `E` from `{BASE_DATA_PATH}/_ti_td_snccgp_conflict_cache/pairs_epochs.pkl`; Akhil's histogram cell `analysis/fig5_cells/akhil_snccgp_hists.py` (defines `PAIRS`, `CUT_TI`, `CUT_TD`, the 698-neuron set `BOTH`) |
| Figure 5 results, the behaviour-conditioned index, the rule null | `analysis/reports/results_2026-09-15_updated_figure5_v3.md` |
| standing rules (pre-register thresholds, results doc as you go, S12 report shape) | `NHP_FEF/FEF_v2/prompts/STANDING_RULES.md`; figure conventions: absolute `fig_dir`, `plt.savefig(fig_dir + 'name.svg', bbox_inches='tight', facecolor='white', edgecolor='none')`, rcParams as in `Figure_3_analysis_plots` |

## 1. What is already known, so it is not redone

From `TI_TD_geometry_bernardi.ipynb` on the 12 conflict sessions with **conflict-defined** classes:

* choice across rule blocks is abstract (CCGP 0.83, 12 / 12 sessions above the geometric null); % TI predicts it, r = +0.91 (N = 15); PS TI 0.86 vs TD 0.33; no CCGP–SD trade-off.
* the hidden **rule is not abstract**: CCGP across choice × congruence 0.47 in the choice window (0 / 12), 0.54 pre-stimulus (3 / 12); a rule decoder trained on the other blocks classifies a held-out block **below** chance (drift). Figure 5 v3 §5 reproduced this (held-out block 0.38–0.43) and found rule-gated choice tuning at the false-call rate.
* the 8-condition cube used there was rule × congruence × choice.

From Figure 5 v3 (priming-defined classes, 698 neurons that are choice class in both sessions, 9 pairs):

* TI decodes choice across rules 0.90 vs TD 0.65; TI code unchanged through the covert switch; on errors TI follows the choice (0.91), not the rule-relevant cue.
* TD neurons: 23% follow the choice, 32% a cue (mostly their priming modality), 31% nothing; their across-rule index falls to chance on rule-following trials (0.57 → 0.51) and cue followers reverse; TI unchanged (0.70 → 0.69).
* Behaviour: the mice follow the old rule for tens of trials after a covert switch; 12 of 21 post-switch blocks recover (0.66 → 0.73), 9 end the session unrecovered.

## 2. What this notebook adds

Three things the existing work does not have:

1. **A cue axis in the cube.** On incongruent trials the visual-cue side is defined on every trial and the audio cue is its opposite, so the natural design is **rule × visual-cue side × choice** (8 conditions). The earlier cube used congruence instead of cue side, so cue-side abstraction was never tested.
2. **Priming-defined classes.** All previous geometry used classes from the same session. Here TI / TD come from the priming session (Figure 5's rule), so a class-level abstraction profile is fully out of session.
3. **Dichotomies that the conflict task alone can pose**: choice across the animal's strategy (rule-following vs rule-violating), outcome as a computed conjunction, and congruency as a conflict signal.

The claim to test: **TI and TD neurons differ in *which* variable they make abstract — TI the choice, TD the cue — and neither makes the rule abstract.**

## 3. Design

**Data.** The conflict cache: per pair, `conf` has `X` (trials × all neurons, choice-window mean), `choice`, `outcome`, `rule` (1 visual, 2 audio), `is_conflict`, `block_id`, `trial_in_block`, `vis_side`, `aud_side`, `followed_rule`, `context` (0 = congruent). Neuron set = Figure 5's 698 (choice class in both sessions; `BOTH` in Akhil's cell), classes by `CUT_TI` / `CUT_TD` on the priming index; the priming-only set (1,361) as a robustness check. 9 usable pairs (3 mice; per-mouse values always reported).

**Conditions (incongruent trials).** `cond = rule × vis_side × choice` → 8 cells. The audio side is `1 − vis_side`. Report the cell counts per session; the animals follow one cue most of the time, so cells are unbalanced (e.g. under the audio rule, choice = vis side is a rule violation and can be rare). Require ≥ `MIN_PER_CELL` (start at 5) trials in every cell used by a dichotomy; sessions or dichotomies that fail are counted, not silently dropped (rule S8).

**Dichotomies** (each a 4-vs-4 split of the cube; CCGP = train on some condition pairs, test on the held-out ones, using `ccgp_splits` with the same-context split convention where a main effect dominates):

| # | dichotomy | abstract across | what a high CCGP means | prediction TI / TD |
|---|---|---|---|---|
| D1 | choice | rule and cue side | the choice code is independent of the sensory configuration and the rule | high / low |
| D2 | visual-cue side | rule and choice | the cue is represented independently of what the animal did with it | low / high |
| D3 | rule | cue side and choice | a rule signal within the choice window | chance / chance; drift-confounded, see controls |
| D4 | outcome (choice = rule-relevant cue) | rule and cue side | a computed evaluation signal (outcome is a conjunction of the three variables) | open; watch the window |
| D5 | XOR-type residuals (the remaining balanced dichotomies) | — | shattering dimensionality (SD) = mean decodability over all 35 balanced dichotomies | reported, not predicted |

Two extra dichotomies outside the cube:

| # | design | test |
|---|---|---|
| D6 | **choice across strategy**: conditions = strategy (rule-following vs rule-violating) × choice, within each rule; train choice on following trials, test on violating, and back | population version of the behaviour-conditioned index: TI transfers, TD does not |
| D7 | **congruency**: add congruent trials; conditions = congruency (CG vs ICG) × cue side × choice (choice ≈ cue side on CG, so use cue side and choice as the generalization axes where counts allow) | a conflict-detection signal abstract across side and choice; no prior |

**Per class.** Every dichotomy on TI, TD and all neurons, unit-count matched (≥ 6, 5 draws) and at fixed N = 15 (10 draws) for the session-level dial; PS and SD alongside CCGP as in the Bernardi notebook. Classes from priming; the priming-only set as robustness.

**Windows.** Choice window (the cache) as headline. For D4 (outcome) also the pre-turn part of the window if the frame-level data are rebuilt (the conflict builder shows how: `DataLoader.load_data_dff_only` + `normalize_activity_previous_trial`, window slices); state clearly whether outcome is measured before or after the turn.

## 4. Controls (pre-register in `THRESHOLDS.json` before running)

1. **Rule = block.** D3 is reported with the leave-one-block-out decoder (`lobo_job`) as the decisive control and the within-block time benchmark; a rule CCGP above the geometric null but below chance on held-out blocks is drift. Sessions with ≥ 2 blocks per rule: 4.
2. **Geometric null** for every CCGP (`geometric_null`, ≥ 100 draws); "abstract" = CCGP above null mean + 2 SD, counted per session (`abstract_count`).
3. **Same-context splits** for the 2 × 2 sub-designs where a main effect dominates (the strict 4-split trap noted in the Bernardi results doc).
4. **Cell balance.** Report per-cell counts; balanced accuracy throughout; repeat the headline with a stricter `MIN_PER_CELL` (8) to show the sessions that survive give the same answer.
5. **Choice ≈ cue in non-adopting sessions.** In sessions where the animal never adopts the rule (KO-5-1L), choice and one cue are nearly identical, which inflates D2 for choice neurons and D1 for cue neurons. Report D1 and D2 per mouse and, per session, against the session's rule-following rate.
6. **Class noise.** The priming TD label is weak (≈ 25 trials per context); interpret TD results as "no demonstrable cross-context code in priming" and lean on the TI side of every contrast.

## 5. Expected panel (one figure, "abstraction profile")

* a: CCGP per dichotomy (D1 choice, D2 cue side, D3 rule, D4 outcome, D6 strategy, D7 congruency), TI vs TD vs all, matched n, with the geometric null band; sessions as dots.
* b: PS and SD, TI vs TD (extends the earlier result to priming-defined classes).
* c: the dial: % TI (priming) vs D1 CCGP and vs D2 CCGP at N = 15 (expect opposite signs).
* d: D3 rule with the held-out-block control side by side (expect below chance).
* text / ED: per-mouse tables, cell counts, MIN_PER_CELL = 8 replication, priming-only set.

## 6. Implementation steps

1. `analysis/build_conflict_ccgp_notebook.py` → `analysis/notebooks/Conflict_CCGP.ipynb`; figures `figures/conflict_ccgp/`; cache `{BASE_DATA_PATH}/_conflict_ccgp_cache/`; results doc `analysis/reports/results_<date>_conflict_ccgp.md` (question → method → result).
2. Setup cell: copy the estimator functions from the Bernardi and 8-cond builders (do not import the notebooks); register the rules in `THRESHOLDS.json` (`conflict_ccgp` entry) before any analysis cell.
3. Data cell: build `E` exactly as Figure 5 v3 does (reuse its data-cell code and Akhil's histogram cell for `PAIRS`, cuts, `BOTH`); add `cond8`, strategy and congruency labels; print cell-count tables.
4. One cell per dichotomy family (cube D1–D5, strategy D6, congruency D7), each with its null and its per-class version; cache the per-session results as CSV.
5. Dial cell, panel cell, summary table with the predictions of §3 filled in.
6. Execute with `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=14400`; rasterise SVGs with PyMuPDF (`fitz`) to check them (no rsvg / cairosvg on this machine).
7. Report in the S12 shape: five-point summary, next steps, what Akhil must decide.

## 7. Decisions to take before or while building (with recommendations)

1. Neuron set: the 698 shared set (recommended, matches Figure 5) with the priming-only set as a check.
2. Whether D4 (outcome) waits for a pre-turn window rebuild (recommended: run it on the cache window first, flag the window in the doc, rebuild only if the result is interesting).
3. Whether D7 (congruency) is in the main panel or ED (recommended: run it, decide on the result).
4. Whether this becomes a Figure 5 panel or Extended Data (recommended: one panel, the abstraction profile, in Figure 5 if the TI / TD crossover on D1 vs D2 holds; otherwise ED).
