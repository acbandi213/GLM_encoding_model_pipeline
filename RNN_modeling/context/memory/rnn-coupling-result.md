---
name: rnn-coupling-result
description: How the RNN model was made to reproduce the core biological coupling finding (CD neurons LESS coupled than CI)
metadata: 
  node_type: memory
  type: project
  originSessionId: 55f18ad3-1c5e-4670-9e37-731fdf208806
---

The CORE success criterion of the [[rnn-modeling-subproject]]: reproduce the real-data finding that
coupling gain (ΔFDE = FDE_coupling − FDE_base, to the WHOLE population with the target excluded from
the PCA) DECREASES with |CPI| — i.e. context-dependent (CD) neurons are LESS coupled than
context-invariant (CI) neurons (CI = backbone). Real data: r(ΔFDE, |CPI|) ≈ −0.27.

**The original latent net FAILED it: slope +0.55 (CD MORE coupled).** Diagnosed mechanism (confirmed):
model CD units were behaviorally impoverished — base-GLM FDE CD=0.12 << CI=0.22 — because they only
encoded a per-trial context/belief DC offset the GLM can't capture. That unmodeled, population-wide
context signal leaked straight into the coupling term, so context-encoding (CD) units read as
over-coupled. NOT caused by trial imbalance (balanced context×choice×outcome battery didn't fix it) or
recurrence level.

**FIX (reproduces the finding, slope −0.13, CI 0.42 > CD 0.34, base FDE CI 0.20 ≈ CD 0.18):** the §2.2
enriched within-trial task —
  1. `rnn/task_enriched.py` two-segment rollout: approach (evidence accumulates + corridor navigation +
     bell velocity) → commit turn L/R → choice-conditioned ARM navigation + OUTCOME. Gives every unit
     rich GLM-readable behavioral coding (position, velocity, choice×position, outcome) so the base GLM
     regresses it out. This ALSO solved the audio-CD problem — one net now has BOTH visual-CD and
     audio-CD (~13 + ~15), no longer per-seed one-sided.
  2. **context-gated place fields** (`context_gated_place=True`): two approach corridor banks, only the
     current context's bank active → CD units become place cells in ONE context only (remapping),
     genuinely SILENT in the other context. The GLM predicts ~0 there (no residual) so they carry LOW
     coupling; context is captured by the position predictors instead of leaking. THIS flipped the slope
     negative.
  Files: `rnn/task_enriched.py`, `rnn/train_enriched.py` (two-segment closed-loop),
  `readout/export_enriched.py`, `analysis/run_enriched.py`. Driver trains + balanced-exports + coupling plot.

**Standard readout hygiene established this session:** (a) coupling PCA must EXCLUDE the target neuron —
`subpop_coupling_gain_loo` + `exclude_col` in core/session_pipeline.py (fixes the [[rnn-modeling-subproject]]
§1.1 self-prediction artifact, applies to real data `GLM_all_ctx_cpl_subpop.py` too); (b) use a
BALANCED battery (equal context×choice×outcome) via `balance_trials`; (c) ≥16 export streams (8 gave a
64% visual imbalance that biased CD identification).

**CORRECTION (2026-07-10 session):** the "−0.13" quoted above is the NAIVE self-inclusive
full-population slope (measured −0.127). The leakage-corrected LOO slope (target excluded from the
population PCA — the honest number, `global_coupling_loo`) is **−0.085** at the pf2.0 baseline. Naive is
NOT a reliable proxy for LOO here (self-inclusion inflates the CI backbone's coupling more than CD's,
exaggerating the negative slope by ~0.04). The LOO gain-vs-|CPI| profile is **U-shaped**: CI backbone
gain 0.40 at |CPI|≈0, a trough (~0.06–0.13) in the middle, then a CD "bump" back up to 0.33 at |CPI|≈1
(9 of 28 CD units have gain>0.4 — residual belief-gated units). That CD bump competing with the CI
backbone is why the correlation is weak; the data is monotone-decreasing.

**Lever that strengthens the slope (2026-07-10):** stronger context-gated `place_field_gain` (2→4)
suppresses the CD bump (CD naive gain 0.34→0.29, CI held ~0.41) → naive slope −0.127→−0.164. A metabolic
activity penalty (`lambda_act`, new knob in `train_enriched.py`) BACKFIRES ALONE (pf2/la0.1 → −0.063) but
in COMBINATION with strong place fields is potent (pf4/la0.1 → naive −0.337, LOO −0.315 at seed 1): the
strong place fields give a cheap place-gated alternative so the penalty pushes units off the belief offset.

**THE KEY 2026-07-10 FINDING — the coupling slope is NOISE-DOMINATED; the single-seed "success" does not
survive multi-seed stats.** Ran 6 winner (pf4/la0.1) + 6 baseline (pf2/la0.0) seeds, all leakage-corrected LOO:
- Winner LOO: −0.315, −0.077, −0.195, +0.002, −0.283, +0.071 → mean **−0.133 ± 0.064**, 2/6 ≥ 0.
- Baseline LOO: −0.110, +0.040, +0.014, −0.149, +0.191, +0.039 → mean **+0.004** (≈ZERO), range −0.15..+0.19.
So the baseline slope AVERAGES ~0 across seeds — the prior single-seed −0.085 (naive −0.127) was NOT
representative; the model does NOT robustly reproduce the negative coupling slope at this dense L1=0 level.
- Paired (baseline-S vs winner-S share the SAME init+RNG seed, differ only in the two levers): Δ = **−0.137 ±
0.089, t=−1.54, n=6, NOT significant** (negative on 4/6 seeds, flips on seeds 4 & 6). An earlier 3-seed subset
(seeds 1–3) gave a SPURIOUS paired t≈−6 — every time more data was added the effect shrank (the signature of a
noise-dominated statistic). Behavior (acc ~0.81) and CD counts (~30, two-sided) are stable across all seeds —
it is specifically the COUPLING SLOPE that is noisy (~60 responsive units, one recurrence level).
Implication: NO single-seed or small-subset coupling claim is reliable; the M3 sweep MUST use many paired
seeds per level. The levers show a negative tendency but it's unproven at n=6.

Tooling built: `analysis/run_enriched_seeds.py` (train+fit+naive/LOO+CSV), `loo_sharded.py` (parallel LOO,
~4× faster), `seeds_batch.sh`, `make_comparison_fig.py`, `make_seed_fig.py`, `make_results_doc.py`
(reproducible question→method→result HTML). Results doc: `report/results_2026-07-10_coupling_slope.html`.

**PHASE 3 STEP A — N-scaling gate (2026-07-13, commit `8d77c5b`).** Scaled the frozen baseline
(pf2/la0/g1.2/L1=0) from N=128→256, 6 seeds each, leakage-corrected LOO. Result: **slope SD dropped
0.122→0.086 (−29%), landing almost exactly on the 1/√(responsive-units) sampling-noise prediction
(0.089)** — the slope variance is SAMPLING-NOISE-DOMINATED over responsive units, so N is a real but
√-diminishing lever. **This unblocks the sweep: ~6–8 paired seeds/level (was ~20).** Population healthy
at 256: responsive fraction held ~48–52% (not dead-ReLU dilution), CD two-sided every seed (V~35/A~24),
strong-form CD in all 6, pooled CI gain 0.40 ≈ CD gain 0.39, acc 0.81. **But scaling N did NOT move the
baseline slope toward −0.27: mean +0.004→+0.067 (both n.s. from 0, if anything slightly MORE positive).
N buys precision, not an effect — the untested prediction lives at higher recurrence (the sweep's job).**
One seed end-to-end at 256 ≈ 52 min (8-core box, 4-way sharded LOO). PR very low+stable (~5.9) for the
place-field-dominated enriched task — track relative change across the sweep, not absolute.
Gate decision: N=256 for the sweep (defer 512); A3 per-context penalty DEFERRED (baseline clean, don't
risk manufacturing). Doc: `report/results_2026-07-13_stepA_gate.html` + artifact
https://claude.ai/code/artifact/0e232454-9089-400c-98a7-c635029348d7

Scale-N infra added to `run_enriched_seeds.py`: `--n_units --lambda_l1 --export_seed --n_streams --gate`
(gate = weak/strong CD + PR/k90); tags backward-compatible (128 checkpoints still resolve);
`analysis/gate_batch.sh` = N-aware multi-seed wrapper.
Next: A2 variance decomposition (re-export one net under ≥4 `--export_seed` → readout vs solution noise),
FF control at 256 (`--recurrent 0`), then the coarse g-sweep {0.8,1.2,1.5,2.0,2.5} + L1 axis, paired
seeds. See [[rnn-modeling-subproject]].
