# Claude Code — Phase 2: harden the readout, fix fidelity, then sweep

Work in `RNN_modeling/` (inside the `GLM_encoding_model` repo). Same rules as before: **core logic in `.py` classes, thin validation notebooks, import the GLM pipeline — never fork it, small commits, surface assumptions, ask before any training run over a few minutes.** Read `PPC_RNN_recurrence_model_PLAN.md` and `RESULTS_SUMMARY.md` first for full context.

## Where we are
The single-network latent/reward-inference readout (regime ii, notebooks 03–04) is validated: recurrent net matches mouse accuracy (~75%, matched across contexts), holds a decodable context belief, feedforward twin is a clean negative control (0 CD units). **New (verified by hand from the saved pkls, not yet in the code):** the backbone/periphery block-coupling dissociation already emerges — CI units are predicted ~5× better by other CI units, CD units ~5× better by other CD units, matching the sign and rough ratio of the real Fig 4. That is the scientific headline and it is currently uncomputed in the pipeline.

But three issues make the current readout not yet sweep-ready, and this phase fixes them **before** M3:
1. The 8 CD units are the **weak form** (readable in visual, ~silent in audio: every one has FDE_audio ≈ 0) and **all visual-preferring** — a modality asymmetry. Real CPI is symmetric.
2. Latent units encode context as a **per-trial DC offset** (~96% of variance) the GLM structurally can't read; this was patched with place-field inputs, which inflates CI and makes CD count depend on an arbitrary `place_field_gain` knob.
3. Coupling **magnitudes** are inflated (0.2–0.43 vs data 0.06–0.09) because recurrent noise is the only shared pathway — so model coupling is **directional/architectural evidence, not a quantitative anchor**. Bake that interpretation in; do not tune to match data magnitudes.

> Ordering note (confirm with Akhil): the recommended path is fidelity-first (Phases 1→2→3). A faster proof-of-concept could run the Phase 3 sweep on the *current* readout, but CD counts would be knob-dependent and weak-form — flag that loudly if taking the fast path.

---

## Phase 1 — Analysis hardening (do first; no retraining, low risk)

### 1.1 Make the backbone/periphery block-coupling test a first-class analysis
Add a reusable method to `readout/glm_readout.py` (e.g. `GLMReadout.block_coupling()`), surfaced as a panel in notebook 04 and callable at every sweep point. It must reproduce these numbers on `results/RNN/latent_v1_rec` as a **regression test**:

```python
import pickle, numpy as np
def load(p):
    with open(p,'rb') as f: return pickle.load(f)
base = 'results/RNN/latent_v1_rec'
uni  = load(f'{base}/GLM_uni_results/GLM_uni_full.pkl')               # no-coupling baseline
ci   = load(f'{base}/GLM_uni_coupling_results_ci/glm_uni_cpl_ci_full.pkl')
cd   = load(f'{base}/GLM_uni_coupling_results_cd/glm_uni_cpl_cd_full.pkl')

fde  = np.asarray(uni['test_frac_dev'], float)          # per-unit FDE, no coupling
pc   = uni['test_frac_dev_per_ctx']                     # {1: visual, 2: audio}
cpi  = (np.asarray(pc[1],float)-np.asarray(pc[2],float))/(np.asarray(pc[1],float)+np.asarray(pc[2],float)+1e-9)
resp = fde > 0.1
CI   = resp & (np.abs(cpi) < 0.1)     # -> 16
CD   = resp & (np.abs(cpi) >= 0.8)    # -> 8
gain_ci = np.asarray(ci['test_frac_dev'],float) - fde
gain_cd = np.asarray(cd['test_frac_dev'],float) - fde
# EXPECT: CI units mean gain_ci=0.209, gain_cd=0.039 ;  CD units gain_ci=0.089, gain_cd=0.434
#         corr(|CPI|, gain_ci) = -0.20 ;  corr(|CPI|, gain_cd) = +0.84
```
Report: per-class mean gains (CI-net vs CD-net), the two |CPI|-scaling correlations, and a unity-line scatter like the paper's Fig 4h–l. **Done:** function reproduces the numbers above and the notebook shows the double dissociation.

### 1.2 Validate the nested coupling gain against the canonical lesion
The current coupling gain is a nested two-model diff (`GLM_uni_coupling` − `GLM_uni`). The paper uses the per-group `network_pc` lesion from `run_lesion_models`. Run the canonical lesion on `latent_v1_rec` and confirm the per-unit `network_pc` ΔFDE tracks the nested gain (correlation + Bland–Altman). **Done:** either they agree (then keep the fast nested version for the sweep) or the discrepancy is documented and the canonical lesion is used.

### 1.3 Separate weak-form from strong-form CD (diagnostic)
The CPI metric (joint model evaluated per context) cannot tell "silent in one context" from "active in both but remapping." Add a diagnostic that fits **per-context** GLMs and reports, for each high-|CPI| unit, whether it has real signal (FDE > 0.1) in the *non-preferred* context.
- **weak-form CD:** signal only in one context (current 8 units).
- **strong-form / remapping CD:** FDE > 0.1 in both context-specific fits but different tuning — the biologically interesting kind (matches your conflict/remapping story).

Also add the artifact guard as a standing check: plot the joint (FDE_visual, FDE_audio) scatter for all responsive units and mark CD units; flag any CD unit with a non-preferred-context FDE ≈ 0. **Done:** notebook reports weak vs strong CD counts and the scatter; both are tracked at every future sweep point.

### 1.4 Add dimensionality metrics to the readout
Add participation ratio and k90 (fraction of PCs for 90% variance) of the hidden activity to `GLMReadout`, computed on the exported activity, so the sweep captures Kong's manifold-dimensionality prediction (sparse → higher-D). **Done:** both metrics computed for `latent_v1_rec` and its feedforward twin.

---

## Phase 2 — Readout fidelity (the root fixes; requires retraining)

### 2.1 Diagnose and fix the modality asymmetry
All CD units are visual-preferring with FDE_audio ≈ 0. First **diagnose**: (a) does the audio stimulus predictor group get meaningful weight in the GLM at all? (b) is audio-context activity genuinely present in the hidden units (decode audio evidence from hidden state) but GLM-unreadable, or is the network under-using audio? (c) is the asymmetry from the stimulus encoding — visual gratings map to a clean time-locked predictor while the audio code (`Audio_Stim` 0/90 vs `Visual_Stim` −90/90) does not? Make visual and audio enter **both** the network inputs and the `glm_data_dict` predictors symmetrically (same temporal profile, comparable stimulus coding). **Done:** CD units split roughly evenly between visual- and audio-preferring, or the residual asymmetry has a documented mechanistic reason.

### 2.2 Give the trial genuine within-trial dynamics (root fix for the DC-offset / weak-CD problem)
Redesign the trial from a near-instantaneous choice into a **temporal rollout** so units carry within-trial structure the GLM reads natively and context modulates *within-trial* coding:
- Evidence streams in over the approach phase (frames ~0→125); the network **accumulates** toward a decision and commits at the turn (~frame 125); outcome at ITI (~140) — mirroring the real corridor→T→reward timeline.
- Context gates **which modality's evidence is weighted**, so a context-modulated unit is active in both contexts with different tuning (strong-form CD / remapping) rather than silent in one.
- Reduce reliance on the place-field readability crutch: accumulation dynamics should supply within-trial structure. Keep a light navigation signal if useful, but it should no longer be the primary reason units pass the responsive filter.
- Losses: choice at the turn; optionally an accumulation/evidence-decoding aux loss. Keep the reward-inference / latent-context machinery from regime ii.

**Done (measurable):**
- DC-offset fraction of per-unit variance drops substantially from ~96% (target: within-trial variance is a meaningful share).
- Units pass FDE > 0.1 without heavy `place_field_gain` (target: comparable responsive count at gain ≈ 1).
- A non-trivial fraction of CD units are **strong-form** (§1.3), spread across both modalities.
- Behavior stays matched (~75% both contexts) and the feedforward twin stays at 0 CD (negative control preserved).

---

## Phase 3 — Recurrence sweep (M3; only after Phases 1–2 pass)
- **Axes:** primary = L1 penalty on `W_rec` (Kong's knob); co-axis = **spectral gain `g`** (initialize/rescale `W_rec` to a target spectral radius, or a gain multiplier) — needed because L1=0 is only *weakly* recurrent (training just needs a 1-bit latch), so vary effective recurrence directly and extend toward the **high-recurrence** end, not just L1≈0. Optionally an Erdős–Rényi mask `p` as a third robustness axis.
- **Grid:** ~8–12 levels per axis × **5–10 seeds**; retrain to loss plateau at each; freeze a config per point.
- **At every point compute:** CI/CD fractions (weak and strong-form), coupling gain vs |CPI|, the block-coupling dissociation (§1.1), and dimensionality (§1.4).
- **Predictions to test:** recurrence↑ → CD↑ / CI↓ (monotone); dimensionality↓; block dissociation strengthens. Report the relationship for **both** L1 and `g` so it is not parameterization-specific.
- **Outputs:** one tidy dataframe/CSV (level, axis, seed → metrics) that regenerates every figure; mean ± SEM across seeds; shuffle/permutation tests mirroring the paper. **Done:** the CI/CD-vs-recurrence and dimensionality-vs-recurrence curves with error bars, for L1 and g.

---

## Phase 4 — Later (do not start without Akhil's go-ahead)
- **M4 recurrence knockdown:** prune/penalize `W_rec` on a trained dense net, re-run the readout → expect a shift toward CI/stable (the in-silico VGLUT1-cKO analogue).
- **M5 multisensory/conflict:** add congruent + conflict trials; test CD identity reorganization across a conflict switch while the coupling architecture is preserved (your Fig 6).

---

## Cross-cutting rigor (apply throughout)
- **Seeds + stats** on anything quantitative; single-seed numbers are diagnostics only.
- **Coupling is directional, not magnitude-matched** to data — state this wherever coupling is reported.
- **Freeze configs** per experiment and log seeds; write all metrics to CSV so figures are reproducible.
- **Keep the negative control** (feedforward `W_rec≡0`) in every comparison as the floor.
- Update `README.md` and the HTML report as you go; keep notebooks thin.

## Report back at each phase boundary
End of Phase 1: the block-coupling panel + numbers, the nested-vs-lesion check, weak/strong CD split, dimensionality. End of Phase 2: the fidelity metrics above. **Do not start Phase 3 until Akhil confirms Phases 1–2.**
