# Claude Code — Phase 3: scale N, cut variance, then the recurrence sweep

Work in `RNN_modeling/` (branch `rnn-recurrence-model`). Same rules: core logic in `.py` classes, thin validation notebooks, import the GLM pipeline (never fork), small commits, surface assumptions, **ask before any multi-hour compute batch**. Read `prompts/HANDOFF_2026-07-10_coupling_multiseed.md`, `prompts/CLAUDE_CODE_PHASE2_PROMPT.md`, and `prompts/PPC_RNN_recurrence_model_PLAN.md` first.

## Where we are (read before starting)
Phases 1–2 done. Audio-symmetry fix worked (CD now two-sided, ~30 units; pooled ~51–55% visual / 45–49% audio). Enriched within-trial task gives strong-form CD; lesion validation passed (nested≈canonical r=0.97); recurrent net lower-D than feedforward. **But the coupling headline is null-ish under rigor:** with leakage-corrected leave-one-out (LOO), the global coupling slope vs |CPI| at the current dense (L1=0, g=1.2) point averages ≈0 across 6 seeds (+0.004, range −0.15..+0.19); the training levers give only a non-significant tendency (Δ = −0.137 ± 0.089, t=−1.54, n=6). The block "double dissociation" from the prior round was mostly PCA leakage and largely collapses under LOO. **The slope is a low-signal, high-variance statistic at ~60 responsive units** — that variance is the blocker, and the recurrence sweep is the actual test of the hypothesis.

## Non-negotiables (rigor — this project has been burned by single-seed / leakage artifacts)
- **LOO always** (target excluded from the coupling PCA): `global_coupling_loo` / `add_coupling_predictor(..., exclude_col=i)`. Never report the naive self-inclusive slope.
- **Every coupling number is a multi-seed mean ± SEM, paired where possible; state n.** No cherry-picked seed subsets — a favorable 3-seed subset already produced a spurious t≈−6 that evaporated with more data.
- **Coupling magnitude is directional only** (recurrent noise is the sole shared pathway → inflated). The anchor is the **sign and slope of gain vs |CPI|**, target ≈ −0.27.
- **For the sweep, hold EVERYTHING fixed except recurrence.** Do not tune place-field gain, penalties, or any lever per recurrence level — that would manufacture the effect instead of testing it. Pick one config, freeze it, vary only recurrence.
- Keep the **feedforward control** (recurrent off) in every comparison as the floor.
- **Update the results doc every round** (question → method → result, with figures; `make_results_doc.py` pattern). Akhil wants this each analysis round.

---

## Step A — Scale N and characterize variance (the gate before the sweep)
Goal: pick the sweep's N and its seeds-per-level, and confirm the CD population stays healthy at larger N. This is fast and is the N bump we want anyway.

**A1. Scale units.** Retrain the fixed enriched config at **N ∈ {256, 512}** (keep 128 as reference), ~4–6 seeds each. Re-verify the readout + LOO run at the new N. Note L1/g interact with N — recheck the recurrence knob behaves. Report **per seed and pooled**:
- responsive count *and fraction* (watch for dead ReLU units — if the fraction falls, you're adding redundancy not signal);
- CD count with **V/A split and weak/strong-form** (§1.3 diagnostic — confirm the two-sided CD are genuine strong-form, not ratio-artifact);
- LOO coupling slope (mean ± **SD**);
- PR / k90 dimensionality.
- **Key question:** does the per-seed slope SD drop with N, and where do responsive/CD/PR saturate? → choose the sweep N (default **256**; go **512** only if slope SD at 256 is still too high for a feasible seed count and compute allows).

**A2. Decompose the variance** (do at the chosen N, one config):
- re-export the **same trained net** with different **export seeds** → isolates readout/Poisson noise;
- vs different **training seeds** → isolates trained-solution variance.
- If readout noise dominates → add export streams/trials (cheap). If solution variance dominates → it's intrinsic (N and seeds are the levers). This tells us where to spend.

**A3. Per-context activity penalty (optional targeted lever — validate it doesn't manufacture).** The residual belief-gated CD units (context as a per-trial DC offset the GLM can't read) create the U-shaped gain-vs-|CPI| bump that weakens/destabilizes the slope. A penalty on a unit's activity **in its non-preferred context** should silence them → monotone profile → lower-variance slope. **Critical check:** run it on the **feedforward control** — the FF slope must stay ≈0. If the penalty drags FF negative, it is manufacturing the effect → drop it. If it passes, it may be included **only if held constant across the entire sweep**.

**Gate output (report before launching Step B):** chosen N, seeds-per-level needed for power (given observed paired SD ~0.22, detecting Δ≈−0.14 at 80% power needs ~20 seeds at N=128; larger N should cut this — state the number), and whether the per-context penalty is in or out.

---

## Step B — Recurrence sweep (M3, the main event)
Config **fixed** from Step A (task, N, place-field gain, penalty decision). Only recurrence varies.

**Axes:**
- **Primary = spectral gain `g` (sweep UP into strong recurrence).** Rationale: the current dense L1=0 point is already null *and* likely only weakly recurrent (training builds just enough recurrence to latch a 1-bit context belief), so the untested prediction lives at **higher effective recurrence**. Sweep g ≈ {0.8, 1.0, 1.2 (current), 1.5, 2.0, 2.5}. Watch training stability at high g (gradient clipping / lower LR; drop levels that don't converge).
- **Secondary = L1 on `W_rec` (Kong's knob, sparsification).** From 0 upward at fixed g — this moves toward the sparse/stable/high-D (CI) end; expect the slope to head to ≈0, matching the FF floor.
- **Feedforward floor:** recurrent off (`--recurrent 0`) at several seeds.

**Design:** **paired seeds across levels** — for each seed, train one network per recurrence level from the *same initialization*, so the cross-level slope *differences* are paired and the seed-init variance drops out of the trend. Use the seed count from the Step A gate. Use `analysis/loo_sharded.py` (LOO per net is the bottleneck; ~4× speedup). Port `analysis/sweep_coupling.py` to the **enriched** task + LOO + per-level paired seeds. Start **coarse** (fewer levels, moderate seeds) to see the trend, then refine the interesting region.

**At each level, compute mean ± SEM over seeds:** LOO coupling slope vs |CPI|; CI/CD fractions (+ V/A split, weak/strong); PR / k90 dimensionality; steady-state accuracy.

**Predictions being tested (state them, then let the data decide):**
1. **Coupling slope becomes more negative as recurrence increases** (g↑; L1↓), → 0 at the FF floor. This is the core test of the hypothesis.
2. CD fraction higher / dimensionality lower at higher recurrence (Kong's direction; PR already 17 recurrent vs 27 FF at one point).
3. **If the slope stays ≈0 across all recurrence levels, that is an honest negative result for the RNN model** — a legitimate, reportable outcome, not a bug to engineer away.

---

## Step C — Deliverables each round
- **Results doc** (question → method → result + figures): slope-vs-recurrence (mean ± SEM, both axes), CD-fraction-vs-recurrence, dimensionality-vs-recurrence, and a panel tracking **V/A split + strong-form CD across levels** (answers the standing "are A and V CD balanced, and do they stay balanced?" question).
- **CSVs:** per-seed, per-level metrics (extend `seed_loo.csv` schema).
- **Report at the Step A gate** before committing to the full sweep compute.

## Timing note
One seed end-to-end was ~30–40 min at 128 units; expect more at 256/512 (training ~O(N²), readout ~O(N)). Budget the sweep accordingly, lead with a coarse pass, and flag the wall-clock before launching the full grid.
