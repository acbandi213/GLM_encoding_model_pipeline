# Addendum 2 to HYPOTHESES_recruitment_2026-10-29.md: replication and influence matching

Written 2026-10-29, after the T-maze recruitment pilot and before any of the runs below. The hypotheses, contrasts and analyses of the original file and addendum 1 are unchanged. This addendum adds two things.

## 1 · Replication

The same design is run in two more network sets, each on its own Phase 2 test trials (seed base 205000):
- `q1_relu_shared`, pair Go Mod1 / Go Mod2 (draw task Go Mod1);
- `q1_softplus_shared`, the same pair.

Labels:
- ceiling: stored labels;
- ~71 %: choice-balanced labels measured in the noise setting (`results/labels/matched_noise_balanced_<run>.csv`).

A result is called **robust** if its sign is the same in ≥ 9 of 10 networks in each of the three network sets (T-maze ReLU, Go Mod ReLU, Go Mod Softplus), at ~71 % correct, for both stimulated tasks. Otherwise it is called **model-dependent**.

## 2 · Influence-matched controls

**Influence of an ensemble.** The summed |rate change| of all non-targeted active units during the pulse, at 16 SD, averaged over the two tasks.

**Screening.** Influence is measured on separate screening trials: 100 per task, seed base 206000, never used for testing.

**Candidates.** Per network, setting and preference, 100 ensembles each of:
- random choice units of that preference;
- TD units of that preference (10 from the 15 most TD-like).

These are drawn with a different seed from the test ensembles.

**Matching.**
- For each TI ensemble (10 draws × 2 preferences per network and setting), take the unused candidate whose influence is closest to the TI ensemble's.
- Accept it only if it is within ±10 % of the TI ensemble's influence.
- TI ensembles without an acceptable match stay unmatched and are reported, never padded.
- New kinds: `matched-random-R/L` and `matched-TD-R/L`; each takes the draw number of the TI ensemble it matches.

**Test.** The matched ensembles go through the same test as everything else (400 test trials per task, 4 and 16 SD). Their influence on the test trials is reported to confirm the match.

**Added contrasts.** Same form as the pre-stated ones, with the matched control replacing the random ensemble:
- (TI-same − TD-same | TI stimulation) − (TI-same − TD-same | matched control);
- TI-same | TI stimulation − TI-same | matched control.

These are computed per network, over the TI draws that found a match.

**Reading.**
- If TI-specific recruitment survives against matched-random controls, it is not explained by how hard the ensemble pushes the network.
- If it disappears, the ensemble's influence explains it (H4 / Bounds & Adesnik).
