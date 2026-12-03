# Addendum 1 to HYPOTHESES_recruitment_2026-10-29.md (same day, before the pilot run)

**What happened.** A smoke test (1 draw, 40 trials, TI-R and random-R only, 16 SD) showed that the pre-stated response measure fails at ceiling. At ceiling, many T-maze units vary very little from trial to trial, so the within-condition SD of their rate is tiny and the z-response blows up: group means of 2.5 to 900 z.

**Disclosure.** Those smoke-test numbers were seen, and they also showed broad suppression of about −0.1 z in every responder group at ~71 %. No full-pilot result had been computed.

**Changes, fixed before the pilot run.**

1. **Primary response measure: the raw rate change** (`d_during`, `d_after`; rate units, mean over the 400 twin-trial pairs).
   - Twin trials share stimulus and noise, so this is an exact causal difference and needs no noise normalisation.
   - All units share one nonlinearity, so rate units are comparable across units.
2. **Secondary measure: the z-response with a floor.** The SD is floored at the 25th percentile of the within-condition SDs of active units in the same network, setting and task.
3. **Responders analysed:** active units only (mean rate > 1e-4 during the window on unstimulated trials).
4. **Group summaries:** each network's mean over the units of a group, then mean ± s.e.m. over networks, as before.

Everything else in the design, hypotheses and analyses is unchanged.
