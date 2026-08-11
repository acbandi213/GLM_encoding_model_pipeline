# Data layout

Root: `/Volumes/Akhil Data/Akhil/FEF_Data/data` — **26 sessions, 87 GB**, all
`*_g0-044e61186379fd29.mat` (MATLAB v7.3 = HDF5, MCOS-encoded tables).

| monkey | prefix | n | sessions |
|---|---|---|---|
| S ("scrappy") | `kendra_scrappy_` | **16** | 0136a 0137a 0138a **0139a** 0140a 0141a **0142a** 0143a 0144a **0145a** 0146a 0147a 0149a **0158a** **0159a** 0160a |
| Y | `Ya_` | **10** | 250429_s385 250430_s386 250506_s390 250514_s394 250515_s395 250520_s397 250522_s399 250609_s405 250619_s412 250721_s422 |

**Bold = never analyzed.** v1 covered 11 Monkey S sessions (0136a 0137a 0138a
0140a 0141a 0143a 0144a 0146a 0147a 0149a 0160a). Fifteen sessions are new,
including all of Monkey Y.

For reference, the Noneman manuscript reports 47 recording sessions total
(31 S / 16 Y; by hemisphere, left/right FEF = 15/16 for S and 11/5 for Y) across
4 recording chambers in the 2 monkeys. This directory is a subset.

---

## Schema

```
S
├── sess_name                      'EXPERIMENTER_SUBJECT_NUMBER'
├── metadata{monkey, probe_label[2], probe_depth_mm[2], probe_type,
│            probe_config, probe_gridHole, experimenter}
├── protocol{preprocessing, sorting, postprocessing, quality_metrics, ...}
│        ← pipeline SETTINGS only. No per-unit QC values are stored.
├── sorting{spike_times, spike_clusters, spike_positions, amplitudes,
│           templates, similar_templates, channel_positions, channel_map, ...}
└── <block>  for block in {mdir1, purs1, rfmp1}   (+ mdir2/purs2 in 0146a, 0147a)
     ├── tbl            per-trial table (MCOS-encoded; read by matio.py)
     ├── dat            the same trials pre-table (raw trialcodes, text, params)
     ├── params         block-level task parameters (the xml settings)
     ├── hdr            recording header (Fs 30 kHz, timeOrigin, nSamples)
     ├── spike_times, eye_times, eyedata, trial_events
```

Verified structurally on `Ya_250429_s385`: `mdir1`, `purs1`, `rfmp1` present,
same three-block layout as Monkey S; single blocks (no repeats).

## `tbl` columns

`data_format_notes.txt` is **incomplete** — it lists 13 of 44 saccade columns and
14 of 41 pursuit columns, and documents a `jump = 0` level that does not exist.
Use `../../VARIABLES.md` (built by reading the files) as the authority.

**Shared:** `trialName`, `xmlName`, `angle` (8 levels), `result`, `eyePos`,
`eyeVel`, `eyeAcc`, `pupil`, `diode`, `eyedata`, `saccades`, `fixDuration`,
`imec_sec`, `time_sec`, `spiketimes_1`, `spiketimes_2` (cell arrays, n_units x 1).

**Saccade only:** `distance` (10/20 deg), `delay` (5 levels 500-900 ms),
`targetOnsetDelay` (3 levels), `TARG_ON`, `TARG_OFF`, `FIX_ON`, `FIX_OFF`,
`FIXATE`, `saccadeOnset`, `saccadeOffset`, `saccadeLatency`, `ACQUIRE_TARG`,
`saccadeOffset_dRho/dTheta/dist`, `REWARD`, `CORRECT`, error-event columns.

**Pursuit only:** `speed` (10/20 deg/s), `jump` (**-1 / +1 only, ~50/50**),
`PURSUIT_TARG_ON`, `PURSUIT_TARG_OFF`, `TARG3_ON`, `TARG3_OFF`, `pursuitOnset`,
`pursuitLatency`.

All times in ms from `START_TRIAL`. `result` is the label **string**
(`'CORRECT'`), not the numeric code.

## Known non-universal columns

`IGNORED` appears in `mdir1` in only 1 of 9 single-block Monkey S sessions;
`STIM8_ON` is missing from `purs1` in 0143a, 0149a, 0160a. Neither is used — but
**any new predictor must be checked for universality across all 26 sessions**,
now including Monkey Y, which has never been checked at all.

## Practical notes

- Files are 1.7-5.6 GB each; they cannot be copied off the server. Fit in place.
- Per-unit quality metrics are **not in the files** (`protocol.quality_metrics`
  holds only the metric settings). The Noneman pipeline applied five criteria
  (firing rate >= 0.1 Hz, `amplitude_cutoff` <= 0.1, `isi_violations_ratio` <=
  0.10, `nn_hit_rate` >= 0.2, `l_ratio` <= 5) rejecting 67% of Kilosort4
  clusters (35190 -> 11411). **Ask the authors for the per-unit metric table** —
  v1 identified the absence of unit QC as the top fixable cause of the low-rate
  units that generated the coupling artifact.
- Probe labels give hemisphere. **Fit and report hemispheres separately** — they
  do differ — but note that v1's two statements of *which way* they differ
  contradict each other (`01_TASKS_AND_VARIABLES.md` §5). Re-derive it.
