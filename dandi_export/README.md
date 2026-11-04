# DANDI export of the 39 paper mouse sessions

Converts every session in `config/session_registry.PPC_AVC` to one NWB file and checks that the
paper's arrays can be rebuilt from it. No raw movies; per-session GLM fits go to Zenodo separately.

Environment: `conda activate dandi` (pynwb, neuroconv, nwbinspector, dandi). Output goes to
`/Volumes/Akhil Data/Akhil/DANDI/`.

| file | what it does |
|---|---|
| `inventory.py` | read-only check of all 39 sessions: inputs present, frame / cell / trial counts agree → `DANDI/inventory.csv` |
| `convert_session.py MOUSE DATE` | writes `DANDI/sub-MOUSE/sub-MOUSE_ses-YYYYMMDD_behavior+ophys.nwb` |
| `convert_all.py [--workers 3] [--only-failed]` | all 39 sessions: convert + round trip + nwbinspector → `DANDI/conversion_log.csv`, `DANDI/logs/` (~40 min) |
| `paper_windows.py` | rebuilds the paper trial table, trial windows and `normalized_activity` from an NWB file (ships with the data) |
| `roundtrip_check.py MOUSE DATE` | compares the rebuilt arrays with the stored ProcessedData files |
| `lab_metadata.yaml`, `subjects.csv` | metadata; `TODO` marks values still needed |
| `bruker.py`, `sources.py` | Bruker XML reader (frame times, optics) and input paths |

## What is in each NWB file

- **ophys**: all suite2p ROIs (pixel masks, `iscell`, `paper_neuron_index`), raw F and neuropil,
  our dF/F and OASIS deconvolution for the cells in paper order, mean images.
- **behavior**: ViRMEn position, velocity, view angle, ITI and reward flags per imaging frame.
- **trials**: every imaged trial with event times, frame indices and `included_in_paper`.
- **epochs**: context blocks (congruent / visual / audio).

## Timing

One clock per session, t = 0 at the first imaging frame. Frame times come from the Bruker XML
(`<Sequence time>` + per-frame `relativeTime`), so the ~10–17 s gaps between acquisitions are kept.
The real frame period is ~0.0662 s (15.1 Hz); suite2p's `fs = 15` and the XML's configured
`framePeriod` (0.0650 s) are both nominal. TSeries folder names carry a stale template date.

## Sources

dF/F, deconvolution and the cell list (`celi`, suite2p ROI index per cell) come from
`spikes/processed_activity_py.pkl` (present in all 39 sessions; `Fall_*.mat` only in a few).
On IS-2-1L 2025-03-20 and 2025-11-20 suite2p segmented several same-day folders together; the
paper used only the first, which is the first N frames of F / Fneu (checked by correlation with
dF/F), so only those frames are written.

## How the paper windows were cut (`Neural Data Alignment/post_processing.ipynb`)

Frames from the trial start: baseline 0–15, stimulus 15–60 (fixed, not cue-aligned), choice = 45
frames before ITI start, ITI = last 74 frames without the final one; edge padding; deconvolved
values < 0.05 set to 0. Trial gates: 100 ≤ frames ≤ 500 for the trial list (`prev_choice` is taken
over it), then 120 < frames < 500 and ≥ 50 ITI frames for the paper table.
