"""Data values for the comparison figures, read from the notebooks' own pipeline on 2026-10-07 (not from the slides).

Source: analysis/xor_removal/results/sessions.csv (the XOR-removal engine: cd_decode within / across = pipe_within /
pipe_across, the balanced four-condition decoder acc_xor / acc_task / acc_choice; full group, all trials, session means;
removal = class removal minus the same number of random units, session means) and the label tables of
~/scratch/reuse_separation/labels/{mouse,fef}_interleaved_s0.parquet (snCCGP histograms, both halves pooled).
Mouse PPC: 37 sessions (removal), 7 mice. Macaque FEF: 21 sessions, 2 monkeys.
"""
import numpy as np

DATA = {
    'mouse_like': dict(
        label='mouse PPC', n_sessions=37,
        within=0.922, across=0.873, xor=0.636, task=0.828, choice=0.918,
        removal={'-TI': dict(across=-0.096, within=-0.058, xor=+0.002, task=+0.011),
                 '-TD': dict(across=+0.024, within=+0.016, xor=-0.013, task=-0.015)},
        three_point=dict(TI=0.908, random=0.808, TD=0.548),           # across-task accuracy of size-matched subsets (Fig. 4)
        snccgp=dict(n=16374, mean=0.573, median=0.570, frac_below_05=0.279, frac_below_045=0.147, q25=0.489, q75=0.645,
                    hist=[6, 43, 156, 683, 1511, 2176, 2511, 2852, 2522, 1645, 1113, 624, 285, 168, 70, 9]),
        snccgp_gated=dict(n=10418, mean=0.610, median=0.619, frac_below_05=0.182, frac_below_045=0.131, q25=0.547, q75=0.687,
                          hist=[6, 41, 132, 477, 705, 539, 760, 1722, 2174, 1600, 1106, 624, 285, 168, 70, 9]),
    ),
    'monkey_like': dict(
        label='macaque FEF', n_sessions=21,
        within=0.878, across=0.647, xor=0.767, task=0.955, choice=0.812,
        removal={'-TI': dict(across=-0.204, within=-0.034, xor=+0.006, task=+0.001),
                 '-TD': dict(across=+0.113, within=-0.012, xor=-0.043, task=+0.005)},
        three_point=dict(TI=0.778, random=0.580, TD=0.321),
        snccgp=dict(n=2246, mean=0.519, median=0.514, frac_below_05=0.428, frac_below_045=0.205, q25=0.462, q75=0.574,
                    hist=[12, 21, 55, 119, 253, 501, 534, 354, 180, 118, 61, 26, 10, 1, 0, 0]),
        snccgp_gated=dict(n=1281, mean=0.533, median=0.560, frac_below_05=0.376, frac_below_045=0.322, q25=0.431, q75=0.618,
                          hist=[12, 21, 55, 119, 204, 70, 93, 310, 180, 118, 61, 26, 10, 1, 0, 0]),
    ),
}
HIST_EDGES = np.arange(0.1, 1.0001, 0.05)      # histogram bins; the data arrays above start at 0.2 (two empty bins are prepended by the figure code)
