"""Phase 1 setup: build a compact per-session cache of epoch-averaged population activity.

One pass over the raw dF/F windows (~10 min). Everything downstream reads this.

Raw 179-frame window layout (15.6 Hz):
    baseline  0:15    stimulus 15:60    choice 60:105    iti 105:179
Epochs cached:
    stim    raw[15:60]   — cue onset -> +2.9 s   (native stimulus window)
    choice  raw[60:105]  — choice window, ends at ITI start
    fig3f   raw[0:60] + raw[75:120] — the exact window Figure_3 cell 35 decodes on
             (epochs [(0,60),(75,105),(105,150)] then frame_range (0,105))
"""
import os, sys, pickle, time
import numpy as np, pandas as pd

REPO = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'analysis/notebooks'))
sys.path.insert(0, os.path.join(REPO, 'analysis/reports/phase0_geometry'))
from data_loading import DataLoader
from phase0_cicd import PPC_AVC_39, load_sessions, build_neuron_df

OUT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(OUT, 'epoch_cache.pkl')

EPOCH_SLICES = {
    'stim':   [slice(15, 60)],
    'choice': [slice(60, 105)],
    'fig3f':  [slice(0, 60), slice(75, 120)],
}


def main():
    print('Loading GLM_uni neuron labels...')
    df = build_neuron_df(load_sessions(PPC_AVC_39, 'GLM_uni_results', 'GLM_uni'))
    df['sid'] = df['mouse_ID'] + '/' + df['date']

    dl = DataLoader()
    cache, mismatches = {}, []
    t_start = time.time()

    for mouse, dates in PPC_AVC_39.items():
        for date in dates:
            sid = f'{mouse}/{date}'
            t0 = time.time()
            task_df = dl.load_behavioral_data(mouse, date)
            dff = dl.load_data_dff_only(mouse, date).astype(np.float32)
            na = dl.normalize_activity_previous_trial(dff)     # (trials, 179, neurons)
            del dff

            n_tr, n_fr, n_neu = na.shape
            g = df[df['sid'] == sid]
            if len(g) != n_neu:
                mismatches.append((sid, n_neu, len(g)))
                print(f'  {sid}: NEURON COUNT MISMATCH npz={n_neu} glm={len(g)} — SKIPPED')
                continue
            if len(task_df) != n_tr:
                mismatches.append((sid, f'trials {n_tr}', f'task_df {len(task_df)}'))
                print(f'  {sid}: TRIAL COUNT MISMATCH — SKIPPED')
                continue

            ep = {}
            for name, slices in EPOCH_SLICES.items():
                ep[name] = np.concatenate([na[:, s, :] for s in slices], axis=1
                                          ).mean(axis=1).astype(np.float32)  # (trials, neurons)
            del na

            # ── trial table ────────────────────────────────────────────────
            t = task_df.copy()
            t['trial_row'] = np.arange(n_tr)
            valid = (t['context'].isin([1, 2]) & t['choice'].isin([0, 1])
                     & t['outcome'].isin([0, 1]) & t['prev_choice'].isin([0, 1]))
            t = t[valid].copy()
            t['ch'] = np.where(t['choice'] == 1, 1, -1)
            t['oc'] = np.where(t['outcome'] == 1, 1, -1)
            t['stim'] = t['ch'] * t['oc']          # verified purity 1.0 vs Visual/Audio_Stim
            t['pc'] = np.where(t['prev_choice'] == 1, 1, -1)

            cache[sid] = {
                'epochs': {k: v[t['trial_row'].to_numpy()] for k, v in ep.items()},
                'trials': t[['trial_row', 'context', 'ch', 'oc', 'stim', 'pc']].reset_index(drop=True),
                'neurons': g[['neuron_idx', 'test_frac_dev', 'frac_dev_visual', 'frac_dev_audio',
                              'vis_aud_ci', 'is_responsive', 'neuron_class']].reset_index(drop=True),
            }
            print(f'  {sid}: {len(t):4d} trials x {n_neu:5d} neurons  ({time.time()-t0:.1f}s)')

    print(f'\nBuilt cache for {len(cache)}/39 sessions in {(time.time()-t_start)/60:.1f} min')
    if mismatches:
        print('MISMATCHES:', mismatches)
    with open(CACHE, 'wb') as f:
        pickle.dump(cache, f, protocol=4)
    print(f'wrote {CACHE} ({os.path.getsize(CACHE)/1e6:.0f} MB)')


if __name__ == '__main__':
    main()
