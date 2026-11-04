"""Convert one paper session to NWB.

    python convert_session.py IS-2-1L 2025-03-10 [--out DIR]

Writes <out>/sub-<mouse>/sub-<mouse>_ses-<YYYYMMDD>_behavior+ophys.nwb (default out = the DANDI
folder on the data drive). Contents, all on one clock (s from the first imaging frame):

  ophys    PlaneSegmentation   every suite2p ROI (pixel masks), iscell flag + probability, and
                               paper_neuron_index = column of the neuron in the paper's arrays (-1 = not a cell)
           Fluorescence        raw F and neuropil Fneu, all ROIs (suite2p)
           DfOverF             our dF/F, cells only, paper order
           Deconvolved         our OASIS deconvolution, cells only, NOT thresholded
           SegmentationImages  suite2p mean and enhanced-mean images
  behavior ViRMEn position, velocity, view angle, in-ITI and reward flags per imaging frame
           (NaN outside imaged trials)
  trials   every imaged trial, with event times, frame indices and an included_in_paper flag
  epochs   context blocks

The paper's trial windows and normalisation are rebuilt from this file by paper_windows.py.
"""
import argparse
import datetime as dt
import os
import pickle
import uuid
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml
from hdmf.backends.hdf5.h5_utils import H5DataIO
from pynwb import NWBHDF5IO, NWBFile, TimeSeries
from pynwb.base import Images
from pynwb.behavior import BehavioralTimeSeries, CompassDirection, Position, SpatialSeries
from pynwb.file import Subject
from pynwb.image import GrayscaleImage
from pynwb.ophys import DfOverF, Fluorescence, ImageSegmentation, OpticalChannel, RoiResponseSeries

import bruker
import sources

HERE = os.path.dirname(os.path.abspath(__file__))
CONTEXT_NAMES = {0: 'congruent', 1: 'visual', 2: 'audio'}
VR_CHANNELS = ['y_position', 'x_position', 'y_velocity', 'x_velocity', 'view_angle', 'in_ITI', 'is_reward']


def compressed(data, chunk_rows=2000, chunk_cols=64):
    chunks = (min(chunk_rows, data.shape[0]),) + ((min(chunk_cols, data.shape[1]),) if data.ndim == 2 else ())
    return H5DataIO(data=data, compression='gzip', compression_opts=4, chunks=chunks)


def first_frame(mask):
    w = np.flatnonzero(mask)
    return int(w[0]) if len(w) else -1


def load_inputs(mouse, date):
    p = sources.session_paths(mouse, date)
    ft = bruker.session_frame_times(sources.tseries_xmls(mouse, date))
    with open(p['imaging_pkl'], 'rb') as f:
        imaging = pickle.load(f)
    act = sources.read_activity(p['activity'])
    return dict(
        paths=p, frames=ft,
        F=np.load(p['F']), Fneu=np.load(p['Fneu']), iscell=np.load(p['iscell']),
        stat=np.load(p['stat'], allow_pickle=True), ops=np.load(p['ops'], allow_pickle=True).item(),
        dff=act['dff'], deconv=act['deconv'], celi=act['celi'],
        imaging=imaging, task_df=pd.read_csv(p['task_df']),
    )


def imaged_trials(imaging, task_df, n_frames):
    """One row per imaged ViRMEn trial (the trial has a dF/F slice), plus per-frame VR arrays."""
    in_paper = set(task_df['Trial'].astype(int))
    vr = {k: np.full(n_frames, np.nan) for k in VR_CHANNELS}
    rows = []
    keys = sorted((int(k.split('_')[1]) for k in imaging if k.startswith('trial_')
                   and isinstance(imaging[k].get('dff'), np.ndarray)))
    for k in keys:
        t = imaging[f'trial_{k}']
        rf = np.asarray(t['relative_frames']).astype(int)
        start, stop = rf[0], rf[-1]                      # the trial's dF/F slice is frames [start, stop)
        n = stop - start
        assert t['dff'].shape[1] == n
        mv = {c: np.asarray(t['movement_in_imaging_time'][c], dtype=float).ravel() for c in VR_CHANNELS}
        for c in VR_CHANNELS:
            assert len(mv[c]) == n
            vr[c][start:stop] = mv[c]
        info = t['virmen_trial_info']
        rows.append(dict(
            vr_trial=k, start_frame=start, stop_frame=stop,
            condition=int(info['condition']), left_turn=int(info['left_turn']), correct=int(info['correct']),
            cue_entry_frame=first_frame(mv['y_position'] > 50),   # 'sound onset' in the analysis code
            iti_start_frame=first_frame(mv['in_ITI'] > 0),
            reward_frame=first_frame(mv['is_reward'] > 0),
            included_in_paper=k in in_paper,
        ))
    return pd.DataFrame(rows), vr


def build_nwb(mouse, date, inp, meta, subj):
    ft = inp['frames']
    ts = ft['times']
    tz = ZoneInfo(meta['timezone'])
    start = ft['start'].replace(tzinfo=tz)
    session_date = dt.date.fromisoformat(date)
    imaging_params = bruker.imaging_parameters(ft['state'], ts)
    trials, vr = imaged_trials(inp['imaging'], inp['task_df'], len(ts))

    nwb = NWBFile(
        session_description=(f"Two-photon imaging of PPC during the ViRMEn task '{meta['virmen_maze']}' "
                             f"(visual, auditory and congruent cue contexts). {len(trials)} imaged trials, "
                             f"{int(trials.included_in_paper.sum())} used in the paper."),
        identifier=str(uuid.uuid5(uuid.NAMESPACE_URL, f'ppc-avc/{mouse}/{date}')),
        session_start_time=start,
        session_id=f'{mouse}_{date}',
        experimenter=meta['experimenter'],
        lab=meta['lab'], institution=meta['institution'],
        experiment_description=meta['experiment_description'],
        keywords=meta['keywords'],
        related_publications=meta['related_publications'] or None,
        protocol=meta['protocol'],
    )

    # subject age: from the date of birth when the lab sheet has it, else 8 weeks at the first training
    # day + days since, else an open-ended lower bound
    s = meta['subject']
    given = lambda k: subj.get(k) if isinstance(subj.get(k), str) and subj[k] else None
    dob = None
    if given('date_of_birth'):
        dob = dt.datetime.fromisoformat(given('date_of_birth')).replace(tzinfo=tz)
        age = f'P{(session_date - dob.date()).days}D'
    elif given('training_start_date'):
        days = s['age_at_training_start_days'] + (session_date - dt.date.fromisoformat(given('training_start_date'))).days
        age = f'P{days}D'
    else:
        age = f"P{s['age_at_training_start_days']}D/"
    nwb.subject = Subject(subject_id=mouse, species=s['species'], genotype=s['genotype'],
                          sex=given('sex') or 'U', age=age, age__reference='birth', date_of_birth=dob,
                          strain=given('strain'), description=s['description'])

    # imaging plane
    im = meta['imaging']
    device = nwb.create_device(name='Microscope', description=im['device_description'],
                               manufacturer=im['device_manufacturer'])
    channel = OpticalChannel(name='Green', description='GCaMP6s channel (Bruker channel 2)',
                             emission_lambda=im['emission_lambda'])
    lo, hi = im['depth_um']
    plane = nwb.create_imaging_plane(
        name='ImagingPlane', optical_channel=channel, device=device,
        description=(f"Single plane, {lo}-{hi} um below the brain surface (exact depth per session not recorded). "
                     f"Objective {imaging_params['objective']}, optical zoom {imaging_params['optical_zoom']}, "
                     f"{imaging_params['pixels'][0]}x{imaging_params['pixels'][1]} pixels."),
        excitation_lambda=imaging_params['excitation_lambda'], imaging_rate=imaging_params['imaging_rate'],
        indicator=im['indicator'], location=im['location'],
        grid_spacing=list(imaging_params['microns_per_pixel']), grid_spacing_unit='micrometers',
    )

    ophys = nwb.create_processing_module('ophys', 'suite2p segmentation, fluorescence, dF/F and deconvolution')
    seg = ImageSegmentation()
    ophys.add(seg)
    ps = seg.create_plane_segmentation(
        name='PlaneSegmentation', imaging_plane=plane,
        description='All suite2p ROIs. Only ROIs with iscell = True were analysed in the paper.')
    # the cells are the ROIs our dF/F was computed for (celi); iscell.npy is kept as suite2p left it
    celi = inp['celi']
    n_rois = len(inp['stat'])
    for st in inp['stat']:
        ps.add_roi(pixel_mask=list(zip(st['xpix'].astype(int), st['ypix'].astype(int), st['lam'].astype(float))))
    paper_index = np.full(n_rois, -1)
    paper_index[celi] = np.arange(len(celi))
    ps.add_column('iscell', 'suite2p classifier decision (curated), as saved in iscell.npy',
                  data=inp['iscell'][:, 0].astype(bool).tolist())
    ps.add_column('iscell_probability', 'suite2p classifier probability', data=inp['iscell'][:, 1].tolist())
    ps.add_column('paper_neuron_index', 'column of this neuron in the paper arrays and in DfOverF / Deconvolved; '
                  '-1 = not analysed', data=paper_index.tolist())
    all_rois = ps.create_roi_table_region('all suite2p ROIs', region=list(range(n_rois)))
    cells = ps.create_roi_table_region('analysed cells, paper order', region=celi.tolist())

    ops = inp['ops']
    ophys.add(Images(name='SegmentationImages', description='suite2p summary images of the imaging plane', images=[
        GrayscaleImage(name='mean', data=ops['meanImg'], description='suite2p mean image'),
        GrayscaleImage(name='mean_enhanced', data=ops['meanImgE'], description='suite2p enhanced mean image'),
    ]))

    n_frames = len(ts)
    assert inp['dff'].shape[1] == n_frames, 'frame count mismatch between XML and dF/F'
    assert inp['dff'].shape[0] == len(celi)
    # on two days suite2p segmented several same-day folders together (date, date_1, ...); the paper used only
    # the first folder, which is the first n_frames of F (checked by correlation with dF/F)
    s2p_note = ''
    if inp['F'].shape[1] > n_frames:
        s2p_note = (f" suite2p was run on {len(ops['data_path'])} same-day recordings together; only the first "
                    f"({n_frames} of {inp['F'].shape[1]} frames, the recording analysed in the paper) is included.")
    assert inp['F'].shape[1] >= n_frames
    f_series = RoiResponseSeries(name='RoiResponseSeries', data=compressed(inp['F'][:, :n_frames].T), rois=all_rois,
                                 unit='a.u.', timestamps=compressed(ts),
                                 description='suite2p raw fluorescence F.' + s2p_note)
    neu_series = RoiResponseSeries(name='Neuropil', data=compressed(inp['Fneu'][:, :n_frames].T), rois=all_rois,
                                   unit='a.u.', timestamps=f_series,
                                   description='suite2p neuropil fluorescence Fneu.' + s2p_note)
    ophys.add(Fluorescence(name='Fluorescence', roi_response_series=[f_series, neu_series]))
    ophys.add(DfOverF(name='DfOverF', roi_response_series=[RoiResponseSeries(
        name='DfOverF', data=compressed(inp['dff'].T), rois=cells, unit='n.a.', timestamps=f_series,
        description=('dF/F of F - 0.7 Fneu against a running-percentile baseline (our pipeline, spikes/processed_activity_py.pkl). '
                     'Cells only, in paper order.'))]))
    ophys.add(Fluorescence(name='Deconvolved', roi_response_series=[RoiResponseSeries(
        name='Deconvolved', data=compressed(inp['deconv'].T), rois=cells, unit='n.a.', timestamps=f_series,
        description=('OASIS AR(1) deconvolution of DfOverF (penalty 1). Not thresholded: the paper set '
                     'values < 0.05 to 0 before cutting trial windows.'))]))

    # behaviour per imaging frame
    behavior = nwb.create_processing_module('behavior', f"ViRMEn variables resampled to imaging frames; NaN outside "
                                                        f"imaged trials. Maze '{meta['virmen_maze']}'.")
    pos = np.column_stack([vr['x_position'], vr['y_position']])
    behavior.add(Position(name='Position', spatial_series=SpatialSeries(
        name='position', data=compressed(pos), timestamps=f_series, unit='n.a.',
        description='ViRMEn position in ViRMEn maze units, per imaging frame',
        reference_frame=('ViRMEn maze coordinates: column 0 = x (lateral), column 1 = y (along the stem; '
                         'the cue zone starts at y = 50, the T junction is near y = 500).'))))
    behavior.add(CompassDirection(name='CompassDirection', spatial_series=SpatialSeries(
        name='view_angle', data=compressed(vr['view_angle']), timestamps=f_series, unit='radians',
        description='ViRMEn view angle per imaging frame',
        reference_frame='ViRMEn view angle, 0 = facing down the stem.')))
    behavior.add(BehavioralTimeSeries(name='BehavioralTimeSeries', time_series=[
        TimeSeries(name='velocity', data=compressed(np.column_stack([vr['x_velocity'], vr['y_velocity']])),
                   timestamps=f_series, unit='ViRMEn units / s',
                   description='ViRMEn velocity; column 0 = x, column 1 = y'),
        TimeSeries(name='in_iti', data=compressed(vr['in_ITI']), timestamps=f_series, unit='n.a.',
                   description='1 while in the inter-trial interval (after the end of the maze arm), 0 in the maze'),
        TimeSeries(name='is_reward', data=compressed(vr['is_reward']), timestamps=f_series, unit='n.a.',
                   description='ViRMEn reward flag'),
    ]))

    # trials
    def t_at(frame_col):
        f = trials[frame_col].to_numpy()
        return np.where(f >= 0, ts[np.clip(trials.start_frame + f, 0, n_frames - 1)], np.nan)
    cols = {
        'vr_trial': 'ViRMEn trial number (the Trial column of the paper trial table)',
        'condition': ('ViRMEn condition 1-6: 1 = Gabor 0 deg + left speaker, 2 = Gabor 90 deg + right speaker '
                      '(congruent); 3 = Gabor 0 deg, 4 = Gabor 90 deg (visual only); 5 = left speaker, '
                      '6 = right speaker (audio only)'),
        'context': 'congruent, visual or audio',
        'context_code': 'paper coding: 0 congruent, 1 visual, 2 audio',
        'visual_stim': 'Gabor orientation in degrees, 0 or 90 (NaN = no visual cue)',
        'audio_stim': 'sound source: 0 = left speaker, 1 = right speaker (NaN = no auditory cue)',
        'left_turn': 'ViRMEn leftTurn flag (1 = left turn)',
        'choice': 'paper coding: 1 - left_turn',
        'correct': '1 = rewarded choice',
        'start_frame': 'first imaging frame of the trial (index into the ophys series)',
        'stop_frame': 'one past the last imaging frame of the trial (= ITI end)',
        'cue_entry_time': "first frame with y_position > 50 (called 'sound onset' in the analysis code)",
        'iti_start_time': ("first frame of the inter-trial interval: the end of the maze arm. The paper's choice "
                           "window is the 45 frames before this ('turn onset' in the paper code)"),
        'reward_time': 'first frame with the ViRMEn reward flag (NaN = none)',
        'included_in_paper': 'trial passed the paper length gates (120 < frames < 500, >= 50 ITI frames)',
    }
    for name, desc in cols.items():
        nwb.add_trial_column(name=name, description=desc)
    vis_map = {1: 0., 2: 90., 3: 0., 4: 90., 5: np.nan, 6: np.nan}
    aud_map = {1: 0., 2: 1., 3: np.nan, 4: np.nan, 5: 0., 6: 1.}
    ctx_map = {1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 2}
    cue_t, iti_t, rew_t = t_at('cue_entry_frame'), t_at('iti_start_frame'), t_at('reward_frame')
    for i, r in trials.iterrows():
        stop_t = ts[r.stop_frame] if r.stop_frame < n_frames else ts[-1] + imaging_params['frame_period']
        nwb.add_trial(
            start_time=ts[r.start_frame], stop_time=stop_t, vr_trial=int(r.vr_trial), condition=int(r.condition),
            context=CONTEXT_NAMES[ctx_map[r.condition]], context_code=ctx_map[r.condition],
            visual_stim=vis_map[r.condition], audio_stim=aud_map[r.condition],
            left_turn=int(r.left_turn), choice=1 - int(r.left_turn), correct=int(r.correct),
            start_frame=int(r.start_frame), stop_frame=int(r.stop_frame),
            cue_entry_time=cue_t[i], iti_start_time=iti_t[i], reward_time=rew_t[i],
            included_in_paper=bool(r.included_in_paper),
        )

    # context blocks as epochs
    ctx = trials.condition.map(ctx_map).to_numpy()
    edges = np.flatnonzero(np.diff(ctx)) + 1
    for a, b in zip(np.r_[0, edges], np.r_[edges, len(ctx)]):
        stop_frame = trials.stop_frame.iloc[b - 1]
        nwb.add_epoch(start_time=ts[trials.start_frame.iloc[a]],
                      stop_time=ts[min(stop_frame, n_frames - 1)], tags=[CONTEXT_NAMES[ctx[a]]])
    return nwb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mouse')
    ap.add_argument('date')
    ap.add_argument('--out', default=sources.DANDI_DIR)
    a = ap.parse_args()

    with open(os.path.join(HERE, 'lab_metadata.yaml')) as f:
        meta = yaml.safe_load(f)
    subjects = pd.read_csv(os.path.join(HERE, 'subjects.csv')).set_index('subject_id')
    subj = subjects.loc[a.mouse].to_dict()

    inp = load_inputs(a.mouse, a.date)
    nwb = build_nwb(a.mouse, a.date, inp, meta, subj)
    out_dir = os.path.join(a.out, f'sub-{a.mouse}')
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"sub-{a.mouse}_ses-{a.date.replace('-', '')}_behavior+ophys.nwb")
    with NWBHDF5IO(path, 'w') as io:
        io.write(nwb)
    print(f'wrote {path} ({os.path.getsize(path) / 1e9:.2f} GB)')


if __name__ == '__main__':
    main()
