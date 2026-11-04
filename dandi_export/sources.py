"""Where every input for one session lives, and small readers for them.

All paths follow the lab layout on the 'Akhil Data' drive:
    RawData/<mouse>/<date>/TSeries-*/TSeries-*.xml     Bruker metadata (frame times, optics)
    ProcessedData/<mouse>/<date>/suite2p/plane0/       suite2p ROIs, F, Fneu
    ProcessedData/<mouse>/<date>/spikes/processed_activity_py.pkl
                                                       our dF/F, OASIS deconv and celi (suite2p ROI index of each
                                                       cell); present in every session (Fall_*.mat only in a few)
    ProcessedData/<mouse>/<date>/imaging_data.pkl      per-trial alignment (frame indices + VR variables per frame)
    ProcessedData/<mouse>/<date>/task_df_pruned.csv    the paper's trial table
"""
import os
import sys
import glob
import pickle

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from config.session_registry import PPC_AVC  # the 39 paper sessions

DRIVE = '/Volumes/Akhil Data/Akhil'
RAW = os.path.join(DRIVE, 'RawData')
PROCESSED = os.path.join(DRIVE, 'ProcessedData')
DANDI_DIR = os.path.join(DRIVE, 'DANDI')


def paper_sessions():
    """(mouse, date) for the 39 paper sessions, registry order."""
    return [(m, d) for m, dates in PPC_AVC.items() for d in dates]


def session_paths(mouse, date):
    p = os.path.join(PROCESSED, mouse, date)
    s2p = os.path.join(p, 'suite2p', 'plane0')
    return dict(
        raw=os.path.join(RAW, mouse, date),
        processed=p,
        suite2p=s2p,
        F=os.path.join(s2p, 'F.npy'),
        Fneu=os.path.join(s2p, 'Fneu.npy'),
        iscell=os.path.join(s2p, 'iscell.npy'),
        stat=os.path.join(s2p, 'stat.npy'),
        ops=os.path.join(s2p, 'ops.npy'),
        activity=os.path.join(p, 'spikes', 'processed_activity_py.pkl'),
        imaging_pkl=os.path.join(p, 'imaging_data.pkl'),
        task_df=os.path.join(p, 'task_df_pruned.csv'),
        win_dff=os.path.join(p, 'neural_activity_windows_dff.npz'),
        win_deconv=os.path.join(p, 'neural_activity_windows_deconv.npz'),
        win_movement=os.path.join(p, 'movement_windows.npz'),
    )


def tseries_xmls(mouse, date):
    """Bruker XML per acquisition, in acquisition order (folder suffix -000, -001, ...)."""
    return sorted(glob.glob(os.path.join(RAW, mouse, date, 'TSeries-*', 'TSeries-*.xml')))


def read_activity(path):
    """dict dff, deconv (cells, frames) float64 and celi (suite2p ROI index per cell)."""
    with open(path, 'rb') as f:
        d = pickle.load(f)
    return dict(dff=d['dff'], deconv=d['deconv'], celi=np.asarray(d['celi']).astype(int))


def npy_header_shape(f):
    """Shape from an open .npy stream without reading the data."""
    version = np.lib.format.read_magic(f)
    read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
    return read(f)[0]


def npy_shape(path):
    with open(path, 'rb') as f:
        return npy_header_shape(f)
