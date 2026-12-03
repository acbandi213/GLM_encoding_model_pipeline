"""Source acquisition, integrity checks and MATLAB adapters for the Minxha (2020) OSF release.

Hashes are the ones recorded in the analysis plan §2.3 and re-verified on download (2026-09-17).
`ha.mat` was not hashed in the plan; its hash is recorded here from first download.

Nothing in this module executes the repository's MATLAB scripts. They are downloaded as
documentation only.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request

import pandas as pd
from scipy.io import loadmat

OSF_NODE = 'u3kcp'

SOURCES = {
    'mfc.mat': dict(osf='krxyv', size=38_835_562, var='data_mfc',
                    sha256='3d643519670c3c7ed3a0dd4b25d0e88856fea9dc7039f52fda01eeb9bf3c51e7'),
    'ha.mat': dict(osf='zdnfr', size=31_795_556, var='data_ha',
                   sha256='304e5015d508b8b8eb3aac72bffe01fc4adcaa3b63427633c5ccb7c3ec75b338'),
    'mfc_cell_annotations.mat': dict(osf='47jc5', size=18_480, var='cell_info',
                                     sha256='d0c3dd63f9e4166c76ed8fd17b105cd9ef1c9825f0cc9a30f28c2d871b4bde44'),
    'README.m': dict(osf='2fn7j', size=8_137, var=None,
                     sha256='0a859c386ba2b1cef19486ce93343cb6f3c72ee07d8757695a7a82dc80f6596b'),
    'main_spikes.m': dict(osf='qjwhr', size=1_611, var=None, sha256=None),
    'compute_fr_trace.m': dict(osf='y5csh', size=1_344, var=None, sha256=None),
}

DATASETS = {'mfc': 'mfc.mat', 'ha': 'ha.mat'}


def sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def ensure_raw(raw_dir: str, names=None, download: bool = True) -> pd.DataFrame:
    """Download any missing source file and verify size/hash. Returns the provenance manifest.

    A hash mismatch raises: a silently different release must not flow into the analysis.
    """
    os.makedirs(raw_dir, exist_ok=True)
    rows = []
    for name in (names or SOURCES):
        spec = SOURCES[name]
        path = os.path.join(raw_dir, name)
        fetched = False
        if not os.path.exists(path):
            if not download:
                raise FileNotFoundError(path)
            urllib.request.urlretrieve(f'https://osf.io/download/{spec["osf"]}/', path)
            fetched = True
        got_size, got_hash = os.path.getsize(path), sha256(path)
        if spec['size'] is not None and got_size != spec['size']:
            raise ValueError(f'{name}: size {got_size} != expected {spec["size"]}')
        if spec['sha256'] and got_hash != spec['sha256']:
            raise ValueError(f'{name}: sha256 mismatch\n  got      {got_hash}\n  expected {spec["sha256"]}')
        rows.append(dict(file=name, osf_id=spec['osf'], bytes=got_size, sha256=got_hash,
                         hash_verified=bool(spec['sha256']), downloaded_now=fetched,
                         url=f'https://osf.io/download/{spec["osf"]}/'))
    return pd.DataFrame(rows)


def load_records(raw_dir: str, dataset: str) -> list:
    """Neuron records from `mfc.mat` ('mfc') or `ha.mat` ('ha'), source order preserved."""
    name = DATASETS[dataset]
    spec = SOURCES[name]
    return list(loadmat(os.path.join(raw_dir, name), simplify_cells=True)[spec['var']])


def load_annotations(raw_dir: str) -> dict:
    """Published MFC cell annotations. Index arrays are MATLAB 1-based and are NOT converted here.

    These are the authors' own selection labels. They are for source comparison and loader sanity
    checks only -- never the eligibility gate for independent TI/TD inference.
    """
    return loadmat(os.path.join(raw_dir, 'mfc_cell_annotations.mat'),
                   simplify_cells=True)['cell_info']


def annotation_index(annotations: dict, key: str, n_records: int):
    """One published index array as validated 0-based positions."""
    import numpy as np
    idx = np.asarray(annotations[key], dtype=int)
    if idx.min() < 1 or idx.max() > n_records:
        raise ValueError(f'{key}: 1-based indices out of bounds [1, {n_records}]')
    return idx - 1
