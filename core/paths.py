"""
paths.py
========
Single place that says where the data lives.

Every script reads and writes under BASE_DATA_PATH:

    {BASE_DATA_PATH}/{mouse_ID}/{date}/glm_data_stacked.pkl      (input)
    {BASE_DATA_PATH}/{mouse_ID}/{date}/{MODEL}_results/*.pkl     (output)

Set the environment variable GLM_BASE_DATA_PATH to point at your own copy:

    export GLM_BASE_DATA_PATH=/path/to/ProcessedData

If it is not set, the lab default below is used.

Event timing of the mouse design matrix
---------------------------------------
    export GLM_EVENT_TIMING=fixed

uses the corrected turn and outcome timing (see GLMPredictorBuilder). Unset, or
'paper', gives the timing of the published fits, unchanged.

With 'fixed', stacked data and fits are written to a separate folder,
{BASE_DATA_PATH}_fixed_timing, so they can never overwrite the published ones.
The per-trial input glm_data_dict.pkl.gz is still read from the original folder
(RAW_DATA_PATH). With 'fixed', the choice place fields fade out over 0.64 s after
the turn; GLM_TURN_FADE changes that (seconds, 0 = cut off in one frame).
"""

import os

_DEFAULT_BASE_DATA_PATH = '/Volumes/Akhil Data/Akhil/ProcessedData'

EVENT_TIMING = os.environ.get('GLM_EVENT_TIMING', 'paper')
if EVENT_TIMING not in ('paper', 'fixed'):
    raise ValueError(f"GLM_EVENT_TIMING must be 'paper' or 'fixed', got {EVENT_TIMING!r}")
TURN_FADE = float(os.environ.get('GLM_TURN_FADE', 0.64))

# Where glm_data_dict.pkl.gz is read from
RAW_DATA_PATH = os.environ.get('GLM_BASE_DATA_PATH', _DEFAULT_BASE_DATA_PATH)
# Where stacked data and fits are read from and written to
BASE_DATA_PATH = RAW_DATA_PATH if EVENT_TIMING == 'paper' else RAW_DATA_PATH.rstrip('/') + '_fixed_timing'
