"""
Checks of the corrected event timing (GLM_EVENT_TIMING=fixed). Needs no real data.

    pytest testing/test_event_timing.py
"""
import os
import subprocess
import sys

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

GLM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, GLM_DIR)

from core.predictor_builder import GLMPredictorBuilder, fill_missing, find_arm_entry  # noqa: E402

N, TURN, ITI = 200, 125, 140
KW = dict(n_reward_bases=6, reward_window=3.0, temporal_bump_width_ratio=2.0)


def trial(choice=1, x_vel=10.0, gap=True):
    """Slow turn (lateral speed below the old threshold of 20), position missing for 3 frames before it."""
    side = 1 if choice == 1 else -1
    y = np.r_[np.linspace(0, 505, TURN), np.full(N - TURN, 510.0)]
    x = np.r_[np.zeros(TURN), side * (2.0 + np.arange(N - TURN))]
    v = np.r_[np.zeros(TURN), np.full(N - TURN, side * x_vel)]
    if gap:
        y[TURN - 3:TURN] = np.nan
    return {'movement': dict(y_position=y, x_position=x, y_velocity=np.ones(N), x_velocity=v),
            'events': dict(sound_onset=0, iti_start=ITI, trial_length=N),
            'Audio_Stim': np.nan, 'Visual_Stim': 90.0, 'choice': choice, 'outcome': 1, 'context': 1}


def build(timing, tr=None, **kw):
    D, _, info = GLMPredictorBuilder(event_timing=timing, **KW, **kw).build_design_matrices({0: tr or trial()})
    return {g: D[0][:, i['start']:i['end']] for g, i in info.items()}


@pytest.mark.parametrize('choice', [0, 1])
def test_slow_turn_is_found(choice):
    tr = trial(choice)
    assert find_arm_entry(tr['movement'], choice, ITI) == TURN
    b = GLMPredictorBuilder()
    assert 'turn_onset' not in b._derive_events({'events': tr['events'], 'choice': choice}, tr['movement'])


def test_no_arm_entry_returns_trial_end():
    tr = trial()
    tr['movement']['x_position'][:] = 0.0
    assert find_arm_entry(tr['movement'], 1, ITI) == ITI


def test_missing_position_does_not_switch_predictors_off():
    assert (build('paper')['choice_spatial'][TURN - 3:TURN] == 0).all()
    on = build('fixed', turn_fade=0.0)['choice_spatial'].sum(1)
    assert (on[TURN - 6:TURN] > 0.5).all() and (on[TURN:] == 0).all()
    assert np.array_equal(fill_missing([np.nan, 1, np.nan, 3]), [1, 1, 2, 3])


def test_outcome_is_anchored_at_trial_end_and_does_not_jump():
    old, cut, new = build('paper'), build('fixed', outcome_smooth_sigma=0), build('fixed')
    assert old['outcome'][:ITI].any() and not cut['outcome'][:ITI].any() and cut['outcome'][ITI].any()
    step = lambda d: np.abs(np.diff(d['outcome'], axis=0)).max()
    assert step(cut) > 0.9 and step(new) < 0.15
    assert not new['outcome'][:ITI - 20].any()          # the blur reaches 4 SD = 20 frames
    assert np.allclose(new['outcome'][:-21], gaussian_filter1d(cut['outcome'], 5, axis=0)[:-21])


def test_turn_predictors_cover_the_turn_without_gaps():
    turn = build('fixed')['turn_onset']
    assert turn.shape[1] == 18 and not turn[:, :9].any()   # right choice: left columns stay empty
    assert np.allclose(turn[TURN - 15:TURN + 33].sum(1), 1)
    assert turn[TURN + 45].any() and not turn[TURN + 46:].any() and not turn[:TURN - 19].any()


def test_combined_choice_group_has_the_same_width_without_a_turn():
    b = GLMPredictorBuilder(event_timing='fixed', include_pre_turn=True, **KW)
    mv = {k: fill_missing(v) for k, v in trial()['movement'].items()}
    a, z = (b._build_combined_choice_trial(mv, N, 1, f)[0] for f in (TURN, N))
    assert a.shape == z.shape


def test_fade_is_gradual_and_leaves_the_approach_unchanged():
    cut, fade = (build('fixed', **k)['choice_spatial'] for k in (dict(turn_fade=0.0), {}))
    assert np.array_equal(cut[:TURN], fade[:TURN])
    s = fade.sum(1)
    assert (np.diff(s[TURN - 1:]) <= 1e-12).all() and s[TURN] > 0.8 * s[TURN - 1] and s[TURN + 9] > 0 and s[TURN + 10] == 0


def test_original_input_is_not_modified():
    tr = trial()
    build('fixed', tr)
    assert np.isnan(tr['movement']['y_position']).sum() == 3 and 'turn_onset' not in tr['events']


@pytest.mark.parametrize('timing', ['paper', 'fixed'])
def test_output_folder(timing):
    env = dict(os.environ, GLM_BASE_DATA_PATH='/data', GLM_EVENT_TIMING=timing)
    out = subprocess.run([sys.executable, '-c', 'import core.paths as p; print(p.RAW_DATA_PATH, p.BASE_DATA_PATH)'],
                         cwd=GLM_DIR, env=env, capture_output=True, text=True, check=True).stdout.split()
    assert out == ['/data', '/data' if timing == 'paper' else '/data_fixed_timing']


def test_fixed_run_reads_the_original_folder_and_writes_only_to_the_new_one(tmp_path):
    """Whole path from glm_data_dict.pkl.gz to glm_data_stacked.pkl, in a temporary folder."""
    code = '''
import gzip, os, pickle, numpy as np
from testing.test_event_timing import trial, TURN
import core.build_stacked_data as b, core.session_pipeline as sp
D = []
for c in (0, 1, 0, 1):
    D.append(dict(trial(c), neural={'deconv': np.random.rand(200, 3)}))
d = os.path.join(sp.RAW_DATA_PATH, 'M', 'D'); os.makedirs(d)
pickle.dump(D, gzip.open(d + '/glm_data_dict.pkl.gz', 'wb'))
assert b.build_stacked_for_one_session('M', 'D')
X, Y, m, *_ = sp.open_glm_stacked_data('M', 'D', print_summary=False)
assert (m['turn_frame_in_trial'] == TURN).all() and np.isfinite(X).all()
assert os.listdir(d) == ['glm_data_dict.pkl.gz']
'''
    env = dict(os.environ, GLM_BASE_DATA_PATH=str(tmp_path / 'data'), GLM_EVENT_TIMING='fixed', PYTHONPATH=GLM_DIR)
    r = subprocess.run([sys.executable, '-W', 'ignore', '-c', code], cwd=GLM_DIR, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / 'data_fixed_timing' / 'M' / 'D' / 'glm_data_stacked.pkl').exists()
