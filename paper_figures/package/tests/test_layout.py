from paper_figures.package import layout as L

def test_rules():
    P, R = L.SERVER_PROCESSED, L.REPO
    assert L.drive_path(L.ICLOUD_PKL) == 'mouse/AVC_data_normalized.pkl'
    assert L.drive_path(f'{P}/_ti_td_snccgp_dial_cache/mouse_raw_index.csv') == 'cache/processed/_ti_td_snccgp_dial_cache/mouse_raw_index.csv'
    assert L.drive_path(f'{P}/_paper_data_store/mouse_uni_pre_2_1.pkl') == 'cache/processed/_paper_data_store/mouse_uni_pre_2_1.pkl'
    assert L.drive_path(f'{P}/KO-5-1L/2023-01-01/GLM_uni_results/glm_uni_full.pkl') == 'mouse/processed/KO-5-1L/2023-01-01/GLM_uni_results/glm_uni_full.pkl'
    assert L.drive_path(f'{P}/gate0_epoch_cache.pkl') == 'mouse/processed/gate0_epoch_cache.pkl'
    assert L.drive_path(f'{L.SERVER_FEF_RESULTS}/fits/x/GLM_base_results/glm_base_full.pkl') == 'monkey/results/fits/x/GLM_base_results/glm_base_full.pkl'
    assert L.drive_path(f'{L.SERVER_FEF_SESSIONS}/Ya_250429_s385_g0-044e61186379fd29.mat') == 'monkey/sessions/Ya_250429_s385_g0-044e61186379fd29.mat'
    assert L.drive_path(f'{R}/multitask_ti_td/results/q1/q1_relu_shared/features.npz') == 'rnn/results/q1/q1_relu_shared/features.npz'
    assert L.drive_path(f'{R}/multitask_ti_td/ed_cache/traj_feat_5000.npz') == 'rnn/ed_cache/traj_feat_5000.npz'
    assert L.drive_path(f'{R}/analysis/sandbox/cache/447cc4c5/x.csv') == 'cache/sandbox/447cc4c5/x.csv'
    assert L.drive_path('/usr/lib/python3.11/os.py') is None
    assert L.drive_path(f'{R}/paper_figures/figures/figure_2/a.svg') is None
    assert L.drive_path(f'{R}/core/paths.py') is None            # tracked source file

def test_untracked_repo_data_falls_back_and_noise_is_dropped():
    R = L.REPO
    assert L.drive_path(f'{R}/analysis/some_untracked_table_for_test.csv') == 'cache/repo/analysis/some_untracked_table_for_test.csv'
    assert L.drive_path(f'{R}/core/__pycache__/paths.cpython-311.pyc') is None
    assert L.drive_path(f'{R}/paper_figures/package/traces/x.jsonl') is None
    assert L.drive_path(f'{R}/.git/index') is None

def test_pickle_is_recognized_through_the_icloud_symlink():
    import os
    assert L.drive_path(os.path.realpath(L.ICLOUD_PKL)) == 'mouse/AVC_data_normalized.pkl'
