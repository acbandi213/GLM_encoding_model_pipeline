from paper_figures.package import extra_inputs as X

def test_session_files_named_files_and_result_folders(tmp_path):
    s = tmp_path / 'KO-5-1L' / '2025-01-01'; (s / 'GLM_uni_results' / 'sub').mkdir(parents=True); (s / 'suite2p').mkdir()
    for f in ['neural_activity_windows_dff.npz', 'task_df_pruned.csv', 'imaging_data.pkl', 'GLM_uni_results/glm_uni_full.pkl',
              'GLM_uni_results/sub/x.pkl', 'GLM_uni_results/.DS_Store', 'suite2p/big.bin']:
        (s / f).write_text('x')
    found, missing = X.session_files(str(s), {'GLM_uni_results', 'GLM_other_results'})
    rel = sorted(p[len(str(s)) + 1:] for p in found)
    assert rel == ['GLM_uni_results/glm_uni_full.pkl', 'GLM_uni_results/sub/x.pkl', 'neural_activity_windows_dff.npz', 'task_df_pruned.csv']
    assert 'movement_windows.npz' in [m[len(str(s)) + 1:] for m in missing] and not any('GLM_other' in m for m in missing)

def test_sessions_from_store_keys():
    uni = {'IS-2-1L/2025-03-10': {}, 'KO-5-1L/2025-01-01': {}}
    pairs = {'IS-2-1L_2025-04-14_1': {'mouse': 'IS-2-1L', 'prim_date': '2025-04-14', 'vac_date': '2025-04-15'}}
    assert X.sessions(uni, pairs, ['mouse/processed/JB-1-00/2025-02-02/GLM_uni_results/a.pkl', 'mouse/processed/gate0_epoch_cache.pkl']) == \
        ['IS-2-1L/2025-03-10', 'IS-2-1L/2025-04-14', 'IS-2-1L/2025-04-15', 'JB-1-00/2025-02-02', 'KO-5-1L/2025-01-01']

def test_result_folders_from_traced_paths():
    paths = ['mouse/processed/A/2025-01-01/GLM_uni_results/a.pkl', 'mouse/processed/B/2025-01-02/GLM_ti_td_side_results/s.pkl',
             'mouse/processed/A/2025-01-01/task_df_pruned.csv', 'cache/processed/_x/GLM_fake_results/y']
    assert X.result_folders(paths) == {'GLM_uni_results', 'GLM_ti_td_side_results'}
