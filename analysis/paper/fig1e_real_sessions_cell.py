# ── Fig 1e from the recorded sessions: accuracy per imaging session (n = 39, 7 mice), visual vs audio task ──
# Trials = every unisensory trial of the session as cached for the decoding analyses (gate0_epoch_cache.pkl:
# context 1 = visual, 2 = audio; oc = +1 correct / -1 error, and oc == (choice == stimulus) on every trial).
GLM_DIR = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
if GLM_DIR not in sys.path: sys.path.insert(0, GLM_DIR)
from core.session_pipeline import BASE_DATA_PATH
from scipy.stats import ttest_rel, wilcoxon

with open(os.path.join(BASE_DATA_PATH, 'gate0_epoch_cache.pkl'), 'rb') as f: G0 = pickle.load(f)
rows = []
for sid, e in G0.items():
    t = e['trials']
    for ctx, name in ((1, 'Visual'), (2, 'Audio')):
        g = t[t.context == ctx]
        rows.append(dict(mouse_id=sid, mouse=sid.split('/')[0], context=name, value=100 * (g.oc > 0).mean(), n_trials=len(g)))
session_df = pd.DataFrame(rows)
assert session_df.mouse_id.nunique() == 39 and session_df.groupby('mouse_id').size().eq(2).all()
session_df.to_csv(fig_dir + 'uni_behavior_sessions.csv', index=False)

fig, ax = plot_accuracy(df=session_df, contexts=['Visual', 'Audio'])       # same function as the panel above; lines pair the two tasks of a session
for ln in ax.lines:                                                        # 39 sessions instead of 15 mice: smaller markers, thinner pairing lines
    if ln.get_marker() not in (None, 'None', ''): ln.set_markersize(2.5); ln.set_markeredgewidth(.3); ln.set_linewidth(.4)
for coll in ax.collections:
    if hasattr(coll, 'set_sizes'): coll.set_sizes([8]); coll.set_linewidths([.3])
ax.set_title(f'Mice (N = {session_df.mouse.nunique()}; {session_df.mouse_id.nunique()} sessions)', fontsize=6, pad=8)
plt.savefig(fig_dir + 'uni_behavior_sessions.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()

W = session_df.pivot(index='mouse_id', columns='context', values='value'); W['mouse'] = W.index.str.split('/').str[0]
A = W.groupby('mouse')[['Visual', 'Audio']].mean()
print(f"sessions (n = {len(W)}): visual {W.Visual.mean():.1f} ± {W.Visual.sem():.1f}%, audio {W.Audio.mean():.1f} ± {W.Audio.sem():.1f}%; "
      f"paired t p = {ttest_rel(W.Visual, W.Audio).pvalue:.3g}, Wilcoxon p = {wilcoxon(W.Visual, W.Audio).pvalue:.3g}; "
      f"trials per session median {session_df.groupby('mouse_id').n_trials.sum().median():.0f}")
print(f"mice (n = {len(A)}): visual {A.Visual.mean():.1f} ± {A.Visual.sem():.1f}%, audio {A.Audio.mean():.1f} ± {A.Audio.sem():.1f}%; paired t p = {ttest_rel(A.Visual, A.Audio).pvalue:.3g}")
print(A.round(1).assign(n_sessions=W.groupby('mouse').size()).to_string())
