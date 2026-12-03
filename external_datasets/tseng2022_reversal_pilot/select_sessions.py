"""Session subset for the multi-session run: both rules followed at >= 60 %, every cue x choice cell >= 10 trials within each rule,
>= 200 neurons, at most 4 sessions per mouse (those with the largest smallest cell). Writes results/selected_sessions.csv."""
import pandas as pd
d = pd.read_csv('results/session_scan.csv'); d = d[d.n_trials.notna()].copy()
d['mouse'] = d.path.str.extract(r'sub-(\d+)/')[0].astype(int); d['area'] = d.path.str.extract(r'area-(\w+?)-L')[0]
d['layer'] = d.path.str.extract(r'-(L\d+)-')[0]; d['date'] = d.path.str.extract(r'date-([\d-]+)-area')[0]
d['mincell'] = d[['mincell_A', 'mincell_B']].min(1); d['accmin'] = d[['acc_A', 'acc_B']].min(1)
s = d[(d.accmin >= 0.6) & (d.mincell >= 10) & (d.n_neurons >= 200)].sort_values('mincell', ascending=False).groupby('mouse').head(4)
s['sid'] = 'm' + s.mouse.astype(str) + '_' + s.date + '_' + s.area + '_' + s.layer
s.sort_values(['mouse', 'date']).to_csv('results/selected_sessions.csv', index=False)
print(len(s), 'sessions'); print(s[['sid', 'n_neurons', 'n_trials', 'acc_A', 'acc_B', 'mincell', 'size_gb']].round(2).to_string())
