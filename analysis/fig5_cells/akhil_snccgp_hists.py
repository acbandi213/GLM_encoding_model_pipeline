# Dual-task choice neurons: Choice class (→ responsive) in BOTH priming and conflict
# Requires: PAIRS from CONF_CACHE/pairs_epochs.pkl, snccgp(), CUT_TI/CUT_TD (or IDXM), CLS_COL, _save

CLS_COL = {'TI': '#1E86B5', 'TD': '#111111', 'Int': '#BBBBBB'}
BIN_W = 0.04
PANEL_SIZE = (1.8, 1.6)

def cut_aligned_bins(td_cut, ti_cut, lo=.2, hi=1.0, w=BIN_W):
    below = np.linspace(lo, td_cut, max(int(round((td_cut - lo) / w)), 1) + 1)
    mid   = np.linspace(td_cut, ti_cut, max(int(round((ti_cut - td_cut) / w)), 1) + 1)
    above = np.linspace(ti_cut, hi, max(int(round((hi - ti_cut) / w)), 1) + 1)
    return np.unique(np.concatenate([below, mid, above]))

# load pairs + Figure 4 cuts if not already in memory
with open(os.path.join(CONF_CACHE, 'pairs_epochs.pkl'), 'rb') as fh_:
    PAIRS = pickle.load(fh_)
IDXM = pd.read_csv(os.path.join(DIAL_CACHE, 'mouse_raw_index.csv'), dtype={'half': str})
v = IDXM[(IDXM.half == 'all') & np.isfinite(IDXM.snCCGP)]
CUT_TI, CUT_TD = float(v.snCCGP.quantile(.75)), float(v.snCCGP.quantile(.25))
print(f'Figure 4 cuts: TI >= {CUT_TI:.4f}, TD <= {CUT_TD:.4f}')

rows = []
for sid, e in PAIRS.items():
    # strict: Choice in both sessions (implies FDE > 0.1 in both)
    both = np.flatnonzero(e['choice_prim'] & e['choice_conf'])
    # softer alternative — priming Choice + conflict-responsive only:
    # both = np.flatnonzero(e['choice_prim'] & e['resp_conf'])
    if len(both) < 1:
        continue
    p, c = e['prim'], e['conf']
    mp = np.isin(p['context'], [1, 2])
    prim_idx, _, _ = snccgp(p['X'][mp][:, both], p['choice'][mp].astype(int), p['context'][mp].astype(int))
    icg = c['is_conflict'].astype(bool)
    conf_idx, _, _ = snccgp(c['X'][icg][:, both], c['choice'][icg].astype(int), c['rule'][icg].astype(int))
    rows.append(pd.DataFrame({
        'pair': sid, 'mouse': e['mouse'], 'col': both,
        'prim_snCCGP': prim_idx, 'conf_snCCGP': conf_idx,
    }))

BOTH = pd.concat(rows, ignore_index=True)
BOTH = BOTH[np.isfinite(BOTH.prim_snCCGP)]
BOTH['cls'] = np.where(BOTH.prim_snCCGP >= CUT_TI, 'TI',
              np.where(BOTH.prim_snCCGP <= CUT_TD, 'TD', 'Int'))
print(f'{len(BOTH):,} dual-task choice neurons in {BOTH.pair.nunique()} pairs; '
      f'TI {(BOTH.cls == "TI").sum()}, Int {(BOTH.cls == "Int").sum()}, TD {(BOTH.cls == "TD").sum()}')

bins = cut_aligned_bins(CUT_TD, CUT_TI)
order = ('TD', 'Int', 'TI')

# ── Plot 1: priming snCCGP (across cue contexts), classed by Figure 4 cuts ──
fig, ax = plt.subplots(figsize=PANEL_SIZE)
x = [BOTH.loc[BOTH.cls == cl, 'prim_snCCGP'].clip(.2, 1).values for cl in order]
ax.hist(x, bins=bins, stacked=True, edgecolor='none', alpha=.3,
        color=[CLS_COL[c] for c in order],
        label=[f'{c} (n = {len(a):,})' for c, a in zip(order, x)])
ax.axvline(.5, color='k', lw=.6, ls=':')
ax.set_xlim(.2, 1)
ax.set_xlabel('snCCGP (choice, priming)')
ax.set_ylabel('# neurons')
ax.legend(frameon=False, fontsize=5, loc='upper left')
_save(fig, 'snccgp_hist_dual_choice_priming')

# ── Plot 2: same neurons' conflict snCCGP (across rule blocks), same priming-defined colors ──
fig, ax = plt.subplots(figsize=PANEL_SIZE)
ok = BOTH[np.isfinite(BOTH.conf_snCCGP)]
x = [ok.loc[ok.cls == cl, 'conf_snCCGP'].clip(.2, 1).values for cl in order]
ax.hist(x, bins=bins, stacked=True, edgecolor='none', alpha=.3,
        color=[CLS_COL[c] for c in order],
        label=[f'{c} (n = {len(a):,})' for c, a in zip(order, x)])
ax.axvline(.5, color='k', lw=.6, ls=':')
ax.set_xlim(.2, 1)
ax.set_xlabel('snCCGP (choice, conflict)')
ax.set_ylabel('# neurons')
ax.legend(frameon=False, fontsize=5, loc='upper left')
_save(fig, 'snccgp_hist_dual_choice_conflict')