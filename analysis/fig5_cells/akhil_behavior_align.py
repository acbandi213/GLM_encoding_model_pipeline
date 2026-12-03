def aligned(vals, key, bins, mask):
    out = np.full(len(bins) - 1, np.nan)
    cnt = np.zeros(len(bins) - 1, int)
    for i in range(len(bins) - 1):
        m = mask & (key >= bins[i]) & (key < bins[i + 1])
        if m.any():
            out[i] = vals[m].mean()
            cnt[i] = len(np.unique(blkkey[m]))
    return out, cnt

FWD, BWD, CF, CB, RUN, SURV = {}, {}, {}, {}, {}, {}
for sid, e in E.items():
    c = e['conf']
    blkkey = c['blk']
    oc = c['oc'].astype(float)
    FWD[sid], CF[sid] = aligned(oc, c['tss'], BINS_F, c['has_prev'])
    BWD[sid], CB[sid] = aligned(oc, c['to_end'], BINS_B, c['has_next'])
    runs, surv = [], []
    for b_ in np.unique(blkkey):
        v = oc[blkkey == b_]
        if len(v) < CRIT_WIN:
            continue
        r = pd.Series(v).rolling(CRIT_WIN).mean().to_numpy()
        runs.append(r)
        hit = np.flatnonzero(r >= CRIT)
        surv.append(hit[0] if len(hit) else np.inf)
    RUN[sid] = runs
    SURV[sid] = np.array(surv, float)

xf = .5 * (BINS_F[:-1] + BINS_F[1:])
xb = .5 * (BINS_B[:-1] + BINS_B[1:])
MF = np.array(list(FWD.values()))
MB = np.array(list(BWD.values()))
NF = np.array(list(CF.values())).sum(0)
NB_ = np.array(list(CB.values())).sum(0)