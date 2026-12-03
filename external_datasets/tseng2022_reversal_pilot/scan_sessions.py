"""Scan the trial tables of every PPC (visA, MM) session in DANDI 000579 by HTTP streaming; write results/session_scan.csv."""
import json, urllib.request, re, fsspec, h5py, numpy as np, pandas as pd, concurrent.futures as cf
VER = "0.230728.1727"
def assets():
    url = f"https://api.dandiarchive.org/api/dandisets/000579/versions/{VER}/assets/?page_size=400"; out = []
    while url:
        r = json.load(urllib.request.urlopen(url, timeout=60)); out += r["results"]; url = r["next"]
    return out
def scan(a):
    u = f"https://api.dandiarchive.org/api/assets/{a['asset_id']}/download/"
    try:
        with fsspec.filesystem("http").open(u, block_size=2**20, cache_type="bytes") as f, h5py.File(f, "r") as h:
            t = h["intervals/trials"]; vis = t["is_vis"][:].astype(bool); A = t["is_ruleA"][:].astype(bool)
            cor = t["is_correct"][:].astype(bool); cue = t["is_cueB"][:].astype(bool); cho = t["is_choL"][:].astype(bool)
            nn = sum(h[f"processing/ophys/{k}/data"].shape[1] for k in h["processing/ophys"] if k.startswith("deconvolved_activity"))
        n = ~vis; row = dict(path=a["path"], asset_id=a["asset_id"], size_gb=a["size"] / 1e9, n_neurons=nn, n_trials=len(A),
                             n_switch=int((np.diff(A.astype(int)) != 0).sum()), acc=cor[n].mean())
        for r, nm in [(True, "A"), (False, "B")]:
            m = n & (A == r); row[f"n_{nm}"] = int(m.sum()); row[f"acc_{nm}"] = cor[m].mean()
            row[f"mincell_{nm}"] = min(int((m & (cue == c) & (cho == k)).sum()) for c in (0, 1) for k in (0, 1))   # smallest cue x choice cell
        return row
    except Exception as e:
        return dict(path=a["path"], error=str(e))
if __name__ == "__main__":
    A = [a for a in assets() if re.search(r"area-(visA|MM)-L", a["path"])]
    with cf.ThreadPoolExecutor(12) as ex: rows = list(ex.map(scan, A))
    df = pd.DataFrame(rows); df.to_csv("results/session_scan.csv", index=False)
    print(len(df), "sessions"); print(df.drop(columns=["asset_id"]).sort_values("acc", ascending=False).head(25).to_string())
