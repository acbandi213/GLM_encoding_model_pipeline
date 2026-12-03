#!/bin/bash
# download every selected session to data/sessions/<sid>.nwb (skips files already complete); 4 in parallel
cd "$(dirname "$0")"
python3 -c "import pandas as pd; [print(r.sid, r.asset_id, int(r.size_gb*1e9)) for r in pd.read_csv('results/selected_sessions.csv').itertuples()]" |
while read sid aid size; do echo "$sid $aid"; done |
xargs -P 4 -n 2 sh -c 'f=data/sessions/$0.nwb; [ -s "$f" ] && exit 0; curl -sL --retry 3 -o "$f.part" "https://api.dandiarchive.org/api/assets/$1/download/" && mv "$f.part" "$f" && echo "done $0" || echo "FAILED $0"'
echo ALL_DONE
