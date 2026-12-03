#!/bin/zsh
# enc_batch.sh — multi-seed batch for the two-axis ENCODING model (rnn/model_encoding.py).
#
# WHY THIS EXISTS (2026-07-16): the encoding model had NEVER been run with more than one
# seed. All 16 enc rows in seed_loo.csv are seed 1, so its seed-noise null did not exist
# and every mechanism verdict in the memory — including the cd_remap dose-response
# (0.015 -> 0.036 -> 0.084, "the first mechanism ever to move CI") — is a single-seed
# point against a measured single-seed slope SD of 0.13.
# See context/memory/rnn-phase0-null-and-target.md.
#
# One invocation per seed. --shard_loo parallelises the per-target LOO refits (~85% of a
# run; the block half had never been parallelised at all). The driver owns its own rdtag,
# so nothing here has to re-derive the train hash.
#
# BASE pins the established baseline. `--iters 1000 --nuisance_gain 1.0` on the current
# defaults reproduces the train hash enc_N256_s1_7b73bb9f EXACTLY — the paper-correct
# composition that cd_remap was tested on, and the config Akhil fixed as base
# ("KEEP nuisance_gain=1.0 as the base config"). The driver's own --iters default is 600
# and --nuisance_gain 0.0, which reproduce NO existing checkpoint; do not rely on them.
#
# cd_remap is EXPORT-ONLY (excluded from the train hash), so the remap arm REUSES the
# baseline's checkpoints — the two arms are paired on identical trained networks and the
# second arm costs no training at all.
#
# Usage:  zsh enc_batch.sh <N> <seed1> <seed2> ...       [env: NSH=8, EXTRA="--cd_remap 1.0"]
#   e.g.  zsh enc_batch.sh 256 1 2 3 4 5 6                        # 6-seed baseline arm
#         EXTRA="--cd_remap 1.0" zsh enc_batch.sh 256 1 2 3 4 5 6   # 6-seed remap arm
# Resilient: a failed seed is logged and skipped, the rest continue.
set -u
cd "$(dirname "$0")/../.."
LOG=RNN_modeling/report/logs
mkdir -p "$LOG"
N="$1"; shift
NSH=${NSH:-8}          # 24-core box; measured shard efficiency 93% at 8 shards
BASE=${BASE:---iters 1000 --nuisance_gain 1.0}
EXTRA=${EXTRA:-}
FAILED=()

for S in "$@"; do
  echo "=== seed $S (N=$N ${EXTRA}) ==="
  # ARM must be part of the log name: without it, a second arm (e.g. EXTRA="--cd_remap 1.0")
  # silently OVERWRITES the first arm's log for the same seed — which destroyed a failed
  # seed's diagnosis on the first run of this script (2026-07-16).
  ARM=$(echo "${EXTRA}" | tr -cd 'A-Za-z0-9.' )
  L="$LOG/enc_s${S}_N${N}${ARM:+_$ARM}.log"
  PYTHONUNBUFFERED=1 python RNN_modeling/analysis/run_encoding_seeds.py \
    --seed "$S" --n_units "$N" --loo --shard_loo "$NSH" ${=BASE} ${=EXTRA} > "$L" 2>&1
  if [ $? -ne 0 ]; then
    echo "  !! seed $S FAILED — see $L"
    tail -3 "$L"
    FAILED+=("$S")
    continue
  fi
  grep -E "NAIVE slope|responsive=|functional-CD|\[shard\]|gate 1|gate 2|CD<-CD" "$L" | tail -8
  # route-A row -> seed_loo.csv (the consolidated LOO table Phase 0's stats read)
  DATE=$(grep -oE "rd_enc_[A-Za-z0-9_.]+" "$L" | head -1)
  if [ -n "$DATE" ]; then
    python RNN_modeling/analysis/loo_sharded.py "$DATE" --combine \
      > "$LOG/enc_s${S}_N${N}_seedloo.log" 2>&1
    grep -E "COMBINE" "$LOG/enc_s${S}_N${N}_seedloo.log" | tail -1
  else
    echo "  !! seed $S: no rdtag in log — seed_loo.csv row NOT written"
  fi
done
echo "=== enc_batch done: N=$N ${EXTRA} seeds: $@ ==="
[ ${#FAILED[@]} -gt 0 ] && echo "!!! FAILED seeds: ${FAILED[@]}"
exit 0
