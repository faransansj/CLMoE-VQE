#!/usr/bin/env bash
# Started in a fresh, checksum-verified attempt directory by restart_watch.sh.
set -euo pipefail; umask 077
trap 'rc=$?; if ((rc)); then printf "batch exit %s\n" "$rc" > batch.failed; fi' EXIT
PY=/data/midori/ours-xattn-o-comp-6666-v1/payload/python/bin/python3.10
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
gpus=(GPU-7576b72d-45ba-6626-5ca6-98d6a1601aef GPU-390c7168-55ac-a06e-e6c4-de73ff48f5bc GPU-001d9561-a1f8-99cb-3d38-f0e4cb0f881b GPU-5c6241e6-eb1d-8527-adff-9e1d72b33ab8 GPU-e8f48b34-585f-ac6a-7e14-5cb99caed4cc)
pids=()
for i in "${!gpus[@]}"; do
  (
    export CUDA_VISIBLE_DEVICES="${gpus[i]}"
    for bank in qv qvo; do "$PY" -B launch.py "$bank" "G$i" || exit 1; done
  ) & pids+=("$!")
done
rc=0
for i in "${!pids[@]}"; do wait "${pids[i]}" || { echo "FAILED G$i" >&2; rc=1; }; done
((rc == 0)) || exit "$rc"
set -C
"$PY" -B scoring.py results > summary.pending.json
mv -T -- summary.pending.json summary.json
