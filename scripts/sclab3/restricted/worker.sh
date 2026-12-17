#!/bin/bash
# Unprivileged payload inside the service root; no host administrator operations.
set -euo pipefail
umask 077
[[ $PWD == /work && $EUID != 0 && $# == 1 && ${INVOCATION_ID:-} =~ ^[0-9a-f]{32}$ ]]
export HOME=/work/home TMPDIR=/work/tmp XDG_CACHE_HOME=/work/cache
export CUDA_CACHE_PATH=/work/cache/cuda HF_HOME=/work/cache/hf TRANSFORMERS_CACHE=/work/cache/transformers
export MPLCONFIGDIR=/work/cache/matplotlib PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
unset PYTHONPATH PYTHONHOME LD_PRELOAD
mkdir -p -- "$HOME" "$TMPDIR" "$XDG_CACHE_HOME"
py=/opt/scot/env/bin/python
# Every invocation has its own private loopback network. Never use a shared host port.
launch=("$py" -B -m torch.distributed.run --nnodes=1 --nproc_per_node=1 --master_addr=127.0.0.1 --master_port=29500 --)
case $1 in
  probe)
    "${launch[@]}" /opt/scot/tools/probe.py
    "$py" -B /opt/scot/tools/host_runtime.py authenticate
    echo 'SCOT_SANDBOX_PROBE_OK';;
  G[0-4])
    [[ ! -e /work/train && ! -e /work/train-reload ]]
    # Mirror authenticated stage boundaries, not per-batch model output, to the unit journal.
    tail -n +1 --retry --follow=name --sleep-interval=2 /work/train/progress.jsonl 2>/dev/null &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || :; wait "$monitor" 2>/dev/null || :' EXIT
    for step in train reload; do
      echo "FOLD_PHASE: $1 $step"
      "${launch[@]}" /opt/scot/tools/host_runtime.py "$step" "$1" || {
        rc=$?; if [[ $step == train ]]; then log=/work/train/native.log; else log=/work/train-reload/native.log; fi
        [[ ! -f $log ]] || tail -c 8192 -- "$log" >&2
        exit "$rc"
      }
    done
    echo "FOLD_RELOAD_COMPLETE: $1";;
  *) exit 2;;
esac
