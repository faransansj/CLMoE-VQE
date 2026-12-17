#!/usr/bin/env bash
set -euo pipefail
root=$PWD
cd "$root/package"
sha256sum --quiet -c code.sha256
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
if [[ $1 == terminal ]]; then
    exec python3 -B collect.py "$root"
fi
method=$1 dataset=$2 label=$3
runtime=/scratch2/faransansj/scot-continuation-20261103
venv=venv-native
[[ $dataset != nextqa ]] || venv=venv-nextqa-20261104
exec "$runtime/$venv/bin/python" -B -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 -- "$root/package/train.py" "$method" "$dataset" "$label" "$root/runs/$method-$dataset-$label"
