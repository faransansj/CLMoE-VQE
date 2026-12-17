#!/usr/bin/env bash
set -euo pipefail
root=$1; name=$2; init=$3
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
(cd "$root" && sha256sum --quiet -c package.sha256)
(cd /scratch2/faransansj/ours-topk-calib-20261123/package && sha256sum --quiet -c code.sha256)
case "$name" in A-VQA-STD) env=venv-native ;; A-NQA-STD) env=venv-nextqa-20261104 ;; *) exit 2 ;; esac
exec "/scratch2/faransansj/scot-continuation-20261103/$env/bin/python" -B -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 -- "$root/efficiency_measure.py" "$root" "$name" "$init"
