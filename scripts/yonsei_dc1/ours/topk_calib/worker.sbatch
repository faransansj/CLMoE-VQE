#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
root=$1; step=$2; name=$3; init=$4
package="$root/package"
(cd "$package" && sha256sum --quiet -c code.sha256)
[[ $step == bank ]]
case "$name" in A-VQA-*) env=venv-native ;; A-NQA-*) env=venv-nextqa-20261104 ;; *) exit 2 ;; esac
runtime=/scratch2/faransansj/scot-continuation-20261103
exec "$runtime/$env/bin/python" -B -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 -- "$package/calibrate.py" "$name" "$init"
