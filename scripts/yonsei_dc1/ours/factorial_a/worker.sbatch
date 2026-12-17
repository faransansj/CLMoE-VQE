#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
root=$1; attempt=$2; step=$3; name=$4; shift 4
package="$root/attempts/$attempt/package"
runtime=/scratch2/faransansj/scot-continuation-20261103
case "$step" in
  bank)
    case "$name" in A-VQA-*) env=venv-native ;; A-NQA-*) env=venv-nextqa-20261104 ;; *) exit 2;; esac
    exec "$runtime/$env/bin/python" -B -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 -- "$package/run_bank.py" "$root" "$attempt" "$name" "$1" ;;
  pair) exec "$runtime/venv-native/bin/python" -B "$package/collect.py" "$root" "$attempt" "$name" ;;
  *) exit 2;;
esac
