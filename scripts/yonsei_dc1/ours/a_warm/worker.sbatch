#!/usr/bin/env bash
#SBATCH --account=ys_ms
set -euo pipefail
root=$PWD
runtime=/scratch2/faransansj/scot-continuation-20261103
old=/scratch2/faransansj/ours-campaign-20261112
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
step=$1; shift
case "$step" in
 prepare) exec "$runtime/venv-native/bin/python" -B "$root/package/prepare.py" ;;
 preflight) exec "$runtime/venv-nextqa-20261104/bin/python" -B "$root/package/preflight.py" ;;
 train|reload) exec "$runtime/venv-native/bin/python" -B "$old/repo/scripts/yonsei_dc1/ours/launch_ours_vlt5.py" --runtime-root "$runtime" --entry "$step" -- "$@" ;;
 collect) exec "$runtime/venv-native/bin/python" -B "$root/package/collect.py" "$@" ;;
 *) exit 2 ;;
esac
