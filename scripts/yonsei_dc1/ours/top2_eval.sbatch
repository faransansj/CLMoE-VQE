#!/bin/bash
#SBATCH --account=ys_ms
#SBATCH --partition=dell_rtx3090,base_suma_rtx3090
#SBATCH --qos=base_qos
#SBATCH --exclude=node05
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-01:00:00
#SBATCH --array=0-9%3
#SBATCH --job-name=D-top2
set -euo pipefail
root=${1:?fresh campaign D root}
original=${2:?read-only original work root}
cd "$root"
site="$original/envs/sema/lib/python3.11/site-packages"
libraries="$site/torch/lib"
for dir in "$site"/nvidia/*/lib; do libraries+=":$dir"; done
export LD_LIBRARY_PATH="$libraries:${LD_LIBRARY_PATH:-}"
export SEMA_DATA_ROOT="$original/data/sema" PYTHONPATH="$original/src/sema:$original/repo"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HOME="$root/cache/hf" TORCH_HOME="$root/cache/torch" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
sha256sum --quiet -c code.sha256
exec "$original/envs/sema/bin/python" "$root/code/top2_eval.py" "$root" "$SLURM_ARRAY_TASK_ID" "${@:3}"
