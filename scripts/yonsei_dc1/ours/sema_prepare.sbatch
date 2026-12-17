#!/usr/bin/env bash
#SBATCH --job-name=ours-sema-assets
#SBATCH --account=ys_ms
#SBATCH --partition=dell_cpu
#SBATCH --qos=cpu_qos
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=0-04:00:00
#SBATCH --exclude=node05
set -euo pipefail
W=${1:?work root required}
SCRIPT=${2:?preparation script required}
PHASE=${3:?resolve or prepare required}
SOURCE=${4:?source archive required}
export HF_HOME="$W/hf_cache" TORCH_HOME="$W/torch_cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
"$W/envs/sema/bin/python" "$SCRIPT" --work-root "$W" --phase "$PHASE" --source-archive "$SOURCE"
