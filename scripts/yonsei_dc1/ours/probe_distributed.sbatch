#!/bin/bash
#SBATCH --account=ys_ms
#SBATCH --partition=suma_a6000
#SBATCH --qos=base_qos
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=0-00:20:00
#SBATCH --exclude=node05
#SBATCH --job-name=bc-nccl-probe
set -euo pipefail
W=/scratch2/faransansj/ours-campaign-20261112
export CUDA_HOME=/opt/ohpc/pub/apps/cuda/11.8
export LD_LIBRARY_PATH="$W/envs/llava/lib/python3.10/site-packages/torch/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
# SLURM visibility is inherited verbatim. GPU count must match --gres override.
exec "$W/envs/llava/bin/python" "$W/repo/scripts/yonsei_dc1/ours/probe_distributed.py" \
  --output "$W/diagnostics/distributed/job-$SLURM_JOB_ID" --gpus "${1:-2}" \
  --cases "${2:-baseline}" --first "${3:-broadcast}"
