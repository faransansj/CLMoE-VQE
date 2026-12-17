#!/usr/bin/env bash
#SBATCH --job-name=come-router-gate
#SBATCH --partition=giga_cpu
#SBATCH --account=ys_ms
#SBATCH --qos=cpu_qos
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=0-23:00:00
set -euo pipefail
# Submit from the deployed repository root. Pass router_gate.py arguments unchanged.
cd "${SLURM_SUBMIT_DIR:?}"
: "${GATE_PYTHON:?set to the certified Python executable for this dataset}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
exec "$GATE_PYTHON" -B scripts/stage0_come/router_gate.py "$@"
