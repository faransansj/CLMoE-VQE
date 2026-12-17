#!/bin/bash
#SBATCH --account=ys_ms
#SBATCH --partition=dell_cpu
#SBATCH --qos=cpu_qos
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=0-00:10:00
#SBATCH --job-name=D-top2-collect
set -euo pipefail
cd "${1:?fresh campaign D root}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
sha256sum --quiet -c code.sha256
exec "${2:?read-only original work root}/envs/sema/bin/python" code/top2_evidence.py collect --root "$PWD" --output "${3:-$PWD/aggregate.json}"
