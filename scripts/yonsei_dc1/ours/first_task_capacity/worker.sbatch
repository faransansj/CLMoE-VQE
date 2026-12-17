#!/usr/bin/env bash
#SBATCH --account=ys_ms
#SBATCH --partition=base_suma_rtx3090,dell_rtx3090
#SBATCH --exclude=node[05,24]
#SBATCH --qos=base_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=0-06:00:00
set -euo pipefail
runtime=/scratch2/faransansj/scot-continuation-20261103
case "$1" in
  vqav2) envname=venv-native;;
  nextqa) envname=venv-nextqa-20261104;;
  *) exit 2;;
esac
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONHASHSEED=0
exec "$runtime/$envname/bin/python" -B -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 -- "$PWD/run.py" "$1" "$2" "$PWD/$1-r$2-$SLURM_JOB_ID" "${@:3}"
