#!/bin/bash
#SBATCH --account=ys_ms
#SBATCH --partition=base_suma_rtx3090,dell_rtx3090
#SBATCH --exclude=node[05,24]
#SBATCH --qos=base_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=0-02:00:00
set -euo pipefail
python=/scratch2/faransansj/scot-continuation-20261103/venv-nextqa-20261104/bin/python
tools=/scratch2/faransansj/ours-campaign-20261112/repo/scripts/yonsei_dc1/ours
ready=/scratch2/faransansj/ours-improvements-20261120/a/readiness-nextqa.json
run="$PWD/runs/A-NQA-STD"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONHASHSEED=0
worker=("$python" -B -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 --)
case "$1" in
  train) exec "${worker[@]}" "$PWD/train.py";;
  reload) exec "${worker[@]}" "$tools/reload_ours_vlt5.py" --readiness "$ready" --run "$run" --output "$run-reload";;
  cw) exec "${worker[@]}" "$PWD/validate_cw.py";;
  *) exit 2;;
esac
