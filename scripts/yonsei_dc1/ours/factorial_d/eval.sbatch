#!/bin/bash
#SBATCH -J D-factor-pair
#SBATCH --account=ys_ms
#SBATCH --partition=dell_rtx3090,base_suma_rtx3090
#SBATCH --qos=base_qos
#SBATCH --exclude=node05,node24
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=0-04:00:00
set -euo pipefail
N=/scratch2/faransansj/ours-factorial-20261123/d
W=/scratch2/faransansj/ours-campaign-20261112
release=${1:?immutable release}; index=${2:?row}; rid=${3:?original ID}; trainjob=${4:?original train receipt}
trap 'rc=$?; printf "eval\\t%s\\t%s\\t%d\\n" "$SLURM_JOB_ID" "$rid" "$rc" >> "$N/events.tsv"' EXIT
cd "$release"; sha256sum --quiet -c eval.sha256
source "$release/env.sh"
"$PY" "$release/evaluate.py" "$index" "$trainjob"
