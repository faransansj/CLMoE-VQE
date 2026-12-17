#!/bin/bash
#SBATCH -J D-factor-warm
#SBATCH --account=ys_ms
#SBATCH --partition=dell_rtx3090,base_suma_rtx3090
#SBATCH --qos=base_qos
#SBATCH --exclude=node05,node24
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=0-06:00:00
set -euo pipefail
N=/scratch2/faransansj/ours-factorial-20261123/d
W=/scratch2/faransansj/ours-campaign-20261112
release=${1:?immutable release}; index=${2:?native row}; rid=${3:?original run ID}
cd "$release"; sha256sum --quiet -c train.sha256
trap 'rc=$?; printf "train\\t%s\\t%s\\t%d\\n" "$SLURM_JOB_ID" "$rid" "$rc" >> "$N/events.tsv"' EXIT
source "$release/env.sh"
out=$N/runs/$SLURM_JOB_ID/$rid
mkdir -p "$N/runs/$SLURM_JOB_ID"
# Tee captures all events including admission failures; pipefail propagates training failures.
"$PY" "$release/train.py" "$index" "$out" | tee "$N/runs/$SLURM_JOB_ID/train.log"
ln "$N/runs/$SLURM_JOB_ID/train.log" "$out/train.log"
cd "$out"
"$PY" -m ours_sema.reload --config config.json --checkpoint "ours_task_$((index < 5 ? 19 : 4)).pth" --expected-stage-metrics stage_metrics.jsonl --output reload.json --predictions reload_predictions.npz | tee reload.log
