#!/usr/bin/env bash
# Archive receipts and small completed measurements only. Never mirror runtime caches/checkpoints.
set -euo pipefail
remote=${1:?remote attempt directory}; shift
[[ $remote == /scratch2/faransansj/paper-efficiency-* ]]
base=experiments/paper_results
a=$(basename "$remote")
logs="$base/logs/efficiency_jobs/$a"; results="$base/results/efficiency_jobs/$a"
mkdir -p "$logs" "$results"
rsh='ssh -o BatchMode=yes -S none'
rsync -rt -e "$rsh" "Yonsei-DC2:$remote/logs/" "$logs/"
rsync -rt -e "$rsh" "Yonsei-DC2:$remote/jobs.tsv" "Yonsei-DC2:$remote/package.sha256" "$results/"
rsync -rt -e "$rsh" "Yonsei-DC2:$remote/efficiency_measure.py" "Yonsei-DC2:$remote/efficiency_worker.sbatch" "$results/"
rsync -rt -e "$rsh" --include='/A-*-STD-*/' --include='inventory.json' --include='latency.json' --exclude='*' "Yonsei-DC2:$remote/" "$results/"
