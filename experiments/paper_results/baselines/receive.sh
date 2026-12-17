#!/usr/bin/env bash
# Run from any directory with the remote campaign basename printed by deployment.
set -euo pipefail
paper=$(cd -- "$(dirname -- "$0")/.." && pwd)
name=${1:?campaign basename from baseline deployment receipt}
[[ $name =~ ^paper-baselines-20261123\.[[:alnum:]]+$ ]] || exit 2
root=/scratch2/faransansj/$name
local_root=$paper/logs/baseline_archive/$name
mkdir -p "$local_root" "$paper/results/baselines"
rsync -rlt -e 'ssh -o BatchMode=yes -S none' --exclude='runtime-cache/' --exclude='replay-*.json' --include='*/' --include='*.json' --include='*.jsonl' --include='*.log' --include='code.sha256' --exclude='*' "Yonsei-DC2:$root/" "$local_root/"
python3 -B "$paper/baselines/collect.py" "$local_root" "$paper/results/baselines"
