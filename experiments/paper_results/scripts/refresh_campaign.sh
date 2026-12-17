#!/usr/bin/env bash
# Supervise only the existing 20261123 campaign. No new training, cancellation or SSH compute.
set -euo pipefail
paper=$(cd "$(dirname "$0")/.." && pwd)
cd "$paper"
# The standard and NExT-QA CPU auditors can finish in either order. Final auditor
# may fail on slurmdbd; the recovery dependency emits equivalent raw certificates.
root=/scratch2/faransansj/paper-baselines-20261123.Jp3xMl
seen=' '
while :; do
  if ! observed=$(ssh -o BatchMode=yes -o ConnectTimeout=15 -S none Yonsei-DC2 "cd '$root' && for j in 2857471 2857829 2857436 2857472; do if test -s terminal-\$j.json; then echo \$j; fi; done"); then
    sleep 180; continue
  fi
  for j in $observed; do
    [[ $seen != *" $j "* ]] || continue
    python3 -B scripts/campaign_status.py --receive
    bash scripts/rebuild.sh | tee "logs/release-after-${j}.log"
    seen+="$j "
    if [[ $j == 2857436 || $j == 2857472 ]]; then exit 0; fi
  done
  sleep 180
done
