#!/usr/bin/env bash
# Run at repo root. This creates a new experiment, never replaces an old attempt.
set -euo pipefail
out=experiments/paper_results
if (($# == 0)); then set -- A-VQA-STD A-NQA-STD; fi
for name in "$@"; do [[ $name == A-VQA-STD || $name == A-NQA-STD ]]; done
sshcmd=(ssh -o BatchMode=yes -S none Yonsei-DC2)
root=$("${sshcmd[@]}" 'mktemp -d /scratch2/$USER/paper-efficiency-20261123.XXXXXX')
rsync -rt -e 'ssh -o BatchMode=yes -S none' "$out/efficiency_measure.py" "$out/configs/efficiency_worker.sbatch" "Yonsei-DC2:$root/"
"${sshcmd[@]}" bash -s -- "$root" "$@" <<'REMOTE' | tee "$out/logs/efficiency_submit_$(basename "$root").log"
set -euo pipefail
cd "$1"; shift; mkdir logs; sha256sum efficiency_measure.py efficiency_worker.sbatch > package.sha256
echo "root=$PWD"; sinfo -p base_suma_rtx3090,dell_rtx3090 -o '%P %D %a %t'; squeue -t R -u "$USER" -o '%.16i %.20P %.22j %t %M %R'
for name in "$@"; do
  for init in single cold warm; do
    job=$(sbatch --parsable -A ys_ms -p base_suma_rtx3090,dell_rtx3090 --qos=base_qos --exclude=node05,node24 --gres=gpu:1 --mem=48G -c 4 -t 0-00:30:00 -J "eff-$name-$init" -o "$PWD/logs/%x-%j.log" efficiency_worker.sbatch "$PWD" "$name" "$init")
    printf '%s\t%s\t%s\n' "$name" "$init" "$job" | tee -a jobs.tsv
  done
done
REMOTE
