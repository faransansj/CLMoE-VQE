#!/usr/bin/env bash
# Run from the workstation, as the operator. No signals or changes to server files.
set -eu
ssh -T -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ClearAllForwardings=yes -o ControlPath=none user@165.132.172.62 'bash -s' <<'REMOTE'
set -u
cd /data/midori/results/rebuttal_experiments/task1a_warm_comp || exit 1
for pass in 1 2; do
  date -Is
  nvidia-smi -i 1,2,3,4,5 --query-gpu=index,uuid,memory.used,utilization.gpu,power.draw --format=csv
  for gpu in 1 2 3 4 5; do
    echo "GPU $gpu compute processes:"
    rows=$(nvidia-smi -i "$gpu" --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader) || continue
    printf '%s\n' "$rows"
    while IFS=, read -r pid rest; do
      [[ $pid =~ ^[0-9]+$ ]] || continue
      ps -p "$pid" -o pid,ppid,user,stat,etime,time,wchan:20,comm
      if [[ -O /proc/$pid ]]; then printf 'cwd: '; readlink "/proc/$pid/cwd" || true; fi
    done <<< "$rows"
  done
  for d in */G[0-4]; do
    [[ -d $d ]] || continue
    for phase in test validate train; do
      log=$d/$phase.log
      if [[ -f $log ]]; then
        stat -c '%n | %y | %s bytes' "$log"
        tail -c 1800 "$log" | tr '\r' '\n' | tail -n 4
        break
      fi
    done
  done
  [[ $pass == 2 ]] || sleep 15
done
REMOTE
