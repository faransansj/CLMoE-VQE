#!/usr/bin/env bash
# Non-submitting and idempotent. Exits 75 after 7 days; rerun to reattach to the same jobs.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../../.." && pwd)
e=$(realpath "${1:?usage: receive.sh artifacts/yonsei-dc1/xattn-o-lr1e3-20261127}")
r=$(cat "$e/remote-root.txt")
[[ $r =~ ^/scratch2/faransansj/xattn-o-lr1e3-[a-zA-Z0-9.]+$ ]]
exec 9>"$e/receive.lock"; if ! flock -n 9; then echo 'Native watcher already active; latest accounting:'; cat "$e"/scheduler-latest.tsv; exit 0; fi
jobs=$(awk '{print $2}' "$e/native-jobs.tsv" | paste -sd,); [[ $jobs =~ ^[0-9]+(,[0-9]+){3}$ ]]
remote=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=3 Yonsei-DC2)
# Accounting runs on the actual cluster master, not login3's unavailable localhost slurmdbd.
account() {
  "${remote[@]}" bash -s -- "$jobs" <<'QUERY'
set -euo pipefail
t=$(mktemp); trap 'rm -f "$t"' EXIT
printf '%s\n' ClusterName=yonsei-ai SlurmctldHost=yonsei-ai-master AccountingStorageType=accounting_storage/slurmdbd AccountingStorageHost=yonsei-ai-master > "$t"
SLURM_CONF=$t sacct -X -nP -j "$1" -o 'JobID,JobName%60,State%60,ExitCode,Start,End,Elapsed,NodeList,WorkDir%180'
squeue -hj "$1" -o 'QUEUE|%i|%j|%T|%R' || :
QUERY
}
deadline=$((SECONDS+7*24*3600))
while (( SECONDS < deadline )); do
  if account > "$e/scheduler-next.tmp" && awk -F'|' -v r="$r" -v jobs="$jobs" 'BEGIN {n=split(jobs,ids,","); for (i in ids) want[ids[i]]=1} $1!="QUEUE" {if(!($1 in want)||$9!=r||$1 in seen) exit 2; seen[$1]=1} END {if(length(seen)!=n) exit 2}' "$e/scheduler-next.tmp"; then
    mv -f "$e/scheduler-next.tmp" "$e/scheduler-latest.tsv"
    { date -Iseconds; cat "$e/scheduler-latest.tsv"; } >> "$e/receive-monitor.log"
    if awk -F'|' '$1!="QUEUE" && $3 ~ /^(FAILED|TIMEOUT|CANCELLED|NODE_FAIL|OUT_OF_MEMORY|PREEMPTED|BOOT_FAIL|DEADLINE)/ {bad=1} END {exit !bad}' "$e/scheduler-latest.tsv"; then
      cp "$e/scheduler-latest.tsv" "$e/terminal-accounting.tsv"
      "${remote[@]}" "cd '$r'; tar -cf - logs" | tar -xf - -C "$e"
      echo 'A native job failed; see terminal-accounting.tsv and logs. No retry or resubmission.' >&2; exit 1
    fi
    if awk -F'|' '$1!="QUEUE" && ($3!="COMPLETED" || $4!="0:0") {bad=1} END {exit bad?1:0}' "$e/scheduler-latest.tsv"; then
      cp "$e/scheduler-latest.tsv" "$e/terminal-accounting.tsv"; break
    fi
  fi
  sleep 180
done
if (( SECONDS >= deadline )); then echo 'Watch deadline reached; rerun this same non-submitting command.'; exit 75; fi
mkdir -p "$e/logs"
h=$(sha256sum "$e/launch.sha256" | cut -d' ' -f1)
# Copy only terminal native evidence; never synchronize evaluation, sources or shared assets.
"${remote[@]}" "set -eu; cd '$r'; echo '$h  launch.sha256' | sha256sum -c - >&2; sha256sum -c launch.sha256 >&2; tar -cf - runs/A-NQA-STD/snap runs/A-NQA-STD/provenance.json runs/A-NQA-STD/controls.json runs/A-NQA-STD/cross_o_gradients.json runs/A-NQA-STD-reload/{reload,provenance}.json summary-A-NQA-STD.json component-check.json logs" | tar -xf - -C "$e"
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$repo/.venv/bin/python" -B "$e/runtime/certify.py" "$e" | tee "$e/native-certificate.log"
