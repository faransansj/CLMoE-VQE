#!/bin/bash
# DC2 user cron: probe on the login node, then hand off to Slurm and exit.
set -euo pipefail
W=/scratch2/faransansj/ours-campaign-20261112
controller=$W/repo/scripts/yonsei_dc1/ours/auto_admit_c.py
state=$W/c/auto-admission-trigger
name=C-assets-admission-2799636
umask 077
mkdir -p "$state"
exec 9>"$state/trigger.lock"
flock -n 9 || { echo 'Another C admission check owns the trigger'; exit 0; }
ready=$(python3 -B "$controller" --work-root "$W" --probe)
printf '%s C asset admission: %s\n' "$(date -Is)" "$ready"
case "$ready" in
  WAIT|DONE) exit 0 ;;
  READY) ;;
  *) echo 'Unexpected readiness response' >&2; exit 1 ;;
esac
# Do not enqueue another controller while an earlier allocation is pending/running.
active=$(squeue --me --noheader --name="$name" --format=%i)
if [[ -n "$active" ]]; then
  printf 'Existing CPU admission job: %s\n' "$active"
  exit 0
fi
exec sbatch --parsable --account=ys_ms --partition=dell_cpu --qos=cpu_qos \
  --cpus-per-task=4 --mem=32G --time=0-23:00:00 --job-name="$name" \
  --output="$state/%j.log" --wrap="exec $W/envs/llava/bin/python -B $controller --work-root $W"
