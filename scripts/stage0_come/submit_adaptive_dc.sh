#!/usr/bin/env bash
# Submit from the fresh, hash-pinned campaign root on the Yonsei login node.
set -euo pipefail
umask 077
[[ $(id -un) == faransansj && $PWD == /scratch2/faransansj/adaptive-come.* ]]
[[ ! -e jobs.tsv && ! -e runs && ! -e logs ]]
sha256sum --quiet -c checkout.sha256
[[ $(df -B1 --output=avail . | tail -1) -gt $((55 * 1024**3)) ]]
queue=$(squeue -hu "$USER" -o '%j')
if grep -q '^acome-' <<<"$queue"; then echo 'Active Adaptive CoME campaign; refusing duplicate' >&2; exit 1; fi
mkdir runs logs
submit=(sbatch --parsable --account=ys_ms --kill-on-invalid-dep=yes --output=logs/%x-%j.log --no-requeue)
gpu=(--partition=base_suma_rtx3090 --qos=base_qos --gres=gpu:1 --cpus-per-task=4 --mem=48G --time=0-23:00:00)
worker=scripts/stage0_come/adaptive_dc.sbatch
record() { [[ $2 =~ ^[0-9]+$ ]]; printf '%s\t%s\n' "$1" "$2" | tee -a jobs.tsv; }
# Start the shared parent first. S0-4 alone depends on the eight S0-3 checkpoints.
ids=()
for i in 3 7 0 5 6 1 2 4; do
    dep=()
    if [[ $i == 4 ]]; then dep=(--dependency="afterok:${ids[0]}"); fi
    job=$("${submit[@]}" "${gpu[@]}" "${dep[@]}" -J "acome-$i" "$worker" "S0-$i")
    record "S0-$i" "${job%%;*}"
    ids+=("${job%%;*}")
done
all=$(IFS=:; echo "${ids[*]}")
report=$("${submit[@]}" --partition=dell_cpu,giga_cpu --qos=cpu_qos --mem=8G --cpus-per-task=2 --time=00:30:00 \
    --dependency="afterok:$all" -J acome-report "$worker" report)
record report "${report%%;*}"
