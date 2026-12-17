#!/usr/bin/env bash
# Run on the DC login node from the deployed repository root. Prints all job IDs.
set -euo pipefail
base=/scratch2/faransansj/scot-continuation-20261103
launcher=scripts/stage0_come/dc_cpu.sbatch
[[ -r "$launcher" ]]
root=$(mktemp -d /scratch2/faransansj/come-router-gate.XXXXXXXX)
printf 'Output: %s\n' "$root"
tasks=(nextqa vqav2)
py=("$base/venv-nextqa-20261104/bin/python" "$base/venv-native/bin/python")
ready=("$base/remaining-nextqa-matrix-2692481/readiness.json" "$base/remaining-vqav2-2684550/readiness.json")
for i in 0 1; do
  [[ -x ${py[i]} && -r ${ready[i]} ]] || { echo "Missing native environment or readiness: ${tasks[i]}" >&2; exit 1; }
done
ids=()
for i in 0 1; do
  name=${tasks[i]}
  job=$(GATE_PYTHON="${py[i]}" sbatch --parsable --output="$root/$name-%j.log" "$launcher" --dataset "$name" --readiness "${ready[i]}" --output "$root/$name.json")
  ids+=("${job%%;*}")
  printf '%s: %s\n' "$name" "$job"
done
GATE_PYTHON="${py[0]}" sbatch --parsable --dependency="afterok:${ids[0]}:${ids[1]}" --kill-on-invalid-dep=yes --cpus-per-task=1 --mem=4G --output="$root/verdict-%j.log" "$launcher" --combine "$root/nextqa.json" "$root/vqav2.json" --output "$root/verdict.json"
