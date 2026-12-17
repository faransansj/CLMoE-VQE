#!/bin/bash
#SBATCH -J D-factor-cert
#SBATCH --account=ys_ms
#SBATCH --partition=dell_cpu
#SBATCH --qos=cpu_qos
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
set -euo pipefail
N=/scratch2/faransansj/ours-factorial-20261123/d
W=/scratch2/faransansj/ours-campaign-20261112
r=${1:?immutable release}; setting=${2:?setting}
trap 'rc=$?; printf "collect\\t%s\\t%s\\t%d\\n" "$SLURM_JOB_ID" "$setting" "$rc" >> "$N/events.tsv"' EXIT
cd "$r"; sha256sum --quiet -c collect.sha256
source "$r/env.sh"
"$PY" collect.py "$setting" "$N/aggregate-$setting-$SLURM_JOB_ID.json"
