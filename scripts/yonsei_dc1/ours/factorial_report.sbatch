#!/bin/bash
#SBATCH --account=ys_ms
#SBATCH --partition=dell_cpu
#SBATCH --qos=cpu_qos
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
set -euo pipefail
umask 077
study=/scratch2/faransansj/ours-factorial-20261123
prior=/scratch2/faransansj/ours-improvements-20261120
release=${1:?report package}
panel=${2:?panel}
cd "$release"
trap 'rc=$?; printf "%s\t%s\t%s\n" "$SLURM_JOB_ID" "$panel" "$rc" >> "$release/terminal.tsv"' EXIT
sha256sum --quiet -c code.sha256
export PYTHONPATH="$prior/reporting/scripts"
/scratch2/faransansj/scot-continuation-20261103/venv-native/bin/python -B compare_ours_factorial.py \
  --original "$prior/reporting/artifacts/yonsei-dc1/ours-campaign" --previous "$prior" --root "$study" --panel "$panel"
