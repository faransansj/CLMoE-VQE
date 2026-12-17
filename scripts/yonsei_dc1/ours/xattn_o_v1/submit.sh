#!/usr/bin/env bash
# Already staged runtime, unique scratch directory. Refuse any existing submission.
set -euo pipefail
[[ $(id -un) = faransansj && $PWD == /scratch2/faransansj/xattn-o-lr1e3-* ]]
[[ ! -e native-jobs.tsv && ! -e runs && ! -e logs && ! -e preparation.json ]]
t=$(mktemp); trap 'rm -f "$t"' EXIT
printf '%s\n' ClusterName=yonsei-ai SlurmctldHost=yonsei-ai-master AccountingStorageType=accounting_storage/slurmdbd AccountingStorageHost=yonsei-ai-master > "$t"
[[ $(SLURM_CONF=$t sacct -X -nP -j 2917275 -o jobid,cluster,state) == '2917275|yonsei-ai|COMPLETED' ]]
q=$(squeue -hu "$USER" -o '%j|%Z'); a=$(SLURM_CONF=$t sacct -X -nP -S 2026-11-26 -u "$USER" -o jobname%64,workdir%160)
if grep -E 'xO84-|xattn-o-lr1e3-' <<<"$q
$a"; then echo 'Existing treatment in scheduler; reconcile before proceeding' >&2; exit 1; fi
sha256sum -c launch.sha256
mkdir logs runs
record() { [[ $2 =~ ^[0-9]+$ ]] && printf '%s\t%s\n' "$1" "$2" | tee -a native-jobs.tsv; }
submit=(sbatch --parsable --output=logs/%x-%j.log --kill-on-invalid-dep=yes)
cpu=("${submit[@]}" --account=ys_ms --partition=dell_cpu --qos=cpu_qos --cpus-per-task=2 --mem=16G --time=00:30:00)
py='export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1; /scratch2/faransansj/scot-continuation-20261103/venv-nextqa-20261104/bin/python -B'
prep=$("${cpu[@]}" -J xO84-prepare --wrap="$py runtime/prepare.py"); record prepare "$prep"
train=$("${submit[@]}" -J xO84-train --dependency=afterok:"$prep" runtime/native.sbatch train); record train "$train"
reload=$("${submit[@]}" -J xO84-reload --dependency=afterok:"$train" runtime/native.sbatch reload); record reload "$reload"
tools=/scratch2/faransansj/ours-campaign-20261112/repo/scripts/yonsei_dc1/ours
summary=$("${cpu[@]}" -J xO84-summary --dependency=afterok:"$reload" --wrap="$py $tools/summarize_ours_vlt5.py --run \"\$PWD/runs/A-NQA-STD\" --reload \"\$PWD/runs/A-NQA-STD-reload/reload.json\" --output \"\$PWD/summary-A-NQA-STD.json\""); record summary "$summary"
