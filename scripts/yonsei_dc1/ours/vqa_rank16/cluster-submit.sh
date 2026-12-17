#!/bin/bash
# Only called inside the exclusively-created experiment directory. Never append to an existing admission.
set -euo pipefail
[[ $(id -un) == faransansj && $PWD == /scratch2/faransansj/vqa-rank16-20261201 ]]
[[ ! -e native-jobs.tsv && ! -e submission-claimed ]]
sha256sum --quiet -c launch.sha256
for f in /scratch2/faransansj/ours-improvements-20261120/a/{readiness-vqav2.json,summary-A-VQA-STD.json,logs/wA-train-A-VQA-STD-2831504.log} /scratch2/faransansj/scot-continuation-20261103/venv-native/bin/python; do test -r "$f"; done
printf '%s\n' ClusterName=yonsei-ai SlurmctldHost=yonsei-ai-master AccountingStorageType=accounting_storage/slurmdbd AccountingStorageHost=yonsei-ai-master > accounting.conf
q=$(squeue -hu "$USER" -o '%j|%Z'); history=$(SLURM_CONF=$PWD/accounting.conf sacct -X -nP -S 2026-11-30 -u "$USER" -o jobname%64,workdir%160)
if grep -E 'vqa16-(train|reload|primary|calibration|compare|bundle)|/vqa-rank16-20261201' <<< "$q
$history"; then echo 'Prior experiment found; refusing duplicate.' >&2; exit 1; fi
mkdir submission-claimed logs runs
record() { [[ $2 =~ ^[0-9]+$ ]] && printf '%s\t%s\n' "$1" "$2" | tee -a native-jobs.tsv; }
common=(sbatch --parsable --account=ys_ms --chdir="$PWD" --output="$PWD/logs/%x-%j.log" --kill-on-invalid-dep=yes)
gpu=("${common[@]}" --partition=base_suma_rtx3090,dell_rtx3090 --exclude='node[05,24]' --qos=base_qos --gres=gpu:1 --cpus-per-task=4 --mem=48G)
cpu=("${common[@]}" --partition=dell_cpu --qos=cpu_qos --cpus-per-task=2 --mem=16G --time=0-01:00:00)
w=$PWD/runtime/worker.sh
t=$("${gpu[@]}" -J vqa16-train --time=0-08:00:00 "$w" train); record train "$t"
r=$("${gpu[@]}" -J vqa16-reload --time=0-03:00:00 --dependency=afterok:"$t" "$w" reload); record reload "$r"
p=$("${cpu[@]}" -J vqa16-primary --dependency=afterok:"$r" "$w" primary); record primary "$p"
c=$("${gpu[@]}" -J vqa16-calibration --time=0-12:00:00 --dependency=afterok:"$p" "$w" calibration); record calibration "$c"
s=$("${cpu[@]}" -J vqa16-compare --dependency=afterok:"$c" "$w" compare); record compare "$s"
b=$("${cpu[@]}" -J vqa16-bundle --dependency=afterany:"$t:$r:$p:$c:$s" "$w" bundle); record bundle "$b"
squeue -hj "$t,$r,$p,$c,$s,$b" -o '%i|%j|%T|%R' > submitted-states.tsv
cat submitted-states.tsv
