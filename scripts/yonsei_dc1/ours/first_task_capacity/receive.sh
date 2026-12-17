#!/usr/bin/env bash
# Mirror each owned terminal job before the controller expires its record.
# No cluster accounting database required. Pass the unique successful-retry root.
set -euo pipefail
remote=${1:?remote campaign directory}
dest=${2:?local evidence directory}
case "$remote" in /scratch2/faransansj/first-task-capacity-*);; *) exit 2;; esac
mkdir -p "$dest"
pids=()
while read -r dataset width job; do
    (
        case "$dataset:$width" in vqav2:8|vqav2:16|nextqa:8|nextqa:16);; *) exit 2;; esac
        [[ $job =~ ^[0-9]+$ ]]
        run=$dataset-r$width-$job
        mkdir -p "$dest/$run/snap"
        ssh -o BatchMode=yes Yonsei-DC1 "set -eu; while :; do rec=\$(scontrol show job -o '$job'); case \"\$rec\" in *'JobState=COMPLETED '*|*'JobState=FAILED '*|*'JobState=CANCELLED '*|*'JobState=TIMEOUT '*|*'JobState=OUT_OF_MEMORY '*) printf '%s\n' \"\$rec\"; break;; esac; sleep 45; done" > "$dest/$run/controller.txt"
        grep -q 'JobState=COMPLETED ' "$dest/$run/controller.txt"
        scp -q -o BatchMode=yes "Yonsei-DC1:$remote/$run/controls.json" "Yonsei-DC1:$remote/$run/provenance.json" \
            "Yonsei-DC1:$remote/$run/initialization.json" "$dest/$run/"
        scp -q -o BatchMode=yes "Yonsei-DC1:$remote/$run/snap/ours_stage_00_*.pth" "$dest/$run/snap/"
        if [[ $remote == /scratch2/faransansj/first-task-capacity-cw-lr-* ]]; then
            scp -q -o BatchMode=yes "Yonsei-DC1:$remote/$run/snap/ours_final.pth" "$dest/$run/snap/"
        fi
        scp -q -o BatchMode=yes "Yonsei-DC1:$remote/$run/snap/*.json" "$dest/$run/snap/"
        ssh -o BatchMode=yes Yonsei-DC1 "cat '$remote/logs/cap-$dataset-r$width-$job.log'" | gzip -n > "$dest/$run/slurm.log.gz"
        echo "RECEIVED $run"
    ) &
    pids+=("$!")
done < "$dest/recovery-submissions.tsv"
result=0
for pid in "${pids[@]}"; do wait "$pid" || result=1; done
exit "$result"
