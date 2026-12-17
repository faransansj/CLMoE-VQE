#!/usr/bin/env bash
# Submit exactly two independent first-stage runs. The evidence path must be new.
set -euo pipefail
dest=${1:?new local evidence directory}
mkdir "$dest"
source_dir=$(cd "$(dirname "$0")" && pwd)
remote=$(ssh -o BatchMode=yes Yonsei-DC1 'mktemp -d /scratch2/faransansj/first-task-capacity-cw-lr-XXXXXXXX')
printf '%s\n' "$remote" > "$dest/remote-root.txt"
scp -q -o BatchMode=yes "$source_dir/run.py" "$source_dir/worker.sbatch" "Yonsei-DC1:$remote/"
ssh -o BatchMode=yes Yonsei-DC1 "cd '$remote' && mkdir logs && sha256sum run.py worker.sbatch" > "$dest/launch.sha256"
mkdir "$dest/runtime"
scp -q -o BatchMode=yes "Yonsei-DC1:$remote/run.py" "Yonsei-DC1:$remote/worker.sbatch" "$dest/runtime/"
sources=/scratch2/faransansj/ours-improvements-20261120/a/sources/nextqa/VL-T5
for file in src/ours_trainer.py nextqa/trainer_base.py nextqa/ours_vlt5.py nextqa/vqa_model_nextqa.py; do
    scp -q -o BatchMode=yes "Yonsei-DC1:$sources/$file" "$dest/runtime/"
done
scp -q -o BatchMode=yes Yonsei-DC1:/scratch2/faransansj/ours-campaign-20261112/repo/scripts/yonsei_dc1/ours/run_ours_vlt5.py "$dest/runtime/"
for lr in 3e-4 1e-3; do
    job=$(ssh -o BatchMode=yes Yonsei-DC1 "cd '$remote' && sbatch --parsable --job-name=cw-r8-$lr --output=logs/cap-nextqa-r8-%j.log worker.sbatch nextqa 8 --lr '$lr'")
    [[ $job =~ ^[0-9]+$ ]]
    printf 'nextqa\t8\t%s\n' "$job" >> "$dest/recovery-submissions.tsv"
    printf '%s\t%s\n' "$lr" "$job" | tee -a "$dest/rates.tsv"
done
