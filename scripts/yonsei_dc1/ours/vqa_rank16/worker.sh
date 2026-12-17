#!/bin/bash
set -euo pipefail
[[ $PWD == /scratch2/faransansj/vqa-rank16-20261201 && $(id -un) == faransansj ]]
sha256sum --quiet -c launch.sha256
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
py=/scratch2/faransansj/scot-continuation-20261103/venv-native/bin/python
tools=/scratch2/faransansj/ours-campaign-20261112/repo/scripts/yonsei_dc1/ours
run=$PWD/runs/A-VQA-STD
ready=/scratch2/faransansj/ours-improvements-20261120/a/readiness-vqav2.json
worker=("$py" -B -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 --)
case $1 in
  train) exec "${worker[@]}" "$PWD/runtime/train.py";;
  reload) exec "${worker[@]}" "$tools/reload_ours_vlt5.py" --readiness "$ready" --run "$run" --output "$run-reload";;
  primary)
    "$py" -B "$tools/summarize_ours_vlt5.py" --run "$run" --reload "$run-reload/reload.json" --output "$PWD/summary-A-VQA-STD.json"
    exec "$py" -B runtime/certify.py primary;;
  calibration) exec "${worker[@]}" "$PWD/runtime/calibrated.py";;
  compare) exec "$py" -B runtime/certify.py secondary;;
  bundle)
    # Even on scientific failure, retain available evidence (without creating a pass result).
    ids=$(cut -f2 native-jobs.tsv | paste -sd,)
    SLURM_CONF=$PWD/accounting.conf sacct -X -nP -j "$ids" -o 'JobID,JobName%50,State%60,ExitCode,Elapsed,NodeList,WorkDir%140' > accounting-at-bundle.tsv
    targets=(native-jobs.tsv launch.sha256 accounting-at-bundle.tsv logs runs runtime calibration-code references.json rank8-bank.json)
    for path in calibration summary-A-VQA-STD.json primary.json comparison.json; do [[ ! -e $path ]] || targets+=("$path"); done
    tar --exclude='*/runtime-cache' --exclude="logs/vqa16-bundle-${SLURM_JOB_ID}.log" -cf evidence.tar.partial "${targets[@]}"
    mv evidence.tar.partial evidence.tar
    sha256sum evidence.tar > bundle.sha256.tmp; mv bundle.sha256.tmp bundle.sha256;;
  *) exit 2;;
esac
