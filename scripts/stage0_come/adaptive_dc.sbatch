#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
sha256sum --quiet -c checkout.sha256
base=/scratch2/faransansj/scot-continuation-20261103
python=$base/venv-nextqa-20261104/bin/python
assets=$base/remaining-nextqa-matrix-2692481
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
unset PYTHONPATH PYTHONHOME LD_PRELOAD
scontrol show job -dd "$SLURM_JOB_ID" > "logs/allocation-$SLURM_JOB_ID.txt"
if [[ $1 == gain ]]; then
    "$python" -B -m scripts.stage0_come.gain_study --root runs --assets "$assets" \
        --baseline "${2:?region-ot required}"
elif [[ $1 == region-ot || $1 == region-kl || $1 == compare ]]; then
    "$python" -B -m scripts.stage0_come.region_study "$1" --root runs --assets "$assets" \
        --baseline "${2:?S0-18 required}"
elif [[ $1 == video ]]; then
    condition=${2:?video condition required}
    source_arm=${3:?S0-21 required}
    "$python" -B -m scripts.stage0_come.video_study --assets "$assets" --root runs --source "$source_arm" \
        --condition "$condition"
    "$python" -B -m scripts.stage0_come.video_scoring --root runs --source "$source_arm" \
        --val "$assets/datasets/nextqa/val.csv" --condition "$condition" --output "runs/$condition/report.json"
    sha256sum "runs/$condition/"{predictions.jsonl,setup.json,report.json}
elif [[ $1 == report ]]; then
    "$python" -B -m scripts.stage0_come.scoring --adaptive --root runs --output runs/report.json
    sha256sum runs/report.json
else
    more=()
    if [[ $1 == S0-4 ]]; then more=(--source runs/S0-3); fi
    case "$1" in
        S0-8|S0-9|S0-1[0-5]) more=(--source "${2:?source arm required}");;
        S0-8R) more=(--source "${2:?S0-8 required}" --mean-output runs/S0-17);;
        S0-16) more=(--source "${2:?S0-8 required}" --mean-output runs/S0-18);;
        S0-19|S0-2[0-9]|S0-30) more=(--source "${2:?router reference required}" --answer-base "${3:?S0-18 required}");;
    esac
    "$python" -B scripts/stage0_come/train_arm.py --dc --assets "$assets" --arm "$1" --output "runs/$1" "${more[@]}"
    if [[ $1 == S0-2[3-9] || $1 == S0-30 ]]; then
        prior=()
        if [[ $1 == S0-2[89] || $1 == S0-30 ]]; then prior=(--prior "${4:?S0-23/25 run root required}"); fi
        "$python" -B -m scripts.stage0_come.expansion_study --arm "$1" --root runs --baseline "$3" \
            "${prior[@]}" --output "runs/$1/report.json"
        if [[ $1 == S0-27 ]]; then
            "$python" -B -m scripts.stage0_come.expansion_study --root runs --baseline "$3" --output comparison.json
        fi
    elif [[ $1 == S0-19 || $1 == S0-2[0-2] ]]; then
        "$python" -B -m scripts.stage0_come.answer_study --study "$1" --root runs --router "$2" \
            --baseline "$3" --output "runs/$1/report.json"
        sha256sum "runs/$1/report.json"
    elif [[ $1 == S0-8R || $1 == S0-16 ]]; then
        "$python" -B -m scripts.stage0_come.answer_scoring --root runs --pair "$1" --stable "$2" \
            --ffn "${3:?S0-1 required}" --output "runs/$1/pair.json"
        sha256sum "runs/$1/pair.json"
    elif [[ $1 == S0-8 ]]; then
        "$python" -B -m scripts.stage0_come.scoring --ffn-source "$2" --root runs --output runs/report.json
        sha256sum runs/report.json
    elif [[ $1 == S0-1[2-5] ]]; then
        "$python" -B -m scripts.stage0_come.scoring --refit-baseline "${3:?S0-8 required}" --root "runs/$1" --output "runs/$1/report.json"
        sha256sum "runs/$1/report.json"
    elif [[ $1 == S0-9 || $1 == S0-10 || $1 == S0-11 ]]; then
        "$python" -B -m scripts.stage0_come.scoring --stable-source "$2" --root "runs/$1" --output "runs/$1/report.json"
        sha256sum "runs/$1/report.json"
    fi
fi
