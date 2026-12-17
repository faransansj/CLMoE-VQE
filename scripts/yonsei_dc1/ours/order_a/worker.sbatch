#!/usr/bin/env bash
set -euo pipefail
root=/scratch2/faransansj/ours-order-20261124
cd "$root/package"
sha256sum --quiet -c code.sha256

runtime=/scratch2/faransansj/scot-continuation-20261103
native="$runtime/venv-native/bin/python"
tools="$root/repo/scripts/yonsei_dc1/ours"
export PYTHONPATH="$PWD:$tools:${tools%/ours}:$root/repo"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
unset A_NATIVE_PARITY_ONLY A_SCORED_PATH_GATE
step=$1; shift
case "$step" in
    prepare|pin|pair) exec "$native" -B "$PWD/$step.py" "$@" ;;
    warmcollect) exec "$native" -B "$PWD/collect_warm.py" "$@" ;;
    summary)
        name=$1
        run="$root/a/runs/$name"
        exec "$native" -B "$tools/summarize_ours_vlt5.py" --run "$run" --reload "$run-reload/reload.json" --output "$root/a/summary-$name.json" ;;
    train|reload)
        exec "$native" -B "$tools/launch_ours_vlt5.py" --runtime-root "$runtime" --entry "$step" -- "$@" ;;
    bank|calib)
        case "$1" in
            A-VQA-STD) env=venv-native ;;
            A-NQA-STD) env=venv-nextqa-20261104 ;;
            *) printf 'Unexpected order stream: %s\n' "$1" >&2; exit 2 ;;
        esac
        exec "$runtime/$env/bin/python" -B -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 -- "$PWD/$step.py" "$@" ;;
    *) printf 'Unexpected order step: %s\n' "$step" >&2; exit 2 ;;
esac
