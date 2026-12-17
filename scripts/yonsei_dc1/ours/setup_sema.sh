#!/usr/bin/env bash
# Login-node entrypoint. Downloads stay here; model work/extraction uses CPU sbatch.
# Usage: bash setup_sema.sh WORK_ROOT EXACT_NATIVE_TAR
set -euo pipefail
W=${1:?work root required}
SOURCE=${2:?exact 5a45512 git archive required}
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ -n ${SLURM_JOB_ID:-} ]]; then
    echo 'Run setup on a login node, never a compute node.' >&2
    exit 2
fi
if [[ -e "$W/envs/sema" ]]; then
    echo "Refusing to overwrite $W/envs/sema" >&2
    exit 2
fi
mkdir -p "$W/d/preparation" "$W/data/sema/archives" "$W/hf_cache" "$W/torch_cache"
export UV_CACHE_DIR="$W/uv-cache-sema"
export HF_HOME="$W/hf_cache" TORCH_HOME="$W/torch_cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv venv --python /usr/bin/python3.11 "$W/envs/sema"
uv pip install --python "$W/envs/sema/bin/python" \
    'torch==2.0.0' 'torchvision==0.15.1' 'timm==0.9.8' 'numpy==1.24.3' \
    scipy tqdm easydict ftfy gdown 'huggingface_hub<1'
# The resolver is CPU-only and does not download or instantiate on the login node.
sbatch --wait --parsable --output="$W/d/preparation/resolve-%j.log" \
    "$HERE/sema_prepare.sbatch" "$W" "$HERE/prepare_sema_assets.py" resolve "$SOURCE"
"$W/envs/sema/bin/python" "$HERE/prepare_sema_assets.py" \
    --work-root "$W" --phase download --source-archive "$SOURCE"
# Missing downloads are recorded individually; independent assets still prepare.
sbatch --parsable --output="$W/d/preparation/prepare-%j.log" \
    "$HERE/sema_prepare.sbatch" "$W" "$HERE/prepare_sema_assets.py" prepare "$SOURCE"
