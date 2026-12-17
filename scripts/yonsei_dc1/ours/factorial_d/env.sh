# shellcheck shell=bash
I=/scratch2/faransansj/ours-improvements-20261120/d
PY="$W/envs/sema/bin/python"
site="$W/envs/sema/lib/python3.11/site-packages"; libraries="$site/torch/lib"
for dir in "$site"/nvidia/*/lib; do libraries+=":$dir"; done
export LD_LIBRARY_PATH="$libraries:${LD_LIBRARY_PATH:-}" PATH="$HOME/.local/bin:$PATH"
export SEMA_DATA_ROOT="$W/data/sema" PYTHONPATH="$W/src/sema:$W/repo:$I/code:$W/repo/scripts/yonsei_dc1/ours"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HOME="$N/cache/hf" TORCH_HOME="$N/cache/torch" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
# Verify the imported adaptive implementation before any Python is started.
(cd "$I"; sha256sum --quiet -c code.sha256)
