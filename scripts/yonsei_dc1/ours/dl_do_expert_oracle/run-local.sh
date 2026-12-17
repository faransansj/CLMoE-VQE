#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../../.." && pwd -P)
script=$repo/scripts/yonsei_dc1/ours/dl_do_expert_oracle
asset=$repo/artifacts/sclab3/xattn-o-comp/payload
out=$repo/artifacts/yonsei-dc1/dl-do-expert-oracle-20261201/$(date -u +%Y%m%dT%H%M%SZ)-$$
mkdir "$out"
exec >"$out/run.log" 2>&1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$asset/site" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export LD_LIBRARY_PATH="/run/opengl-driver/lib:$(dirname "$(readlink -f "$(gcc -print-file-name=libstdc++.so.6)")"):$asset/python/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLCONFIGDIR="$out/cache/matplotlib" XDG_CACHE_HOME="$out/cache" NLTK_DATA="$asset/resources/nltk"
export TORCH_HOME="$out/cache/torch" HF_HOME="$out/cache/hf"
"$asset/python/bin/python" -B -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 -- "$script/diagnose.py" "$repo" "$out"
"$asset/python/bin/python" -B "$script/summarize.py" "$out"
