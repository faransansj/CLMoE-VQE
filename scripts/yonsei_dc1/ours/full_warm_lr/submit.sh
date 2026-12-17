#!/bin/bash
# Only for a separately authorized reproduction, never for verifying archived evidence.
set -euo pipefail
e=${1:?new local evidence directory}
[[ $e == artifacts/yonsei-dc1/* && ! -e $e ]]
s=$(cd "$(dirname "$0")" && pwd)
mkdir "$e"
r=$(ssh -o BatchMode=yes Yonsei-DC1 'mktemp -d /scratch2/faransansj/full-warm-lr1e3-XXXXXXXX')
printf '%s\n' "$r" > "$e/remote-root.txt"
scp -q -o BatchMode=yes "$s"/{train.py,native.sbatch,validate_cw.py,certify.py} "Yonsei-DC1:$r/"
ssh -o BatchMode=yes Yonsei-DC1 bash -s -- "$r" <<'REMOTE'
set -euo pipefail
cd "$1"
mkdir logs runs
sha256sum train.py native.sbatch validate_cw.py certify.py > launch.sha256
record() { [[ $2 =~ ^[0-9]+$ ]] && printf '%s\t%s\n' "$1" "$2" | tee -a native-jobs.tsv; }
submit=(sbatch --parsable --output=logs/%x-%j.log)
t=$("${submit[@]}" -J warmLR-train native.sbatch train); record train "$t"
r=$("${submit[@]}" --dependency=afterok:"$t" --kill-on-invalid-dep=yes -J warmLR-reload native.sbatch reload); record reload "$r"
v=$("${submit[@]}" --dependency=afterok:"$t" --kill-on-invalid-dep=yes -J warmLR-cw native.sbatch cw); record cw "$v"
cpu=("${submit[@]}" --account=ys_ms --partition=dell_cpu --qos=cpu_qos --cpus-per-task=2 --mem=16G --time=00:20:00 --kill-on-invalid-dep=yes)
py='export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1; exec /scratch2/faransansj/scot-continuation-20261103/venv-nextqa-20261104/bin/python -B'
s=$("${cpu[@]}" -J warmLR-summary --dependency=afterok:"$r" --wrap="$py /scratch2/faransansj/ours-campaign-20261112/repo/scripts/yonsei_dc1/ours/summarize_ours_vlt5.py --run \"\$PWD/runs/A-NQA-STD\" --reload \"\$PWD/runs/A-NQA-STD-reload/reload.json\" --output \"\$PWD/summary-A-NQA-STD.json\""); record summary "$s"
c=$("${cpu[@]}" -J warmLR-cert --dependency=afterok:"$s:$v" --wrap="$py certify.py"); record certificate "$c"
REMOTE
