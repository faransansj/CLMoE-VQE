#!/usr/bin/env bash
# Run from the checkout root. No previous experiment path is writable here.
set -euo pipefail
remote=/scratch2/faransansj/ours-improvements-20261120/a
local_evidence=artifacts/yonsei-dc1/improvements-20261120/a
source_evidence=artifacts/yonsei-dc1/ours-campaign
package=scripts/yonsei_dc1/ours/a_warm
ssh_opts=(-o BatchMode=yes)
mkdir -p "$(dirname "$local_evidence")"
mkdir "$local_evidence"
ssh "${ssh_opts[@]}" Yonsei-DC2 "set -e; mkdir -p '${remote%/*}'; mkdir '$remote'; mkdir '$remote'/{package,expected,logs,runs}"
scp "${ssh_opts[@]}" "$package"/{collect.py,prepare.py,preflight.py,previous_qv.py,submit.py,worker.sbatch,trainer.patch,launch.sh} "Yonsei-DC2:$remote/package/"
scp "${ssh_opts[@]}" "$source_evidence"/summary-{2757364,2757366,2757546,2757587,2757590,2757593,2757596,2757599,2758412,2758415,2758418,2758421,2758424,2758427}.json "Yonsei-DC2:$remote/expected/"
ssh "${ssh_opts[@]}" Yonsei-DC2 "cd '$remote' && sha256sum package/* expected/* && python3 -B package/submit.py" | tee "$local_evidence/launch.log"
scp "${ssh_opts[@]}" "Yonsei-DC2:$remote/submissions.json" "Yonsei-DC2:$remote/submission-ledger.jsonl" "$local_evidence/"
