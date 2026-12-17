#!/bin/bash
# Wait for each controller record before expiry; preserve every native stage checkpoint.
set -euo pipefail
e=${1:?local evidence directory containing remote-root.txt}
r=$(cat "$e/remote-root.txt")
[[ $r =~ ^/scratch2/faransansj/full-warm-lr1e3-[A-Za-z0-9.-]+$ ]]
ssh=(ssh -o BatchMode=yes Yonsei-DC1)
scp=(scp -q -o BatchMode=yes)
mkdir -p "$e/receipts" "$e/runtime" "$e/logs"
"${scp[@]}" "Yonsei-DC1:$r/native-jobs.tsv" "Yonsei-DC1:$r/launch.sha256" "$e/"
for file in train.py native.sbatch validate_cw.py certify.py; do "${scp[@]}" "Yonsei-DC1:$r/$file" "$e/runtime/"; done
(cd "$e/runtime"; sha256sum -c ../launch.sha256)
w=/scratch2/faransansj/ours-improvements-20261120/a
t=/scratch2/faransansj/ours-campaign-20261112/repo/scripts/yonsei_dc1/ours
mkdir -p "$e/frozen-runtime"
"${scp[@]}" "Yonsei-DC1:$w/sources/nextqa/VL-T5/src/previous_qv.py" "Yonsei-DC1:$w/sources/nextqa/VL-T5/src/ours_trainer.py" "Yonsei-DC1:$w/sources/nextqa/VL-T5/nextqa/nextqa_ours.py" "Yonsei-DC1:$t/ours_protocol.py" "Yonsei-DC1:$t/run_ours_vlt5.py" "Yonsei-DC1:$t/reload_ours_vlt5.py" "Yonsei-DC1:$t/summarize_ours_vlt5.py" "$e/frozen-runtime/"
"${ssh[@]}" "cat '$w/readiness-nextqa.json'" | gzip -n > "$e/frozen-runtime/readiness-nextqa.json.gz"
(cd "$e/frozen-runtime"; sha256sum *.py *.gz) > "$e/frozen-runtime.sha256"
pids=()
while read -r role job; do
  [[ $job =~ ^[0-9]+$ && $role =~ ^(train|reload|cw|summary|certificate)$ ]]
  (
    "${ssh[@]}" "set -e; while :; do x=\$(scontrol show job -o '$job'); case \"\$x\" in *'JobState=COMPLETED '*|*'JobState=FAILED '*|*'JobState=CANCELLED '*|*'JobState=TIMEOUT '*|*'JobState=OUT_OF_MEMORY '*|*'JobState=NODE_FAIL '*|*'JobState=PREEMPTED '*) printf '%s\\n' \"\$x\"; break;; esac; sleep 30; done" > "$e/receipts/$role-$job.txt"
    logrole=$role; [[ $role != certificate ]] || logrole=cert
    "${ssh[@]}" "cat '$r/logs/warmLR-$logrole-$job.log'" | gzip -n > "$e/logs/$role-$job.log.gz"
    grep -q 'JobState=COMPLETED ' "$e/receipts/$role-$job.txt" && grep -q 'ExitCode=0:0 ' "$e/receipts/$role-$job.txt" || { echo "FAILED $role $job"; exit 1; }
    case $role in
      train) data='runs/A-NQA-STD/provenance.json runs/A-NQA-STD/controls.json runs/A-NQA-STD/snap';;
      reload) data='runs/A-NQA-STD-reload/reload.json runs/A-NQA-STD-reload/provenance.json';;
      cw) data='cw-validation/validation.json';;
      summary) data=summary-A-NQA-STD.json;;
      certificate) data=native-certificate.json;;
    esac
    "${ssh[@]}" "cd '$r' && tar -cf - $data" | tar -xf - -C "$e"
    echo "RECEIVED $role $job"
  ) &
  pids+=("$!")
done < "$e/native-jobs.tsv"
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
