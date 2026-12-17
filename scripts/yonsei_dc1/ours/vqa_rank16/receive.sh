#!/usr/bin/env bash
# Non-submitting reattachment. A single open authenticated SSH session waits on Slurm; no repeated SSH login.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd); repo=$(cd "$src/../../../.." && pwd)
e=$repo/artifacts/yonsei-dc1/vqa-rank16-20261201; cd "$e"
[[ ! -e received ]] || { echo 'Evidence already received'; exit 0; }
exec 9>receive.lock; flock -n 9 || exit 0
host=${1:-$(cat admission-host.txt)}; [[ $host == Yonsei-DC1 || $host == Yonsei-DC2 ]]
opts=(-o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 -o ServerAliveInterval=45 -o ServerAliveCountMax=4)
[[ ${2:-} != --mux ]] || opts+=(-o ProxyCommand=false)
ssh "${opts[@]}" "$host" bash -s 2>>receive.log <<'REMOTE' | (
set -euo pipefail
cd /scratch2/faransansj/vqa-rank16-20261201
[[ $(wc -l < native-jobs.tsv) -eq 6 ]]
ids=$(cut -f2 native-jobs.tsv | paste -sd,); bundle=$(awk '$1=="bundle" {print $2}' native-jobs.tsv)
export SLURM_CONF=$PWD/accounting.conf
limit=$((SECONDS + 7*86400))
while (( SECONDS < limit )); do
  status=$(sacct -X -nP -j "$bundle" -o 'JobID,State%60,ExitCode' || :)
  case "$status" in
    "$bundle|COMPLETED|0:0") break;;
    *'|FAILED|'*|*'|TIMEOUT|'*|*'|CANCELLED'*|*'|NODE_FAIL|'*|*'|OUT_OF_MEMORY|'*) echo "$status" >&2; exit 1;;
  esac
  sleep 180
done
(( SECONDS < limit )); test -s bundle.sha256
ledger=$(sacct -X -nP -j "$ids" -o 'JobID,JobName%50,State%60,ExitCode,Elapsed,NodeList,WorkDir%140')
[[ $(wc -l <<< "$ledger") -eq 6 ]]
cat bundle.sha256; printf '%s\n' "$ledger"; cat evidence.tar
REMOTE
  read -r h f; [[ $h =~ ^[[:xdigit:]]{64}$ && $f == evidence.tar ]]
  for ((i=0; i<6; ++i)); do IFS= read -r row; printf '%s\n' "$row"; done > terminal-accounting.tsv.tmp
  mv terminal-accounting.tsv.tmp terminal-accounting.tsv
  cat > evidence.tar.partial; echo "$h  evidence.tar.partial" | sha256sum -c -
  stage=$(mktemp -d "$e/.incoming-XXXXXXXX"); tar -xf evidence.tar.partial -C "$stage"
  cmp "$stage/launch.sha256" "$e/launch/launch.sha256"; (cd "$stage" && sha256sum --quiet -c launch.sha256)
  awk -F'|' -v r=/scratch2/faransansj/vqa-rank16-20261201 'NR==FNR{split($0,v,"\t");want[v[2]]=1;next} !($1 in want)||seen[$1]++||$7!=r{exit 1} END{if(length(seen)!=6)exit 1}' "$stage/native-jobs.tsv" terminal-accounting.tsv
  mv "$stage" received; mv evidence.tar.partial evidence.tar; printf '%s  evidence.tar\n' "$h" > received.sha256
  if [[ -f received/comparison.json ]] && awk -F'|' '$3!="COMPLETED"||$4!="0:0" {exit 1}' terminal-accounting.tsv; then echo 'Rank-16 comparison and all six terminal receipts received'; else echo 'Terminal failure; partial evidence retained' >&2; exit 1; fi
)
