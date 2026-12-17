#!/usr/bin/env bash
# One authorized treatment. Rerunning after an ambiguous submission never calls sbatch again.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd); repo=$(cd "$src/../../../.." && pwd)
e=$repo/artifacts/yonsei-dc1/vqa-rank16-20261201; cd "$e"
host=${1:-Yonsei-DC1}; [[ $host == Yonsei-DC1 || $host == Yonsei-DC2 ]]
[[ ! -e migrated-to-sclab3.json ]] || { echo 'Admission retired: this run moved to SCLAB3. Nothing submitted.' >&2; exit 73; }
r=/scratch2/faransansj/vqa-rank16-20261201
opts=(-o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 -o ServerAliveInterval=45 -o ServerAliveCountMax=4)
if [[ ${2:-} == --mux ]]; then opts+=(-o ProxyCommand=false); ssh "${opts[@]}" -O check "$host"; fi
exec 9>admit.lock; flock -n 9 || { echo 'Another admission owns this experiment.' >&2; exit 73; }
[[ ! -e admission-claimed ]] || { echo 'Already claimed. Reconcile native-jobs.tsv or reattach via receive.sh; never resubmit.' >&2; exit 73; }
sha256sum -c upload.sha256
ssh "${opts[@]}" "$host" 'set -eu; test "$(id -un)" = faransansj; test -d /scratch2/faransansj; command -v sbatch; hostname'
mkdir admission-claimed; date -Iseconds > admission-claimed/time; printf '%s\n' "$host" > admission-host.txt
# Fixed remote identity + atomic mkdir covers concurrent admissions even on different workstations.
h=$(cut -d' ' -f1 upload.sha256); [[ $h =~ ^[[:xdigit:]]{64}$ ]]
ssh "${opts[@]}" "$host" "set -eu; umask 077; mkdir '$r'; cd '$r'; cat > launch.tar.gz; echo '$h  launch.tar.gz' | sha256sum -c -; tar -xzf launch.tar.gz; exec bash runtime/cluster-submit.sh" < launch.tar.gz | tee submission.log
ssh "${opts[@]}" "$host" "cat '$r/native-jobs.tsv'" > native-jobs.tsv
[[ $(wc -l < native-jobs.tsv) -eq 6 ]]; printf '%s\n' "$r" > remote-root.txt
systemd-run --user --unit=clmoe-vqa-rank16-receive-20261201 --property=RuntimeMaxSec=8d --working-directory="$repo" "$(command -v bash)" "$src/receive.sh" "$host" "${2:-}"
