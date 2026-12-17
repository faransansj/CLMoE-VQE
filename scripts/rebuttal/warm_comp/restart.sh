#!/usr/bin/env bash
# Run locally by the SCLAB3 operator. The assignment is indices 1..5, not any five idle GPUs.
set -euo pipefail
cd -- "$(dirname -- "$0")/../../.."
code=scripts/rebuttal/warm_comp
base=results/rebuttal_experiments/task1a_warm_comp
host=user@165.132.172.62
ssh_opts=(-T -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ClearAllForwardings=yes -o ControlPath=none)
case $#:${1:-} in
  0:)
    # Preserve stage.sh's diagnostics and use only the ID from a successful stage.
    output=$(bash "$code/stage.sh" | tee /dev/stderr)
    id=$(awk '/^Attempt ID: / {print $3}' <<< "$output");;
  2:resume|2:log) id=$2;;
  *) echo "Usage: bash $code/restart.sh [resume ID | log ID]" >&2; exit 2;;
esac
[[ $id =~ ^warm6666-[0-9]{8}T[0-9]{6}Z$ ]] || { echo 'Invalid staged attempt ID' >&2; exit 2; }
if [[ ${1:-} == log ]]; then
  exec ssh "${ssh_opts[@]}" "$host" "tail -n 40 /data/midori/$base/$id/supervisor.log"
fi
# On resume, require this checkout's CPU receipt and exact corrected staged sources.
read_hashes=$(python3 - "$code" "$base/input-checks/$id/cpu-asset-check.json" "$id" <<'PY'
import hashlib, json, sys
from pathlib import Path
code, receipt, attempt = sys.argv[1:]
r = json.loads(Path(receipt).read_text())
hashes = {f: hashlib.sha256((Path(code)/f).read_bytes()).hexdigest() for f in ('run.py', 'science.py')}
if (r['attempt'], r['scope'], r['method'], r['kind'], r['program_sha256']) != (
        attempt, 'task1a_warm_comp', 'warm_qv', 'input_check_only', hashes):
    sys.exit('Refusing stale stage or mismatched 1A input check')
print(*hashes.values())
PY
)
read -r run_sha science_sha <<< "$read_hashes"
printf 'If pre-launch admission blocks, keep this ID; once resolved run:\n  bash %s/restart.sh resume %s\n' "$code" "$id"
ssh "${ssh_opts[@]}" "$host" "bash -s -- $id $run_sha $science_sha" <<'REMOTE'
set -euo pipefail; umask 077
id=$1; cd /data/midori
[[ $(hostname -s) == user-G5500-V7 && $(id -un) == user && $EUID != 0 ]] || { echo 'Wrong host/account' >&2; exit 1; }
code=$PWD/rebuttal-code-$id
root=$PWD/results/rebuttal_experiments/task1a_warm_comp/$id
py=$PWD/ours-xattn-o-comp-6666-v1/payload/python/bin/python3.10
entry=$code/run.py
[[ $(realpath -e "$code") == "$code" && $(realpath -m "$root") == "$root" ]] || exit 1
exec 9>>"$code/restart.lock"
flock -n 9 || { echo 'Concurrent admission; refusing a second launch' >&2; exit 1; }
[[ ! -e $root && ! -L $root ]] || { echo 'Attempt was already initialized. Preserve it; no relaunch.' >&2; exit 1; }
(cd "$code"; printf '%s  run.py\n%s  science.py\n' "$2" "$3" | sha256sum -c -)
unset PYTHONPATH PYTHONOPTIMIZE; export PYTHONNOUSERSITE=1
admit_log=$(mktemp "$code/prelaunch.XXXXXXXX")
printf 'Prelaunch record: %s\n' "$admit_log"
(cd "$code"; "$py" -B -u - "$id" <<'PY'
import csv, json, os, re, shutil, subprocess, sys
from pathlib import Path
import run
attempt = sys.argv[1]
run.dependencies(run.SEALED)
query = subprocess.check_output(['/usr/bin/nvidia-smi', '--query-gpu=index,name,uuid', '--format=csv,noheader'], text=True, timeout=25)
assigned = {}
for row in csv.reader(query.splitlines()):
    index, name, uuid = (v.strip() for v in row)
    i = int(index)
    if 1 <= i <= 5:
        if i in assigned or name not in ('L40S', 'NVIDIA L40S') or not re.fullmatch(r'GPU-[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}', uuid):
            sys.exit(f'Invalid assigned GPU mapping: {row}')
        assigned[i] = uuid
if len(assigned) != 5 or len(set(assigned.values())) != 5:
    sys.exit('Need five distinct assigned L40S at indices 1..5')
lines = ''.join(assigned[i] + '\n' for i in range(1,6))
mapping = Path('assigned-uuids')
if mapping.exists():
    if mapping.read_text() != lines:
        sys.exit('Live GPU assignment differs from original mapping; stopping')
else:
    with mapping.open('x') as f:
        f.write(lines)
for i in range(1,6):
    print(f'G{i-1}: index {i}, L40S, {assigned[i]}')
ram = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))) * 1024
disk = shutil.disk_usage('/data/midori').free
print(f'Available RAM: {ram} bytes; /data free: {disk} bytes')
if ram < 248*(1<<30) or disk < 32*(1<<30):
    sys.exit('Need 248 GiB available RAM and 32 GiB disk for five concurrent folds')
failed = False
for i in range(1,6):
    uuid = os.environ['CUDA_VISIBLE_DEVICES'] = assigned[i]
    try:
        admitted = run.admission(run.SEALED, uuid, attempt)
        print(f'G{i-1}:', json.dumps(admitted))
    except ValueError as ex:
        print(f'G{i-1} {uuid}: {ex}', file=sys.stderr)
        failed = True
if failed:
    sys.exit('No folds started. Only for a verified display-permission blocker: use the README administrator procedure for this ID; issue one receipt covering all independently assigned UUIDs together. Otherwise resolve the refusal; never bypass it.')
PY
) 2>&1 | tee "$admit_log"
mapfile -t devices < "$code/assigned-uuids"
command -v nohup setsid >/dev/null
"$py" -B "$entry" init --attempt "$id"
cp -- "$admit_log" "$root/prelaunch.log"
# Transfer no terminal, SSH descriptors or stdin to the supervisor. Wait every child,
# preserve any failure, and never aggregate a partial or mixed set of folds.
supervise() {
  set -euo pipefail
  local id=$1 root=$2 py=$3 entry=$4; shift 4
  local -a devices=("$@") pids=(); local i rc failed=0
  printf '%s\n' "$BASHPID" > "$root/supervisor.pid"
  for i in "${!devices[@]}"; do
    CUDA_VISIBLE_DEVICES=${devices[i]} "$py" -B -u "$entry" fold --attempt "$id" --fold "G$i" &
    pids+=("$!"); printf '%s G%d pid=%s uuid=%s\n' "$(date -Is)" "$i" "${pids[i]}" "${devices[i]}"
  done
  for i in "${!pids[@]}"; do
    rc=0; wait "${pids[i]}" || rc=$?
    printf '%s G%d exit=%d\n' "$(date -Is)" "$i" "$rc"
    if (( rc != 0 )) || [[ ! -f $root/G$i/fold.json ]]; then failed=1; fi
  done
  if (( failed )); then echo 'FAILED: preserving all folds; no retry or aggregate.'; return 1; fi
  "$py" -B "$entry" aggregate --attempt "$id"
  "$py" -B "$entry" verify --attempt "$id"
  echo 'VERIFIED: five-fold 1A aggregate'
}
nohup setsid bash -c "$(declare -f supervise); supervise \"\$@\"" _ "$id" "$root" "$py" "$entry" "${devices[@]}" \
  </dev/null >"$root/supervisor.log" 2>&1 9>&- &
for ((n=0; n<50; n++)); do [[ ! -s $root/supervisor.pid ]] || break; sleep 0.1; done
[[ -s $root/supervisor.pid ]] || { echo "No supervisor acknowledgment; inspect $root/supervisor.log; do not relaunch" >&2; exit 1; }
printf 'Supervisor PID %s; local monitoring:\n  bash scripts/rebuttal/warm_comp/follow.sh %s\n  bash scripts/rebuttal/warm_comp/restart.sh log %s\n' "$(cat "$root/supervisor.pid")" "$id" "$id"
REMOTE
