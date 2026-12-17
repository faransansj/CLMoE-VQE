#!/usr/bin/env bash
# Run from the administrator's local terminal, never from the server or an agent.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
mode=${1:-install}
case "$#:$mode" in 0:install|1:--check-package|1:--add-storage-report) ;; *) echo 'Usage: bash install_restricted_service.sh [--check-package | --add-storage-report]' >&2; exit 2 ;; esac
umask 077
stage=$(mktemp -d)
master=$stage/master
admin=user@165.132.172.62
key=$HOME/.ssh/sclab3_scot
cleanup() {
  if [[ -S $master ]]; then ssh -S "$master" -O exit "$admin" >/dev/null 2>&1 || :; fi
  rm -rf -- "$stage"
}
trap cleanup EXIT
cd "$root"
if [[ $mode != --add-storage-report ]]; then
  mkdir -p "$stage/files/"{restricted,tools}
  for file in scripts/sclab3/restricted/*; do
    case $file in *.sh|*.py) install -m 0644 "$file" "$stage/files/restricted/" ;; esac
  done
  for module in prepare_scot_protocol_assets run_scot_protocol reload_scot_protocol run_scot_initialization_control scot_ablation scot_protocol diagnose_scot_predictions; do
    install -m 0644 "scripts/yonsei_dc1/$module.py" "$stage/files/tools/"
  done
  install -m 0644 scripts/sclab3/scot_amp_audit.py "$stage/files/tools/"
  install -m 0644 artifacts/yonsei-dc1/scot-remaining/nextqa-readiness-2692481.json "$stage/files/reference.json"
  install -m 0644 artifacts/sclab3/scot-dc1-download-rju88hry/bundle/public/manifest.json "$stage/files/manifest.json"
  install -m 0644 artifacts/sclab3/scot-dc1-eval-download-ot_4qs1e/bundle/provenance/public/runtime-packages.json "$stage/files/"
  install -m 0644 patches/scot-99ced52/0006-nextqa-execution.patch "$stage/files/"
  # Reviewed control-plane-only revisions: no change to packages, data, or worker.
  cat > "$stage/files/bundle-upgrades.sha256" <<'UPGRADES'
b10d048b739064981549624df5194f8e6ef85ad68ed6e92e8e8691140b1b8d51 197f516a96bd7e8c3bc6df81e92af1c7cdc1e5deb017c496da16f6ddf26e260e
08f456d1766573dc1b83da0a598d672dd7e1e3ea4e01c5f304698c7f03551c1b 197f516a96bd7e8c3bc6df81e92af1c7cdc1e5deb017c496da16f6ddf26e260e
0c538926d74141b12155812e7b9c2a53156a44acef18a5b56d351cfff7550a2f 197f516a96bd7e8c3bc6df81e92af1c7cdc1e5deb017c496da16f6ddf26e260e
UPGRADES
  (cd "$stage/files" && tar -czf "$stage/package.tgz" restricted tools reference.json manifest.json runtime-packages.json bundle-upgrades.sha256 0006-nextqa-execution.patch)
  digest=$(sha256sum "$stage/package.tgz" | cut -d' ' -f1)
fi
if [[ $mode == --check-package ]]; then
  tar -tzf "$stage/package.tgz"
  (export LC_ALL=C; cd "$stage/files"; printf 'BUNDLE_ID: '; sha256sum restricted/* tools/* reference.json manifest.json runtime-packages.json *.patch | sha256sum | cut -d' ' -f1)
  echo "PACKAGE_OK: $digest"; exit
fi
[[ $(hostname -s) != user-G5500-V7 && -t 0 && -t 1 ]] || { echo 'Run in the administrator’s LOCAL interactive terminal.' >&2; exit 2; }
[[ -r $key && -r $key.pub ]] || { echo "Missing existing restricted identity: $key" >&2; exit 2; }
[[ $(ssh-keygen -lf "$key.pub" | awk '{print $2}') == SHA256:mA1VIeMpax9OM0EiQIParjFq7cWWOHeJmEJDgGSdzwg ]] || { echo 'Unexpected operator public key' >&2; exit 2; }
if ! ssh-add -T "$key.pub" >/dev/null 2>&1 && ! ssh-keygen -y -P '' -f "$key" >/dev/null 2>&1; then
  [[ -S ${SSH_AUTH_SOCK:-} ]] || { echo 'Encrypted operator key: run from a terminal with your local SSH agent.' >&2; exit 2; }
  ssh-add -t 8h "$key"
fi
# Separate admin and operator transports. Never forward either agent to the host.
ssh -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ControlPersist=no -o ConnectTimeout=15 -M -S "$master" -fN "$admin"
admin_ssh=(ssh -o ForwardAgent=no -o BatchMode=yes -o StrictHostKeyChecking=yes -S "$master" "$admin")
# Authenticate the storage bootstrap from local bytes before staging anything. Never
# execute an uploaded program as root through the shared, non-sticky /data parent.
quote_bootstrap() {
  python3 -c 'import pathlib,shlex,sys; print(shlex.quote(pathlib.Path(sys.argv[1]).read_text()))' "$1"
}
operator=(ssh -T -n -i "$key" -o BatchMode=yes -o IdentitiesOnly=yes -o PreferredAuthentications=publickey -o ControlMaster=no -o ControlPath=none -o ClearAllForwardings=yes -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ForwardX11=no scot-runner@165.132.172.62)
if [[ $mode == --add-storage-report ]]; then
  # Deliver reviewed local bytes directly; never run scripts from shared /data as root.
  enable=$(quote_bootstrap scripts/sclab3/enable_storage_report.py)
  report=$(base64 -w0 scripts/sclab3/storage_report.py)
  gate=$(base64 -w0 scripts/sclab3/restricted/login-gate.sh)
  ssh -tt -S "$master" -o BatchMode=yes -o ForwardAgent=no "$admin" \
    "cd / && sudo -- /usr/bin/python3 -ISB -c $enable '$report' '$gate'"
  "${operator[@]}" storage-report | python3 -ISB -c '
import json, sys
r = json.load(sys.stdin)
expected = {run + "/" + variant + "/snap" for run in (
    "scot-dual-smoke-20261102-090930-lzxb92bc", "scot-dual-amp-smoke-20261102-183711-dflye373"
) for variant in ("paper", "public")}
if set(r["directories"]) != expected or type(r["available_bytes"]) != int:
    sys.exit("unexpected storage report")
for path, rows in sorted(r["directories"].items()):
    print(f"{path}: {len(rows)} checkpoint files")
'
  if denied=$("${operator[@]}" 'storage-report /data' 2>&1); then
    echo 'UNSAFE: storage-report accepted a path' >&2; exit 1
  else rc=$?; fi
  [[ $rc == 1 && $denied == *'DENIED:'* ]] || { echo 'Argument refusal not verified' >&2; exit 1; }
  "${operator[@]}" status
  echo 'SCLAB3_STORAGE_REPORT_READY'
  exit
fi
pin=$(quote_bootstrap scripts/sclab3/restricted/pin_storage.py)
ssh -tt -S "$master" -o BatchMode=yes -o ForwardAgent=no "$admin" "cd / && sudo -- /usr/bin/python3 -I -c $pin"
remote=$("${admin_ssh[@]}" '/usr/bin/python3 -I -' <<'PY'
import os, socket, stat, subprocess, tempfile
from pathlib import Path
root = Path('/run/scot-native-storage')
mnt = subprocess.check_output(['findmnt','-n','-o','TARGET,FSTYPE','-T',root], text=True).split()
s = root.lstat()
if (socket.gethostname() != 'user-G5500-V7' or root.resolve(strict=True) != root
        or mnt != [str(root),'ext4'] or not stat.S_ISDIR(s.st_mode)
        or s.st_uid != os.geteuid() or stat.S_IMODE(s.st_mode) != 0o700):
    raise SystemExit('Private storage bind missing or unsafe; not staging')
print(tempfile.mkdtemp(prefix='scot-service-install-', dir=root))
PY
)
[[ $remote =~ ^/run/scot-native-storage/scot-service-install-[a-zA-Z0-9_]{8}$ ]]
echo "관리자 설치 기록: $remote"
"${admin_ssh[@]}" "set -eu; cd '$remote'; umask 077; cat > package.tgz; echo '$digest  package.tgz' | sha256sum -c -; tar --no-same-owner -xzf package.tgz" < "$stage/package.tgz"
# Pin the privileged bootstrap to LOCAL bytes, not a script on a shared filesystem.
# sudo reads from the administrator's TTY. Do not capture or log prompts/input.
bootstrap=$(quote_bootstrap scripts/sclab3/restricted/root_stage.py)
ssh -tt -S "$master" -o BatchMode=yes -o ForwardAgent=no "$admin" "cd '$remote' && /usr/bin/env -i PATH=/usr/sbin:/usr/bin:/sbin:/bin LC_ALL=C /bin/bash restricted/install-host.sh && cd / && sudo -- /usr/bin/python3 -I -c $bootstrap '$remote/package.tgz' '$digest'"
status=$("${operator[@]}" status)
printf '%s\n' "$status"
for fold in G{0..4}; do grep -q "^$fold " <<<"$status" || { echo "Missing fold status: $fold" >&2; exit 1; }; done
if denied=$("${operator[@]}" id 2>&1); then echo 'UNSAFE: id was accepted.' >&2; exit 1; else rc=$?; fi
[[ $rc == 1 && $denied == *'DENIED:'* ]] || { printf 'Command refusal NOT verified (%s): %s\n' "$rc" "$denied" >&2; exit 1; }
echo 'SCLAB3_RESTRICTED_READY: status / logs G0..G4 / start-fold G0..G4. No fold was started.'
