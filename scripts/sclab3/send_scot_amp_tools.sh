#!/usr/bin/env bash
# S13j-scot-amp-upload — new tools directory only; no probe or training execution
set -euo pipefail
LOG="NOT_CREATED (preflight)"
trap 'rc=$?; echo "LOG: $LOG"; echo "DONE S13j exit=$rc"' EXIT
if [ "$(hostname)" = "user-G5500-V7" ]; then
  echo "WRONG_MACHINE: 로컬 PC 터미널에서 실행하세요."
  exit 2
fi
if [ ! -t 0 ]; then
  echo "INTERACTIVE_TERMINAL_REQUIRED: 로컬 터미널에서 직접 실행하세요."
  exit 4
fi
ROOT=/home/midori/Projects/CLMoE-VQE
STAGE=$(mktemp -d "$ROOT/artifacts/sclab3/scot-amp-upload-XXXXXX")
LOG="$STAGE/S13j-scot-amp-upload-$(date +%Y%m%d-%H%M%S).log"
REMOTE="/home/user/midori/src/tools/$(basename "$STAGE")"
echo "LOCAL_STAGE: $STAGE" | tee "$LOG"
for name in launch_scot_amp.py status_scot_amp.py scot_amp_audit.py; do
  cp -f "$ROOT/scripts/sclab3/$name" "$STAGE/$name"
done
cp -f "$ROOT/patches/scot-99ced52/0003-amp-update.patch" "$STAGE/0003-amp-update.patch"
printf '%s\n' \
  'cddd67478f1a14a749e455569a83611fd8b3441371ac8e33d9993b8a8e9f26e2  launch_scot_amp.py' \
  '42446f51333080c1e67e62bf5b1e987173e7fdec663bf6ab48b10867e67b3055  status_scot_amp.py' \
  '544a6f8271f2a0fc2511dcf4a19b51203c99b515fcd2578bccf0d1fb3861fb6f  scot_amp_audit.py' \
  '0d0f79f3946b76057dc6607fd04cf56d220edb8d8d1dc9cddb1f4e3e111dc7f5  0003-amp-update.patch' \
  > "$STAGE/SHA256SUMS"
(cd "$STAGE" && sha256sum -c SHA256SUMS && printf '%s\n' \
  '41ec4689cee314ba6b2fa4c2325c675e9cce988f57db4d4bb0ff3e1f4844221b  SHA256SUMS' | sha256sum -c -) 2>&1 | tee -a "$LOG"
echo "서버 비밀번호는 로컬 인증 프롬프트에만 입력하세요." | tee -a "$LOG"
sftp -v -o BatchMode=no -o PreferredAuthentications=password -o PubkeyAuthentication=no \
  -o NumberOfPasswordPrompts=1 -o ConnectTimeout=15 -b - \
  user@165.132.172.62 <<SFTP 2>&1 | tee -a "$LOG"
mkdir "$REMOTE"
put "$STAGE/launch_scot_amp.py" "$REMOTE/launch_scot_amp.py"
put "$STAGE/status_scot_amp.py" "$REMOTE/status_scot_amp.py"
put "$STAGE/scot_amp_audit.py" "$REMOTE/scot_amp_audit.py"
put "$STAGE/0003-amp-update.patch" "$REMOTE/0003-amp-update.patch"
put "$STAGE/SHA256SUMS" "$REMOTE/SHA256SUMS"
ls -l "$REMOTE"
bye
SFTP
printf 'REMOTE_UPLOAD: %s\n' "$REMOTE" | tee -a "$LOG"
echo 'MANIFEST_SHA256: 41ec4689cee314ba6b2fa4c2325c675e9cce988f57db4d4bb0ff3e1f4844221b' | tee -a "$LOG"
echo "UPLOAD_ONLY: 원본 AMP 계측·수정 smoke·환경 변경은 아직 실행하지 않았습니다." | tee -a "$LOG"
