#!/usr/bin/env bash
# S13d-scot-smoke-upload — new payload directory only; no GPU jobs or environment changes
set -euo pipefail
LOG="NOT_CREATED (preflight)"
trap 'rc=$?; echo "LOG: $LOG"; echo "DONE S13d exit=$rc"' EXIT
if [ "$(hostname)" = "user-G5500-V7" ]; then
  echo "WRONG_MACHINE: 로컬 PC 터미널에서 실행하세요."
  exit 2
fi
if [ ! -t 0 ]; then
  echo "INTERACTIVE_TERMINAL_REQUIRED: 로컬 터미널에서 직접 실행하세요."
  exit 4
fi
ROOT=/home/midori/Projects/CLMoE-VQE
STAGE=$(mktemp -d "$ROOT/artifacts/sclab3/scot-smoke-upload-XXXXXX")
LOG="$STAGE/S13d-scot-smoke-upload-$(date +%Y%m%d-%H%M%S).log"
REMOTE="/home/user/midori/src/tools/$(basename "$STAGE")"
echo "LOCAL_STAGE: $STAGE" | tee "$LOG"
cp -f "$ROOT/scripts/sclab3/launch_scot_smoke.py" "$STAGE/launch_scot_smoke.py"
cp -f "$ROOT/scripts/sclab3/status_scot_smoke.py" "$STAGE/status_scot_smoke.py"
printf '%s\n' \
  '2b82c92182bed324b47bc55beade76b32cd71e932f732628f0b6bf866a58f832  launch_scot_smoke.py' \
  'f893cc6b44eb09215d84337fd8a3e664f1e4d4848c07550d975764fcacd52f00  status_scot_smoke.py' \
  > "$STAGE/SHA256SUMS"
(cd "$STAGE" && sha256sum -c SHA256SUMS && printf '%s\n' \
  'd21b030ff94e566655b344b59789969419d2f171acca5cf267b6db2af0a62454  SHA256SUMS' | sha256sum -c -) 2>&1 | tee -a "$LOG"
echo "서버 비밀번호는 로컬 인증 프롬프트에만 입력하세요." | tee -a "$LOG"
sftp -o BatchMode=no -o NumberOfPasswordPrompts=1 -o ConnectTimeout=15 -b - \
  user@165.132.172.62 <<SFTP 2>&1 | tee -a "$LOG"
mkdir "$REMOTE"
put "$STAGE/launch_scot_smoke.py" "$REMOTE/launch_scot_smoke.py"
put "$STAGE/status_scot_smoke.py" "$REMOTE/status_scot_smoke.py"
put "$STAGE/SHA256SUMS" "$REMOTE/SHA256SUMS"
ls -l "$REMOTE"
bye
SFTP
printf 'REMOTE_UPLOAD: %s\n' "$REMOTE" | tee -a "$LOG"
echo 'MANIFEST_SHA256: d21b030ff94e566655b344b59789969419d2f171acca5cf267b6db2af0a62454' | tee -a "$LOG"
echo "UPLOAD_ONLY: GPU 학습·환경 변경은 아직 실행하지 않았습니다." | tee -a "$LOG"
