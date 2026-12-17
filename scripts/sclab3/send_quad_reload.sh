#!/usr/bin/env bash
# S12h-quad-reload-upload — local transfer only; no evaluation or training
set -euo pipefail
LOG="NOT_CREATED (preflight)"
trap 'rc=$?; echo "LOG: $LOG"; echo "DONE S12h exit=$rc"' EXIT
if [ "$(hostname)" = "user-G5500-V7" ]; then
  echo "WRONG_MACHINE: 로컬 PC 터미널에서 실행하세요."
  exit 2
fi
if [ ! -t 0 ]; then
  echo "INTERACTIVE_TERMINAL_REQUIRED: 로컬 터미널에서 직접 실행하세요."
  exit 4
fi
ROOT=/home/midori/Projects/CLMoE-VQE
STAGE=$(mktemp -d "$ROOT/artifacts/sclab3/quad-reload-upload-XXXXXX")
LOG="$STAGE/S12h-quad-reload-upload-$(date +%Y%m%d-%H%M%S).log"
REMOTE="/home/user/midori/src/tools/$(basename "$STAGE")"
echo "LOCAL_STAGE: $STAGE" | tee "$LOG"
cp -f "$ROOT/scripts/sclab3/check_quad_reload.py" "$STAGE/check_quad_reload.py"
printf '%s\n' \
  '4c12f311e54ec87040f3bdae6a7113d43fe8043959917265bf629f781932603f  check_quad_reload.py' \
  > "$STAGE/SHA256SUMS"
(cd "$STAGE" && sha256sum -c SHA256SUMS) 2>&1 | tee -a "$LOG"
echo "서버 비밀번호는 로컬 인증 프롬프트에만 입력하세요." | tee -a "$LOG"
sftp -o BatchMode=no -o NumberOfPasswordPrompts=1 -o ConnectTimeout=15 -b - \
  user@165.132.172.62 <<SFTP 2>&1 | tee -a "$LOG"
mkdir "$REMOTE"
put "$STAGE/check_quad_reload.py" "$REMOTE/check_quad_reload.py"
put "$STAGE/SHA256SUMS" "$REMOTE/SHA256SUMS"
ls -l "$REMOTE"
bye
SFTP
printf 'REMOTE_UPLOAD: %s\n' "$REMOTE" | tee -a "$LOG"
echo "UPLOAD_ONLY: 서버 checksum 확인·재평가·학습은 아직 실행하지 않았습니다." | tee -a "$LOG"
