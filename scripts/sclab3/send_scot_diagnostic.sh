#!/usr/bin/env bash
# S13h-scot-diagnostic-upload — new tools directory only; no diagnostic or training execution
set -euo pipefail
LOG="NOT_CREATED (preflight)"
trap 'rc=$?; echo "LOG: $LOG"; echo "DONE S13h exit=$rc"' EXIT
if [ "$(hostname)" = "user-G5500-V7" ]; then
  echo "WRONG_MACHINE: 로컬 PC 터미널에서 실행하세요."
  exit 2
fi
if [ ! -t 0 ]; then
  echo "INTERACTIVE_TERMINAL_REQUIRED: 로컬 터미널에서 직접 실행하세요."
  exit 4
fi
ROOT=/home/midori/Projects/CLMoE-VQE
STAGE=$(mktemp -d "$ROOT/artifacts/sclab3/scot-diagnostic-upload-XXXXXX")
LOG="$STAGE/S13h-scot-diagnostic-upload-$(date +%Y%m%d-%H%M%S).log"
REMOTE="/home/user/midori/src/tools/$(basename "$STAGE")"
echo "LOCAL_STAGE: $STAGE" | tee "$LOG"
cp -f "$ROOT/scripts/sclab3/diagnose_scot_smoke.py" "$STAGE/diagnose_scot_smoke.py"
printf '%s\n' \
  '4020811cd426c97471affdc948dc321617f84840014e9f8a0c468224a701f822  diagnose_scot_smoke.py' \
  > "$STAGE/SHA256SUMS"
(cd "$STAGE" && sha256sum -c SHA256SUMS && printf '%s\n' \
  '77b3c403973a2345df509c4879b6fd666b16c46d9a7183d20b786bec78c297e3  SHA256SUMS' | sha256sum -c -) 2>&1 | tee -a "$LOG"
echo "서버 비밀번호는 로컬 인증 프롬프트에만 입력하세요." | tee -a "$LOG"
sftp -v -o BatchMode=no -o PreferredAuthentications=password -o PubkeyAuthentication=no \
  -o NumberOfPasswordPrompts=1 -o ConnectTimeout=15 -b - \
  user@165.132.172.62 <<SFTP 2>&1 | tee -a "$LOG"
mkdir "$REMOTE"
put "$STAGE/diagnose_scot_smoke.py" "$REMOTE/diagnose_scot_smoke.py"
put "$STAGE/SHA256SUMS" "$REMOTE/SHA256SUMS"
ls -l "$REMOTE"
bye
SFTP
printf 'REMOTE_UPLOAD: %s\n' "$REMOTE" | tee -a "$LOG"
echo 'MANIFEST_SHA256: 77b3c403973a2345df509c4879b6fd666b16c46d9a7183d20b786bec78c297e3' | tee -a "$LOG"
echo "UPLOAD_ONLY: CPU 진단·GPU 학습·환경 변경은 아직 실행하지 않았습니다." | tee -a "$LOG"
