#!/usr/bin/env bash
# S12a-quad-upload — local, user-authenticated transfer only; no server patch or training
set -euo pipefail
LOG="NOT_CREATED (preflight)"
trap 'rc=$?; echo "LOG: $LOG"; echo "DONE S12a exit=$rc"' EXIT
if [ "$(hostname)" = "user-G5500-V7" ]; then
  echo "WRONG_MACHINE: 로컬 PC 터미널에서 실행하세요."
  exit 2
fi
if [ ! -t 0 ]; then
  echo "INTERACTIVE_TERMINAL_REQUIRED: 로컬 터미널에서 직접 실행하세요."
  exit 4
fi
ROOT=/home/midori/Projects/CLMoE-VQE
STAGE=$(mktemp -d "$ROOT/artifacts/sclab3/quad-paper-upload-XXXXXX")
LOG="$STAGE/S12a-quad-upload-$(date +%Y%m%d-%H%M%S).log"
REMOTE="/home/user/midori/src/tools/$(basename "$STAGE")"
echo "LOCAL_STAGE: $STAGE" | tee "$LOG"
cp -f "$ROOT/patches/quad-14b1feb/0003-paper-attention.patch" "$STAGE/0003-paper-attention.patch"
cp -f "$ROOT/scripts/sclab3/check_quad_attention.py" "$STAGE/check_quad_attention.py"
printf '%s\n' \
  'fb4d53cce82ee2767e645b395a5e7c7c5e8793e4b2667205759a801df0a11343  0003-paper-attention.patch' \
  '4521b22d56f52057dbed6e6ac95ea2fc542480489ceeac154c9c48ef0fcbbd6d  check_quad_attention.py' \
  > "$STAGE/SHA256SUMS"
(cd "$STAGE" && sha256sum -c SHA256SUMS) 2>&1 | tee -a "$LOG"
echo "서버 비밀번호는 로컬 인증 프롬프트에만 입력하세요." | tee -a "$LOG"
# Batch commands abort on mkdir/put failure; BatchMode=no permits the user's password prompt.
sftp -o BatchMode=no -o NumberOfPasswordPrompts=1 -o ConnectTimeout=15 -b - \
  user@165.132.172.62 <<SFTP 2>&1 | tee -a "$LOG"
mkdir "$REMOTE"
put "$STAGE/0003-paper-attention.patch" "$REMOTE/0003-paper-attention.patch"
put "$STAGE/check_quad_attention.py" "$REMOTE/check_quad_attention.py"
put "$STAGE/SHA256SUMS" "$REMOTE/SHA256SUMS"
ls -l "$REMOTE"
bye
SFTP
printf 'REMOTE_UPLOAD: %s\n' "$REMOTE" | tee -a "$LOG"
echo "UPLOAD_ONLY: 서버 checksum 확인·patch 적용·검증·학습은 아직 실행하지 않았습니다." | tee -a "$LOG"
