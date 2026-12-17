#!/usr/bin/env bash
# S13b-scot-upload — new payload directory only; no environment changes or training
set -euo pipefail
LOG="NOT_CREATED (preflight)"
trap 'rc=$?; echo "LOG: $LOG"; echo "DONE S13b exit=$rc"' EXIT
if [ "$(hostname)" = "user-G5500-V7" ]; then
  echo "WRONG_MACHINE: 로컬 PC 터미널에서 실행하세요."
  exit 2
fi
if [ ! -t 0 ]; then
  echo "INTERACTIVE_TERMINAL_REQUIRED: 로컬 터미널에서 직접 실행하세요."
  exit 4
fi
ROOT=/home/midori/Projects/CLMoE-VQE
STAGE=$(mktemp -d "$ROOT/artifacts/sclab3/scot-prepare-upload-XXXXXX")
LOG="$STAGE/S13b-scot-upload-$(date +%Y%m%d-%H%M%S).log"
REMOTE="/home/user/midori/src/tools/$(basename "$STAGE")"
echo "LOCAL_STAGE: $STAGE" | tee "$LOG"
cp -f "$ROOT/patches/scot-99ced52/0001-execution.patch" "$STAGE/0001-execution.patch"
cp -f "$ROOT/patches/scot-99ced52/0002-paper-consolidation.patch" "$STAGE/0002-paper-consolidation.patch"
cp -f "$ROOT/scripts/sclab3/check_scot.py" "$STAGE/check_scot.py"
cp -f "$ROOT/scripts/sclab3/prepare_scot.py" "$STAGE/prepare_scot.py"
printf '%s\n' \
  'dc6c14d3c66d960f79b2c1c3d2c7f774bd19d7be6e089243aa2df8d6bad8f283  0001-execution.patch' \
  'b58d8ab2be4b9ea94036117198ea05111921329548b710a6a9acdc303fb799e1  0002-paper-consolidation.patch' \
  '711626ea533aa25d618c6d5ef34eb14ac912a2b06645685574ecad8d82f3d60a  check_scot.py' \
  '0d55e1c3638f31e3f40c9fb0fc863e88d752ebcfc68c3f44b2302f9df66a3c03  prepare_scot.py' \
  > "$STAGE/SHA256SUMS"
(cd "$STAGE" && sha256sum -c SHA256SUMS && printf '%s\n' \
  '7bd7ee43da97fe49c40741e5b9821491cc5cfa756e80ef8e6bb792d37ee41a38  SHA256SUMS' | sha256sum -c -) 2>&1 | tee -a "$LOG"
echo "서버 비밀번호는 로컬 인증 프롬프트에만 입력하세요." | tee -a "$LOG"
sftp -o BatchMode=no -o NumberOfPasswordPrompts=1 -o ConnectTimeout=15 -b - \
  user@165.132.172.62 <<SFTP 2>&1 | tee -a "$LOG"
mkdir "$REMOTE"
put "$STAGE/0001-execution.patch" "$REMOTE/0001-execution.patch"
put "$STAGE/0002-paper-consolidation.patch" "$REMOTE/0002-paper-consolidation.patch"
put "$STAGE/check_scot.py" "$REMOTE/check_scot.py"
put "$STAGE/prepare_scot.py" "$REMOTE/prepare_scot.py"
put "$STAGE/SHA256SUMS" "$REMOTE/SHA256SUMS"
ls -l "$REMOTE"
bye
SFTP
printf 'REMOTE_UPLOAD: %s\n' "$REMOTE" | tee -a "$LOG"
echo 'MANIFEST_SHA256: 7bd7ee43da97fe49c40741e5b9821491cc5cfa756e80ef8e6bb792d37ee41a38' | tee -a "$LOG"
echo "UPLOAD_ONLY: 두 조건의 서버 준비·GPU 학습은 아직 실행하지 않았습니다." | tee -a "$LOG"
