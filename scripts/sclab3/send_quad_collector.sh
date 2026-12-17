#!/usr/bin/env bash
# S12n-quad-collector-upload — local transfer only; no training or collection yet
set -euo pipefail
LOG="NOT_CREATED (preflight)"
trap 'rc=$?; echo "LOG: $LOG"; echo "DONE S12n exit=$rc"' EXIT
if [ "$(hostname)" = "user-G5500-V7" ]; then
  echo "WRONG_MACHINE: 로컬 PC 터미널에서 실행하세요."
  exit 2
fi
if [ ! -t 0 ]; then
  echo "INTERACTIVE_TERMINAL_REQUIRED: 로컬 터미널에서 직접 실행하세요."
  exit 4
fi
ROOT=/home/midori/Projects/CLMoE-VQE
STAGE=$(mktemp -d "$ROOT/artifacts/sclab3/quad-collector-upload-XXXXXX")
LOG="$STAGE/S12n-quad-collector-upload-$(date +%Y%m%d-%H%M%S).log"
REMOTE="/home/user/midori/src/tools/$(basename "$STAGE")"
echo "LOCAL_STAGE: $STAGE" | tee "$LOG"
cp -f "$ROOT/scripts/sclab3/collect_quad_results.py" "$STAGE/collect_quad_results.py"
cp -f "$ROOT/scripts/sclab3/collect_er_results.py" "$STAGE/collect_er_results.py"
printf '%s\n' \
  '8c0f938d5d517ad98843a40c5f1b1ea6fb1cb6e4e947200ad72abb72ab591eff  collect_quad_results.py' \
  '1f1a9a96ad33a1ddec40b67eb5124ca55163692f48a91667d978aab97eb0fdd4  collect_er_results.py' \
  > "$STAGE/SHA256SUMS"
(cd "$STAGE" && sha256sum -c SHA256SUMS) 2>&1 | tee -a "$LOG"
echo "서버 비밀번호는 로컬 인증 프롬프트에만 입력하세요." | tee -a "$LOG"
sftp -o BatchMode=no -o NumberOfPasswordPrompts=1 -o ConnectTimeout=15 -b - \
  user@165.132.172.62 <<SFTP 2>&1 | tee -a "$LOG"
mkdir "$REMOTE"
put "$STAGE/collect_quad_results.py" "$REMOTE/collect_quad_results.py"
put "$STAGE/collect_er_results.py" "$REMOTE/collect_er_results.py"
put "$STAGE/SHA256SUMS" "$REMOTE/SHA256SUMS"
ls -l "$REMOTE"
bye
SFTP
printf 'REMOTE_UPLOAD: %s\n' "$REMOTE" | tee -a "$LOG"
echo "UPLOAD_ONLY: 서버 결과 묶음 생성·회수·학습은 아직 실행하지 않았습니다." | tee -a "$LOG"
