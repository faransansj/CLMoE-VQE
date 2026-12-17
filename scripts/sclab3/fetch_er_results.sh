#!/usr/bin/env bash
# S11d-er-fetch — 로컬 PC에서 실행. 변경: 프로젝트 artifacts/에 결과 묶음·로그 생성
set -euo pipefail
LOG="NOT_CREATED (preflight)"
trap 'rc=$?; echo "LOG: $LOG"; echo "DONE S11d exit=$rc"' EXIT
HOST=$(hostname)
echo "HOST: $HOST"
echo "USER: $(whoami)"
if [ "$HOST" = "user-G5500-V7" ]; then
  echo "WRONG_MACHINE: SCLAB3 서버입니다. SSH에 연결되지 않은 로컬 PC 터미널에서 실행하세요."
  echo "파일 전송·변경 없음."
  exit 2
fi
ROOT=/home/midori/Projects/CLMoE-VQE
if [ ! -d "$ROOT" ]; then
  echo "LOCAL_PROJECT_NOT_FOUND: $ROOT"
  echo "전송하지 않았습니다. 이 출력과 실제 로컬 프로젝트 경로를 알려주세요."
  exit 3
fi
if [ ! -t 0 ]; then
  echo "INTERACTIVE_TERMINAL_REQUIRED: 비밀번호를 직접 입력할 로컬 터미널에서 실행하세요."
  exit 4
fi
mkdir -p "$ROOT/artifacts/sclab3"
DEST=$(mktemp -d "$ROOT/artifacts/sclab3/er-full-20261027-211948-591833-collect-XXXXXX")
LOG="$DEST/S11d-er-fetch-$(date +%Y%m%d-%H%M%S).log"
echo "LOCAL_DIR: $DEST" | tee "$LOG"
echo "SFTP 인증 요청이 나오면 로컬 터미널에 비밀번호를 입력하세요. 입력은 표시되지 않습니다." | tee -a "$LOG"
sftp -o BatchMode=no -o NumberOfPasswordPrompts=1 -o ConnectTimeout=15 \
  user@165.132.172.62 <<SFTP 2>&1 | tee -a "$LOG"
get "/home/user/midori/runs/er-collect-u9qr020j.tar.gz" "$DEST/er-collect-u9qr020j.tar.gz"
bye
SFTP
printf '%s  %s\n'   bd819f71a3764387e602baf09d6def60b9b7a78ae6940503f40d6b729181b97b   "$DEST/er-collect-u9qr020j.tar.gz" | sha256sum -c - 2>&1 | tee -a "$LOG"
python3 - "$DEST/er-collect-u9qr020j.tar.gz" <<'PY' 2>&1 | tee -a "$LOG"
import hashlib
import json
from pathlib import Path
import sys
import tarfile

path = Path(sys.argv[1])
with tarfile.open(str(path), "r:gz") as archive:
    hashes = json.load(archive.extractfile("SHA256SUMS.json"))
    for name, expected in hashes.items():
        actual = hashlib.sha256(archive.extractfile(name).read()).hexdigest()
        assert actual == expected, "MEMBER_HASH_MISMATCH: " + name
    report = json.load(archive.extractfile("analysis.json"))
    print("VERIFIED_MEMBERS", len(hashes))
    print("AP", report["AP"], "Forget", report["Forget"])
    print("DURATION_SECONDS", report["duration_seconds"])
    print("SOURCE_RUN", report["source_run"])
print("LOCAL_BUNDLE", path)
print("Archive verified without extraction; server files unchanged.")
PY
