#!/usr/bin/env bash
# S12p-quad-fetch — local user-authenticated download; server files unchanged
set -euo pipefail
LOG="NOT_CREATED (preflight)"
trap 'rc=$?; echo "LOG: $LOG"; echo "DONE S12p exit=$rc"' EXIT
if [ "$(hostname)" = "user-G5500-V7" ]; then
  echo "WRONG_MACHINE: 로컬 PC 터미널에서 실행하세요."
  exit 2
fi
if [ ! -t 0 ]; then
  echo "INTERACTIVE_TERMINAL_REQUIRED: 로컬 터미널에서 직접 실행하세요."
  exit 4
fi
ROOT=/home/midori/Projects/CLMoE-VQE
DEST=$(mktemp -d "$ROOT/artifacts/sclab3/quad-full-20261029-095229-006161-collect-XXXXXX")
LOG="$DEST/S12p-quad-fetch-$(date +%Y%m%d-%H%M%S).log"
echo "LOCAL_DIR: $DEST" | tee "$LOG"
echo "서버 비밀번호는 로컬 인증 프롬프트에만 입력하세요." | tee -a "$LOG"
sftp -o BatchMode=no -o NumberOfPasswordPrompts=1 -o ConnectTimeout=15 -b - \
  user@165.132.172.62 <<SFTP 2>&1 | tee -a "$LOG"
get "/home/user/midori/runs/quad-collect-jb4apk5s.tar.gz" "$DEST/quad-collect-jb4apk5s.tar.gz"
bye
SFTP
printf '%s  %s\n' \
  027785823f12d9a5fba0f62acba627e2161777d0678daf8760cd3bc4e0b09842 \
  "$DEST/quad-collect-jb4apk5s.tar.gz" | sha256sum -c - 2>&1 | tee -a "$LOG"
python3 - "$DEST/quad-collect-jb4apk5s.tar.gz" "$ROOT/scripts/sclab3" <<'PY' 2>&1 | tee -a "$LOG"
import hashlib
import json
import math
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, sys.argv[2])
from collect_er_results import summarize

path = Path(sys.argv[1])
with tarfile.open(str(path), "r:gz") as archive:
    hashes = json.load(archive.extractfile("SHA256SUMS.json"))
    names = archive.getnames()
    assert len(names) == len(set(names)), "Duplicate archive members"
    assert set(names) == set(hashes) | {"SHA256SUMS.json"}, "Unexpected archive members"
    for name, expected in hashes.items():
        actual = hashlib.sha256(archive.extractfile(name).read()).hexdigest()
        assert actual == expected, "MEMBER_HASH_MISMATCH: " + name
    matrix = json.load(archive.extractfile("results_matrix.json"))
    log_tail = archive.extractfile("run-log-last200.txt").read().decode()
    report = json.load(archive.extractfile("analysis.json"))
    computed = summarize(matrix, log_tail)
    for key in ("AP", "Forget"):
        assert math.isclose(computed[key], report[key], rel_tol=0, abs_tol=1e-9), key
    assert report["source_run"] == "/home/user/midori/runs/quad-paper-full-20261029-095229-006161"
    print("VERIFIED_MEMBERS", len(hashes))
    print("RECOMPUTED_AP", computed["AP"], "Forget", computed["Forget"])
    print("DURATION_SECONDS", report["duration_seconds"])
    print("PYTORCH_PEAK_GIB", report["peak_allocated_GiB"], report["peak_reserved_GiB"])
    print("SOURCE_RUN", report["source_run"])
print("LOCAL_BUNDLE", path)
print("Archive verified without extraction; server files unchanged.")
PY
