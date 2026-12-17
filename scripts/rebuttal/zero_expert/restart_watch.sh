#!/usr/bin/env bash
# Run locally in the operator's terminal (or an attached tmux session).
set -euo pipefail
cd -- "$(dirname -- "$0")"
staged=$(bash stage.sh); printf '%s\n' "$staged"
id=${staged##*export ID=}; id=${id%%$'\n'*}
[[ $id =~ ^zero-[0-9]{8}T[0-9]{6}Z$ ]] || { echo 'Invalid staging ID; no launch' >&2; exit 1; }
ssh -T -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ClearAllForwardings=yes -o ControlPath=none user@165.132.172.62 \
  "set -eu; umask 077; cd /data/midori/$id; sha256sum --check --strict --status SHA256SUMS; mkdir batch-started; nohup bash batch.sh </dev/null >batch.log 2>&1 &"
exec python3 -B watch.py "$id"
