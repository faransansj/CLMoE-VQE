#!/usr/bin/env bash
# Operator terminal only. Stage code, not models, data, environments or jobs.
set -euo pipefail
cd -- "$(dirname -- "$0")"
files=(launch.py worker.py model.py scoring.py batch.sh)
id=zero-$(date -u +%Y%m%dT%H%M%SZ)
sums=$(sha256sum -- "${files[@]}")
# Only fixed basenames, digests and a locally generated UTC ID enter the remote command.
printf 'Attempt: %s\n' "$id"
tar -cf - -- "${files[@]}" | ssh -T -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ClearAllForwardings=yes \
  -o ControlPath=none user@165.132.172.62 "set -eu; umask 077; test \"\$(findmnt -rn -o TARGET -T /data/midori)\" = /data; cd /data/midori; mkdir '$id'; cd '$id'; tar --keep-old-files -xf -; printf '%s\\n' '$sums' > SHA256SUMS; sha256sum -c SHA256SUMS"
printf 'Staged only. On SCLAB3: export ID=%s\n' "$id"
