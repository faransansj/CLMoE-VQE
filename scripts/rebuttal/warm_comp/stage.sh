#!/usr/bin/env bash
# Operator terminal only. No GPU allocation, training, or remote execution of uploaded code.
set -euo pipefail
cd -- "$(dirname -- "$0")/../../.."
assets=artifacts/sclab3/xattn-o-comp/payload
code=scripts/rebuttal/warm_comp
id=warm6666-$(date -u +%Y%m%dT%H%M%SZ)
printf 'Attempt ID: %s\n' "$id"
"$assets/python/bin/python3.10" -B "$code/run.py" check-inputs --assets "$assets" --attempt "$id"
tar -C "$code" -cf - run.py science.py | ssh -T -o StrictHostKeyChecking=yes -o ForwardAgent=no \
  -o ClearAllForwardings=yes -o ControlPath=none user@165.132.172.62 \
  "set -eu; umask 077; cd /data/midori; mkdir rebuttal-code-$id; tar --keep-old-files -xf - -C rebuttal-code-$id"
printf 'Staged only. In your ordinary SCLAB3 Bash session: export ID=%s\n' "$id"
printf 'Next: %s/README.md (Ordinary SCLAB3 user: execute and admit outputs).\n' "$code"
