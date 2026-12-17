#!/usr/bin/env bash
# A private copy of remote files is mounted at the originally authenticated paths.
set -euo pipefail
mirror=$1; shift
pkg=$PWD/scripts/yonsei_dc1/ours/a_warm
ledger=$PWD/artifacts/yonsei-dc1/improvements-20261120/a/submissions-node24.json
out=$PWD/artifacts/yonsei-dc1/improvements-20261120/a/workstation-verification
mkdir -p "$out"
bwrap=${BWRAP:-$(command -v bwrap || ls -1 /nix/store/*-bubblewrap-*/bin/bwrap | head -1)}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for name in "$@"; do
 original=$(jq -er --arg name "$name" '.streams[$name]|select(.scope=="full")|.baseline_summary' "$ledger")
 env -u SLURM_JOB_ID "$bwrap" --die-with-parent --ro-bind /nix /nix --ro-bind /run /run --ro-bind /etc /etc --ro-bind /home /home --ro-bind /tmp /tmp --ro-bind /usr /usr --ro-bind /bin /bin --ro-bind-try /lib /lib --ro-bind /lib64 /lib64 --proc /proc --dev /dev --dir /scratch2/faransansj --ro-bind "$mirror" /scratch2/faransansj --bind "$out" /results --tmpfs /var/tmp --setenv TMPDIR /var/tmp -- /tmp/ours-core-venv/bin/python -B "$pkg/verify_mirror.py" "$name" "$original" "/results/$name.json"
done
