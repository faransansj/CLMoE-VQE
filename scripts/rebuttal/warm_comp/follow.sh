#!/usr/bin/env bash
# Run locally as the operator. Only reads the selected attempt on the server.
set -euo pipefail
id=${1:?Supply the 1A attempt ID}
[[ $id =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ ]] || { echo 'Invalid attempt ID' >&2; exit 2; }
monitor=$(dirname -- "$0")/monitor.py
remote=/data/midori/results/rebuttal_experiments/task1a_warm_comp/$id
ssh -T -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ClearAllForwardings=yes -o ControlPath=none \
  user@165.132.172.62 "python3 -u - $remote --follow" < "$monitor"
