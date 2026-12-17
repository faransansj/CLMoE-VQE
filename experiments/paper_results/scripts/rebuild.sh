#!/usr/bin/env bash
# Offline release build. No checkpoint training, SSH, job submission or test-set selection.
set -euo pipefail
paper=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd -- "$paper"
export PYTHONDONTWRITEBYTECODE=1
python3 scot_evidence.py
python3 generate_table4.py
python3 generate_tables.py
python3 scripts/qualitative.py
python3 generate_supplement.py
python3 scripts/protocol_matrix.py
python3 scripts/inventory.py
if [[ -n ${PLOT_PYTHON:-} ]]; then plot=("$PLOT_PYTHON");
elif python3 -c 'import matplotlib, numpy' 2>/dev/null; then plot=(python3);
else plot=(uv run --offline --no-project --with matplotlib==3.10.8 --with numpy==2.2.6 python); fi
for figure in generate_figure{1,2,_memory,3}.py; do "${plot[@]}" "$figure"; done
python3 scripts/verify_release.py "$@"
