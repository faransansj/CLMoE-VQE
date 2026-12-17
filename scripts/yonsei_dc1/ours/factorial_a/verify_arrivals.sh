#!/usr/bin/env bash
# Listen to workstation rsync rename events, not remote Slurm or file polling.
set -euo pipefail
artifact=$(realpath "$1")
attempt=$2
here=$(dirname "$(realpath "$0")")
metric_python="$HOME/.local/share/uv/python/cpython-3.10.21-linux-x86_64-gnu/bin/python3.10"
study="$artifact/factorial-20261123/a"
mkdir -p "$study/trace-replays" "$study/workstation-pairs"
verify() {
    local name=$1 cell bank stage_file stage_count stage_idx
    local src="$study/attempts/$attempt/$name"
    [[ -f "$study/pairs/$name.json" && ! -f "$study/trace-replays/$name.json" ]] || return 0
    case "$name" in A-VQA-*) stage_count=10 ;; A-NQA-*) stage_count=8 ;; *) return 0 ;; esac
    for cell in cold warm; do
        bank="$src/$cell"
        [[ -f "$bank/bank.json" && -f "$bank/frozen.json" ]] || return 0
        for ((stage_idx=0; stage_idx<stage_count; ++stage_idx)); do
            printf -v stage_file 'decisions-%02d.jsonl.gz' "$stage_idx"
            [[ -f "$bank/$stage_file" ]] || return 0
        done
    done
    if [[ ! -e "$study/workstation-pairs/$name.json" ]]; then
        "$metric_python" -B "$here/mirror.py" "$name" "$attempt" --archive-root "$artifact"
    else
        cmp "$study/workstation-pairs/$name.json" "$study/pairs/$name.json"
    fi
    python3 -B "$here/replay_trace.py" "$src" "$study/trace-replays/$name.json"
}
# Start the listener before the initial directory snapshot to avoid missing a move.
coproc WATCH { fswatch -m inotify_monitor -r -l 1 "$study"; }
exec {changes}<&"${WATCH[0]}"
trap 'kill "$WATCH_PID" 2>/dev/null || true' EXIT
for pair in "$study"/pairs/A-*.json; do
    [[ -e "$pair" ]] && verify "$(basename "$pair" .json)"
done
while IFS= read -r path <&"$changes"; do
    case "$path" in
        "$study"/pairs/A-*.json) verify "$(basename "$path" .json)" ;;
        "$study/attempts/$attempt/"A-*/*) rest=${path#"$study/attempts/$attempt/"}; verify "${rest%%/*}" ;;
    esac
    shopt -s nullglob
    complete=("$study"/trace-replays/A-*.json)
    if ((${#complete[@]}==12)); then exit 0; fi
done
