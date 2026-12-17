"""Read one 1A attempt in place; no SSH, allocation or training actions."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import time


def snapshot(root):
    states = []
    for idx in range(5):
        fold = root / f'G{idx}'
        if (fold / 'fold.json').is_file():
            states.append(('fold-certificate-present', ''))
            continue
        for phase in ('test', 'validate', 'train'):
            log = fold / (phase + '.log')
            if log.is_file():
                with log.open('rb') as stream:
                    stream.seek(max(0, log.stat().st_size - 8192))
                    lines = stream.read().decode(errors='replace').splitlines()
                last = next((line.strip() for line in reversed(lines) if line.strip()), '')
                states.append((phase + '-log', last[-280:]))
                break
        else:
            states.append(('no-phase-log', ''))
    return states


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attempt_dir', type=Path)
    parser.add_argument('--follow', action='store_true')
    args = parser.parse_args()
    if not (args.attempt_dir / 'attempt.json').is_file():
        parser.error('No attempt.json: use the actual remote or recovered 1A attempt directory')
    previous = None
    while True:
        states = snapshot(args.attempt_dir)
        if previous != states:
            print(datetime.now(timezone.utc).isoformat(), args.attempt_dir.name, flush=True)
            for idx, (state, detail) in enumerate(states):
                print(f'G{idx} {state}: {detail}', flush=True)
        if not args.follow or all(state == 'fold-certificate-present' for state, _ in states):
            break
        previous = states
        time.sleep(30)
