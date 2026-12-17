"""Pin the matched reverse-order standard summaries before decoding either bank."""
import hashlib
import json
from pathlib import Path


ROOT = Path('/scratch2/faransansj/ours-order-20261124')
DATASETS = {'A-VQA-STD': 'vqav2', 'A-NQA-STD': 'nextqa'}


def streams():
    """Calibration imports this census from the flat package."""
    return tuple(DATASETS)


def pin():
    pins = {}
    for name, dataset in DATASETS.items():
        sources = {}
        profiles = []
        for init, directory in [('cold', ROOT / 'a'), ('warm', ROOT / 'warm')]:
            path = directory / f'summary-{name}.json'
            content = path.read_bytes()
            summary = json.loads(content)
            run, = summary['runs']
            cfg = run['profile']
            if not (summary['ok'] and run['ok'] and run['reload_exact'] and run['frozen_experts_unchanged']
                    and Path(run['run']) == directory / 'runs' / name and cfg['task_order'] == 'reverse'
                    and cfg['protocol'] == f'{dataset}-standard' and cfg['scope'] == 'full' and cfg['mode'] == 'expand'):
                raise ValueError(f'Uncertified reverse-order source: {path}')
            sources[init] = {'path': str(path), 'sha256': hashlib.sha256(content).hexdigest()}
            profiles.append(cfg)
            if init == 'warm':
                pair = summary['pairing']
                if (pair['baseline_summary'], pair['baseline_summary_sha256']) != (sources['cold']['path'], sources['cold']['sha256']):
                    raise ValueError(f'Warm control does not match pinned cold summary: {name}')
        if profiles[0] != profiles[1]:
            raise ValueError(f'Cold/warm profiles differ: {name}')
        pins[name] = sources
    root = ROOT / 'factorial'
    (root / 'pairs').mkdir(parents=True, exist_ok=True)
    with (root / 'source-pins.json').open('x') as out:
        json.dump(pins, out, indent=2)
        out.write('\n')


if __name__ == '__main__':
    pin()
