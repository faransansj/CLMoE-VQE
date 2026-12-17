"""Pin both banks' successful historical summaries from the independent workstation archive."""
import hashlib
import json
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def streams():
    return ['A-VQA-STD','A-NQA-STD',*[f'A-{ds}-COMP-G{group}' for i in range(5) for ds,group in [('NQA',i),('VQA',i+1)]]]


def main(repo, out):
    a = repo / 'artifacts/yonsei-dc1'
    pins = {}
    for name in streams():
        warm = a / 'improvements-20261120/a' / f'summary-{name}.json'
        cert = json.loads(warm.read_text())
        old = Path(cert['pairing']['baseline_summary'])
        cold = a / 'ours-campaign' / old.name
        if sha(cold) != cert['pairing']['baseline_summary_sha256']:
            raise ValueError(f'Cold/warm source link differs: {name}')
        c, = json.loads(cold.read_text())['runs']; w, = cert['runs']
        if c['profile'] != w['profile'] or w['profile']['scope'] != 'full' or Path(c['run']).name != name or Path(w['run']).name != name:
            raise ValueError(f'Unmatched historical stream: {name}')
        pins[name] = {'cold':{'path':str(old),'sha256':sha(cold)},
                      'warm':{'path':str(Path(w['run']).parents[1] / warm.name),'sha256':sha(warm)}}
    with out.open('x') as f:
        json.dump(pins, f, indent=2); f.write('\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
