"""Append one completed priority to summary.md. Run in the local checkout after collecting/verifying its evidence."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import tempfile

from evaluation_tables import DATA, online_report, timing_report
from priority1_tables import report

ROOT = Path(__file__).resolve().parents[2] / 'results/rebuttal_experiments'


def standard_table(task):
    directory = ROOT / task / 'report'
    receipt = json.loads((directory / 'summary.json').read_text())
    if receipt['task'] != task:
        raise ValueError(f'wrong {task} report')
    expected = ({('nextqa', seed, arm) for seed in (10, 20, 30) for arm in ('qv', 'qv_o')} if task == 'task2' else
                {('vqav2', 66666, arm) for arm in ('qv', 'qv_o')} if task == 'task3' else
                {(ds, DATA[ds][3], arm) for ds in DATA for arm in ('qv', 'cold_qv')})
    sources = receipt['sources']
    if len(sources) != len(expected) or {(s['dataset'], s['seed'], s['arm']) for s in sources} != expected:
        raise ValueError(f'incomplete {task} report')
    for s in sources:
        path = ROOT / s['path']
        if sha256(path.read_bytes()).hexdigest() != s['sha256'] or (task != 'task4c' and s['train_gpu'] != 'NVIDIA L40S'):
            raise ValueError(f'changed or mismatched bank: {path}')
    print(f'Verification and source hashes: [{task} report]({task}/report/summary.json).\n')
    print('```latex\n' + (directory/'tables.tex').read_text().strip() + '\n```')


def publish(args):
    path = ROOT/'summary.md'; old = path.read_text()
    existing = [int(line.split()[-1]) for line in old.splitlines() if line.startswith('## Verified priority ')]
    if existing != list(range(1, args.priority)):
        raise ValueError('publish each completed priority once, in order')
    buf = StringIO()
    with redirect_stdout(buf):
        print(f'\n## Verified priority {args.priority}\n')
        if args.priority == 1:
            if not args.warm or not args.er:
                raise ValueError('need --warm and --er verified attempt directory names')
            warm = ROOT/'task1a_warm_comp'/args.warm/'summary.json'; er = ROOT/'1B_er_comp'/args.er/'comparison.json'
            print(f'Verified attempts: [Q/V]({warm.relative_to(ROOT)}) and [ER]({er.relative_to(ROOT)}).\n')
            report(warm, er)
        elif args.priority in (2, 3):
            standard_table(f'task{args.priority}')
        else:
            if not args.eval_attempt:
                raise ValueError('need --eval-attempt for the matched online and timing receipts')
            online = ROOT/'task4a'/args.eval_attempt; timing = ROOT/'task4b'/args.eval_attempt
            print(f'Online and timing attempt: `{args.eval_attempt}`; [online](task4a/{args.eval_attempt}) / [timing](task4b/{args.eval_attempt}).\n')
            online_report(online); timing_report(timing); standard_table('task4c')
    lines = old.splitlines(keepends=True)
    index, = [i for i, line in enumerate(lines) if line.startswith('**Status:')]
    lines[index] = f'**Status: verified through Priority {args.priority}.** Results and evidence links follow the protocol below.\n'
    with tempfile.NamedTemporaryFile('w', dir=ROOT, delete=False) as tmp:
        tmp.write(''.join(lines).rstrip() + '\n' + buf.getvalue())
    os.replace(tmp.name, path)
    print(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('priority', type=int, choices=range(1, 5))
    parser.add_argument('--warm'); parser.add_argument('--er'); parser.add_argument('--eval-attempt')
    publish(parser.parse_args())
