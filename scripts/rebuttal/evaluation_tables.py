"""Render verified standard online-calibration trajectories and L40S decoding measurements."""
import argparse
import json
from pathlib import Path

from booktabs import grouped_table

DATA = {'vqav2': ('VQAv2', 10, 23461, 66666), 'nextqa': ('NExT-QA', 8, 9085, 10)}
METHOD = {'qv': 'Q/V', 'qv_o': 'Q/V+O'}


def read_cell(root, dataset, method):
    path = root / dataset / method / 'summary.json'
    d = json.loads(path.read_text())
    if (d['complete'] is not True or d['dataset'] != dataset or d['method'] != method
            or d['device']['gpu'] != 'NVIDIA L40S' or d['seed'] != DATA[dataset][3]):
        raise ValueError(f'{path}: incomplete or wrong bank/device/seed')
    return d


def online_report(attempt):
    for dataset, (label, size, _, _) in DATA.items():
        record = read_cell(attempt, dataset, 'qv')
        rows = record['rows']
        groups = []
        if record['learning_rate'] != 0.0001 or {r['stage'] for r in rows} != set(range(size)):
            raise ValueError(f'{dataset}: base Q/V bank or stage coverage mismatch')
        for t in range(size):
            group = []
            for policy in ['online', 'retrospective']:
                row, = [r for r in rows if r['stage'] == t and r['policy'] == policy]
                group.append((f'{t + 1}: {policy}', [row[k] for k in ('acquisition', 'AP', 'Forget', 'BWT')]))
            groups.append(group)
        grouped_table(f'{label}: stage-local versus retrospective calibration on the same checkpoints. AP is the last-row mean at the stated stage.',
                      ('Stage / policy', 'Acquisition', 'AP', 'Forgetting', 'BWT'), groups, [3] * 4, lower={2})


def timing_report(attempt):
    # All four measurements feed the same hardware-unified Table 8.
    device_uuid = None
    for dataset, (label, size, full_n, _) in DATA.items():
        groups = []
        for method, name in METHOD.items():
            record = read_cell(attempt, dataset, method)
            uuid = record['device']['uuid']
            if not uuid or (device_uuid is not None and uuid != device_uuid):
                raise ValueError(f'{dataset}/{method}: all Table 8 cells require the same physical L40S')
            device_uuid = uuid
            rows = record['rows']
            if len(rows) != 2 or {r['policy'] for r in rows} != {'top1', 'calibrated'}:
                raise ValueError(f'{dataset}/{method}: need exactly both measured policies')
            lr = 0.001 if (dataset, method) == ('nextqa', 'qv_o') else 0.0001
            if record['learning_rate'] != lr or len({r['checkpoint_sha256'] for r in rows}) != 1:
                raise ValueError(f'{dataset}/{method}: wrong LR or unmatched checkpoint')
            group = []
            for r in sorted(rows, key=lambda r: r['policy'] != 'top1'):
                if (r['timed_questions_per_run'], r['repetitions'], r['full_questions']) != (size * 100, 3, full_n):
                    raise ValueError(f'{dataset}/{method}: wrong measurement population or repetitions')
                n = r['full_second_calls']
                if not 0 <= n <= full_n or (r['policy'] == 'top1' and n != 0):
                    raise ValueError(f'{dataset}/{method}: invalid full second-call count')
                group.append((f"{name} {r['policy']}", [r[k] for k in ('AP', 'ms_per_question', 'questions_per_second', 'full_second_calls')]))
            groups.append(group)
        grouped_table(f'{label}: batched decoding on L40S; second calls count questions over the full test set. Bold compares policies within each bank.',
                      ('Bank / policy', 'AP', 'ms/question', 'questions/s', 'Second calls'), groups, [3, 2, 1, 0], lower={1, 3})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('online_attempt', type=Path)
    parser.add_argument('timing_attempt', type=Path)
    args = parser.parse_args()
    online_report(args.online_attempt)
    timing_report(args.timing_attempt)
