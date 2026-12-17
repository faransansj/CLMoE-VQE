"""Describe replay parity against the *first* bank in the historical warm stream.

Metadata task-list length necessarily differs. Compare learned parameters exactly,
not whole checkpoint bytes; the paired experiment does not reuse archive scores.
"""
import argparse
from collections.abc import Mapping
import json
from pathlib import Path

import torch

from collect import CONFIG, DESIGN, get, sha


def tensors(obj, prefix=()):
    if torch.is_tensor(obj):
        yield prefix, obj
    elif isinstance(obj, Mapping):
        for key, value in obj.items():
            yield from tensors(value, (*prefix, str(key)))
    elif isinstance(obj, (list, tuple)):
        for index, value in enumerate(obj):
            yield from tensors(value, (*prefix, str(index)))


def compare(archived, fresh):
    before, after = dict(tensors(archived)), dict(tensors(fresh))
    if set(before) != set(after) or not before:
        raise ValueError('Checkpoint tensor keys differ or no tensors available')
    mismatches = ['.'.join(key) for key, v in before.items() if not torch.equal(v, after[key])]
    return {'tensor_count': len(before), 'bitwise_equal': not mismatches, 'differing_tensors': mismatches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=DESIGN)
    parser.add_argument('fresh_run_dir', type=Path)
    parser.add_argument('archived_stage_copy', type=Path)
    args = parser.parse_args()
    run_name, task, *_ = DESIGN[args.dataset]
    pin = next(p['checkpoint_hashes'][0] for p in get(CONFIG) if p['run'] == run_name)
    if sha(args.archived_stage_copy) != pin['sha256']:
        raise ValueError('Archive does not match certified warm bank')
    stage_path = args.fresh_run_dir / 'snap' / f'ours_stage_00_{task}.pth'
    provenance = get(args.fresh_run_dir / 'provenance.json')
    if sha(stage_path) != provenance['checkpoint_writes'][0]['sha256']:
        raise ValueError('Transfer mismatch')
    a, b = (torch.load(p, map_location='cpu', weights_only=False) for p in (args.archived_stage_copy, stage_path))
    if (a['meta']['idx'], b['meta']['idx'], b['meta']['rank'], b['meta']['task_list']) != (0, 0, 8, [task]):
        raise ValueError('Not matching stage-zero rank-8 checkpoints')
    result = {k: compare(a['bank'][k], b['bank'][k]) for k in ('projections', 'modules')}
    result.update(router_tensors=compare(a['router'], b['router']),
                  router_training_ids_equal=a['meta']['router_question_ids'] == b['meta']['router_question_ids'],
                  archived_checkpoint=pin, fresh_checkpoint=provenance['checkpoint_writes'][0],
                  note='Comparison of learned tensors, not checkpoint bytes: stage metadata correctly records a shorter task list.')
    with (args.fresh_run_dir / 'archived_parity.json').open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')


if __name__ == '__main__':
    main()
