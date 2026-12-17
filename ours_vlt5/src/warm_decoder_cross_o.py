"""One treatment at the training expansion boundary; never called during reload."""
import hashlib
import json
from pathlib import Path

import torch


def tensor_digest(tensor):
    array = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(memoryview(array).cast('B')).hexdigest()


@torch.no_grad()
def initialize_warm(bank, stage, snap):
    outputs = {f'decoder.block.{i}.layer.1.EncDecAttention.o' for i in range(12)}
    if bank.num_experts != stage + 1 or len(bank.projections) != 84 or not outputs <= bank.projections.keys():
        raise RuntimeError('Unexpected task expansion or decoder cross-attention targets')
    records = {}
    for name, proj in sorted(bank.projections.items()):
        if (name not in outputs and not name.endswith(('.q', '.v'))) or (proj.rank, proj.alpha) != (8, 16):
            raise RuntimeError('Unexpected LoRA configuration: ' + name)
        record = records[name] = {}
        for factor in ('A', 'B'):
            params = getattr(proj, factor)
            new = params[-1]
            if len(params) != stage + 1 or not new.requires_grad or any(p.requires_grad or p.grad is not None for p in list(params)[:-1]):
                raise RuntimeError('LoRA freeze mismatch: ' + name)
            if factor == 'B' and torch.count_nonzero(new).item() != 0:
                raise RuntimeError('Native allocation did not initialize B to zero: ' + name)
            before = tensor_digest(new)
            source = None
            if stage:
                old = params[stage - 1].detach()
                if old.untyped_storage().data_ptr() == new.untyped_storage().data_ptr():
                    raise RuntimeError('Shared LoRA storage: ' + name)
                source = tensor_digest(old)
                new.copy_(old)
                if not torch.equal(old, new):
                    raise RuntimeError('Inexact LoRA copy: ' + name)
            initialized = tensor_digest(new) if stage else before
            if stage and initialized != source:
                raise RuntimeError('Incorrect initial value: ' + name)
            record[factor] = {'allocated': before, 'source': source, 'initialized': initialized}
    row = {'stage': stage, 'source_stage': stage - 1 if stage else None,
           'targets': records, 'older_frozen': True, 'independent_storage': bool(stage)}
    row['visual_initialized'] = {f'{name}.{key}': tensor_digest(value)
                                 for name, experts in bank.modules.items()
                                 for key, value in experts[stage].state_dict().items()}
    with (Path(snap) / f'warm_init_{stage:02d}.json').open('x') as handle:
        json.dump(row, handle, sort_keys=True, allow_nan=False)
        handle.write('\n')
