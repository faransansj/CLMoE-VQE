"""Paths, immutable input identities and shared content fingerprints."""
import hashlib
import json
from pathlib import Path

SCRATCH = Path('/scratch2/faransansj')
TOOLS = SCRATCH / 'ours-campaign-20261112/repo/scripts/yonsei_dc1/ours'
READY = SCRATCH / 'ours-improvements-20261120/a/readiness-vqav2.json'
READY_SHA = '26b47bdfa7cb992a9f52b2361654c598a13ac57a9b4f106b3e5fa5290b70bcd1'
NAME = 'A-VQA-STD'
TASKS = ['q_' + s for s in 'recognition location judge commonsense count action color type subcategory causal'.split()]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def get(path):
    return json.loads(path.read_text())


def emit(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


def bank_tensors(state):
    import torch
    found = {}
    def visit(path, obj):
        if torch.is_tensor(obj):
            array = obj.detach().cpu().contiguous().numpy()
            found[path] = [str(array.dtype), list(array.shape), hashlib.sha256(array.tobytes()).hexdigest()]
        elif isinstance(obj, dict):
            for key, value in obj.items():
                visit(f'{path}/{key}', value)
        elif isinstance(obj, (list, tuple)):
            for i, value in enumerate(obj):
                visit(f'{path}/{i}', value)
    for key in ('bank', 'router'):
        visit(key, state[key])
    return found
