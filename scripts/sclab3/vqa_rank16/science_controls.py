"""Canonical checkpoint controls, independent of CUDA placement and pickle layout."""
import hashlib
import json
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def tensor_bytes(t):
    array = t.detach().cpu().contiguous().numpy()
    return hashlib.sha256(memoryview(array).cast('B')).hexdigest()


def content(value):
    """Retain tensor dtype/shape/content, scalar settings, ordered rows and typed keys."""
    import torch
    if torch.is_tensor(value):
        return ['tensor', str(value.dtype), list(value.shape), tensor_bytes(value)]
    if isinstance(value, dict):
        return ['dict', sorted(([type(k).__name__, k, content(v)] for k, v in value.items()), key=lambda x: x[:2])]
    if isinstance(value, (list, tuple)):
        return [type(value).__name__, [content(v) for v in value]]
    if value is None or type(value) in (int, float, str, bool):
        return value
    raise TypeError(f'Unsupported checkpoint payload: {type(value)}')


def router_proof(state):
    return digest(state['meta']['router_question_ids']), digest(content(state['router']))


def extract(summary, snap):
    """Recreate rank-8 constants below from the ten original, SHA-verified checkpoints."""
    import torch
    from contract import sha
    assert sha(summary) == 'd75cf0c13c4b1fb7eef147618ed464d1b3d655e3e4609e93dfdcbe869853d77b'
    record, = json.loads(summary.read_text())['runs']
    inventory = {Path(r['path']).name: r['sha256'] for r in record['checkpoint_hashes']}
    for i,task in enumerate(record['profile']['tasks']):
        ck = snap / f'ours_stage_{i:02}_{task}.pth'
        assert sha(ck) == inventory[ck.name], ck
        print(*router_proof(torch.load(ck, map_location='cpu')), sep=' ')


# (ordered router question map, complete router state) by native task stage.
RANK8 = [row.split() for row in """\
3d7d4203acb155fa8ee3fbf7e0afcd41f898c43cd9b78f65bd939e7ea19b74d9 6e91c6d2b1e0453158ba6c9e416810e9af3a98126df362f9ae4bd4275718c4d3
dde9383bdbbd6cbc5fd5066af15c2daefea509342ba79986e3e883c5ec5790ba 9a7eeee0f3d6f6b43f29142c351ceb0ac7f637aecc93f878d1afc340268928f8
3c13f730215826f5681c3f337dfe5c455509d0ece33b44191fdcb3b46b5a02e3 c5f7c11307e6c329f98771aea35f7cdef6cc4f10b77fcfddc7a229f749080a18
4342435bdc38beb121c7c033e3b2530f8541531e5a8a5f9caddbd8393ede18c8 35ec311ae61a55ecab11d4d8410627c977d10b0c57198d91af5c20665a58b491
ba9fd1a68381edbec10b42441700ebbd4d7663f6d623eb826c42e3eac4395ed4 801d83d27deccbb0534184e398f7161adcb7b7916b1e327fbd9cf996e1dd97f8
cc13abf6fb9702c06dd423b8ed7071386420e0270c86d159af0dfd08004111c2 ffd829e2baac3c55f197d6627372b1e8713ffa7e704f66a62e09018b2e79e842
c833effa60a2d6e6dd9f03eb07a6079f4cff8cc8cefa4111fe40b572bd0546ca 60c5686bd3ce7f449e6cb8a8249056befcec9a3bee683acd14bba0e0319fba6d
2240ea7668d44019c5a509a522ed0611eb7ae4393ca281d515fa016f0b60cd56 4d9bdfc631e5042e18e35772f3187146aaafe6c62aa71807f6da2efdd414caab
bfc7a2329be9a7bd9e82c93dfba9b66207b0da371e9cd1f698b66b5b0f6a30c9 2d7a30c0e819f75a405b98bef98c1166f02fe9fad2b32bd0ad54d40102391120
c8bac52e86cd494db87859f1e3cebe6482e2a17f072a14a29e969c1bb1e57422 885a90eb99375a2f878a7c56080e09b5db87e5f54516bbd19d6593675b9c6d71""".splitlines()]


if __name__ == '__main__':
    import sys
    extract(*(Path(p) for p in sys.argv[1:]))
