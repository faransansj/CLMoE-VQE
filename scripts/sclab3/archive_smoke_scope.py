"""Closed allowlist from the administrator-approved November 2 storage report."""
RUNS = ('scot-dual-smoke-20261102-090930-lzxb92bc',
        'scot-dual-amp-smoke-20261102-183711-dflye373')
VARIANTS = ('public', 'paper')
_TASKS = ('action', 'causal', 'color', 'commonsense', 'count', 'judge',
          'location', 'recognition', 'subcategory', 'type')
NAMES = tuple(sorted(['final_model_tv.pth', 'initial_weights.pth'] + [
    f'q_{task}_{stage}.pth' for task in _TASKS for stage in ('LAST', 'ft')
    if (task, stage) != ('causal', 'ft')]))
PATHS = tuple(sorted(f'{run}/{variant}/snap/{name}'
                     for run in RUNS for variant in VARIANTS for name in NAMES))
CHUNK = 1 << 20
