#!/usr/bin/env python3
"""Explicit ports of SCoT Tables 3–6 controls; native consolidation remains the implementation."""
from contextlib import contextmanager
import re

from diagnose_scot_predictions import require
from scot_protocol import profile

GROUPS = {'early': (0, 3), 'mid': (4, 7), 'late': (8, 11)}
ALPHAS = {'alpha-005-030': (0.05, 0.30), 'alpha-015-060': (0.15, 0.60),
          'alpha-030-080': (0.30, 0.80)}
EXPERIMENTS = ('full', 'c1', 'c1-c2', 'c1-c2-c3', 'replay-off', 'magmax', 'magmax-replay-off',
              *ALPHAS, *(f'memory-{size}' for size in (100, 200, 300, 400, 1000, 2000, 3000, 4000)),
              *(f'depth-{encoder}-{decoder}' for encoder in GROUPS for decoder in GROUPS
                if (encoder, decoder) != ('late', 'early')))


def profile_for_experiment(ready, protocol, fold, scope, experiment='full'):
    config = profile(ready, protocol, fold, scope)
    require(experiment in EXPERIMENTS, 'Unknown paper experiment')
    if experiment == 'full':
        return config
    control = dict(mode='similarity', projection=True, depth=True, encoder='late', decoder='early',
                   alpha_min=0.08, alpha_max=0.45)
    config.update(experiment=experiment, consolidation_control=control)
    if experiment in ('c1', 'c1-c2', 'c1-c2-c3'):
        control['depth'] = False
        control['projection'] = experiment == 'c1-c2-c3'
        if experiment == 'c1':
            # Uniform interpolation of the two offsets in Eq. (6), not an
            # undocumented task-count-dependent average over historical models.
            control.update(mode='uniform', alpha_min=0.5, alpha_max=0.5)
    elif experiment.startswith('depth-'):
        _, control['encoder'], control['decoder'] = experiment.split('-')
    else:
        require(not config['has_composition'], 'This paper control is reported for standard testing only')
        if experiment in ALPHAS:
            control['alpha_min'], control['alpha_max'] = ALPHAS[experiment]
        elif experiment.startswith('memory-'):
            size = int(experiment.split('-')[1])
            allowed = (1000, 2000, 3000, 4000) if config['dataset'] == 'vqav2' else (100, 200, 300, 400)
            require(size in allowed, 'Memory budget belongs to the other dataset')
            config['m_size'] = size
        elif experiment in ('magmax', 'magmax-replay-off', 'replay-off'):
            if experiment.startswith('magmax'):
                control['mode'] = 'magmax'
            if experiment.endswith('replay-off'):
                require(config['dataset'] == 'vqav2', 'Table 6A replay ablation is VQAv2 only')
                config.update(memory=False, m_size=0)
    return config


@contextmanager
def consolidation_control(module, variant, config, evidence):
    """Install controls before the native trainer imports its consolidation function."""
    control = config['consolidation_control']
    original_merge = module.consolidate_layer
    original_cap = module.depth_stability_cap
    original_projection = module.TaskVector.project_away
    original_linear_projection = getattr(module, 'resolve_linear_conflict', None)
    evidence.update(configuration=dict(control), layer_calls=0, projection_policy=(
        'native' if control['projection'] else 'disabled by component ablation'))

    def cap_for(layer_id, alpha_min, alpha_max, name=None):
        if not control['depth']:
            return alpha_max
        match = re.fullmatch(r'(encoder|decoder)_(\d+)', str(layer_id))
        if match is None:
            return alpha_max
        side, index = match.group(1), int(match.group(2))
        low, high = GROUPS[control[side]]
        if not low <= index <= high:
            return alpha_max
        if variant == 'public':
            if side == 'encoder' and 'encoder.block' not in name:
                return alpha_max
            if side == 'decoder' and 'EncDecAttention' not in name:
                return alpha_max
        return alpha_min if side == 'encoder' else min(1.5 * alpha_min, alpha_max)

    def public_cap(name, layer_id, alpha_min=0.08, alpha_max=0.45):
        return cap_for(layer_id, alpha_min, alpha_max, name)

    def paper_cap(layer_id, alpha_min=0.08, alpha_max=0.45):
        return cap_for(layer_id, alpha_min, alpha_max)

    def keep_current(current, previous, eps=1e-8):
        return current

    def keep_linear(current, previous, has_conflict, eps=1e-8):
        return original_linear_projection(current, previous, has_conflict=False, eps=eps)

    def consolidate(previous, current, layer_id, similarity, alpha_min=0.08, alpha_max=0.45):
        evidence['layer_calls'] += 1
        if control['mode'] == 'magmax':
            # Native elementwise maximum-magnitude merging is associative;
            # previous is the accumulated maximum; native ties select the incoming vector.
            return module.merge_max_abs([previous, current]).vector
        return original_merge(previous, current, layer_id, similarity,
                              alpha_min=control['alpha_min'], alpha_max=control['alpha_max'])

    module.depth_stability_cap = public_cap if variant == 'public' else paper_cap
    if not control['projection']:
        module.TaskVector.project_away = keep_current
        if original_linear_projection is not None:
            module.resolve_linear_conflict = keep_linear
    module.consolidate_layer = consolidate
    try:
        yield
    finally:
        module.consolidate_layer = original_merge
        module.depth_stability_cap = original_cap
        module.TaskVector.project_away = original_projection
        if original_linear_projection is not None:
            module.resolve_linear_conflict = original_linear_projection
