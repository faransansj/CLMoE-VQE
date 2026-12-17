"""Strict recovered B/C/D collectors and their complete measured table families.

No training package, remote path, model checkpoint or raw prediction is opened.
Collectors authenticate those artifacts; this consumer checks their attestations,
canonical run inventories and metrics, and fingerprints the recovered JSON bytes.
"""
import hashlib
import json
from pathlib import Path
import statistics

from ours_paper_rows import render as render_paper
from ours_table_comparisons import b_comparison, c_comparison, d_comparison

B_TASKS = ('recognition', 'location', 'judge', 'commonsense', 'count', 'action',
           'color', 'type', 'subcategory', 'causal')
D_SETTINGS = {'C100': 10, 'R5': 5, 'R10': 10, 'R20': 20, 'A20': 20, 'V5': 5,
              'R50': 50, 'A50': 50}
D_METHODS = {'ours': 'OURS', 'sema': 'SEMA', 'ft_adapter': 'FTADAPTER'}
D_METRICS = ('micro_final', 'micro_average', 'task_macro_final', 'task_macro_average')


def hashes(value, context, api):
    """Check every SHA field, including keyed checkpoint inventories."""
    count = 0
    if isinstance(value, dict):
        for key, child in value.items():
            if key.endswith('sha256') and child is not None:
                if isinstance(child, dict):
                    api.require(child, context + '/' + key + ': empty hash inventory')
                    for name, item in child.items():
                        if isinstance(item, dict):
                            count += hashes(item, context + '/' + key + '/' + name, api)
                        else:
                            api.digest(item, context + '/' + key + '/' + name)
                            count += 1
                else:
                    api.digest(child, context + '/' + key)
                    count += 1
            else:
                count += hashes(child, context + '/' + key, api)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            count += hashes(child, context + '/' + str(index), api)
    return count


def load(directory, protocol, api):
    api.require(directory.is_dir(), f'Input directory does not exist: {directory}')
    documents, sources = [], []
    for path in sorted(directory.rglob('*.json')):
        # Inputs are collector JSON only; raw stage reports have a protocol too.
        raw = path.read_bytes()
        try:
            report = json.loads(raw, object_pairs_hook=api.object_pairs)
        except (ValueError, TypeError):
            if 'summary' in path.name.lower():
                raise
            continue
        if not isinstance(report, dict) or report.get('protocol') != protocol:
            continue
        if report.get('scope') == 'smoke' or report.get('diagnostic_only') is True:
            continue
        collector = ('matrix' in report if protocol == 'B' else
                     'runs' in report)
        if not collector:
            continue
        api.require(report.get('ok') is True, f'{path}: failed {protocol} collector')
        api.require(report.get('scope') in ('full', 'ablations'), f'{path}: non-full collector')
        api.require(not report.get('errors'), f'{path}: collector contains errors')
        api.require(hashes(report, str(path), api) > 0, f'{path}: no artifact hash evidence')
        documents.append(report)
        sources.append([str(path.relative_to(directory)), hashlib.sha256(raw).hexdigest()])
    api.require(documents, f'Missing Protocol {protocol} collector evidence')
    return documents, sources


def indexed(records, key, expected, context, api):
    api.require(isinstance(records, list), context + ': expected a list')
    result = {}
    for row in records:
        name = row[key]
        api.require(name not in result, context + ': duplicate ' + name)
        result[name] = row
    api.require(set(result) == set(expected), context + ': missing/unexpected IDs: ' +
                ', '.join(sorted(set(result) ^ set(expected))))
    return result


def compare_metrics(reported, calculated, context, api):
    for key, value in calculated.items():
        api.same_number(reported.get(key), value, context + '/' + key)


def resource_leaves(value, prefix=''):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from resource_leaves(child, prefix + '/' + str(key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from resource_leaves(child, prefix + '/' + str(index))
    else:
        yield [prefix.lstrip('/'), value]


def resources(value, context, api):
    api.require(isinstance(value, (dict, list)) and value, context + ': missing resource observations')
    for key, child in resource_leaves(value):
        if isinstance(child, (int, float)) and not isinstance(child, bool):
            api.require(api.number(child, context + '/' + key) >= 0, context + ': negative resource')


def evidence_table(value, api):
    return api.table(['Field / observation', 'Recorded value'], resource_leaves(value))


def d_contracts():
    result = {}
    for method, label in D_METHODS.items():
        for setting in list(D_SETTINGS)[:6]:
            for seed in range(1993, 1998):
                result[f'D-{label}-{setting}-s{seed}'] = (method, setting, seed, 'main')
    for method in ('ours', 'sema'):
        for setting in list(D_SETTINGS)[:6]:
            result[f'D-{D_METHODS[method]}-IN21K-{setting}-s1993'] = (method, setting, 1993, 'in21k')
        for setting in ('R50', 'A50'):
            result[f'D-{D_METHODS[method]}-{setting}-s1993'] = (method, setting, 1993, 'fifty_task')
    return result


def validate_d(documents, api):
    full = [row for row in documents if row['scope'] == 'full']
    ablated = [row for row in documents if row['scope'] == 'ablations']
    api.require(len(full) == len(ablated) == 1, 'D needs exactly one full and one ablations collector')
    report, abl = full[0], ablated[0]
    api.require(report['expected_runs'] == 106 and abl['expected_runs'] == 6, 'D collector run counts differ')
    api.require(report.get('smoke_included_in_paper_tables') is False, 'D smoke exclusion not attested')
    contracts = d_contracts()
    runs = indexed(report['runs'], 'run_id', contracts, 'D full', api)
    for name, run in runs.items():
        api.require(tuple(run[key] for key in ('method', 'setting', 'seed', 'scope')) == contracts[name], name + ': contract differs')
        api.digest(run['provenance_sha256'], name + '/provenance')
        api.digest(run['stage_metrics_sha256'], name + '/stage metrics')
        api.require(run.get('initialization'), name + ': missing actual pretrained configuration')
        metrics, res = run['metrics'], run['resources']
        stages = D_SETTINGS[run['setting']]
        for prefix in ('micro', 'task_macro'):
            curve = metrics[prefix + '_curve']
            api.require(isinstance(curve, list) and len(curve) == stages, name + ': incomplete curve')
            for value in curve:
                api.require(0 <= api.number(value, name) <= 100, name + ': invalid accuracy')
            api.same_number(metrics[prefix + '_final'], curve[-1], name + ': final')
            api.same_number(metrics[prefix + '_average'], statistics.mean(curve), name + ': average')
        resources(res, name, api)
        api.require(len(res['stages']) == stages, name + ': missing resource growth stages')
        api.require(res['training_by_phase'], name + ': missing phase timings')
        api.number(run['training_wall_seconds'], name + ': wall seconds')
        reload = run['reload']
        api.require(isinstance(reload, dict) and reload['reload_exact'] is True
                    and reload['variant'] == 'native' and reload['task'] == stages - 1,
                    name + ': missing final fresh reload')
        api.digest(reload['prediction_sha256'], name + ': reload prediction')
        api.same_number(reload['cnn_accy']['top1'], metrics['micro_final'], name + ': reload score')
        if run['method'] == 'ours':
            proof = run['checkpoint_evidence']
            api.require(proof['old_experts_unchanged'] is True, name + ': frozen-expert proof missing')
            checkpoints = proof['checkpoints']
            api.require(len(checkpoints) == stages and [row['task'] for row in checkpoints] == list(range(stages)), name + ': checkpoint coverage')
            for index, checkpoint in enumerate(checkpoints):
                api.digest(checkpoint['sha256'], name + '/checkpoint')
                api.require(checkpoint['file'] == f'ours_task_{index}.pth' and checkpoint['old_experts_unchanged'] is True, name + ': checkpoint identity')
                api.require(checkpoint['tensor_sha256'], name + ': no tensor hashes')
                api.same_number(checkpoint['stored_parameters'], res['stages'][index]['stored_parameters'], name + ': stored parameters')
            api.require(res['final_stored_parameters'] == checkpoints[-1]['stored_parameters'], name + ': final stored count')
        else:
            proof = run['checkpoint_evidence']
            api.require(isinstance(proof, dict), name + ': missing native final checkpoint')
            api.digest(proof['sha256'], name + ': native checkpoint')
            api.digest(proof['network_state_sha256'], name + ': native network state')
            api.require(proof['storage_scope'] == 'full_native_network_including_frozen_base_and_rd',
                        name + ': native storage scope not declared')
            api.same_number(res['final_stored_parameters'], proof['stored_parameters'], name + ': native final stored count')
            api.require(proof['stored_parameters'] > 0, name + ': missing actual stored parameters')
        for stage in res['stages']:
            resources(stage, name, api)
            api.require(stage['training'] and stage['inference'], name + ': timing records missing')
    groups = report['main_five_seed']
    api.require(len(groups) == 18 and len({(g['method'], g['setting']) for g in groups}) == 18, 'D missing five-seed groups')
    for group in groups:
        api.require(group['method'] in D_METHODS and group['setting'] in list(D_SETTINGS)[:6], 'D unexpected seed group')
        api.require(group['seeds'] == list(range(1993, 1998)) and group['n'] == 5, 'D seed inventory differs')
        selected = [runs[f"D-{D_METHODS[group['method']]}-{group['setting']}-s{seed}"] for seed in group['seeds']]
        for key in D_METRICS:
            values = [run['metrics'][key] for run in selected]
            api.require(group[key]['values'] == values and group[key]['std_ddof'] == 0, 'D seed values/ddof differ')
            api.same_number(group[key]['mean'], statistics.mean(values), 'D mean')
            api.same_number(group[key]['std'], statistics.pstdev(values), 'D std')
    api.require(report['extensions'] == [run for run in report['runs'] if run['scope'] != 'main'], 'D extensions differ')
    expected = {f'D-ABL-{setting}-{variant.upper()}' for setting in ('A20', 'V5') for variant in ('oracle', 'random', 'uniform')}
    variants = indexed(abl['runs'], 'run_id', expected, 'D ablations', api)
    for name, row in variants.items():
        parent = runs[f"D-OURS-{row['setting']}-s1993"]
        api.require(row['parent_run_id'] == parent['run_id'] and row['seed'] == 1993 and row['scope'] == 'ablations', name + ': ablation parent')
        api.require(name == f"D-ABL-{row['setting']}-{row['variant'].upper()}", name + ': variant identity')
        evaluation = row['evaluation']
        api.require(evaluation['variant'] == row['variant'] and evaluation['reload_exact'] is None, name + ': intervention cannot claim native reload')
        api.require(evaluation['evaluation_count'] == parent['reload']['evaluation_count'], name + ': ablation coverage differs')
        counts = row['routing_counts']
        api.require(counts and all(type(v) is int and v >= 0 for v in counts.values())
                    and sum(counts.values()) == evaluation['evaluation_count'], name + ': routing coverage')
        if row['variant'] == 'oracle':
            api.same_number(row['oracle_routing_accuracy'], 1.0, name + ': oracle accuracy')
        else:
            api.require(row['oracle_routing_accuracy'] is None, name + ': not an oracle measurement')
        if row['variant'] == 'uniform':
            api.require(set(counts) == {'-1'}, name + ': uniform should not choose one expert')
        groups = [api.number(v, name) for k, v in evaluation['cnn_accy']['grouped'].items() if '-' in k]
        api.require(len(groups) == D_SETTINGS[row['setting']], name + ': incomplete class groups')
        api.require(set(evaluation['cnn_accy']['grouped']) == set(parent['reload']['cnn_accy']['grouped']),
                    name + ': ablation class ranges differ')
        api.same_number(row['micro_final'], evaluation['cnn_accy']['top1'], name + ': micro')
        api.same_number(row['task_macro_final'], statistics.mean(groups), name + ': macro')
        api.digest(row['provenance_sha256'], name + ': provenance')
        api.digest(evaluation['prediction_sha256'], name + ': prediction')
        resources(evaluation['resources'], name, api)
    return report, runs, variants


def render_d(documents, api):
    report, runs, variants = validate_d(documents, api)
    parts = [render_paper('D', api.table, lambda paper, reference, headers:
                         d_comparison(paper, reference, headers, (report, runs, variants), api)),
             '## Measured D — Tables 1/13: native micro and separate task-macro\n',
             'Five seeds 1993–1997; population standard deviation (ddof=0). Native shuffle flags are preserved. '
             'All methods require fresh-process exact final reload. Native SEMA/FT final storage includes '
             'the complete frozen backbone, heads, adapters and representation descriptors; ours stores '
             'only its LoRA/head bank. These stored counts are not comparable deployment increments. '
             'Native intermediate stages have no stored checkpoint and remain null, not zero.\n']
    parts.append(api.table(['Method / setting', *D_METRICS], [
        [f"{g['method']} {'ours' if g['method'] == 'ours' else 'repro'} / {g['setting']}",
         *(f"{g[key]['mean']:.4f} ± {g[key]['std']:.4f}" for key in D_METRICS)] for g in report['main_five_seed']]))
    parts.append('## Measured D — Tables 4/10: IN21K and 50-task extensions (seed1993 only)\n')
    parts.append(api.table(['Run', *D_METRICS], [[r['run_id'], *(r['metrics'][k] for k in D_METRICS)] for r in report['extensions']]))
    parts.append('## Measured D — Tables 2/7: final-only routing interventions\n')
    rows = [[f'D-OURS-{s}-s1993 / native', runs[f'D-OURS-{s}-s1993']['metrics']['micro_final'],
             runs[f'D-OURS-{s}-s1993']['metrics']['task_macro_final']] for s in ('A20', 'V5')]
    rows += [[name, r['micro_final'], r['task_macro_final']] for name, r in variants.items()]
    parts.append(api.table(['Run / variant', 'Micro AN', 'Task-macro AN'], rows))
    parts.append('No expansion-training ablation was approved for D. Native ours is top-1; image-only is identical and omitted.\n')
    parts.append('## Measured D — Tables 5/6/8/9, Figures 8/10: parameters, growth and timings\n')
    parts.append('Counts below are parameters, peaks/router buffers are bytes, wall/train time seconds, inference ms/image. '
                 'Every observed stage and training phase is retained; null means not recorded/not applicable. '
                 'Timing records retain observed/measured batch counts and the ten-batch warmup; zero measured batches do not imply zero latency.\n')
    resource_keys = ('final_deployed_parameters', 'final_stored_parameters', 'final_router_memory_bytes',
                     'final_router_coefficient_bytes', 'peak_allocated_bytes', 'peak_reserved_bytes',
                     'final_inference_ms_per_image')
    parts.append(api.table(['Run', *resource_keys, 'Training wall seconds'],
                          [[name, *(run['resources'][key] for key in resource_keys), run['training_wall_seconds']]
                           for name, run in runs.items() if run['seed'] == 1993]))
    parts.append(api.table(['Run', 'Training phase', 'Measured batches', 'Measured images', 'Seconds', 'Seconds/batch'],
                          [[name, phase, timing['measured_batches'], timing['measured_images'],
                            timing['seconds'], timing['seconds_per_batch']]
                           for name, run in runs.items() if run['seed'] == 1993
                           for phase, timing in run['resources']['training_by_phase'].items()]))
    for name, run in runs.items():
        if run['seed'] == 1993:
            growth_keys = ('deployed_parameters', 'stored_parameters', 'router_memory_bytes', 'router_coefficient_bytes')
            parts.extend([f'### {name}\n',
                          api.table(['Stage', *growth_keys],
                                    [[index + 1, *(stage[key] for key in growth_keys)]
                                     for index, stage in enumerate(run['resources']['stages'])]),
                          evidence_table(run['resources'], api)])
    parts.append('## Measured D — Figure 3 and complete seed-level learning curves\n')
    for name, run in runs.items():
        parts.extend([f'### {name}\n', api.table(['Stage', 'Native micro', 'Task-macro'],
                      [[i + 1, micro, macro] for i, (micro, macro) in enumerate(zip(run['metrics']['micro_curve'], run['metrics']['task_macro_curve']))]),
                      evidence_table({k: run[k] for k in ('initialization', 'training_wall_seconds', 'provenance_sha256', 'stage_metrics_sha256', 'reload', 'checkpoint_evidence')}, api)])
    parts.append('## D ablation evidence\n')
    for name, row in variants.items():
        parts.extend([f'### {name}\n', evidence_table(row, api)])
    return '\n'.join(parts)


C_TASKS = ('ScienceQA', 'TextVQA', 'Flickr30k', 'ImageNet', 'GQA', 'VQAv2')
C_ZERO = ('VizWiz', 'TextCaps', 'OCRVQA')
C_DATASETS = (*C_TASKS, *C_ZERO, 'Places365')


def c_cell(cell, dataset, variant, final, method, context, api, qualitative=False):
    api.require(cell['dataset'] == dataset and cell['variant'] == variant, context + ': wrong cell identity')
    count = cell['count']
    api.require(type(count) is int and count > 0, context + ': invalid coverage')
    for key in ('answers', 'questions', 'generator'):
        api.digest(cell[key]['sha256'], context + '/' + key)
    resources(cell['rank_resources'], context, api)
    api.require(all(row['ok'] is True for row in cell['rank_resources']), context + ': failed generation')
    if final:
        api.require(cell['reload_exact'] is True, context + ': missing independent final reload')
        api.digest(cell['reload']['answers']['sha256'], context + '/reload answers')
        api.require(cell['reload']['count'] == count, context + ': reload coverage')
        resources(cell['reload']['rank_resources'], context + '/reload', api)
    if method == 'ours':
        counts = cell['routing_counts']
        api.require(counts and all(type(v) is int and v >= 0 for v in counts.values())
                    and sum(counts.values()) == count, context + ': incomplete routing counts')
        if variant == 'oracle':
            api.require(counts.get(str(C_TASKS.index(dataset))) == count, context + ': oracle not exact')
    if qualitative:
        api.require(count == 5 and len(cell['examples']) == 5, context + ': qualitative first-five incomplete')
        api.require([row['source_index'] for row in cell['examples']] == list(range(5)), context + ': qualitative order')
        api.require(all(isinstance(row['prediction'], str) and isinstance(row['question'], dict)
                        for row in cell['examples']), context + ': qualitative content missing')
    else:
        api.number(cell['score'], context + ': score')
        positive, negative = cell['if_positive'], cell['if_negative']
        api.require(type(positive) is int and type(negative) is int and min(positive, negative) >= 0
                    and positive + negative == count, context + ': IF decision coverage')
        api.same_number(cell['if_rate'], 100 * positive / count, context + ': IF rate')
        for key in ('scorer', 'if_predicate', 'score_artifact', 'if_artifact'):
            api.digest(cell[key]['sha256'], context + '/' + key)


def c_evaluation(evaluation, datasets, variants, run, stage, context, api, qualitative=False):
    api.require(evaluation['ok'] is True and evaluation['scope'] == 'full'
                and evaluation['diagnostic_only'] is False, context + ': non-full evaluation')
    api.require(evaluation['stage'] == stage and evaluation['method'] == run['method']
                and evaluation['instruction_mode'] == run['instruction_mode'], context + ': evaluation metadata')
    api.require(set(evaluation['cells']) == set(variants), context + ': incomplete variants')
    api.digest(evaluation['report_evidence']['sha256'], context + ': evaluation report')
    for variant in variants:
        api.require(set(evaluation['cells'][variant]) == set(datasets), context + ': incomplete dataset cells')
        for dataset, cell in evaluation['cells'][variant].items():
            c_cell(cell, dataset, variant, stage == 6, run['method'], context + '/' + dataset, api, qualitative)


def c_stage(stage, run, index, previous, context, api, shot=None):
    api.require(stage['ok'] is True and stage['training_ok'] is True and stage['scope'] == 'full'
                and stage['diagnostic_only'] is False, context + ': non-full training')
    api.require(stage['method'] == run['method'] and stage['instruction_mode'] == run['instruction_mode']
                and stage['stage'] == index and stage['shot'] == shot and stage['global_batch'] == 64,
                context + ': training contract')
    api.digest(stage['report_evidence']['sha256'], context + ': stage report')
    api.require(hashes({'checkpoint_sha256': stage['checkpoint_sha256']}, context, api), context + ': checkpoint hashes')
    if previous is not None:
        api.require(stage['previous_checkpoint_sha256'] == previous['checkpoint_sha256'], context + ': wrong parent checkpoint')
    api.require(stage['lr_trace'] and all('learning_rate' in row for row in stage['lr_trace']), context + ': missing LR trace')
    provenance = stage['resources']
    api.require(len(provenance) == (1 if run['method'] == 'ours' else 4), context + ': missing rank provenance')
    for rank in provenance:
        api.require(rank['ok'] is True and rank['world_size'] == 4 and rank['environment'], context + ': failed training rank')
        source_hashes = rank['source_sha256' if run['method'] == 'ours' else 'source_hashes']
        api.require(isinstance(source_hashes, dict) and source_hashes, context + ': source hashes missing')
        for source, value in source_hashes.items():
            api.digest(value, context + ': source ' + source)
        args = rank['training_arguments']
        micro, accum = (8, 2) if shot is None and index <= 4 else (4, 4)
        for key, value in {'per_device_train_batch_size': micro, 'gradient_accumulation_steps': accum,
                           'num_train_epochs': 1, 'learning_rate': 1e-4, 'weight_decay': .01,
                           'warmup_ratio': .03, 'seed': 42, 'bf16': True, 'gradient_checkpointing': True,
                           'lr_scheduler_type': 'cosine'}.items():
            api.require(args[key] == value, context + ': changed ' + key)
        api.require(args['max_steps'] <= 0, context + ': capped training')
        if run['method'] == 'ours':
            api.require(rank['expert_sha256_before'] == rank['expert_sha256_after'][:-1], context + ': old expert changed')
            api.require(rank['ours_arguments']['ours_router_memory'] == 128, context + ': router memory')
            api.require(rank['trainable_parameters'] == 4194304, context + ': q/v rank8 parameter count')
        else:
            api.require(rank['scheduler_class'] and rank['engine_scheduler_class'], context + ': actual scheduler unknown')
    # Provenance contains signed model statistics and argument sentinels too;
    # do not treat the whole record as a nonnegative numeric resource vector.
    api.require(provenance, context + ': missing resource provenance')


def validate_c(documents, api):
    api.require(len(documents) == 1, 'C needs one complete campaign collector')
    report = documents[0]
    api.require(report['schema_version'] == 1 and report['scope'] == 'full'
                and report['diagnostic_only'] is False, 'C full schema differs')
    expected = {f'C-{mode.upper()}-{method.upper()}': (mode, method)
                for mode in ('single', 'multi') for method in ('ours', 'smolora', 'seqlora')}
    runs = report['runs']
    api.require(isinstance(runs, dict) and set(runs) == set(expected), 'C missing/unexpected six runs')
    api.require(report['shared_assets']['ok'] is True and set(report['smoke_gates']) == {'ours', 'smolora', 'seqlora'},
                'C missing shared assets or smoke gate attestations')
    for name, run in runs.items():
        api.require((run['instruction_mode'], run['method']) == expected[name] and run['tasks'] == list(C_TASKS),
                    name + ': run identity')
        compare_metrics(run['metrics'], api._METRICS.ap_map_bwt(run['matrix'], list(C_TASKS)), name, api)
        api.require(len(run['stages']) == len(run['evaluations']) == 6, name + ': incomplete stage records')
        previous = None
        for index, (stage, evaluation) in enumerate(zip(run['stages'], run['evaluations']), 1):
            c_stage(stage, run, index, previous, name, api)
            c_evaluation(evaluation, C_TASKS[:index], ('native',), run, index, name, api)
            api.require(stage['evaluation']['sha256'] == evaluation['report_evidence']['sha256'], name + ': stage evaluation link')
            for dataset, cell in evaluation['cells']['native'].items():
                api.same_number(run['matrix'][C_TASKS[index - 1]][dataset], cell['score'], name + ': matrix cell')
            previous = stage
        final = run['evaluations'][-1]['cells']['native']
        api.require(run['if_rates'] == {task: final[task]['if_rate'] for task in C_TASKS}, name + ': IF final rates')
        api.same_number(run['metrics']['MIF'], statistics.mean(run['if_rates'].values()), name + ': MIF')
        zero = run['zero_shot']
        c_evaluation(zero['evaluation'], C_ZERO, ('native',), run, 6, name + '/ZS', api)
        for key, field in (('scores', 'score'), ('if_rates', 'if_rate')):
            api.require(zero[key] == {task: zero['evaluation']['cells']['native'][task][field] for task in C_ZERO},
                        name + ': zero-shot values')
        api.same_number(zero['AP'], statistics.mean(zero['scores'].values()), name + ': ZS AP')
        api.same_number(zero['MIF'], statistics.mean(zero['if_rates'].values()), name + ': ZS MIF')
        few = run['few_shot']
        api.require(set(few['branches']) == {'5', '10'}, name + ': missing independent few-shot branches')
        for shot, branch in few['branches'].items():
            c_stage(branch['stage'], run, 6, previous, name + '/FS' + shot, api, int(shot))
            c_evaluation(branch['evaluation'], ('Places365',), ('native',), run, 6, name + '/FS' + shot, api)
            cell = branch['evaluation']['cells']['native']['Places365']
            api.same_number(branch['score'], cell['score'], name + ': FS score')
            api.same_number(branch['if_rate'], cell['if_rate'], name + ': FS IF')
        api.same_number(few['AP'], statistics.mean(branch['score'] for branch in few['branches'].values()), name + ': FS AP')
        api.same_number(few['MIF'], statistics.mean(branch['if_rate'] for branch in few['branches'].values()), name + ': FS MIF')
        api.require(set(run['qualitative']) == {'1', '6'}, name + ': missing qualitative stages')
        for index, evaluation in run['qualitative'].items():
            c_evaluation(evaluation, ('ScienceQA', 'Flickr30k'), ('native',), run, int(index), name + '/qual', api, True)
    ours = runs['C-SINGLE-OURS']
    ablations = report['ablations']
    c_evaluation(ablations, C_TASKS, api.VARIANTS, ours, 6, 'C ablations', api)
    api.require(set(ablations['metrics']) == set(api.VARIANTS), 'C missing ablation metrics')
    for variant, cells in ablations['cells'].items():
        compare_metrics(ablations['metrics'][variant],
                        {'AP': statistics.mean(c['score'] for c in cells.values()),
                         'MIF': statistics.mean(c['if_rate'] for c in cells.values())}, variant, api)
    for task in C_TASKS:
        api.same_number(ablations['cells']['native'][task]['score'], ours['matrix'][C_TASKS[-1]][task], 'C native ablation')
    routing = report['routing']
    c_evaluation(routing, C_DATASETS, ('native',), ours, 6, 'C routing', api)
    api.require(set(routing['histograms']) == set(C_DATASETS), 'C missing ten routing datasets')
    for dataset, hist in routing['histograms'].items():
        cell = routing['cells']['native'][dataset]
        api.require(hist['counts'] == cell['routing_counts'] and hist['count'] == cell['count'], 'C histogram coverage')
        api.require(set(hist['ratios']) == set(hist['counts']), 'C ratio keys differ')
        for expert, count in hist['counts'].items():
            api.require(expert in {str(i) for i in range(6)}, 'C routing must use final six-expert bank')
            api.same_number(hist['ratios'][expert], count / hist['count'], 'C routing fraction')
    return report


def render_c(documents, api):
    report = validate_c(documents, api)
    runs = report['runs']
    parts = [render_paper('C', api.table, lambda paper, reference, headers:
                         c_comparison(paper, reference, headers, report, api)),
             '## Measured C — Table 1: upstream final performance\n',
             'Seed42, one epoch, global batch64, BF16. Ours freezes CLIP/projector/Vicuna and trains q/v rank8 experts; '
             'native SeqLoRA/SMoLoRA use FFN adapters and train projector groups. No significance claim. '
             'Scores retain native caption scales above100. MIF is a dataset-macro percentage, never question-weighted. '
             'Valid imageless ScienceQA questions are retained: router-only zero pixels, native generation without image.\n']
    parts.append(api.table(['Run / kind', *C_TASKS, 'AP', 'MAP', 'BWT', 'MIF'],
                          [[name + (' / ours' if run['method'] == 'ours' else ' / repro'),
                            *(run['matrix'][C_TASKS[-1]][t] for t in C_TASKS),
                            *(run['metrics'][k] for k in ('AP', 'MAP', 'BWT', 'MIF'))] for name, run in runs.items()]))
    parts.append('## Measured C — Table 2: downstream zero-shot\n')
    parts.append(api.table(['Run', *C_ZERO, 'AP', 'MIF'],
                          [[name, *(run['zero_shot']['scores'][t] for t in C_ZERO),
                            run['zero_shot']['AP'], run['zero_shot']['MIF']] for name, run in runs.items()]))
    parts.append('## Measured C — Table 3: independent Places365 branches\n')
    parts.append(api.table(['Run', '5-shot', '10-shot', 'AP', 'MIF'],
                          [[name, *(run['few_shot']['branches'][s]['score'] for s in ('5', '10')),
                            run['few_shot']['AP'], run['few_shot']['MIF']] for name, run in runs.items()]))
    parts.append('## Measured C — per-dataset instruction following\n')
    for name, run in runs.items():
        rates = {**run['if_rates'], **run['zero_shot']['if_rates'],
                 **{'Places365 FS' + shot: branch['if_rate'] for shot, branch in run['few_shot']['branches'].items()}}
        parts.extend([f'### {name}\n', api.table(['Dataset / branch', 'IF %'], rates.items())])
    parts.append('## Measured C — Tables 5/6 and Figure 4: all 21-cell matrices\n')
    for name, run in runs.items():
        parts.extend([f'### {name}\n', api.render_matrix(run['matrix'], C_TASKS)])
    parts.append('## Measured C — Table 4 correspondence: final-only ours routing interventions\n')
    parts.append('These are not SMoLoRA VU/IF/fusion training ablations. No stagewise MAP/BWT is inferred from final-only interventions.\n')
    parts.append(api.table(['Variant', *C_TASKS, 'AP', 'MIF'],
                          [[v, *(report['ablations']['cells'][v][t]['score'] for t in C_TASKS),
                            report['ablations']['metrics'][v]['AP'], report['ablations']['metrics'][v]['MIF']]
                           for v in api.VARIANTS]))
    parts.append('## Measured C — Figure 6 correspondence: full ten-dataset routing distribution\n')
    parts.append('Places365 here uses the final upstream six-expert bank, not a few-shot seventh expert.\n')
    parts.append(api.table(['Dataset', 'Expert', 'Count', 'Fraction', 'Total'],
                          [[dataset, expert, count, hist['ratios'][expert], hist['count']]
                           for dataset, hist in report['routing']['histograms'].items()
                           for expert, count in hist['counts'].items()]))
    parts.append('## Measured C — REPORT-QUAL-C (native first five, no cherry picking)\n')
    for name, run in runs.items():
        for stage, evaluation in run['qualitative'].items():
            parts.append(api.table(['Run', 'Stage', 'Dataset', 'Source index', 'Native question record', 'Prediction'],
                                  [[name, stage, dataset, row['source_index'], json.dumps(row['question'], ensure_ascii=False), row['prediction']]
                                   for dataset, cell in evaluation['cells']['native'].items() for row in cell['examples']]))
    parts.extend(['## C native conditions\n', '\n'.join('- ' + item for item in report['conditions']),
                  '## C resources, actual scheduler/LR traces, checkpoint/reload and scorer evidence\n',
                  'Full per-stage/rank records follow; units and storage scope remain as recorded. Smoke entries below are gate hashes only, never scores.\n'])
    for name, run in runs.items():
        parts.extend([f'### {name}\n', evidence_table({key: run[key] for key in
                      ('stages', 'evaluations', 'zero_shot', 'few_shot')}, api)])
    parts.extend(['### Ablation/routing provenance\n', evidence_table({'ablations': report['ablations'], 'routing': report['routing']}, api),
                  '### Shared immutable assets and prerequisite smoke receipts\n',
                  evidence_table({'shared_assets': report['shared_assets'], 'smoke_gates': report['smoke_gates']}, api)])
    return '\n'.join(parts)


def b_inference(record, context, api):
    count = record['questions']
    api.require(type(count) is int and count > 0, context + ': missing question count')
    ranks = record['per_rank']
    api.require(len(ranks) == 2 and [row['rank'] for row in ranks] == [0, 1], context + ': missing inference ranks')
    api.require(sum(row['questions'] for row in ranks) == count, context + ': rank coverage differs')
    for row in ranks:
        api.digest(row['provenance_sha256'], context + ': inference provenance')
        api.same_number(row['inference_seconds'], row['generation_seconds'] + row['routing_seconds'], context + ': timing sum')
        api.require(row['peak_reserved_bytes'] >= row['peak_allocated_bytes'] >= 0, context + ': invalid peaks')
    api.same_number(record['inference_seconds'], sum(row['inference_seconds'] for row in ranks), context + ': total time')
    api.same_number(record['inference_ms_per_question'], 1000 * record['inference_seconds'] / count, context + ': latency')


def validate_b(documents, api):
    expected = {(method, direction) for direction, methods in
                (('forward', ('ours', 'clmoe', 'vanilla')), ('reverse', ('ours', 'clmoe')))
                for method in methods}
    runs = {}
    for report in documents:
        identity = report['method'], report['direction']
        api.require(identity in expected and identity not in runs, 'B unexpected/duplicate method/order')
        api.require(report['scope'] == 'full' and report['diagnostic_only'] is False, 'B non-full matrix')
        name = 'B-' + ('FWD' if identity[1] == 'forward' else 'REV') + '-' + identity[0].upper()
        tasks = list(B_TASKS if identity[1] == 'forward' else reversed(B_TASKS))
        api.require(report['tasks'] == tasks, name + ': task order differs')
        compare_metrics(report['metrics'], api._METRICS.ap_af_diag(report['matrix'], tasks), name, api)
        api.require(report['reload_exact'] is True, name + ': missing exact final ten-task reload')
        api.require(len(report['evidence']) == 10 and [row['stage'] for row in report['evidence']] == list(range(1, 11)),
                    name + ': stage evidence incomplete')
        for row in report['evidence']:
            for key in ('training_sha256', 'evaluation_sha256'):
                api.digest(row[key], name + '/' + key)
            api.require(hashes({'checkpoint_sha256': row['checkpoint_sha256']}, name, api), name + ': checkpoint hashes missing')
        resources(report['resources'], name, api)
        api.require(len(report['resources']) == 10 and [row['stage'] for row in report['resources']] == list(range(1, 11)),
                    name + ': missing per-stage resources')
        api.require(report['native_score_precision'] and report['reload_scope'], name + ': scorer/reload condition missing')
        api.require(report['frozen_experts_unchanged'] is (True if identity[0] == 'ours' else None),
                    name + ': invalid frozen-expert attestation')
        if identity[0] == 'clmoe':
            momentum = report['momentum']
            for key in ('tensor_count', 'element_count', 'changed_tensor_count', 'changed_element_count'):
                api.require(type(momentum[key]) is int and momentum[key] >= 0, name + ': invalid momentum count')
            api.require(momentum['tensor_count'] > 0 and momentum['element_count'] > 0
                        and momentum['changed_tensor_count'] <= momentum['tensor_count']
                        and momentum['changed_element_count'] <= momentum['element_count'], name + ': momentum count range')
            api.require(momentum['key_shape_dtype_identity'] is True
                        and momentum['momentum_noop'] is (momentum['changed_tensor_count'] == 0),
                        name + ': inconsistent actual momentum inspection')
            for key in ('sha256', 'raw_sha256', 'merged_sha256'):
                api.digest(momentum['evidence'][key], name + ': momentum ' + key)
        for index, row in enumerate(report['resources'], 1):
            for key in ('trainable_parameters', 'stored_parameters', 'wall_seconds', 'mean_train_microstep_seconds'):
                api.require(api.number(row[key], name + '/' + key) > 0, name + ': missing measured ' + key)
            for key in ('router_memory_bytes', 'router_coefficient_bytes'):
                api.require(api.number(row[key], name + '/' + key) >= 0, name + ': invalid ' + key)
            api.require(len(row['per_rank']) == 2 and row['provenance'] and row['storage_scope'], name + ': rank/storage evidence')
            api.require(set(row['inference']) == set(tasks[:index]), name + ': missing stage inference cells')
            for task, record in row['inference'].items():
                b_inference(record, name + '/' + task, api)
            question_count = sum(record['questions'] for record in row['inference'].values())
            elapsed = sum(record['inference_seconds'] for record in row['inference'].values())
            api.same_number(row['inference_ms_per_question'], 1000 * elapsed / question_count, name + ': stage latency')
        if identity[1] == 'forward':
            qualitative = report['qualitative']
            api.require(all(key in qualitative for key in
                            ('selection', 'question_id', 'question', 'image', 'reference', 'stage1', 'final')),
                        name + ': deterministic qualitative evidence incomplete')
            api.require(all(isinstance(qualitative[key], str) for key in ('question', 'stage1', 'final')),
                        name + ': invalid qualitative text')
        runs[identity] = report
    api.require(set(runs) == expected, 'B missing main runs: ' + str(sorted(expected - set(runs))))
    selected = [runs[(method, 'forward')]['qualitative']['question_id'] for method in ('ours', 'clmoe', 'vanilla')]
    api.require(len(set(selected)) == 1, 'B qualitative methods evaluated different selected questions')
    ablations = runs[('ours', 'forward')]['ablations']
    api.require(set(ablations) == set(api.VARIANTS), 'B missing final routing variants')
    for variant, item in ablations.items():
        api.require(set(item['scores']) == set(B_TASKS), 'B ablation missing final task scores')
        for task, value in item['scores'].items():
            api.require(0 <= api.number(value, 'B ablation') <= 100, 'B invalid native percent')
        api.same_number(item['AP'], statistics.mean(item['scores'].values()), 'B ablation AP')
        api.require(hashes(item['evidence'], 'B ablation evidence', api), 'B missing ablation hashes')
        api.require(set(item['resources']) == set(B_TASKS), 'B ablation resource task coverage')
        for task, record in item['resources'].items():
            b_inference(record, 'B ablation/' + task, api)
        resources(item['resources'], 'B ablation resources', api)
        if variant == 'native':
            api.require(item['scores'] == runs[('ours', 'forward')]['matrix'][B_TASKS[-1]], 'B native ablation differs')
    return runs


def render_b(documents, api):
    runs = validate_b(documents, api)
    parts = [render_paper('B', api.table, lambda paper, reference, headers:
                         b_comparison(paper, reference, headers, runs, api)),
             '## Measured B — Table 1 and supplementary per-task results\n',
             'Seed42 (HF Trainer default; not specified by paper), BF16, 1 epoch/task, global batch16. '
             'Native CL4VQA single-answer case-insensitive EM and printed two-decimal score artifacts are preserved. '
             'Public annotations differ from paper counts; no resplitting/filtering. AF is diagonal-minus-final '
             'over nine old tasks, not Protocol A max-based Forget. Final rows have separate-process exact repeated '
             'generation; intermediate stage cells are separate evaluation processes, not duplicate-generation claims.\n']
    for direction in ('forward', 'reverse'):
        parts.append(f'### {direction}\n')
        selected = [(method, run) for (method, order), run in runs.items() if order == direction]
        parts.append(api.table(['Method / kind', *B_TASKS, 'AP', 'AF (diagonal)'],
                              [[method + (' / ours' if method == 'ours' else ' / repro'),
                                *(run['matrix'][run['tasks'][-1]][task] for task in B_TASKS),
                                run['metrics']['AP'], run['metrics']['AF']] for method, run in selected]))
    parts.append('## Measured B — Table 4 forward/reverse comparison\n')
    parts.append(api.table(['Method / kind', 'Forward AP', 'Forward AF', 'Reverse AP', 'Reverse AF'],
                          [[method + (' / ours' if method == 'ours' else ' / repro'),
                            *(runs[(method, direction)]['metrics'][key]
                              for direction in ('forward', 'reverse') for key in ('AP', 'AF'))]
                           for method in ('clmoe', 'ours')]))
    parts.append('## Measured B — all five 55-cell native stage matrices\n')
    for (method, direction), run in runs.items():
        parts.extend([f'### {method} / {direction}\n', api.render_matrix(run['matrix'], run['tasks'])])
    parts.append('## Measured B — final-only six routing variants (Table 2 correspondence)\n')
    parts.append('These ours-specific interventions do not reproduce MMoE/RMoE components. '
                 'AF is not invented for final-only intervention rows: no matching intervened diagonal was measured.\n')
    ablations = runs[('ours', 'forward')]['ablations']
    parts.append(api.table(['Variant', *B_TASKS, 'Final AP'],
                          [[variant, *(ablations[variant]['scores'][task] for task in B_TASKS),
                            ablations[variant]['AP']] for variant in api.VARIANTS]))
    parts.append('## Measured B — REPORT-QUAL-B\n')
    parts.append('Deterministic first recognition question whose text begins “What is the weather like”; '
                 'otherwise the first recognition question. Same question across methods.\n')
    parts.append(api.table(['Method', 'Question ID', 'Question', 'Image', 'Reference', 'Stage1', 'Final'],
                          [[method, *(runs[(method, 'forward')]['qualitative'][key] for key in
                                      ('question_id', 'question', 'image', 'reference', 'stage1', 'final'))]
                           for method in ('vanilla', 'clmoe', 'ours')]))
    parts.append('## B native implementation conditions, resources and evidence\n')
    parts.append('Ours freezes CLIP/projector/Vicuna and trains q/v rank8; native baselines use FFN LoRA/MoE '
                 'and train projector groups. Public task-level routing is not silently restored from equations. '
                 'Momentum inspection is reported as observed, including zero changed tensors if native key matching '
                 'makes momentum ineffective. Source/precision/scorer identities and per-stage measurements follow. '
                 'Unknown resource fields remain null, not zero; stored parameter scopes are not pooled.\n')
    resource_keys = ('stage', 'trainable_parameters', 'stored_parameters', 'router_memory_bytes',
                     'router_coefficient_bytes', 'wall_seconds', 'mean_train_microstep_seconds',
                     'inference_ms_per_question')
    parts.append(api.table(['Method / order', *resource_keys],
                          [[method + '/' + direction, *(row[key] for key in resource_keys)]
                           for (method, direction), run in runs.items() for row in run['resources']]))
    for (method, direction), run in runs.items():
        parts.extend([f'### {method} / {direction}\n',
                      evidence_table({key: value for key, value in run.items()
                                      if key not in ('matrix', 'metrics', 'qualitative')}, api)])
    return '\n'.join(parts)


def render_protocol(directory, protocol, api):
    documents, sources = load(directory, protocol, api)
    renderer = {'B': render_b, 'C': render_c, 'D': render_d}[protocol]
    text = renderer(documents, api)
    return text + '\n## Recovered collector inventory\n\n' + api.table(
        ['Recovered JSON', 'Local SHA-256'], sources) + (
        '\nCollector attestations authenticate original files before recovery. This local report validates '
        'the self-contained collected values, IDs, hashes and coverage; it does not reopen remote paths. '
        'Paper rows are literal citations, not fabricated missing measurements.\n')
