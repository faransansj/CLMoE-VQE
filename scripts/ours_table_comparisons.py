"""Place validated measurements directly below their cited primary-paper panel.

Paper rows stay literal. Non-equivalent component interventions, denominators,
and timing estimands get a separate explicitly labeled block, never fake cells.
"""
from statistics import mean


D_SETTINGS = ('C100', 'R5', 'R10', 'R20', 'A20', 'V5')
D_COST_SETTINGS = ('C100', 'R20', 'A20', 'V5')
D_LABELS = {'ours': 'OURS', 'sema': 'SEMA', 'ft_adapter': 'FTADAPTER'}
B_TASKS = ('recognition', 'location', 'judge', 'commonsense', 'count', 'action',
           'color', 'type', 'subcategory', 'causal')
C_TASKS = ('ScienceQA', 'TextVQA', 'Flickr30k', 'ImageNet', 'GQA', 'VQAv2')
C_ZERO = ('VizWiz', 'TextCaps', 'OCRVQA')


def block(table, headers, values, note, title='Measured rows appended to this paper panel'):
    return '\n#### ' + title + '\n\n' + note + '\n\n' + table(headers, values)


def label(method):
    return 'Ours (measured)' if method == 'ours' else method + ' (repro, measured)'


def a_comparison(paper, reference, headers, training, evaluations, api):
    note = ('Campaign measurements, not newly reproduced VQACL/QUAD comparator rows. '
            'Pretrained-T5-preserving BF16/frozen-backbone initialization differs from the original paper condition. '
            'Paper numbers above remain untouched; no measured SCoT row is inferred from these ours summaries.')
    def metrics(name, subset='all'):
        return training[name]['metrics']['test'][subset]
    def folds(short):
        return [f'A-{short}-COMP-G{fold}' for fold in (range(1, 6) if short == 'VQA' else range(5))]
    if reference == 'Table 1':
        values = ['Ours (measured; condition differs)']
        for short in ('VQA', 'NQA'):
            standard = metrics(f'A-{short}-STD')
            novel = [metrics(name, 'novel') for name in folds(short)]
            values.extend([standard['AP'], standard['Forget']])
            if short == 'VQA':
                values.extend([mean(row['supplementary_6type_AP'] for row in novel), '— (6-type Forget not collected)'])
            else:
                values.extend([mean(row['AP'] for row in novel), mean(row['Forget'] for row in novel)])
        text = block(api.table, headers, [values], note + ' Novel AP uses all five folds: VQAv2 supplementary six-type '
                     'and NExT-QA native seven-type. The six-type forgetting cell is structurally unavailable '
                     'in this collector and is not filled with nine-task forgetting.')
        native = [[short, len(api.TASKS['vqav2' if short == 'VQA' else 'nextqa']) - 1,
                   mean(metrics(name, 'novel')['AP'] for name in folds(short)),
                   mean(metrics(name, 'novel')['Forget'] for name in folds(short))] for short in ('VQA', 'NQA')]
        return text + block(api.table, ['Dataset', 'Native novel task denominator', 'Novel AP', 'Novel Forget (max)'],
                            native, 'Separate native composition denominator; never substitute these columns into '
                            'the VQAv2 six-type panel.', 'Native-denominator measurements for this panel')
    if reference == 'Table 2':
        values, native = [], []
        for short, dataset in (('VQA', 'VQAv2'), ('NQA', 'NExT-QA')):
            key = 'supplementary_6type_AP' if short == 'VQA' else 'AP'
            pairs = [[metrics(name, subset)[key] for subset in ('novel', 'seen')] for name in folds(short)]
            values.append([dataset + ' / Ours (measured)', *(v for pair in pairs for v in pair),
                           *(mean(pair[i] for pair in pairs) for i in (0, 1))])
            for group, name in enumerate(folds(short), 1):
                native.append([dataset, group, name, metrics(name, 'novel')['AP'], metrics(name, 'seen')['AP']])
        return block(api.table, headers, values, note + ' VQAv2 uses the separately collected supplementary six-type '
                     'AP, not native nine-type AP. NExT-QA uses native seven-type AP. Paper Group-1 maps to '
                     'campaign VQAv2 G1 and NExT-QA G0. Means are five-fold means, not seed means.') + block(
                     api.table, ['Dataset', 'Paper group', 'Run', 'Native Novel AP', 'Native Seen AP'], native,
                     'Native nine/seven-type values retained separately.', 'Native-denominator fold measurements')
    # Method-specific paper components cannot be given fictitious campaign equivalents.
    selected = ('A-NQA-STD', 'A-NQA-STD-NOEXP', 'A-NQA-COMP-G0', 'A-NQA-COMP-G0-NOEXP') if paper == 'VQACL' else (
        'A-VQA-STD', 'A-VQA-STD-NOEXP', 'A-NQA-STD', 'A-NQA-STD-NOEXP')
    values = [[name, subset, result['AP'], result['Forget'], result['BWT']]
              for name in selected for subset, result in training[name]['metrics']['test'].items()]
    text = block(api.table, ['Run', 'Native subset', 'AP', 'Forget (max)', 'BWT'], values,
                 note + ' Ours no-expansion is not removal of VQACL SS/SI or QUAD QR/ACD. These are separately '
                 'approved training interventions; no equivalence to the paper component rows is claimed.',
                 'Ours-specific interventions corresponding to this ablation panel')
    routing = []
    for name, report in evaluations.items():
        if name.startswith('A-ABL-'):
            for item in report['series']:
                for subset, result in item['metrics'].items():
                    routing.append([name, item['variant'], subset, result['AP'], result['Forget'], result['BWT']])
    return text + api.table(['Run', 'Routing variant', 'Native subset', 'AP', 'Forget (max)', 'BWT'], routing)


def b_comparison(paper, reference, headers, runs, api):
    def final(run):
        return [run['matrix'][run['tasks'][-1]][task] for task in B_TASKS]
    note = ('Measured native CL4VQA EM, published two-decimal scoring, seed42/BF16. Public annotation counts and '
            'frozen q/v-rank8 ours versus native FFN/projector adaptation differ as documented; AF remains diagonal-based.')
    for direction in ('forward', 'reverse'):
        observed = runs[('clmoe', direction)]['momentum']
        note += (f" Actual CL-MoE stage2 {direction} momentum inspection: "
                 f"{observed['changed_tensor_count']}/{observed['tensor_count']} tensors and "
                 f"{observed['changed_element_count']}/{observed['element_count']} elements changed"
                 + (" (native momentum no-op)." if observed['momentum_noop'] else "."))
    if reference.startswith('Table 1') or paper == 'CL-MoE supplement':
        direction = 'reverse' if paper == 'CL-MoE supplement' else 'forward'
        values = [[label(method), *final(run), run['metrics']['AP'], run['metrics']['AF']]
                  for (method, order), run in runs.items() if order == direction]
        return block(api.table, headers, values, note)
    if reference == 'Table 4':
        values = [[label(method), *(runs[(method, direction)]['metrics'][key]
                                   for direction in ('forward', 'reverse') for key in ('AP', 'AF'))]
                  for method in ('clmoe', 'ours')]
        return block(api.table, headers, values, note + ' Reverse Vanilla was not approved and is not synthesized.')
    ablations = runs[('ours', 'forward')]['ablations']
    return block(api.table, ['Ours final-only routing variant', *B_TASKS, 'Final AP'],
                 [[variant, *(ablations[variant]['scores'][task] for task in B_TASKS), ablations[variant]['AP']]
                  for variant in api.VARIANTS],
                 note + ' These evaluation-only interventions are not the paper MMoE/RMoE training components. '
                 'No intervened diagonal exists, so AF is deliberately not a column here.',
                 'Separate ours-specific routing intervention block')


def c_comparison(paper, reference, headers, report, api):
    runs = report['runs']
    note = ('Measured native score scales (including unnormalized caption scores), seed42/BF16, first-stage LLaVA. '
            'Ours freezes projector/base and adapts q/v rank8; repro methods retain native FFN/projector behavior. '
            'Native Flickr CIDEr behavior and OCR Samples defect are preserved. MIF is dataset-macro percent.')
    if reference.startswith('Table 1'):
        mode = 'single' if 'single' in reference else 'multi'
        values = [[label(run['method']), *(run['matrix'][C_TASKS[-1]][task] for task in C_TASKS),
                   *(run['metrics'][key] for key in ('AP', 'MAP', 'BWT', 'MIF'))]
                  for run in runs.values() if run['instruction_mode'] == mode]
        return block(api.table, headers, values, note)
    if reference == 'Table 2':
        values = [[run['instruction_mode'] + ' / ' + label(run['method']),
                   *(run['zero_shot']['scores'][task] for task in C_ZERO), run['zero_shot']['AP'], run['zero_shot']['MIF']]
                  for run in runs.values()]
        return block(api.table, headers, values, note + ' All use their final upstream VQAv2 checkpoint, with no adaptation to these three datasets.')
    if reference == 'Table 3':
        values = [[run['instruction_mode'] + ' / ' + label(run['method']),
                   *(run['few_shot']['branches'][shot]['score'] for shot in ('5', '10')),
                   run['few_shot']['AP'], run['few_shot']['MIF']] for run in runs.values()]
        return block(api.table, headers, values, note + ' Independent 5/10-shot branches both start from the same final upstream state; AP/MIF average those two branches.')
    if reference == 'Table 4':
        ablation = report['ablations']
        values = [[variant, *(ablation['cells'][variant][task]['score'] for task in C_TASKS),
                   ablation['metrics'][variant]['AP'], ablation['metrics'][variant]['MIF']] for variant in api.VARIANTS]
        return block(api.table, ['Ours single-type final-only variant', *C_TASKS, 'Final AP', 'MIF'], values,
                     note + ' Not VU/IF/AF component removal. Final-only interventions cannot supply stagewise MAP/BWT; '
                     'neither metric is inferred or filled.', 'Separate ours-specific evaluation intervention block')
    mode = 'single' if 'single' in reference else 'multi'
    method = 'seqlora' if reference.startswith('Table 5') else 'smolora'
    parts = []
    for selected in (method, 'ours'):
        run = runs[f'C-{mode.upper()}-{selected.upper()}']
        values = [[task, *(run['matrix'][task].get(other, '—') for other in C_TASKS)] for task in C_TASKS]
        parts.append(block(api.table, headers, values, note + ' Dashes are structurally untrained future-task cells, not zero scores.',
                           label(selected) + ' — matching ' + mode + ' stage matrix'))
    return '\n'.join(parts)


def d_comparison(paper, reference, headers, collected, api):
    report, runs, variants = collected
    note = ('Measured native micro accuracy, not task-macro. Main results use seeds1993–1997; extension/resource '
            'rows use seed1993 only. Native shuffle/initialization flags are preserved. The measured main '
            '“IN1K” initialization resolves to timm/vit_base_patch16_224.augreg2_in21k_ft_in1k '
            '(IN21K pretraining followed by IN1K fine-tuning, not IN1K-only pretraining); the IN21K '
            'extension resolves to timm/vit_base_patch16_224.augreg_in21k. Actual pretrained configurations '
            'and checkpoint identities are retained per run below. FT Adapter is the approved campaign '
            'implementation that keeps training the first adapter/global head and skips SEMA expansion '
            'and RD training; it is not an upstream FT learner. Ours LoRA+local heads '
            'and native adapters/global head are distinct adaptation architectures.')
    def main_value(method, setting, key, uncertainty=False):
        group = next(row for row in report['main_five_seed'] if row['method'] == method and row['setting'] == setting)
        result = group[key]
        return f"{result['mean']:.4f} ± {result['std']:.4f}" if uncertainty else result['mean']
    def selected_run(method, setting, extension=False):
        return runs[f"D-{D_LABELS[method]}-{'IN21K-' if extension else ''}{setting}-s1993"]
    if reference in ('Table 1', 'Table 13', 'Table 7'):
        values = [[label(method), *(main_value(method, setting, key, reference == 'Table 13')
                                   for setting in D_SETTINGS for key in ('micro_average', 'micro_final'))]
                  for method in ('ft_adapter', 'sema', 'ours')]
        text = block(api.table, headers, values, note + (' Population std ddof=0; paper ddof unspecified.' if reference == 'Table 13' else
                     ' Entries are five-seed means; full seed values and population std appear in the Table13 correspondence.'))
        if reference != 'Table 7':
            return text
        return text + d_interventions(runs, variants, api, note)
    if reference == 'Table 2':
        # Five-seed native full-run rows have both average and final metrics.
        values = [[label(method), *(main_value(method, setting, key)
                                   for setting in ('A20', 'V5') for key in ('micro_average', 'micro_final'))]
                  for method in ('ft_adapter', 'sema', 'ours')]
        return block(api.table, headers, values, note + ' These are complete native method runs, not renamed paper ablation variants.') + d_interventions(runs, variants, api, note)
    if reference in ('Table 4', 'Table 10'):
        settings = D_SETTINGS if reference == 'Table 4' else ('R50', 'A50')
        values = [[label(method), *(selected_run(method, setting, reference == 'Table 4')['metrics'][key]
                                   for setting in settings for key in ('micro_average', 'micro_final'))]
                  for method in ('sema', 'ours')]
        return block(api.table, headers, values, note + ' These are single-seed extension rows, not estimates of a five-run mean.')
    if reference in ('Table 5', 'Table 6'):
        if reference == 'Table 6':
            values = [[label(method), *(value for setting in D_COST_SETTINGS for value in (
                       selected_run(method, setting)['resources']['final_deployed_parameters'] / 1_000_000,
                       selected_run(method, setting)['metrics']['micro_final']))] for method in ('ft_adapter', 'sema', 'ours')]
            return block(api.table, headers, values, note + ' Params are measured deployed adaptation parameters in millions: '
                         'ours LoRA+heads; native functional adapters+head/router, excluding frozen base and training-only RD. '
                         'Stored full-network checkpoint sizes are a different quantity and are not used here.')
        values = [[setting, label(method), selected_run(method, setting)['resources']['final_deployed_parameters'] / 1_000_000,
                   selected_run(method, setting)['metrics']['micro_final']]
                  for setting in D_COST_SETTINGS for method in ('ft_adapter', 'sema', 'ours')]
        return block(api.table, ['Setting', 'Measured method', 'Deployed adaptation params (M)', 'Native micro AN'], values,
                     note + ' Ours is not the paper naive expansion-by-task adapter variant, so it is not placed '
                     'in that variant column. Deployed counts exclude frozen base and training-only RD; stored checkpoints are separate.',
                     'Measured parameter/accuracy rows — distinct expansion architectures')
    if reference == 'Table 8':
        values = []
        for method in ('ft_adapter', 'sema', 'ours'):
            phases = sorted({phase for setting in D_COST_SETTINGS
                             for phase in selected_run(method, setting)['resources']['training_by_phase']})
            for phase in phases:
                values.append([label(method) + ' / ' + phase, *(
                    selected_run(method, setting)['resources']['training_by_phase'][phase]['seconds_per_batch']
                    if phase in selected_run(method, setting)['resources']['training_by_phase'] else '— (phase not executed)'
                    for setting in D_COST_SETTINGS)])
        return block(api.table, headers, values, note + ' Seconds per measured batch, pooled by observed phase across the run, '
                     'excluding each timing window’s first ten batches. This is not silently relabeled as the paper’s task-averaged '
                     'overall training time. Adapter/RD phase means are not added to invent an overall mean; null means no measured batches.',
                     'Measured phase timings — explicit aggregation condition')
    # Table9 uses per-image inference latency, same reported units but measured hardware/timing scope.
    values = [[label(method), *(selected_run(method, setting)['resources']['final_inference_ms_per_image']
                               for setting in D_COST_SETTINGS)] for method in ('ft_adapter', 'sema', 'ours')]
    return block(api.table, headers, values, note + ' Milliseconds per image at the final stage, synchronized timing after '
                 'ten warmup batches. Paper hardware and measured provenance remain separate; no unmeasured hardware normalization.')


def d_interventions(runs, variants, api, note):
    values = [[setting, 'native (ours)', runs[f'D-OURS-{setting}-s1993']['metrics']['micro_final'],
               runs[f'D-OURS-{setting}-s1993']['metrics']['task_macro_final']] for setting in ('A20', 'V5')]
    values.extend([row['setting'], row['variant'], row['micro_final'], row['task_macro_final']] for row in variants.values())
    return block(api.table, ['Setting', 'Ours final-only routing variant', 'Native micro AN', 'Separate task-macro AN'], values,
                 note + ' Evaluation-only oracle/random/uniform do not reproduce paper training/composing ablations '
                 'or RD routing. No incremental-average Ā is inferred from one final stage. Ours native itself is hard top-1.',
                 'Separate ours-specific final-state intervention block')
