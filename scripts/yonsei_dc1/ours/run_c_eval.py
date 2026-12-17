#!/usr/bin/env python3
"""Native C generators/scorers/IF, strict fresh reload and routing evidence.

--mode seen|zero-shot|few-shot|ablation|routing|qualitative; --stage 1..6;
--shot 5|10 only for few-shot. Extensions use full final stage; qualitative
uses stage1 or6 and the first five native ScienceQA/Flickr rows, never scores.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import time
import traceback

from c_protocol import (DATASETS, GENERATORS, INS_TYPES, METHODS, MODES, SCORERS, TASKS,
    VARIANTS, ZERO_SHOT, allocation, annotation, assets_gate, checkpoint, dump,
    environment, evidence, finite, load, models, ordered_answers, require, run_root,
    stage_name, verify)


def native_score(work, mode, dataset, answers, directory, commands):
    python = str(work / 'envs/llava/bin/python')
    native = work / 'src/smolora'
    folder = native / 'llava/eval/SMoLoRA/Eval'
    question = annotation(work, mode, dataset)
    scorer = folder / SCORERS[dataset]
    common = ['--result-file', str(answers)]
    metadata = []
    if dataset == 'ScienceQA':
        base = work / 'data/llava/ScienceQA'
        ids = [row['question_id'] for row in load(question)]
        require(set(ids) == set(load(base / 'pid_splits.json')['test']), 'ScienceQA native scorer domain differs from annotation')
        metadata = [base / 'pid_splits.json', base / 'problems.json']
        flags = common + ['--base-dir', str(base), '--output-file', str(directory / 'output.jsonl'),
                          '--output-result', str(directory / 'output_result.jsonl')]
        result = directory / 'output_result.jsonl'
    elif dataset == 'GQA':
        converter = native / 'scripts/convert_gqa_for_eval.py'
        converted = directory / 'testdev_balanced_predictions.json'
        command = [python, str(converter), '--src', str(answers), '--dst', str(converted)]
        subprocess.run(command, cwd=native, env=environment(work), check=True)
        commands.append(command)
        metadata = [work / 'data/llava/GQA/testdev_balanced_questions.json']
        require(set(load(metadata[0])) == {str(row['question_id']) for row in load(question)}, 'GQA scorer metadata coverage differs')
        flags = ['--tier', 'testdev_balanced', '--path', str(directory), '--output-dir', str(directory),
                 '--questions', str(metadata[0])]
        result = directory / 'Result.text'
    else:
        reference = work / 'data/llava/TextVQA/TextVQA_0.5.1_val.json' if dataset == 'TextVQA' else question
        metadata = [reference]
        if dataset == 'TextVQA':
            require({row['question_id'] for row in load(reference)['data']} ==
                    {row['question_id'] for row in load(question)}, 'TextVQA scorer metadata coverage differs')
        flags = common + ['--test-file' if dataset in ('ImageNet', 'Places365') else '--annotation-file',
                          str(reference), '--output-dir', str(directory)]
        result = directory / ('Result.text')
    command = [python, str(scorer), *flags]
    with (directory / 'score.stdout').open('x') as log:
        subprocess.run(command, cwd=native, env=environment(work), stdout=log, stderr=subprocess.STDOUT, check=True)
    commands.append(command)
    if dataset == 'ScienceQA':
        output = load(result)
        require(output['count'] == len(load(question)), 'ScienceQA scorer count mismatch')
        score = output['acc']
    elif dataset in ('Flickr30k', 'TextCaps'):
        # The upstream file name is not shared by classification scorers.
        result = directory / 'cider_result.txt'
        match = re.search(r'CIDEr[^\n:]*:\s*([-+0-9.eE]+)%', result.read_text().splitlines()[0])
        require(match is not None, 'native caption score absent')
        score = float(match.group(1))
    else:
        match = re.search(r'Accuracy:\s*([-+0-9.eE]+)%', result.read_text())
        require(match is not None, 'native accuracy absent')
        score = float(match.group(1))
    predicate = ('eval_scienceqa_instruction.py' if dataset == 'ScienceQA' else
                 'eval_caption_instruction.py' if dataset in ('Flickr30k', 'TextCaps') else 'eval_vqa_instruction.py')
    if_output = directory / 'eval_if_output.jsonl'
    flags = ['--result-file', str(answers), '--output-file', str(if_output)]
    flags += (['--base-dir', str(work / 'data/llava/ScienceQA')] if dataset == 'ScienceQA'
              else ['--annotation-file', str(question)])
    command = [python, str(folder / predicate), *flags]
    with (directory / 'if.stdout').open('x') as log:
        subprocess.run(command, cwd=native, env=environment(work), stdout=log, stderr=subprocess.STDOUT, check=True)
    commands.append(command)
    text = if_output.read_text()
    decisions = json.loads(text[text.index('{'):])
    positive, negative = decisions['positive'], decisions['negative']
    ids = [row['question_id'] for row in positive + negative]
    expected = [row['question_id'] for row in load(question)]
    require(len(ids) == len(expected) and set(ids) == set(expected), 'native IF coverage differs from complete questions')
    return {'score': finite(score), 'if_rate': 100.0 * len(positive) / len(ids),
            'if_positive': len(positive), 'if_negative': len(negative),
            'scorer': evidence(scorer), 'score_artifact': evidence(result),
            'if_predicate': evidence(folder / predicate), 'if_artifact': evidence(if_output),
            'scorer_metadata': [evidence(path) for path in metadata],
            'scorer_dependencies': [evidence(path) for path in sorted(folder.glob('cider*.py'))]
                if dataset in ('Flickr30k', 'TextCaps') else [],
            'score_precision': 'native published artifact (ScienceQA unrounded; other scorers 2 decimals)',
            'native_samples_field_is_coverage': dataset != 'OCRVQA'}


def generate(work, method, mode, dataset, bank, questions, destination, variant, commands):
    python = str(work / 'envs/llava/bin/python')
    native = work / 'src/smolora'
    module = 'llava.eval.SMoLoRA.MET.' + GENERATORS[dataset]
    m = models(work)
    count = len(load(questions))
    # Native ceil chunking needs every launched rank to have a nonempty chunk.
    world = min(4, count)
    while (world - 1) * ((count + world - 1) // world) >= count:
        world -= 1
    command = [python, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1', f'--nproc_per_node={world}',
        str(work / 'repo/scripts/yonsei_dc1/ours/run_llava_generator.py'), '--generator', module,
        '--answers-dir', str(destination)]
    if method == 'ours':
        command += ['--ours-bank', str(bank / 'ours_bank.pth'), '--variant', variant]
        if variant == 'oracle':
            command += ['--oracle-task-index', str(TASKS.index(dataset))]
    command += ['--', '--model-path', str(bank), '--model-base', str(m['vicuna']),
        '--question-file', str(questions), '--image-folder', str(work / 'data/llava'),
        '--temperature', '0', '--conv-mode', 'vicuna_v1',
        '--mm_pretrain', str(m['projector'] / 'mm_projector.bin')]
    # Only native SMoLoRA receives the instruction label. No task identity goes to ours.
    if method == 'smolora':
        command += ['--ins-type', str(INS_TYPES[dataset])]
    subprocess.run(command, cwd=native, env=environment(work), check=True)
    commands.append(command)
    merged = destination / 'merge.jsonl'
    resources, sidecars, counts = [], [], Counter()
    with merged.open('x') as stream:
        for rank in range(world):
            answer = destination / f'{world}_{rank}.jsonl'
            report_path = answer.with_suffix('.execution.json')
            report = load(report_path)
            require(report.get('ok') is True and report['world_size'] == world and report['rank'] == rank,
                    'native generator rank failed')
            require(report['answers_sha256'] == evidence(answer)['sha256'], 'rank answers changed')
            stream.write(answer.read_text())
            resources.append(report)
            sidecars += [evidence(answer), evidence(report_path)]
            if method == 'ours':
                routing_path = Path(str(answer) + '.routing.json')
                provenance_path = Path(str(answer) + '.provenance.json')
                routing, provenance = load(routing_path), load(provenance_path)
                require(routing.get('ok') is True and provenance.get('ok') is True, 'strict ours reload failed')
                require(provenance['bank']['sha256'] == evidence(bank / 'ours_bank.pth')['sha256'], 'bank changed during generation')
                counts.update(routing['expert_counts'])
                resources[-1]['ours'] = provenance
                sidecars += [evidence(routing_path), evidence(provenance_path)]
    answers = ordered_answers(merged)
    require([item[0] for item in answers] == [row['question_id'] for row in load(questions)], 'merged ordered native coverage failed')
    require(all(isinstance(item[1], str) for item in answers), 'non-string generated answer')
    return {'answers': evidence(merged), 'count': count, 'rank_resources': resources,
            'sidecars': sidecars, 'routing_counts': dict(counts),
            'generator': evidence(native / (module.replace('.', '/') + '.py'))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work-root', type=Path, required=True)
    p.add_argument('--method', choices=METHODS, required=True)
    p.add_argument('--instruction-mode', choices=MODES, required=True)
    p.add_argument('--stage', type=int, choices=range(1, 7), required=True)
    p.add_argument('--scope', choices=('smoke', 'full'), required=True)
    p.add_argument('--mode', choices=('seen', 'zero-shot', 'few-shot', 'ablation', 'routing', 'qualitative'), required=True)
    p.add_argument('--shot', type=int, choices=(5, 10))
    a = p.parse_args()
    allocation()
    require((a.mode == 'few-shot') == bool(a.shot), 'shot must accompany few-shot mode only')
    require(a.scope == 'full' or (a.mode == 'seen' and a.stage == 1), 'smoke only evaluates first task')
    require(a.mode in ('seen', 'qualitative') or a.stage == 6, 'extension requires final VQAv2 checkpoint')
    require(a.mode != 'qualitative' or a.stage in (1, 6), 'qualitative stage must be1 or6')
    require(a.mode not in ('ablation', 'routing') or (a.method == 'ours' and a.instruction_mode == 'single'),
            'routing/ablation are ours single only')
    W = a.work_root.resolve()
    root = run_root(W, a.instruction_mode, a.method, a.scope)
    stage = root / stage_name(a.stage, a.shot)
    training_path = stage / 'training-report.json'
    training = load(training_path)
    require(training.get('ok') is True and training['scope'] == a.scope, 'training evidence did not pass')
    for item in training['checkpoint_sha256'].values():
        verify(item)
    bank = checkpoint(root, a.stage, a.method, a.shot)
    datasets = {'seen': TASKS[:a.stage], 'zero-shot': ZERO_SHOT, 'few-shot': ('Places365',),
                'ablation': TASKS, 'routing': DATASETS, 'qualitative': ('ScienceQA', 'Flickr30k')}[a.mode]
    variants = VARIANTS if a.mode == 'ablation' else ('native',)
    report = {'schema_version': 1, 'protocol': 'C', 'ok': False, 'scope': a.scope,
        'diagnostic_only': a.scope == 'smoke', 'method': a.method, 'instruction_mode': a.instruction_mode,
        'stage': a.stage, 'shot': a.shot, 'mode': a.mode, 'started_at': time.time(),
        'training_report': evidence(training_path), 'cells': {}, 'commands': []}
    try:
        for variant in variants:
            report['cells'][variant] = {}
            for dataset in datasets:
                assets = assets_gate(W, a.instruction_mode, dataset)
                questions = annotation(W, a.instruction_mode, dataset)
                destination = stage / a.mode / variant / dataset
                destination.mkdir(parents=True, exist_ok=False)
                cap = 50 if a.scope == 'smoke' else 5 if a.mode == 'qualitative' else None
                if cap:
                    rows = load(questions)
                    require(len(rows) >= cap, 'diagnostic/qualitative input too short')
                    questions = destination / 'questions.json'
                    dump(questions, rows[:cap])
                cell = generate(W, a.method, a.instruction_mode, dataset, bank, questions,
                                destination / 'answers', variant, report['commands'])
                cell.update(assets=assets, questions=evidence(questions), variant=variant, dataset=dataset)
                if not cap:
                    cell.update(native_score(W, a.instruction_mode, dataset,
                        Path(cell['answers']['path']), destination, report['commands']))
                # Fresh independent processes, same ordered IDs/text, UUID fields excluded.
                if a.scope == 'smoke' or a.stage == 6:
                    reload = generate(W, a.method, a.instruction_mode, dataset, bank, questions,
                                      destination / 'reload', variant, report['commands'])
                    require(ordered_answers(cell['answers']['path']) == ordered_answers(reload['answers']['path']),
                            'fresh reload ordered answers differ')
                    cell['reload'] = reload
                    cell['reload_exact'] = True
                if a.mode == 'qualitative':
                    cell['examples'] = [{'source_index': index, 'question': row,
                                         'prediction': answer[1]} for index, (row, answer) in
                                        enumerate(zip(load(questions), ordered_answers(cell['answers']['path'])))]
                report['cells'][variant][dataset] = cell
        report['ok'] = True
    except BaseException:
        report['error'] = traceback.format_exc()
        raise
    finally:
        report['ended_at'] = time.time()
        report['wall_seconds'] = report['ended_at'] - report['started_at']
        dump(stage / (a.mode + '-report.json'), report)


if __name__ == '__main__':
    main()
