#!/usr/bin/env python3
"""Collect ONLY a complete full Protocol C campaign; missing assets/runs fail.

--work-root W --output summary-C.json. Run on the evidence filesystem before
copying the self-contained summary to the paper-table input directory. All six
runs,12 independent few-shot branches, ZS/IF, single ours ablations/routing,
qualitative records and full final fresh-answer reloads are mandatory.
"""
import argparse
import json
from pathlib import Path
import re
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ours_core.metrics import ap_map_bwt, mif
from c_protocol import (DATASETS, METHODS, MODES, TASKS, VARIANTS, ZERO_SHOT,
    annotation, assets_gate, dump, evidence, finite, load, ordered_answers, require,
    run_id, run_root, stage_name, sha256, SOURCE_PIN)


class Collector:
    def __init__(self, work):
        self.work = work
        self.verified = set()

    def verify(self, item):
        key = (item['path'], item['sha256'])
        if key not in self.verified:
            require(sha256(item['path']) == item['sha256'], 'changed evidence: ' + item['path'])
            self.verified.add(key)
        return Path(item['path'])

    def evidence_tree(self, item):
        if isinstance(item, dict):
            if isinstance(item.get('path'), str) and isinstance(item.get('sha256'), str):
                self.verify(item)
            for value in item.values():
                self.evidence_tree(value)
        elif isinstance(item, list):
            for value in item:
                self.evidence_tree(value)

    def report(self, path, **expected):
        item = load(path)
        require(item.get('ok') is True and item.get('protocol') == 'C', 'failed/non-C report: ' + str(path))
        for key, value in expected.items():
            require(item.get(key) == value, f'{path}: {key} differs from {value!r}')
        self.evidence_tree(item)
        return item

    def stage(self, mode, method, index, shot=None, scope='full'):
        root = run_root(self.work, mode, method, scope)
        path = root / stage_name(index, shot) / 'stage-report.json'
        record = self.report(path, scope=scope, method=method, instruction_mode=mode,
                             stage=index, shot=shot, diagnostic_only=scope == 'smoke')
        require(record['training_ok'] is True and record['global_batch'] == 64, 'training evidence incomplete')
        require(record['source_pin'] == SOURCE_PIN, 'unexpected native source pin')
        state = load(self.verify(record['trainer_state']))
        require(state['global_step'] == record['global_step'] and state['epoch'] == record['completed_epochs'],
                'recorded budget differs from saved TrainerState')
        require(state['global_step'] == 20 if scope == 'smoke' else state['epoch'] >= 1,
                'completed training budget differs')
        require(record['lr_trace'] == [row for row in state['log_history'] if 'learning_rate' in row],
                'LR trace differs from saved TrainerState')
        train = []
        for item in record['training_provenance']:
            data = load(self.verify(item))
            require(data.get('ok') is True and data['world_size'] == 4, 'native training failed')
            args = data['training_arguments']
            micro, accum = (8, 2) if not shot and index <= 4 else (4, 4)
            for key, expected in {'per_device_train_batch_size': micro, 'gradient_accumulation_steps': accum,
                'num_train_epochs': 1, 'learning_rate': 1e-4, 'weight_decay': .01,
                'warmup_ratio': .03, 'seed': 42, 'bf16': True, 'gradient_checkpointing': True}.items():
                require(args[key] == expected, 'C native training budget changed: ' + key)
            require(args['lr_scheduler_type'] == 'cosine', 'requested native scheduler changed')
            if scope == 'full':
                require(args['max_steps'] <= 0, 'full run has a step cap')
            else:
                require(args['max_steps'] == 20, 'smoke must have20 steps')
            sources = data['source_sha256'] if method == 'ours' else data['source_hashes']
            require(bool(sources) and bool(data['environment']), 'missing source/environment provenance')
            require(bool(data['scheduler_class']) and bool(data['optimizer_class']), 'missing observed optimizer/scheduler identity')
            for name, digest in sources.items():
                self.verify({'path': name, 'sha256': digest})
            if method == 'ours':
                require(data.get('scheduler_policy') == 'native_deepspeed_warmup_lr' and
                        data['scheduler_class'] == 'deepspeed.runtime.lr_schedules.WarmupLR',
                        'ours C must use the approved native WarmupLR policy')
                require(data['ours_arguments']['ours_router_memory'] == 128, 'ours C router memory differs')
                require(data['expert_sha256_before'] == data['expert_sha256_after'][:-1], 'prior expert changed')
                require(data['tasks'] == list(TASKS[:index]) + (['Places365'] if shot else []), 'ours bank tasks differ')
                require(data['trainable_parameters'] == 4194304, 'ours must train exactly64 q/v rank8 matrices')
                for name, digest in data['model_sha256'].items():
                    self.verify({'path': name, 'sha256': digest})
            else:
                require(data['engine_scheduler_class'] == 'deepspeed.runtime.lr_schedules.WarmupLR',
                        'native C engine scheduler is not WarmupLR')
                require(data['trainer_state']['global_step'] == 20 if scope == 'smoke'
                        else data['trainer_state']['epoch'] >= 1, 'native training budget incomplete')
            train.append(data)
        require(len(train) == (1 if method == 'ours' else 4), 'missing rank provenance')
        require(record['lr_trace'] and all('learning_rate' in row for row in record['lr_trace']), 'actual LR trace missing')
        if method == 'smolora':
            require(record['embedding']['mode'] == mode, 'wrong instruction embedding mode')
        else:
            require(record['embedding'] is None, 'ours/SeqLoRA must not consume instruction embeddings')
        if index > 1 or shot:
            previous = self.stage_cache[(mode, method, 6 if shot else index - 1)]
            require(record['previous_checkpoint_sha256'] == previous['checkpoint_sha256'], 'branch/stage input checkpoint differs')
            require(load(record['previous_stage_report']['path'])['checkpoint_sha256'] == previous['checkpoint_sha256'],
                    'previous stage report differs')
        coverage = assets_gate(self.work, mode, 'Places365' if shot else TASKS[index - 1], True, shot)
        require(record['assets'] == coverage, 'training coverage changed')
        record['resources'] = train
        record['report_evidence'] = evidence(path)
        return record

    def cell(self, cell, mode, method, dataset, final, qualitative=False, smoke=False):
        require(cell['dataset'] == dataset, 'cell dataset differs')
        self.evidence_tree(cell)
        questions = load(self.verify(cell['questions']))
        native = load(annotation(self.work, mode, dataset))
        expected = native[:50] if smoke else native[:5] if qualitative else native
        require(questions == expected, 'evaluation question set/order differs from native annotation')
        predictions = ordered_answers(self.verify(cell['answers']))
        require(len(predictions) == cell['count'] == len(expected) and
                [pair[0] for pair in predictions] == [row['question_id'] for row in expected], 'ordered prediction coverage differs')
        require(all(isinstance(pair[1], str) for pair in predictions), 'invalid answer type')
        require(all(row['ok'] is True for row in cell['rank_resources']), 'generator rank failed')
        if final or smoke:
            require(cell.get('reload_exact') is True, 'fresh final/smoke reload absent')
            require(ordered_answers(self.verify(cell['reload']['answers'])) == predictions, 'fresh ordered answers differ')
            require(cell['reload']['count'] == cell['count'], 'fresh coverage differs')
        if method == 'ours':
            counts = cell['routing_counts']
            require(sum(counts.values()) == len(expected), 'routing histogram does not cover all questions')
            if cell['variant'] == 'oracle':
                require(counts.get(str(TASKS.index(dataset))) == len(expected), 'oracle routing not exact')
        if not qualitative and not smoke:
            artifact = self.verify(cell['score_artifact'])
            if dataset == 'ScienceQA':
                score = load(artifact)['acc']
                require(load(artifact)['count'] == len(expected), 'ScienceQA score domain mismatch')
            else:
                pattern = r'CIDEr[^\n:]*:\s*([-+0-9.eE]+)%' if dataset in ('Flickr30k', 'TextCaps') else r'Accuracy:\s*([-+0-9.eE]+)%'
                match = re.search(pattern, artifact.read_text())
                require(match is not None, 'native score artifact has no score')
                score = float(match.group(1))
            require(finite(cell['score']) == finite(score), 'reported score differs from native artifact')
            text = self.verify(cell['if_artifact']).read_text()
            decisions = json.loads(text[text.index('{'):])
            positive, negative = decisions['positive'], decisions['negative']
            ids = [row['question_id'] for row in positive + negative]
            require(len(ids) == len(expected) and set(ids) == {row['question_id'] for row in expected}, 'IF coverage mismatch')
            require(cell['if_positive'] == len(positive) and cell['if_negative'] == len(negative)
                    and cell['if_rate'] == 100 * len(positive) / len(ids), 'IF rate differs from native predicate decisions')
            finite(cell['if_rate'])
        if qualitative:
            require(cell['examples'] == [{'source_index': i, 'question': row, 'prediction': pair[1]}
                    for i, (row, pair) in enumerate(zip(expected, predictions))], 'qualitative selection is not native first5')
        return cell

    def evaluation(self, mode, method, index, kind, shot=None, scope='full'):
        path = run_root(self.work, mode, method, scope) / stage_name(index, shot) / (kind + '-report.json')
        result = self.report(path, scope=scope, method=method, instruction_mode=mode, stage=index,
                             shot=shot, mode=kind, diagnostic_only=scope == 'smoke')
        datasets = {'seen': TASKS[:index], 'zero-shot': ZERO_SHOT, 'few-shot': ('Places365',),
                    'ablation': TASKS, 'routing': DATASETS, 'qualitative': ('ScienceQA', 'Flickr30k')}[kind]
        variants = VARIANTS if kind == 'ablation' else ('native',)
        require(set(result['cells']) == set(variants), 'missing/unexpected evaluation variants')
        for variant in variants:
            require(set(result['cells'][variant]) == set(datasets), 'incomplete extension datasets')
            for dataset in datasets:
                cell = result['cells'][variant][dataset]
                require(cell['variant'] == variant, 'wrong routing variant')
                self.cell(cell, mode, method, dataset, index == 6,
                          qualitative=kind == 'qualitative', smoke=scope == 'smoke')
        result['report_evidence'] = evidence(path)
        return result

    def collect(self):
        self.stage_cache = {}
        shared = load(self.work / 'assets-llava.json')
        require(shared['ok'] is True, 'shared assets failed')
        for model in shared['models'].values():
            for name, info in model['files'].items():
                self.verify({'path': str(Path(model['path']) / name), 'sha256': info['sha256']})
        smokes = {}
        for method in METHODS:
            stage = self.stage('single', method, 1, scope='smoke')
            evaluation = self.evaluation('single', method, 1, 'seen', scope='smoke')
            smokes[method] = {'stage': stage['report_evidence'], 'evaluation': evaluation['report_evidence']}
        runs = {}
        for mode in MODES:
            for method in METHODS:
                stages, matrix, evaluations = [], {}, []
                for index, task in enumerate(TASKS, 1):
                    stage = self.stage(mode, method, index)
                    self.stage_cache[(mode, method, index)] = stage
                    evaluation = self.evaluation(mode, method, index, 'seen')
                    require(stage['evaluation']['sha256'] == evaluation['report_evidence']['sha256'], 'stage links wrong evaluation')
                    matrix[task] = {name: evaluation['cells']['native'][name]['score'] for name in TASKS[:index]}
                    stages.append(stage)
                    evaluations.append(evaluation)
                final = evaluations[-1]['cells']['native']
                metrics = dict(ap_map_bwt(matrix, TASKS), MIF=mif({name: final[name]['if_rate'] for name in TASKS}))
                zs = self.evaluation(mode, method, 6, 'zero-shot')
                zcells = zs['cells']['native']
                zero = {'scores': {name: zcells[name]['score'] for name in ZERO_SHOT},
                        'if_rates': {name: zcells[name]['if_rate'] for name in ZERO_SHOT},
                        'AP': sum(zcells[name]['score'] for name in ZERO_SHOT) / 3,
                        'MIF': mif({name: zcells[name]['if_rate'] for name in ZERO_SHOT}), 'evaluation': zs}
                few = {'branches': {}}
                for shot in (5, 10):
                    stage = self.stage(mode, method, 6, shot)
                    evaluation = self.evaluation(mode, method, 6, 'few-shot', shot)
                    cell = evaluation['cells']['native']['Places365']
                    few['branches'][str(shot)] = {'score': cell['score'], 'if_rate': cell['if_rate'],
                                                  'stage': stage, 'evaluation': evaluation}
                few['AP'] = sum(row['score'] for row in few['branches'].values()) / 2
                few['MIF'] = mif([row['if_rate'] for row in few['branches'].values()])
                qualitative = {str(index): self.evaluation(mode, method, index, 'qualitative') for index in (1, 6)}
                runs[run_id(mode, method)] = {'instruction_mode': mode, 'method': method, 'tasks': list(TASKS),
                    'matrix': matrix, 'metrics': metrics, 'if_rates': {name: final[name]['if_rate'] for name in TASKS},
                    'stages': stages, 'evaluations': evaluations, 'zero_shot': zero, 'few_shot': few,
                    'qualitative': qualitative}
        ablation = self.evaluation('single', 'ours', 6, 'ablation')
        native = runs['C-SINGLE-OURS']['evaluations'][-1]['cells']['native']
        for name in TASKS:
            require(ordered_answers(ablation['cells']['native'][name]['answers']['path']) ==
                    ordered_answers(native[name]['answers']['path']), 'native ablation differs from main final answers')
        ablation['metrics'] = {variant: {'AP': sum(cell['score'] for cell in cells.values()) / 6,
            'MIF': mif({name: cell['if_rate'] for name, cell in cells.items()})}
            for variant, cells in ablation['cells'].items()}
        routing = self.evaluation('single', 'ours', 6, 'routing')
        routing['histograms'] = {name: {'counts': cell['routing_counts'], 'count': cell['count'],
            'ratios': {expert: count / cell['count'] for expert, count in cell['routing_counts'].items()}}
            for name, cell in routing['cells']['native'].items()}
        return {'schema_version': 1, 'protocol': 'C', 'scope': 'full', 'ok': True, 'diagnostic_only': False,
            'runs': runs, 'ablations': ablation, 'routing': routing, 'smoke_gates': smokes,
            'shared_assets': shared, 'verified_files': len(self.verified),
            'conditions': ['Native Flickr best-reference/reversed CIDEr preserved; caption scores are not normalized.',
                'Native OCRVQA Samples field is defective; ordered prediction count is the coverage authority.',
                'Native baseline generator reloads stage1 projector after non_lora_trainables, as upstream.',
                'Native requested cosine and actual DeepSpeed scheduler identities/LR traces are retained.',
                'Smoke20steps/50questions is diagnostic only; no smoke score enters an aggregate.',
                'All final six-task and independent Places checkpoints freshly regenerated exact ordered answers.',
                'Qualitative Flickr stage1 is forward/unseen evaluation of five examples, not a matrix cell.',
                'Routing Places uses the final six-expert VQAv2 bank, not either adapted Places branch.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        report = Collector(args.work_root.resolve()).collect()
    except BaseException:
        dump(args.output, {'schema_version': 1, 'protocol': 'C', 'scope': 'full', 'ok': False,
                           'error': traceback.format_exc()})
        raise
    dump(args.output, report)


if __name__ == '__main__':
    main()
