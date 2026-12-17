"""Build the two fixed qualitative panels from archived final-stage test predictions."""
import csv
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

PAPER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER))
from table_records import ART, REPO, RESULTS, load, rel, require, write_csv

TOOLS = REPO / 'scripts/yonsei_dc1/ours'
sys.path.insert(0, str(TOOLS / 'topk_calib'))
from calibrate import DecisionEngine
from replay_trace import sha

FACTORIAL = ART / 'factorial-20261123/a'
CALIBRATION = ART / 'topk-calib-20261123/banks'
CAMPAIGN = ART / 'ours-campaign'
FIELDS = ('dataset', 'panel', 'question_id', 'question', 'gold', 'cold', 'single', 'warm_top1',
          'warm_cal', 'top1_expert', 'cal_expert', 'selection_rule', 'task', 'group', 'stage',
          'loader_index', 'validation_rule', 'question_source', 'cold_source', 'single_source',
          'warm_source', 'calibration_source')


class FinalTrace:
    def __init__(self, name, init):
        pair_path = FACTORIAL / 'pairs' / f'{name}.json'
        pair = load(pair_path)
        path = FACTORIAL / 'attempts/full02' / name / init / 'bank.json'
        bank = load(path)
        bank_sha = sha(path)
        require(pair['complete'] and pair['attempt'] == 'full02' and pair['run_id'] == name
                and pair['source'][init]['bank_sha256'] == bank_sha and bank['complete']
                and not bank['diagnostic_only'] and bank['run_id'] == name and bank['init'] == init
                and bank['profile'] == pair['profile'], f'Uncertified bank: {path}')
        self.tasks = bank['profile']['tasks']
        self.stage = len(self.tasks) - 1
        self.proof = bank['stages'][-1]
        require(self.proof['stage'] == self.stage and self.proof['task'] == self.tasks[-1]
                and self.proof['ordered_hard_matches_training'], f'Not final native predictions: {path}')
        self.path = path.parent / f'decisions-{self.stage:02d}.jsonl.gz'
        require(sha(self.path) == self.proof['decisions_sha256'], f'Trace hash differs: {self.path}')
        if init == 'warm':
            cal_path = CALIBRATION / name / init / 'calib.json'
            cal = load(cal_path)
            require(cal['complete'] and (cal['run_id'], cal['init']) == (name, init)
                    and cal['profile'] == bank['profile'] and cal['test_bank_sha256'] == bank_sha
                    and cal['pair_sha256'] == sha(pair_path), f'Wrong calibration: {cal_path}')
            self.engine = DecisionEngine(bank['generation_config'])
            self.chosen = cal['val']['chosen']
            self.rule = self.chosen['g'], self.chosen['lam'], self.chosen['tau']
            self.calibration_source = rel(cal_path) + '#/val/chosen'

    def loaders(self):
        with gzip.open(self.path, 'rt', encoding='utf8') as stream:
            for proof, line in zip(self.proof['parts'], stream, strict=True):
                task, group, records = json.loads(line)
                require((task, group, len(records)) == (proof['task'], proof['group'], proof['n']),
                        f'Wrong loader in {self.path}: {task}/{group}')
                yield task, group, records

    def decide(self, record, index, task, group):
        expert, answer, _ = self.engine.decide(self.engine.checked(record), *self.rule)
        return dict(task=task, group=group or 'all', stage=self.stage, loader_index=index,
                    question_id=str(record[0]), warm_top1=record[2], warm_cal=answer,
                    top1_expert=record[1], cal_expert=expert, validation_rule=self.chosen['rule'],
                    warm_source=rel(self.path), calibration_source=self.calibration_source)


def vqa_examples():
    path = CAMPAIGN / 'report-A.json'
    report = load(path)
    panels = [('A-VQA-STD', 'q_recognition', None), ('A-VQA-COMP-G1', 'q_location', 'G1')]
    require(report['ok'] and report['role'] == 'qualitative', 'VQAv2 report not certified')
    for p, (panel, (name, task, group)) in enumerate(zip(report['panels'], panels, strict=True)):
        require((panel['task'], panel['fold']) == (task, group) and panel['sources']['ours']['run'] == name
                and panel['sources']['no_expansion']['run'] == name + '-NOEXP', 'Different VQAv2 panel')
        trace = FinalTrace(name, 'warm')
        records, = (records for t, g, records in trace.loaders() if (t, g) == (task, group))
        indexed = {str(rec[0]): (i, rec) for i, rec in enumerate(records)}
        examples = panel['examples']
        require(len(indexed) == len(records) == panel['selection_count']
                and len(examples) == len({e['question_id'] for e in examples}) == 5, 'Incomplete VQAv2 panel')
        for j, example in enumerate(examples):
            i, rec = indexed[str(example['question_id'])]
            source = f'{rel(path)}#/panels/{p}/examples/{j}'
            yield dict(**trace.decide(rec, i, task, group), dataset='vqav2', panel=panel['name'],
                       question=example['question'], gold=json.dumps(example['native_answer_labels'],
                       ensure_ascii=False, sort_keys=True), cold=example['predictions']['ours'],
                       single=example['predictions']['no_expansion'], selection_rule=report['selection_rule'],
                       question_source=source, cold_source=source + '/predictions/ours',
                       single_source=source + '/predictions/no_expansion')


def next_single(stage, tasks):
    name = 'A-NQA-STD-NOEXP'
    summary = load(CAMPAIGN / 'summary-2758430.json')
    run, = summary['runs']
    raw = gzip.decompress((RESULTS / 'efficiency_training' / f'{name}.json.gz').read_bytes())
    require(summary['ok'] and run['ok'] and run['reload_exact'] and Path(run['run']).name == name
            and hashlib.sha256(raw).hexdigest() == run['provenance_sha256'], 'Single LoRA provenance differs')
    prov = json.loads(raw)
    profile = prov['profile']
    require(prov['ok'] and profile == run['profile'] and profile['tasks'] == tasks and profile['fold'] is None
            and profile['protocol'] == 'nextqa-standard' and profile['mode'] == 'no_expansion',
            'Single LoRA population differs')
    result, = (row['result'] for row in prov['evaluation_rows']
               if (row['result']['stage_index'], row['result']['split'], row['result']['variant'])
               == (stage, 'test', 'native'))
    path = CAMPAIGN / name / 'snap' / f'predictions_stage_{stage:02d}.json'
    require(sha(path) == prov['json_artifacts_sha256'][path.name] and load(path) == result['predictions'],
            'Single LoRA answers differ from certified final test predictions')
    return result, rel(path)


def next_selection():
    name = 'A-NQA-STD'
    warm, cold = FinalTrace(name, 'warm'), FinalTrace(name, 'cold')
    require(len(warm.tasks) == 8 and warm.tasks == cold.tasks, 'NExT-QA task order differs')
    single, single_path = next_single(warm.stage, warm.tasks)
    first, switches = [], []
    for task, (wt, wg, wr), (ct, cg, cr) in zip(warm.tasks, warm.loaders(), cold.loaders(), strict=True):
        require((wt, wg) == (ct, cg) == (task, None), 'Expected NExT-QA native all loader')
        ids = [rec[0] for rec in wr]
        require(ids == [rec[0] for rec in cr] == single['question_ids'][task] and len(set(ids)) == len(ids),
                f'Final test question ID order differs: {task}')
        for i, rec in enumerate(wr):
            row = warm.decide(rec, i, task, None)
            if i == 0:
                dest, panel, rule = first, 'task-first', 'First native all-loader record of each task.'
            elif row['top1_expert'] != row['cal_expert']:
                dest, panel, rule = switches, 'expert switch', 'First five additional expert switches in task/loader order.'
            else:
                continue
            dest.append(dict(**row, dataset='nextqa', panel=panel, selection_rule=rule, cold=cr[i][2],
                             single=single['predictions'][rec[0]], cold_source=rel(cold.path), single_source=single_path))
            if len(switches) == 5:
                break  # Still take the first native record from each remaining task.
    require(len(first) == 8 and len(switches) == 5, 'Incomplete NExT-QA panels')
    return first + switches


def next_examples():
    rows = next_selection()  # Selection is finished before any reference answers are opened.
    path = ART / 'scot-remaining/NExT-OE.zip'
    ready = load(path.parent / 'nextqa-readiness-2692481.json')
    pin, = (value for name, value in ready['inputs'].items() if Path(name).name == path.name)
    require(ready['ok'] and sha(path) == pin['sha256'], 'Native NExT-OE archive differs')
    with ZipFile(path) as archive:
        for task in dict.fromkeys(row['task'] for row in rows):
            member = f'NExT-OE/Partition_Q/test_{task}.csv'
            wanted = {row['question_id']: row for row in rows if row['task'] == task}
            with archive.open(member) as raw, io.TextIOWrapper(raw, encoding='utf-8-sig', newline='') as stream:
                for ref in csv.DictReader(stream):
                    qid = f"{ref['video']}_{ref['qid']}"
                    if qid in wanted:
                        row = wanted[qid]
                        require(ref['type'] == task and 'question' not in row, f'Ambiguous native reference: {qid}')
                        row.update(question=ref['question'], gold=ref['answer'], question_source=f'{rel(path)}:{member}')
            require(all('question' in r for r in wanted.values()), f'Missing native references: {task}')
    return rows


def main():
    rows = [*vqa_examples(), *next_examples()]
    require(len({(r['dataset'], r['question_id']) for r in rows}) == len(rows) == 23, 'Repeated qualitative case')
    write_csv(RESULTS / 'qualitative_examples.csv', FIELDS, rows)


if __name__ == '__main__':
    main()
