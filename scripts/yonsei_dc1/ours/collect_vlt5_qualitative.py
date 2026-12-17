#!/usr/bin/env python3
"""Collect approved REPORT-QUAL-A from existing full-test answers; no inference."""
import argparse
import json
import os
from pathlib import Path

from ours_protocol import authenticate_readiness, require, sha256


PANELS = (
    ('standard', 'q_recognition', None, 'A-VQA-STD'),
    ('novel G1', 'q_location', 'G1', 'A-VQA-COMP-G1'),
)


def load(path):
    return json.loads(Path(path).read_text())


def evidence(path):
    return {'path': str(path), 'sha256': sha256(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--readiness', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(os.environ.get('SLURM_JOB_ID'), 'Run collection in a CPU SLURM allocation')
    require(not args.output.exists(), 'Qualitative report already exists')
    ready = authenticate_readiness(args.readiness)
    require(ready['dataset'] == 'vqav2', 'VQACL Fig.2 concerns VQAv2')
    jobs = {job['run']: job for job in load(args.manifest)['jobs']}
    panels = []
    for name, task, fold, run_name in PANELS:
        selection = ready['selection']['test'][task]
        eligible = selection['groups'][fold] if fold else selection['all']
        # Fix the ordered prefix before reading either method's answers.
        ids = [str(qid) for qid in eligible['ids'][:5]]
        require(len(ids) == 5 and len(set(ids)) == 5, 'Incomplete qualitative selection')
        partition = Path(ready['datasets']) / 'vqa/Partition_Q' / f'karpathy_test_{task}.json'
        require(sha256(partition) == selection['partition_sha256'], 'Native partition changed')
        records = {str(row['question_id']): row for row in load(partition)}
        methods = {}
        sources = {}
        for method, key in (('ours', run_name), ('no_expansion', run_name + '-NOEXP')):
            job = jobs[key]
            summary_path = Path(job['summary'])
            summary = load(summary_path)
            require(summary.get('ok') is True, 'Full run summary did not pass')
            matches = [run for run in summary['runs'] if run['run'] == job['output']]
            require(len(matches) == 1, 'Missing or ambiguous full run')
            certified = matches[0]
            require(certified.get('ok') is True and certified.get('reload_exact') is True
                    and certified.get('diagnostic_only') is False, 'Uncertified full result')
            provenance_path = Path(job['output']) / 'provenance.json'
            require(sha256(provenance_path) == certified['provenance_sha256'], 'Provenance changed')
            provenance = load(provenance_path)
            profile = provenance['profile']
            require(profile['scope'] == 'full' and profile['fold'] == fold
                    and profile['mode'] == ('expand' if method == 'ours' else 'no_expansion'),
                    'Wrong method or evaluation protocol')
            final = [entry['result'] for entry in provenance['evaluation_rows']
                     if entry['result']['stage_index'] == len(profile['tasks']) - 1
                     and entry['result']['split'] == 'test'
                     and entry['result']['variant'] == 'native']
            require(len(final) == 1, 'Missing or ambiguous final test answers')
            result = final[0]
            require(set(ids).issubset(result['question_ids'][task]), 'Selected question not evaluated')
            methods[method] = {qid: result['predictions'][qid] for qid in ids}
            checkpoints = [item for item in certified['checkpoint_hashes']
                           if Path(item['path']).name == 'ours_final.pth']
            require(len(checkpoints) == 1 and sha256(Path(checkpoints[0]['path'])) == checkpoints[0]['sha256'],
                    'Certified final checkpoint changed')
            sources[method] = {'run': key, 'summary': evidence(summary_path),
                               'provenance': evidence(provenance_path), 'checkpoint': checkpoints[0]}
        examples = []
        for qid in ids:
            row = records[qid]
            question = row.get('sent', row.get('question'))
            require(isinstance(question, str) and bool(question), 'Question text missing')
            image_id = row['img_id']
            require(image_id.startswith(('COCO_train2014_', 'COCO_val2014_')), 'Unknown native image identity')
            split = image_id.split('_')[1]
            require(isinstance(row.get('label'), dict) and bool(row['label']), 'Native answer labels missing')
            examples.append({'question_id': qid, 'image_id': image_id,
                             'image_url': f'http://images.cocodataset.org/{split}/{image_id}.jpg',
                             'question': question, 'native_answer_labels': row['label'],
                             'predictions': {method: answers[qid] for method, answers in methods.items()}})
        panels.append({'name': name, 'task': task, 'fold': fold, 'selection_count': eligible['count'],
                       'selection_ids_sha256': eligible['ids_sha256'], 'partition': evidence(partition),
                       'sources': sources, 'examples': examples})
    report = {'ok': True, 'protocol': 'A', 'role': 'qualitative', 'diagnostic_only': False,
              'selection_rule': 'First five native ordered standard Recognition IDs and novel G1 Location IDs; no answer-based selection.',
              'paper': 'VQACL supplement C.3/Fig.2, physical pp.3–5',
              'paper_url': 'https://openaccess.thecvf.com/content/CVPR2023/supplemental/Zhang_VQACL_A_Novel_CVPR_2023_supplemental.pdf',
              'condition': 'Actual campaign ours versus approved no-expansion ablation; not the paper SS/SI-removal baseline or the same pictured examples. Labels are native soft answer labels, not a new correctness metric.',
              'readiness': evidence(args.readiness), 'manifest': evidence(args.manifest),
              'collector': evidence(Path(__file__)), 'panels': panels}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write('\n')
    print('REPORT_QUAL_A_PASS: 10 retained examples, four certified full runs', flush=True)


if __name__ == '__main__':
    main()
