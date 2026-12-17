#!/usr/bin/env python3
"""Verify completed full-standard training/reload evidence without model execution."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re

ROOT = Path('/scratch2/faransansj/scot-continuation-20261103')


def load(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def summarize(variant, job, precision):
    run = ROOT / 'runs' / f'standard-full-{job}-{variant}'
    provenance = load(run / 'provenance.json')
    require(provenance['status'] == 'native_training_completed' and provenance['scope'] == 'full',
            'Full native training did not complete: ' + variant)
    require(provenance.get('precision', 'fp16') == precision, 'Unexpected training precision')
    if precision == 'bf16':
        observed = provenance['autocast_observation']
        require(observed['dtype'] == 'torch.bfloat16'
                and observed['calls'] == provenance['loss_observation']['calls'] > 0,
                'Missing observed BF16 training contract')
    args = load(run / 'parsed-args.json')
    for key, expected in dict(epochs=3, train_topk=-1, valid_topk=-1, from_scratch=False,
                              batch_size=80, valid_batch_size=100, seed=66666, fp16=True,
                              memory=True, m_size=5000, comp_cate='G-1').items():
        require(args[key] == expected, 'Full argument mismatch: ' + key)
    verified = []
    for relative, expected in provenance['artifacts_sha256'].items():
        require(not Path(relative).is_absolute() and '..' not in Path(relative).parts, 'Unsafe artifact path')
        if not relative.endswith('.pth'):
            require(digest(run / relative) == expected, 'Changed artifact: ' + relative)
            verified.append(relative)
    ready = load(Path(provenance['workspace']) / 'readiness.json')
    require(ready['ok'] and ready['scope'] == 'full', 'Full readiness missing')
    require(digest(Path(provenance['workspace']) / 'readiness.json') == provenance['readiness_sha256'],
            'Readiness changed after training')
    tasks = provenance['tasks']
    matrix = load(run / 'snap/results_matrix.json')
    require(len(tasks) == 10 and set(matrix) == set(tasks), 'Incomplete ten-task matrix')
    for index, task in enumerate(tasks):
        require(set(matrix[task]) == set(tasks[:index + 1]), 'Incomplete stage: ' + task)
        require(all(math.isfinite(value) for value in matrix[task].values()), 'Nonfinite stage score')
    final = matrix[tasks[-1]]
    metrics = dict(AP=sum(final.values()) / len(tasks),
                   Forget=sum(max(matrix[stage][task] for stage in tasks[index:-1]) - final[task]
                              for index, task in enumerate(tasks[:-1])) / (len(tasks) - 1),
                   BWT=sum(final[task] - matrix[task][task] for task in tasks[:-1]) / (len(tasks) - 1))
    text = (run / 'native.log').read_text()
    for key, label in (('AP', 'accuracy'), ('Forget', 'forget')):
        matches = re.findall(r'\*\*\* Avg ' + label + r' \*\*\*\s+([^\r\n]+)', text)
        require(matches and math.isclose(float(matches[-1]), metrics[key], abs_tol=1e-8, rel_tol=0),
                'Native/recomputed metric mismatch: ' + key)
    counts = dict(attempts=0, applied=0, skipped=0)
    with (run / 'amp-step-audit.jsonl').open() as stream:
        for line in stream:
            event = json.loads(line)
            if event['event'] != 'amp_attempt':
                continue
            counts['attempts'] += 1
            if event['optimizer_called']:
                counts['applied'] += 1
                require(event['found_inf'] == 0 and isinstance(event['clip_norm'], (int, float))
                        and math.isfinite(event['clip_norm']), 'Nonfinite applied gradient')
            else:
                counts['skipped'] += 1
    audit = provenance['amp_audit']
    require(counts == dict(attempts=audit['amp_attempts'], applied=audit['optimizer_steps'],
                          skipped=audit['skipped_steps']) and counts['applied'] > 0
            and audit['scaler_instances'] == 1, 'AMP update accounting mismatch')
    require(provenance['initialization']['all_pretrained_tensors_preserved']
            and provenance['optimizer_update']['finite_changed_update_observed'], 'Initialization/update proof missing')
    reload = load(Path(str(run) + '-reload') / 'diagnosis.json')
    require(reload['scope'] == 'full' and reload['reload_score_agreement'] is True,
            'Fresh full reload did not agree')
    require(reload.get('training_precision', 'fp16') == precision,
            'Reload training precision mismatch')
    expected_count = sum(item['selected_count'] for item in ready['evaluation_subset'].values())
    require(reload['selected_question_count'] == reload['distribution']['count'] == expected_count,
            'Full prediction coverage mismatch')
    for task in tasks:
        result = reload['tasks'][task]
        require(result['selected_question_ids'] == ready['evaluation_subset'][task]['selected_question_ids']
                and result['native_score']['overall'] == final[task], 'Reload task mismatch: ' + task)
    return dict(job_id=job, run=str(run), precision=precision, metrics=metrics, final_stage_scores=final,
                amp=counts, all_applied_gradients_finite=True, native_matrix_entries=sum(map(len, matrix.values())),
                checkpoint_files=provenance['native_checkpoint_count'],
                initial_state_sha256=provenance['initialization']['model_state_sha256_before_training'],
                runtime=provenance['runtime'], cuda_memory=provenance['cuda_memory'],
                reload_score_agreement=True, full_prediction_count=expected_count,
                prediction_usefulness=reload['prediction_usefulness'],
                distribution={key: value for key, value in reload['distribution'].items() if key != 'answer_distribution'},
                collected_evidence_hashes_verified=verified)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public-job', type=int, required=True)
    parser.add_argument('--paper-job', type=int, required=True)
    parser.add_argument('--precision', choices=('fp16', 'bf16'), default='fp16')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(os.environ.get('SLURM_JOB_ID'), 'SLURM allocation required')
    report = dict(kind='SCoT-pretrained-preserving-full-standard-summary', ok=False, variants={}, errors=[],
                  scope='VQAv2 standard only; not all SCoT experiments or unchanged original-launcher reproduction')
    with args.output.open('x') as stream:
        for variant, job in (('public', args.public_job), ('paper', args.paper_job)):
            try:
                report['variants'][variant] = summarize(variant, job, args.precision)
            except Exception as error:
                report['errors'].append(dict(variant=variant, job_id=job, type=type(error).__name__, message=str(error)))
        if not report['errors']:
            report['paired_initial_state_hash_equal'] = (
                report['variants']['public']['initial_state_sha256'] == report['variants']['paper']['initial_state_sha256'])
            if not report['paired_initial_state_hash_equal']:
                report['errors'].append(dict(message='Paired initialization differs'))
        report['ok'] = not report['errors']
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(report, allow_nan=False), flush=True)
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
