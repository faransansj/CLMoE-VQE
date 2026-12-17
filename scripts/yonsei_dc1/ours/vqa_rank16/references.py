"""Freeze the certified local comparisons before obtaining any new test scores."""
import csv
import gzip
import json
from pathlib import Path
import sys

from contract import NAME, READY_SHA, TASKS, bank_tensors, emit, fingerprint, get, sha


def main(repo, dest):
    import torch
    arch = repo / 'artifacts/yonsei-dc1'
    warm = arch / 'improvements-20261120/a'
    cal = arch / f'topk-calib-20261123/banks/{NAME}/warm/calib.json'
    summ = warm / f'summary-{NAME}.json'
    cap = arch / 'first-task-capacity-20261126/vqav2-r16-2915292'
    ready = warm / 'readiness-vqav2.json.gz'
    cp = cap / 'snap/ours_stage_00_q_recognition.pth'
    charts = repo / 'experiments/paper_results/results/run_metrics.csv'
    assert sha(cal) == '77b0986f1aa951350b4d4d990a882ce332d25a55d93902955390351b28c4c894'
    assert sha(summ) == 'd75cf0c13c4b1fb7eef147618ed464d1b3d655e3e4609e93dfdcbe869853d77b'
    assert sha(cp) == '2af5e79fc97157bb6d96bc8267111c04bd1af66c0be854a6941bb2c405e502c8'
    case = get(cal); summary = get(summ); old, = summary['runs']
    assert case['complete'] and summary['ok'] and old['reload_exact'] and old['frozen_experts_unchanged']
    assert case['profile'] == old['profile'] and old['profile']['tasks'] == TASKS
    assert summary['pairing']['readiness_sha256'] == READY_SHA
    assert case['cells']['hard']['matrices']['all'] == old['matrices']['test']['all']
    with gzip.open(warm / f'runs/{NAME}/provenance.json.gz', 'rb') as f:
        import hashlib
        payload = f.read(); assert hashlib.sha256(payload).hexdigest() == old['provenance_sha256']
        train = json.loads(payload)
    assert train['profile'] == old['profile'] and train['loss_calls'] == 20235
    first = get(cap / 'provenance.json'); controls = get(cap / 'controls.json')
    assert first['ok'] and controls['final_score'] == 33.14 and controls['rank'] == 16
    row, = first['evaluation_rows']; val = row['result']; assert val['scores'] == {TASKS[0]: 33.14}
    state = torch.load(cp, map_location='cpu', weights_only=False)
    assert state['meta']['idx'] == 0 and state['meta']['rank'] == 16
    with charts.open() as f:
        er, = [r for r in csv.DictReader(f) if r['matrix_id'] == 'ER-vqav2-std-all']
    assert (er['dataset'], er['seed'], er['method'], er['n_tasks']) == ('vqav2', '66666', 'ER', '10')
    fields = ('AP', 'Forget', 'BWT', 'acquisition')
    assert len(case['val']['grid']) == 85
    data = {'sources': {str(p.relative_to(repo)): sha(p) for p in (summ, cal, ready, cp, charts, cap/'controls.json', cap/'provenance.json')},
            'rank8': {'profile': train['profile'], 'native_train_argv': train['native_train_argv'], 'gpu': train['gpu'],
                      'loss_calls': train['loss_calls'], 'runtime_tools_sha256': train['runtime_tools_sha256'],
                      'model_files_sha256': train['model_files_sha256'], 'source_files_sha256': train['source_files_sha256'],
                      'rows': [{'stage': r['args'][0], 'split': r['kwargs']['split'], 'ordered_ids': fingerprint(r['result']['question_ids']),
                                'routing': r['result']['routing']} for r in train['evaluation_rows']],
                      'metrics': {v: {k: case['cells'][v]['metrics']['all'][k] for k in fields} for v in ('hard','cal')},
                      'diagonal': {t: old['matrices']['test']['all'][t][t] for t in TASKS}, 'chosen': case['val']['chosen'],
                      'calibration_code': case['implementation_sha256']},
            'first_task': {'epochs': controls['epochs'], 'group_epoch_order': controls['group_epoch_order'],
                           'validation_questions': controls['final_validation'], 'validation_observables': {k:fingerprint(val[k]) for k in ('question_ids','scores','routing','predictions')},
                           'learned_tensors': bank_tensors(state), 'router_training_ids': fingerprint(state['meta']['router_question_ids'])},
            'ER': {k: float(er[k]) for k in fields}}
    emit(dest, data)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
