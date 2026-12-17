"""Pinned 2799636 inputs, real filesystem journal, and scheduler boundary tests."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts/yonsei_dc1/ours'))
import auto_admit_c as c

ARCHIVE = REPO / 'artifacts/yonsei-dc1/ours-campaign/native-build-retry-terminal'


def test_real_immutable_originals_and_certificate():
    manifest = (ARCHIVE / 'C-full-2799636-campaign.json').read_bytes()
    receipts = (ARCHIVE / 'C-full-2799636-submissions.jsonl').read_bytes()
    work = Path(json.loads(manifest)['collector_command'][3])
    jobs, held, original, collector = c.original_plan(work, manifest, receipts)
    assert len(held) == 44 and len(original) == 24 and not (held & original.keys())
    assert all(jobs[k]['submission'].startswith('held:') for k in held)
    assert all(jobs[k]['stage'] <= 3 and jobs[k]['scope'] == 'full' for k in original)
    assert Path(collector[1]).name == 'collect_smolora.py'
    for m, r in ((manifest + b' ', receipts), (manifest, receipts[:-1])):
        with pytest.raises(ValueError, match='SHA256'):
            c.original_plan(work, m, r)
    certificate = json.loads(c.pinned((ARCHIVE / 'C-certification-2798451.json').read_bytes(), c.CERT_SHA))
    assert {m['method'] for m in certificate['methods']} == c.SMOKE_IDS.keys()
    for m in certificate['methods']:
        job = next(j for j in jobs.values() if j['scope'] == 'smoke' and j['method'] == m['method'])
        assert job['completed_evidence'] == m['stage_report']
        if m['method'] == 'ours':
            archive = ARCHIVE.parent / 'transport-fixed-smoke-terminal/C-ours-2797260-stage.json'
        else:
            archive = ARCHIVE / ('C-%s-%s-stage-report.json' % (m['method'].upper(), c.SMOKE_IDS[m['method']]))
        stage = json.loads(c.pinned(archive.read_bytes(), m['stage_report']['sha256']))
        assert stage['slurm_job_id'] == c.SMOKE_IDS[m['method']] and stage['evaluation'] == m['evaluation_report']


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))
    raw = path.read_bytes()
    return {'path': str(path), 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


def report_fields(job):
    return dict(protocol='C', scope='full', diagnostic_only=False, ok=True, method=job['method'],
                instruction_mode='single', stage=job['stage'], shot=None)


def train_done(job, job_id, parent=None):
    path = Path(job['report'])
    base = report_fields(job)
    evaluation = write_json(path.with_name('seen-report.json'), dict(base, mode='seen'))
    ours = job['method'] == 'ours'
    root = path.parent / ('llava-1.5-7b-ours' if ours else 'llava-1.5-7b-lora')
    names = ('ours_bank.pth', 'config.json') if ours else (
        'adapter_model.bin', 'adapter_config.json', 'config.json', 'non_lora_trainables.bin')
    files = {name: write_json(root / name, {'file': name}) for name in names}
    fields = dict(base, training_ok=True, slurm_job_id=job_id, global_batch=64, global_step=5,
                  completed_epochs=1.0, previous_stage_report=parent,
                  checkpoint=str(root), checkpoint_sha256=files,
                  source_pin='ba50e074f7468e18f0e6d512360acebe8e213424')
    write_json(path.with_name('training-report.json'), fields)
    return write_json(path, dict(fields, evaluation=evaluation))


def batch_script(work, job):
    name = job['id']
    log = Path(job['sbatch']).parent / (name + '-%j.log')
    return f'''#!/bin/bash
#SBATCH --account=ys_ms
#SBATCH --partition=suma_a6000
#SBATCH --qos=base_qos
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=0-23:00:00
#SBATCH --exclude=node05
#SBATCH --job-name={name}
#SBATCH --output={log}
set -euo pipefail
export NCCL_P2P_DISABLE=1
export CUDA_HOME=/opt/ohpc/pub/apps/cuda/11.8
export LD_LIBRARY_PATH={work}/envs/llava/lib/python3.10/site-packages/torch/lib:"$CUDA_HOME/lib64:${{LD_LIBRARY_PATH:-}}"
''' + ' '.join(job['command']) + '\n'


@pytest.fixture
def graph(tmp_path, monkeypatch):
    work = tmp_path
    directory = work / c.ORIGINAL
    directory.mkdir(parents=True)
    (directory / 'campaign-C.json').touch()
    (directory / 'submissions.jsonl').touch()
    jobs = {}
    for key, index, kind, dependencies in [('prefix', 1, 'train', []), ('prefix-eval', 1, 'qualitative', ['prefix']),
                                            ('next', 2, 'train', ['prefix']), ('last', 3, 'train', ['next'])]:
        report = 'stage-report.json' if kind == 'train' else kind + '-report.json'
        jobs[key] = dict(id=key, method='ours', instruction_mode='single', stage=index, shot=None, scope='full',
                         kind=kind, dependencies=dependencies, required_assets=[], command=['python', 'native.py'],
                         sbatch=str(directory / (key + '.sbatch')), report=str(work / 'runs' / str(index) / report))
        Path(jobs[key]['sbatch']).write_text(batch_script(work, jobs[key]))
    collector = ['collector-command', '--output', str(work / 'summary-C.json')]
    # Only the frozen input loader is replaced; the archived bytes are tested above.
    monkeypatch.setattr(c, 'original_plan', lambda *_: (jobs, {'next', 'last'}, {'prefix': '11', 'prefix-eval': '12'}, collector))
    monkeypatch.setattr(c, 'certified', lambda *_: None)
    live, calls, verified = [], [], []
    monkeypatch.setattr(c, 'active_jobs', lambda: live)
    monkeypatch.setattr(c, 'validator', lambda _: lambda job: verified.append(job['id']))
    monkeypatch.setenv('SLURM_JOB_ID', '909')
    monkeypatch.setenv('SLURM_JOB_PARTITION', 'dell_cpu')
    monkeypatch.setenv('SBATCH_PARTITION', 'dell_cpu')

    def scheduler(argv, **kwargs):
        calls.append(argv)
        if argv == collector:
            write_json(Path(collector[-1]), {'ok': True})
        else:
            assert 'SBATCH_PARTITION' not in kwargs['env']
        return subprocess.CompletedProcess(argv, 0, str(100 + len(calls)) + ';dc1\n', '')

    monkeypatch.setattr(c.subprocess, 'run', scheduler)
    return work, jobs, live, calls, verified


def test_dependency_by_receipt_not_age_and_full_collector_once(graph):
    work, jobs, live, calls, verified = graph
    assert c.run(work, True) == 'WAIT'  # no parent report; never assume aged-out == success
    root = train_done(jobs['prefix'], '11')
    live.append(('11', 'prefix'))
    assert c.run(work, True) == 'WAIT'  # report exists but producer has not exited
    live.clear()
    assert c.run(work, True) == 'READY' and not calls and not verified
    assert c.run(work, False) == 'WAIT'
    assert verified == ['next'] and calls == [c.SBATCH + [jobs['next']['sbatch']]]
    assert c.run(work, True) == 'WAIT'  # receipt alone is not successful execution
    middle = train_done(jobs['next'], '101', root)
    assert c.run(work, False) == 'WAIT'
    assert verified == ['next', 'last'] and calls[-1] == c.SBATCH + [jobs['last']['sbatch']]
    train_done(jobs['last'], '102', middle)
    assert c.run(work, False) == 'WAIT' and len(calls) == 2  # missing original qualitative producer
    job = jobs['prefix-eval']
    train = Path(jobs['prefix']['report']).with_name('training-report.json')
    payload = train.read_bytes()
    write_json(Path(job['report']), dict(report_fields(job), mode='qualitative', cells={'native': {}},
               training_report={'path': str(train), 'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}))
    with pytest.raises(ValueError, match='receipt-specific eval log'):
        c.run(work, False)
    (work / c.ORIGINAL / 'prefix-eval-12.log').touch()
    assert c.run(work, True) == 'READY' and len(calls) == 2
    assert c.run(work, False) == c.run(work, True) == c.run(work, False) == 'DONE'
    assert len(calls) == 3 and calls[-1][0] == 'collector-command'
    state = work / c.ORIGINAL / 'auto-admit-v1'
    ledger = [json.loads(row) for row in (state / 'ledger.jsonl').read_text().splitlines()]
    assert [(r['job'], r['event']) for r in ledger] == [(k, e) for k in ('next', 'last', c.COLLECT)
                                                       for e in ('attempt', 'receipt')]
    assert json.loads((state / 'status.json').read_text())['state'] == 'DONE'


@pytest.mark.parametrize('case', ['partial', 'failed', 'complete', 'log', 'active'])
def test_unreceipted_producer_never_dispatched(graph, case):
    work, jobs, live, calls, verified = graph
    train_done(jobs['prefix'], '11')
    job = jobs['next']
    if case == 'partial':
        Path(job['report']).parent.mkdir(parents=True)
    elif case in ('failed', 'complete'):
        write_json(Path(job['report']), dict(report_fields(job), ok=(case == 'complete')))
    elif case == 'log':
        (work / c.ORIGINAL / 'next-155.log').touch()
    else:
        live.append(('155', 'next'))
    with pytest.raises(ValueError, match='unreceipted|without matching receipt'):
        c.run(work, False)
    assert not calls and not verified


@pytest.mark.parametrize('case', ['job', 'identity', 'evaluation', 'failed'])
def test_invalid_parent_never_unlocks_child(graph, case):
    work, jobs, _, calls, _ = graph
    job = jobs['prefix']
    train_done(job, '777' if case == 'job' else '11')
    path = Path(job['report'])
    record = json.loads(path.read_bytes())
    if case == 'identity':
        record['scope'] = 'smoke'
    elif case == 'evaluation':
        record['evaluation']['sha256'] = '0' * 64
    elif case == 'failed':
        record['ok'] = False
    write_json(path, record)
    if case == 'failed':
        assert c.run(work, False) == 'WAIT'
    else:
        with pytest.raises(ValueError):
            c.run(work, False)
    assert not calls


@pytest.mark.parametrize('method, file', [('ours', 'ours_bank.pth'), ('smolora', 'non_lora_trainables.bin')])
@pytest.mark.parametrize('damage', ['absent', 'truncated', 'changed', 'incomplete list'])
def test_consumed_checkpoint_is_still_intact(graph, method, file, damage):
    work, jobs, _, calls, _ = graph
    parent = jobs['prefix']
    parent['method'] = method
    train_done(parent, '11')
    report = Path(parent['report'])
    stage = json.loads(report.read_text())
    weight = Path(stage['checkpoint']) / file
    if damage == 'absent':
        weight.unlink()
    elif damage == 'truncated':
        weight.write_bytes(b'')
    elif damage == 'changed':
        weight.write_bytes(b'X' * weight.stat().st_size)
        assert c.run(work, True) == 'READY'  # login does not hash model weights
    else:
        del stage['checkpoint_sha256'][file]
        write_json(report, stage)
    with pytest.raises(ValueError, match='checkpoint|evidence path/size'):
        c.run(work, False)
    assert not calls


@pytest.mark.parametrize('case', ['crash', 'reject', 'ambiguous'])
def test_dispatch_uncertainty_is_durable(graph, monkeypatch, case):
    work, jobs, _, _, _ = graph
    train_done(jobs['prefix'], '11')
    state = work / c.ORIGINAL / 'auto-admit-v1'
    invocations = []

    def interrupt(argv, **kwargs):
        invocations.append(argv)
        assert (state / 'next.once').is_file()
        assert json.loads((state / 'ledger.jsonl').read_text())['event'] == 'attempt'
        if case == 'crash':
            raise KeyboardInterrupt
        return subprocess.CompletedProcess(argv, 1 if case == 'reject' else 0, 'not a receipt', 'scheduler output')

    monkeypatch.setattr(c.subprocess, 'run', interrupt)
    with pytest.raises(KeyboardInterrupt if case == 'crash' else ValueError):
        c.run(work, False)
    for probe in (True, False):
        with pytest.raises(ValueError, match='ambiguous dispatch|failed or unknown dispatch'):
            c.run(work, probe)
    assert len(invocations) == 1


def test_tampered_sbatch_asset_gate_and_controller_lock(graph, monkeypatch):
    work, jobs, _, calls, _ = graph
    train_done(jobs['prefix'], '11')
    target = Path(jobs['next']['sbatch'])
    target.write_text(target.read_text().replace('--gres=gpu:4', '--gres=gpu:1'))
    with pytest.raises(ValueError, match='changed original sbatch'):
        c.run(work, False)
    state = work / c.ORIGINAL / 'auto-admit-v1'
    assert not (state / 'next.once').exists()
    with c.controller_lock(state):
        assert c.run(work, True) == c.run(work, False) == 'WAIT'

    def invalid(_):
        raise ValueError('incomplete native coverage')
    monkeypatch.setattr(c, 'validator', lambda _: invalid)
    assert c.run(work, False) == 'WAIT'
    assert 'incomplete native coverage' in json.loads((state / 'status.json').read_text())['jobs']['next']
    monkeypatch.setenv('SLURM_JOB_PARTITION', 'suma_a6000')
    with pytest.raises(ValueError, match='dell_cpu'):
        c.run(work, False)
    assert not calls
