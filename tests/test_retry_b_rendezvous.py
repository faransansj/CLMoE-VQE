"""CPU-only regressions; never invoke a live scheduler or modify campaign data."""
import copy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/yonsei_dc1/ours'))
import retry_b_rendezvous as retry
from test_b_eval_parts import evidence  # Real temporary proof files, explicitly synthetic rows.


def campaign_graph():
    jobs = []

    def add(key, kind, stage, deps=()):
        jobs.append({'id': key, 'kind': kind, 'stage': stage, 'dependencies': list(deps),
                     'sbatch': '/' + key, 'sbatch_sha256': key, 'command': [key],
                     'dependency_type': 'afterany' if kind == 'collect' else 'afterok',
                     'submission': {'job_id': str(2826764 + len(jobs))}})
        return key

    parts = [add(f'3-part-{i}', 'part', 3) for i in range(16)]
    reports = [{'id': j['id'], 'job_id': j['submission']['job_id'],
                'ok': j['submission']['job_id'] not in retry.FAILED} for j in jobs]
    prev = add('3-assemble', 'assemble', 3, parts)
    for stage, size in enumerate([18, 21, 23, 26, 28, 30, 31], 4):
        train = add(f'{stage}-train', 'train', stage, [prev])
        parts = [add(f'{stage}-part-{i}', 'part', stage, [train]) for i in range(size)]
        prev = add(f'{stage}-assemble', 'assemble', stage, parts)
    add('collector', 'collect', None, [prev])
    return {'jobs': jobs}, reports


def test_reuses_exact_sbatch_and_only_removes_certified_dependencies():
    old, reports = campaign_graph()
    before = copy.deepcopy(old)
    plan = retry.retry_jobs(old, reports)
    assert old == before
    failures = [r['id'] for r in reports if not r['ok']]
    assert [j['id'] for j in plan[:7]] == failures
    assert [j['previous_job_id'] for j in plan[:7]] == sorted(retry.FAILED)
    assert len(plan) == 200 and len({j['id'] for j in plan}) == len(plan)
    assert plan[7]['id'] == '3-assemble' and plan[7]['dependencies'] == failures
    assert [j['id'] for j in plan[8:]] == [j['id'] for j in old['jobs'][17:]]
    for original, job in zip(old['jobs'][16:], plan[7:]):
        for key in ('sbatch', 'sbatch_sha256', 'command', 'dependency_type', 'kind', 'stage'):
            assert job[key] == original[key]
        if job['id'] != '3-assemble':
            assert job['dependencies'] == original['dependencies']
    assert all(j['submission'] is None for j in plan)
    assert plan[-1]['dependency_type'] == 'afterany'
    # A different seven/nine split is not the bounded recovery even if totals agree.
    reports[0]['ok'], reports[4]['ok'] = reports[4]['ok'], reports[0]['ok']
    with pytest.raises(ValueError, match='nine retained'):
        retry.retry_jobs(old, reports)


@pytest.mark.parametrize('damage', ['rank', 'sidecar', 'native_argv', 'merged', None])
def test_retained_proof_uses_real_files(evidence, tmp_path, damage):
    path = Path(evidence['generation_shards'][0]['part_report'])
    part = retry.load(path)
    if damage == 'rank':
        rank = path.parent / 'predictions/2_0.execution.json'
        rank.write_text('{}')
        part['sidecars'][1]['sha256'] = retry.sha256(rank)
    elif damage == 'sidecar':
        part['sidecars'].pop()
    elif damage == 'native_argv':
        part['rank_resources'][0]['native_argv'][0] = '--other-model-path'
    elif damage == 'merged':
        merged = Path(part['answers'])
        merged.write_text('')
        part['answers_sha256'] = retry.sha256(merged)
    args = (part, path.parent, tmp_path, part['rank_resources'][0]['observer_sha256'])
    if damage is None:
        retry.verify_generation(*args)
    else:
        with pytest.raises(ValueError):
            retry.verify_generation(*args)


def test_archives_only_failures_and_records_partial_interruption(tmp_path, monkeypatch):
    output = tmp_path / 'out'
    output.mkdir()
    records = []
    for job, ok in [('11', False), ('12', True), ('13', False)]:
        directory = tmp_path / job
        directory.mkdir()
        report = directory / 'part-report.json'
        report.write_text('{"ok":' + str(ok).lower() + '}')
        (directory / 'partial-predictions').write_text(job)
        records.append({'job_id': job, 'ok': ok, 'part_report': str(report), 'sha256': retry.sha256(report)})
    rename = retry.rename_exclusive

    def collide(source, target):
        if target.name == '13':
            target.mkdir()  # Even an empty destination may never be overwritten.
        rename(source, target)

    monkeypatch.setattr(retry, 'rename_exclusive', collide)
    with pytest.raises(FileExistsError):
        retry.archive_failures(output, records)
    archive = output / 'failed-parts'
    result = retry.load(archive / 'archive-manifest.json')
    assert not result['complete']
    assert [e['moved'] for e in result['entries']] == [True, False]
    assert result['entries'][0]['files_sha256']['part-report.json'] == records[0]['sha256']
    assert (archive / '11/partial-predictions').read_text() == '11' and not (tmp_path / '11').exists()
    assert (tmp_path / '12/part-report.json').is_file() and not (archive / '12').exists()
    assert (tmp_path / '13/part-report.json').is_file() and not list((archive / '13').iterdir())
    with pytest.raises(FileExistsError):
        retry.archive_failures(output, records)


@pytest.mark.parametrize('row', ['9000|B-FWD-VANILLA-stage-03-eval', '2826768|renamed', '2800452|renamed'])
def test_one_queue_snapshot_rejects_active_matching_name_or_any_known_id(monkeypatch, row):
    calls = []

    def snapshot(command, *, text):
        calls.append(command)
        return row + '\n'

    monkeypatch.setattr(retry.subprocess, 'check_output', snapshot)
    old = {'admission': {'accepted_job_ids': ['2826768']},
           'original_jobs': {'first': {'submission': {'job_id': '2800452'}}}}
    with pytest.raises(ValueError, match='matching Slurm job'):
        retry.queue_guard(old)
    assert len(calls) == 1 and calls[0][0] == 'squeue'


@pytest.mark.parametrize('collision', ['summary-B.json', 'stage-04-unexpected', 'checkpoints/count',
                                       'stage-03-judge/eval-native/evaluation-report.json',
                                       'stage-03-judge/eval-native/recognition/merge.jsonl'])
def test_no_later_stage_checkpoint_collector_or_assembly_outputs(tmp_path, collision):
    partitions = {task: {'ranges': [[0, 2]]} for task in retry.TASKS[:3]}
    for task in partitions:
        (tmp_path / 'stage-03-judge/eval-native' / task / 'parts/part-000000').mkdir(parents=True)
    retry.verify_run_layout(tmp_path, partitions)
    unexpected = tmp_path / collision
    unexpected.parent.mkdir(parents=True, exist_ok=True)
    unexpected.touch()
    with pytest.raises(ValueError):
        retry.verify_run_layout(tmp_path, partitions)
