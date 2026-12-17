#!/usr/bin/env python3
"""Verify the 2826763 bounded B campaign and optionally admit its one selective retry.

Without --submit this is a read-only preflight (no lock, archive, or jobs). A
partial admission is not resumable: retain the run lock, archive, and receipts.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import pwd
import subprocess
import time

from collect_llava_matrix import certify_cell, generation_resources, require, sha256
from prepare_b_eval_recovery import (RUN_ID, fsync_directory, load, persist, submit_jobs,
                                     write_exclusive)
from run_b_eval import generation_command, part_ranges
from run_b_stage import TASKS, checkpoint

PREDECESSOR = Path('b/submissions/bounded-native-recovery-2826740/campaign-B-eval-recovery.json')
PREDECESSOR_SHA = '7301eb7947dd4b69774c8cf811bf7963b2976faaf415aad40f4b9b3afaf7ec82'
LEDGER_SHA = 'e6cba91ab2bfb17f6b9613bad75409b0787061a4c79a928da74282d618585a2c'
# SHA of the sixteen part-report sha256sum lines, sorted by original path, from
# b-port-recovery-2826763/pre-retry-evidence.sha256. No remote snapshot required.
REPORTS_SHA = 'cef249742955153b7cbb9d5731ec75b3601fd1ea1b21060d2d71f70b73beca23'
FAILED = frozenset('2826768 2826769 2826771 2826773 2826774 2826777 2826779'.split())
OUTPUT = Path('b/submissions/rendezvous-recovery-2826763')
MANIFEST = 'campaign-B-rendezvous-recovery.json'


def verify_file(path, expected):
    require(sha256(path) == expected, f'file digest mismatch: {path}')


def verify_original(work):
    path = work / PREDECESSOR
    verify_file(path, PREDECESSOR_SHA)
    old = load(path)
    require(Path(old['work_root']) == work, 'wrong work root for this admitted campaign')
    root = Path(old['run_root'])
    previous_lock = load(root / 'eval-recovery-submission.json')
    require(previous_lock['manifest'] == str(path) and
            previous_lock['original_campaign'] == old['original_campaign'], 'wrong predecessor lock')
    verify_file(path.parent / 'submission-ledger.jsonl', LEDGER_SHA)
    # Both generations of sbatch scripts must still match the admitted evidence.
    original_scripts = {j['original_sbatch']['path']: j['original_sbatch']['sha256'] for j in old['jobs']}
    for source, expected in original_scripts.items():
        verify_file(source, expected)
    for job in old['jobs']:
        verify_file(job['sbatch'], job['sbatch_sha256'])
    verify_file(old['original_campaign']['path'], old['original_campaign']['sha256'])
    return old


def verify_inputs(old):
    # Rehash each completed checkpoint once, not once per candidate shard.
    for entry in old['inputs']:
        path = Path(entry['path'])
        verify_file(path, entry['sha256'])
        if 'checkpoint_sha256' in entry:
            train = load(path)
            require(entry['checkpoint_sha256'] == train['checkpoint_sha256'], 'training/checkpoint mismatch')
            for name, expected in entry['checkpoint_sha256'].items():
                verify_file(Path(train['checkpoint']) / name, expected)
            for rank in entry['training_provenance']:
                verify_file(rank['path'], rank['sha256'])
        elif path.name == 'evaluation-report.json':
            for cell in load(path)['cells'].values():
                certify_cell(cell, 'vanilla')
    questions = {}
    for task, partition in old['partitions'].items():
        path = Path(partition['path'])
        verify_file(path, partition['sha256'])
        if task in TASKS[:3]:
            rows = load(path)
            require(len(rows) == partition['questions'] and partition['ranges'] ==
                    [list(r) for r in part_ranges(len(rows), old['part_size'])], 'source partition mismatch')
            questions[task] = rows
    return questions


def require_children(directory, names):
    require(directory.resolve(strict=True) == directory and directory.is_dir() and
            {p.name for p in directory.iterdir()} == set(names),
            f'unexpected, missing or aliased contents: {directory}')


def verify_run_layout(root, partitions):
    require(not os.path.lexists(root / 'summary-B.json'), 'collector already wrote an output')
    for stage, task in enumerate(TASKS[3:], 4):
        require(not list(root.glob(f'stage-{stage:02d}-*')) and
                not os.path.lexists(checkpoint(root, task, 'vanilla').parent),
                f'later stage/checkpoint already exists: {stage}')
    evaluation = root / 'stage-03-judge/eval-native'
    require_children(evaluation, TASKS[:3])  # No partial assembly/score permitted.
    for task in TASKS[:3]:
        require_children(evaluation / task, ['parts'])
        require_children(evaluation / task / 'parts',
                         [f'part-{i:06d}' for i in range(len(partitions[task]['ranges']))])


def verify_generation(part, directory, work, observer_sha):
    merged = directory / 'predictions/merge.jsonl'
    require(part['answers'] == str(merged), 'merged answers belong to another part')
    verify_file(merged, part['answers_sha256'])
    require(math.isfinite(part['wall_seconds']) and part['wall_seconds'] > 0 and
            part['ended_at'] >= part['started_at'], 'invalid generation time')
    command = generation_command('', Path('.'), Path(part['checkpoint']), directory / 'questions.json',
                                 merged.parent, work, 'vanilla')
    argv = command[command.index('--') + 1:]
    sidecars = []
    for rank, execution in enumerate(part['rank_resources']):
        answers = merged.parent / f'2_{rank}.jsonl'
        for path in (answers, answers.with_suffix('.execution.json')):
            sidecars.append({'path': str(path), 'sha256': sha256(path)})
        require(execution['local_rank'] == rank and execution['variant'] == 'native' and
                execution['ours_bank'] is None and execution['observer_sha256'] == observer_sha and
                execution['generator'] == 'llava.eval.CLMoE.model_vqa_cc_instruction' and
                execution['generation_calls'] == execution['answer_count'] and
                execution['native_argv'] == argv + ['--answers-file', str(answers),
                    '--num-chunks', '2', '--chunk-idx', str(rank)], 'unexpected native rank invocation')
    require(sidecars == part['sidecars'], 'answer/sidecar evidence mismatch')
    # Checks both on-disk execution records, rank counts/timing, answer hashes,
    # ordered question IDs per rank, and exact concatenation into merge.jsonl.
    generation_resources(part, 'vanilla')


def verify_parts(old, questions):
    root = Path(old['run_root'])
    train_path = root / 'stage-03-judge/stage-report.json'
    train = load(train_path)
    training_sha = next(i['sha256'] for i in old['inputs'] if i['path'] == str(train_path))
    observer_sha = sha256(Path(__file__).with_name('run_llava_generator.py'))
    records = []
    for job in old['jobs']:
        if (job['stage'], job['kind']) != (3, 'part'):
            continue
        job_id, task, index = job['submission']['job_id'], job['task'], job['part_index']
        source = old['partitions'][task]
        start, stop = source['ranges'][index]
        directory = train_path.parent / 'eval-native' / task / 'parts' / f'part-{index:06d}'
        path = directory / 'part-report.json'
        require(str(path) == job['part_report'] and path.resolve(strict=True) == path and
                [start, stop] == job['question_range'], 'unexpected part report path/range')
        part = load(path)
        expected = {'protocol': 'B', 'method': 'vanilla', 'direction': 'forward', 'stage': 3,
                    'scope': 'full', 'variant': 'native', 'task': task, 'slurm_job_id': job_id,
                    'checkpoint': train['checkpoint'], 'checkpoint_sha256': train['checkpoint_sha256'],
                    'training_report': str(train_path), 'training_report_sha256': training_sha,
                    'part_size': old['part_size'], 'part_count': len(source['ranges']), 'part_index': index,
                    'source_questions': source['questions'], 'source_question_file': source['path'],
                    'source_question_sha256': source['sha256'], 'range_start': start, 'range_stop': stop,
                    'questions': stop - start, 'question_file': str(directory / 'questions.json')}
        require(all(part[k] == v for k, v in expected.items()) and part['diagnostic_only'] is False and
                part['ok'] is (job_id not in FAILED), f'unexpected part outcome/identity: {path}')
        verify_file(directory / 'questions.json', part['evaluated_question_sha256'])
        require(load(directory / 'questions.json') == questions[task][start:stop], 'part not exact ordered subset')
        if part['ok']:
            verify_generation(part, directory, Path(old['work_root']), observer_sha)
        records.append({'id': job['id'], 'job_id': job_id, 'ok': part['ok'], 'range': [start, stop],
                        'part_report': str(path), 'sha256': sha256(path)})
    snapshot = ''.join(f"{r['sha256']}  {r['part_report']}\n" for r in sorted(records, key=lambda r: r['part_report']))
    require(hashlib.sha256(snapshot.encode()).hexdigest() == REPORTS_SHA, 'terminal part report snapshot changed')
    return records


def retry_jobs(old, records):
    initial = [j for j in old['jobs'] if j['stage'] == 3 and j['kind'] == 'part']
    retained = {r['id'] for r in records if r['ok']}
    require(len(initial) == len(records) == 16 and len(retained) == 9 and
            {r['job_id'] for r in records if not r['ok']} == FAILED and
            {(r['id'], r['job_id']) for r in records} == {(j['id'], j['submission']['job_id']) for j in initial},
            'not the approved nine retained/seven failed jobs')
    planned = []
    for job in old['jobs']:
        if job['id'] in retained:
            continue
        deps = job['dependencies']
        if job['kind'] == 'assemble' and job['stage'] == 3:
            require(deps == [j['id'] for j in initial], 'unexpected stage-3 assembly dependencies')
            deps = [dep for dep in deps if dep not in retained]
        require(not set(deps) & retained, 'unexpected dependency on retained work')
        planned.append({**job, 'dependencies': deps, 'previous_job_id': job['submission']['job_id'], 'submission': None})
    require(len(planned) == 200 and Counter(j['kind'] for j in planned) ==
            {'part': 184, 'train': 7, 'assemble': 8, 'collect': 1} and
            all(j['stage'] >= 4 for j in planned if j['kind'] == 'train'), 'unexpected retry plan')
    return planned


def queue_guard(old):
    # One administrative query; no accounting service or polling required.
    user = pwd.getpwuid(os.getuid()).pw_name
    command = ['squeue', '--noheader', '--states=all', '--user=' + user, '--format=%i|%j']
    result = subprocess.check_output(command, text=True)
    old_ids = set(old['admission']['accepted_job_ids']) | {j['submission']['job_id'] for j in old['original_jobs'].values()}
    for line in result.splitlines():
        job_id, name = line.strip().split('|', 1)
        require(job_id not in old_ids and not name.startswith(RUN_ID), f'matching Slurm job still present: {line}')
    return {'argv': command, 'stdout': result, 'checked_at': time.time()}


def rename_exclusive(source, target):
    # Lustre rejects RENAME_NOREPLACE. Atomically reserve a *new* empty
    # destination inside our private, exclusively claimed archive. POSIX rename
    # may then replace only that reservation, never a pre-existing directory.
    target.mkdir(mode=0o700)
    source.rename(target)
    fsync_directory(target.parent)
    fsync_directory(source.parent)


def archive_failures(output, records):
    archive = output / 'failed-parts'
    archive.mkdir(mode=0o700)
    fsync_directory(output)
    entries = []
    for record in records:
        if record['ok']:
            continue
        source = Path(record['part_report']).parent
        target = archive / record['job_id']
        files = {}
        for path in sorted(source.rglob('*')):
            require(not path.is_symlink() and (path.is_dir() or path.is_file()), f'non-regular archive entry: {path}')
            if path.is_file():
                files[str(path.relative_to(source))] = sha256(path)
        require(files['part-report.json'] == record['sha256'], 'failed report changed before archival')
        entries.append({'job_id': record['job_id'], 'source': str(source), 'destination': str(target),
                        'files_sha256': files, 'moved': False})
    path = archive / 'archive-manifest.json'
    manifest = {'predecessor_sha256': PREDECESSOR_SHA, 'entries': entries, 'complete': False}
    persist(path, manifest)
    for entry in entries:
        rename_exclusive(Path(entry['source']), Path(entry['destination']))
        entry['moved'] = True
        persist(path, manifest)
    manifest['complete'] = True
    persist(path, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    work = args.work_root.resolve(strict=True)
    output = args.output.absolute()
    require(output == work / OUTPUT and output == output.resolve() and not os.path.lexists(output),
            'expected fresh rendezvous-recovery-2826763 output')
    old = verify_original(work)
    root = Path(old['run_root'])
    lock = root / 'rendezvous-recovery-2826763-submission.json'
    require(not os.path.lexists(lock), 'selective retry already claimed; inspect existing archive and receipts')
    if args.submit:
        require(os.environ.get('SLURM_JOB_PARTITION') == 'dell_cpu' and
                os.environ.get('SLURM_JOB_ID', '').isdigit(), '--submit requires a dell_cpu controller allocation')
    tools = work / 'repo/scripts/yonsei_dc1/ours'
    require(Path(__file__).resolve().parent == tools, 'must run from the deployed campaign checkout')
    launch = generation_command('', tools, Path('.'), Path('.'), Path('.'), work, 'vanilla')
    require('--standalone' not in launch and '--rdzv-backend=c10d' in launch and
            '--rdzv-endpoint=localhost:0' in launch, 'repaired launcher not deployed')
    verify_run_layout(root, old['partitions'])
    records = verify_parts(old, verify_inputs(old))
    jobs = retry_jobs(old, records)
    queue = queue_guard(old)
    manifest_path = output / MANIFEST
    summary = {'manifest': str(manifest_path), 'planned_jobs': len(jobs), 'retained_parts': 9,
               'replacement_parts': 7, 'execution_complete': False}
    if not args.submit:
        print(json.dumps({**summary, 'read_only': True, 'accepted_jobs': 0}), flush=True)
        return
    # Both claims are permanent, including on interruption. Never resume from
    # ambiguous sbatch receipts, nor attempt to move failed evidence twice.
    output.mkdir(mode=0o700)
    fsync_directory(output.parent)
    write_exclusive(lock, json.dumps({'manifest': str(manifest_path), 'created_at': time.time(),
                                      'controller_job_id': os.environ['SLURM_JOB_ID']}) + '\n')
    manifest = {'schema_version': 1, 'protocol': 'B', 'recovery': 'selective-rendezvous-retry',
                'work_root': str(work), 'run_root': str(root), 'predecessor': {'path': str(work / PREDECESSOR),
                'sha256': PREDECESSOR_SHA}, 'part_outcomes': records, 'queue_check': queue,
                'archive_manifest': str(output / 'failed-parts/archive-manifest.json'),
                'configuration_complete': True, 'execution_complete': False,
                'planned_counts': dict(Counter(j['kind'] for j in jobs)), 'jobs': jobs,
                'admission': {'requested': True, 'complete': False, 'accepted_jobs': 0, 'accepted_job_ids': []}}
    persist(manifest_path, manifest)
    archive_failures(output, records)
    print(json.dumps(summary), flush=True)
    # Inherited sbatch options override #SBATCH directives. Submit only the
    # pinned scripts and explicit dependency options, never controller overrides.
    for key in tuple(os.environ):
        if key.startswith('SBATCH_'):
            del os.environ[key]
    submit_jobs(manifest, manifest_path, output)


if __name__ == '__main__':
    main()
