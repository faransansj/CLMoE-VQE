#!/usr/bin/env python3
"""Admit only the 44 held full jobs from controller 2799636. No automatic retries.

--probe is an advisory, stdlib-only login check. Execution requires dell_cpu.
The immutable campaign is never regenerated. Keep auto-admit-v1/ for the entire
campaign: an attempt without a receipt requires operator reconciliation, even
if sbatch timed out or there is no longer a matching job in squeue/sacct.
"""
import argparse
from contextlib import contextmanager
import fcntl
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import shlex
import subprocess
import time

from c_admission_assets import candidate, validator

ORIGINAL = Path('c/submissions/full-nativebuild-after-certified-smokes-20261117')
MANIFEST_SHA = 'a0b1f814c91121f5206c4ec93f70bc53f177d8a28d3cc9a6d09d498108a7a47b'
SUBMISSIONS_SHA = 'a9844b8c1b85ed702e03c9356d8d53cb5a204dbc97f2c84776103a872d795cc1'
CERTIFICATE = 'diagnostics/c-native-build-retry-smoke-gate-20261117.json'
CERT_SHA = '04474495e843a79a2d26ae3178e170d56f94db2f462bb5ae290135a03da5932e'
SMOKE_IDS = {'ours': '2797260', 'smolora': '2798403', 'seqlora': '2798404'}
SBATCH = ['sbatch', '--parsable', '--kill-on-invalid-dep=yes']
COLLECT = 'strict-collector'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pinned(raw, expected):
    require(hashlib.sha256(raw).hexdigest() == expected, 'SHA256 mismatch; expected ' + expected)
    return raw


def original_plan(work, manifest_raw, receipts_raw):
    manifest = json.loads(pinned(manifest_raw, MANIFEST_SHA))
    receipts = [json.loads(row) for row in pinned(receipts_raw, SUBMISSIONS_SHA).splitlines()]
    collector = [str(work / 'envs/llava/bin/python'), str(work / 'repo/scripts/yonsei_dc1/ours/collect_smolora.py'),
                 '--work-root', str(work), '--output', str(work / 'c/summary-C.json')]
    require(manifest['collector_command'] == collector, 'wrong campaign root or collector')
    jobs = {j['id']: j for j in manifest['jobs']}
    smokes = {k for k, j in jobs.items() if j['scope'] == 'smoke' and j['completed'] is True}
    held = {k for k, j in jobs.items() if j['scope'] == 'full' and j['completed'] is False
            and j.get('submission') in ('held: scope/assets', 'held: unmet dependency')}
    original = {k: j['submission'] for k, j in jobs.items() if isinstance(j.get('submission'), dict)}
    require(len(jobs) == len(manifest['jobs']) == 71 and len(held) == 44 and len(smokes) == 3
            and len(original) == 24 and receipts == list(original.values()), 'original campaign split differs')
    require(set(jobs) == held | smokes | set(original), 'unclassified original job')
    ids = {k: r['job_id'] for k, r in original.items()}
    require(set(ids.values()) == {str(i) for i in range(2809385, 2809409)}, 'prefix receipt IDs differ')
    for key, j in jobs.items():
        require(j['sbatch'] == str(work / ORIGINAL / (key + '.sbatch')), 'foreign sbatch: ' + key)
        if key in original:
            require(original[key]['argv'][-1] == j['sbatch'], 'receipt target differs: ' + key)
    return jobs, held, ids, collector


def checked_sbatch(job, work):
    # The manifest pins argv, not the mutable shell script. Compare every byte,
    # including environment, allocation, log, and the absence of extra commands.
    path = Path(job['sbatch'])
    key = job['id']
    directives = ['--account=ys_ms', '--partition=suma_a6000', '--qos=base_qos', '--gres=gpu:4',
                  '--cpus-per-task=32', '--mem=192G', '--time=0-23:00:00', '--exclude=node05',
                  '--job-name=' + key, '--output=' + str(path.parent / (key + '-%j.log'))]
    expected = ['#!/bin/bash', *('#SBATCH ' + d for d in directives), 'set -euo pipefail',
                'export NCCL_P2P_DISABLE=1', 'export CUDA_HOME=/opt/ohpc/pub/apps/cuda/11.8',
                'export LD_LIBRARY_PATH=' + str(work / 'envs/llava/lib/python3.10/site-packages/torch/lib')
                + ':"$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"', ' '.join(shlex.quote(x) for x in job['command']), '']
    require(path.read_bytes() == '\n'.join(expected).encode(), 'changed original sbatch: ' + str(path))
    return SBATCH + [str(path)]


def checked_evidence(evidence, path, deep=True):
    require(evidence['path'] == str(path) and evidence['bytes'] == path.stat().st_size,
            'changed evidence path/size: ' + str(path))
    return pinned(path.read_bytes(), evidence['sha256']) if deep else None


def identity(report, job):
    expected = {k: job[k] for k in ('scope', 'method', 'instruction_mode', 'stage', 'shot')}
    expected.update(protocol='C', diagnostic_only=job['scope'] == 'smoke')
    for k, v in expected.items():
        require(k in report and type(report[k]) is type(v) and report[k] == v,
                'wrong report ' + k + ': ' + job['id'])


def certified(work, jobs):
    cert = json.loads(pinned((work / CERTIFICATE).read_bytes(), CERT_SHA))
    for method in cert['methods']:
        job = next(j for j in jobs.values() if j['scope'] == 'smoke' and j['method'] == method['method'])
        p = Path(job['report'])
        require(job['completed_evidence'] == method['stage_report'], 'certification not bound to manifest')
        stage = json.loads(checked_evidence(method['stage_report'], p))
        identity(stage, job)
        require(stage['ok'] is True and stage['training_ok'] is True and stage['global_step'] == 20
                and stage['slurm_job_id'] == SMOKE_IDS[job['method']]
                and stage['evaluation'] == method['evaluation_report'], 'invalid certified smoke: ' + job['id'])
        checked_evidence(method['evaluation_report'], p.with_name('seen-report.json'))


def fsync_dir(path):
    fd = os.open(str(path), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def controller_lock(state):
    state.mkdir(exist_ok=True)
    fsync_dir(state.parent)
    with (state / 'controller.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def write_status(state, value):
    path = state / 'status.tmp'
    with path.open('w') as out:
        json.dump(dict(value, timestamp=time.time()), out, sort_keys=True)
        out.write('\n')
        out.flush()
        os.fsync(out.fileno())
    os.replace(str(path), str(state / 'status.json'))
    fsync_dir(state)


def append_event(state, key, event, **fields):
    with (state / 'ledger.jsonl').open('a') as out:
        out.write(json.dumps(dict(fields, job=key, event=event, timestamp=time.time())) + '\n')
        out.flush()
        os.fsync(out.fileno())
    fsync_dir(state)


def read_journal(state, held, prefix_ids, jobs, collector):
    attempts, receipts = {}, {}
    ledger = state / 'ledger.jsonl'
    if ledger.exists():
        with ledger.open() as rows:
            for line in rows:
                require(line.endswith('\n'), 'partial admission ledger; reconcile ' + str(ledger))
                row = json.loads(line)
                key = row['job']
                require(key in held or key == COLLECT, 'outside original held allowlist: ' + key)
                if row['event'] == 'attempt':
                    argv = collector if key == COLLECT else SBATCH + [jobs[key]['sbatch']]
                    require(row['argv'] == argv and key not in attempts and row['manifest_sha256'] == MANIFEST_SHA,
                            'invalid or repeated dispatch: ' + key)
                    attempts[key] = row
                elif row['event'] == 'receipt':
                    require(key in attempts and key not in receipts, 'invalid receipt ordering: ' + key)
                    if key != COLLECT:
                        require(parse_job_id(row['stdout']) == row['job_id'], 'invalid receipt: ' + key)
                    else:
                        require(row['output'] == collector[-1] and row['bytes'] > 0, 'invalid collector receipt')
                    receipts[key] = row
                else:
                    raise ValueError('failed or unknown dispatch; reconcile ' + key + ' in ' + str(ledger))
    locks = {p.name[:-5] for p in state.glob('*.once')}
    require(locks == set(attempts) == set(receipts), 'ambiguous dispatch; reconcile ' + str(state) + ': '
            + ', '.join(sorted((locks | set(attempts) | set(receipts)) - (locks & set(attempts) & set(receipts)))))
    ids = list(prefix_ids.values()) + [r['job_id'] for k, r in receipts.items() if k != COLLECT]
    require(len(set(ids)) == len(ids), 'duplicate Slurm receipt ID')
    require(COLLECT not in receipts or held <= set(receipts), 'collector before full admission')
    return receipts


def parse_job_id(stdout):
    match = re.fullmatch(r'([1-9][0-9]*)(?:;[A-Za-z0-9_.-]+)?\n?', stdout)
    require(match is not None, 'unrecognized sbatch receipt: ' + repr(stdout))
    return match.group(1)


def dispatch(state, key, argv):
    # Both the permanent exclusive per-job file and the append-only audit trail
    # precede any external side effect. Neither is removed on any failure.
    with (state / (key + '.once')).open('x') as lock:
        lock.write(key + '\n')
        lock.flush()
        os.fsync(lock.fileno())
    fsync_dir(state)
    append_event(state, key, 'attempt', argv=argv, manifest_sha256=MANIFEST_SHA,
                 controller=os.environ['SLURM_JOB_ID'])
    try:
        if key == COLLECT:
            subprocess.run(argv, check=True)
            size = Path(argv[-1]).stat().st_size
            require(size > 0, 'collector produced no summary')
            receipt = {'output': argv[-1], 'bytes': size}
        else:
            # Caller runs under Slurm. Do not let inherited SBATCH_* options
            # override the original GPU script directives.
            env = {k: v for k, v in os.environ.items() if not k.startswith('SBATCH_')}
            result = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    universal_newlines=True, env=env)
            require(result.returncode == 0, 'sbatch failed: %s: %s %s' % (result.returncode, result.stdout, result.stderr))
            receipt = {'job_id': parse_job_id(result.stdout), 'stdout': result.stdout, 'stderr': result.stderr}
        append_event(state, key, 'receipt', **receipt)
        return receipt
    except Exception as exc:
        append_event(state, key, 'error', error=str(exc))
        raise


def active_jobs():
    user = pwd.getpwuid(os.getuid()).pw_name
    output = subprocess.check_output(['squeue', '--noheader', '--user=' + user, '--format=%i|%j'],
                                     universal_newlines=True)
    return [line.strip().split('|', 1) for line in output.splitlines() if line.strip()]


def output_exists(job):
    path = Path(job['report'])
    partial = path.parent if job['kind'] == 'train' else path.parent / job['kind']
    return os.path.lexists(str(partial)) or os.path.lexists(str(path))


def ready_report(job, job_id, parent, parent_id, deep):
    """Absent/explicit failure is not success. Corrupt/misattributed is an error."""
    path = Path(job['report'])
    if not path.is_file():
        return False
    if not deep and job['kind'] != 'train' and path.stat().st_size > 256 * 1024:
        # Eval-only jobs never unlock children. This is an advisory collector
        # wake-up only; CPU mode reads and validates every complete report.
        return True
    report = json.loads(path.read_bytes())
    identity(report, job)
    if report['ok'] is not True:
        return False
    if job['kind'] == 'train':
        require(report['slurm_job_id'] == job_id and report['training_ok'] is True
                and report['global_batch'] == 64 and report['global_step'] > 0 and report['completed_epochs'] >= 1,
                'wrong/incomplete producer: ' + job['id'])
        require(report['source_pin'] == 'ba50e074f7468e18f0e6d512360acebe8e213424',
                'wrong native training source: ' + job['id'])
        if parent is not None:
            checked_evidence(report['previous_stage_report'], Path(parent['report']), deep)
        else:
            require(report['previous_stage_report'] is None, 'unexpected previous stage: ' + job['id'])
        mode = 'few-shot' if job['shot'] else 'seen'
        raw = checked_evidence(report['evaluation'], path.with_name(mode + '-report.json'), deep)
        if deep:
            evaluation = json.loads(raw)
            identity(evaluation, job)
            require(evaluation['ok'] is True and evaluation['mode'] == mode, 'native stage evaluation failed: ' + job['id'])
    else:
        # Original eval-only reports have no slurm_job_id. Tie them to their
        # receipt's exact %j log, stage identity, and hash-linked parent training.
        require(report['mode'] == job['kind'] and bool(report['cells']), 'wrong eval mode/cells: ' + job['id'])
        log = Path(job['sbatch']).with_name('%s-%s.log' % (job['id'], job_id))
        require(log.is_file(), 'missing receipt-specific eval log: ' + str(log))
        raw = checked_evidence(report['training_report'], path.with_name('training-report.json'), deep)
        if deep:
            training = json.loads(raw)
            identity(training, job)
            require(training['ok'] is True and training['training_ok'] is True
                    and training['slurm_job_id'] == parent_id, 'wrong eval parent: ' + job['id'])
    return True


def checkpoint_gate(job, deep):
    """Verify the exact saved files run_c_stage/eval will reload for this parent."""
    path = Path(job['report'])
    stage = json.loads(path.read_bytes())
    ours = job['method'] == 'ours'
    root = path.parent / ('llava-1.5-7b-ours' if ours else 'llava-1.5-7b-lora')
    names = {'ours_bank.pth', 'config.json'} if ours else {
        'adapter_model.bin', 'adapter_config.json', 'config.json', 'non_lora_trainables.bin'}
    require(stage['checkpoint'] == str(root) and set(stage['checkpoint_sha256']) == names,
            'wrong parent checkpoint file set: ' + job['id'])
    for name in sorted(names):
        target = root / name
        evidence = stage['checkpoint_sha256'][name]
        require(target.is_file() and evidence['bytes'] > 0, 'missing/empty parent checkpoint: ' + str(target))
        checked_evidence(evidence, target, deep=False)
        if deep:
            digest = hashlib.sha256()
            with target.open('rb') as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    digest.update(chunk)
            require(digest.hexdigest() == evidence['sha256'], 'changed parent checkpoint: ' + str(target))


def tick(work, state, probe, status):
    directory = work / ORIGINAL
    jobs, held, ids, collector = original_plan(work, (directory / 'campaign-C.json').read_bytes(),
                                              (directory / 'submissions.jsonl').read_bytes())
    receipts = read_journal(state, held, ids, jobs, collector)
    status['accepted_held_jobs'] = len(receipts.keys() & held)
    if COLLECT in receipts:
        require(Path(collector[-1]).stat().st_size == receipts[COLLECT]['bytes'], 'collected summary missing or changed')
        return 'DONE'
    certified(work, jobs)
    ids.update({key: r['job_id'] for key, r in receipts.items()})
    status['jobs'] = reasons = {}
    live = active_jobs()
    active_ids = {job_id for job_id, _ in live}
    for job_id, name in live:
        if name in jobs and jobs[name]['scope'] == 'full':
            require(ids.get(name) == job_id, 'active job without matching receipt: ' + name + ' ' + job_id)
    # Include old Slurm logs even when accounting has aged out and no stage
    # output was created. Use one directory listing, not one glob per job.
    unknown = held - set(receipts)
    for filename in os.listdir(str(directory)):
        if filename.endswith('.log'):
            parts = filename[:-4].rsplit('-', 1)
            if len(parts) == 2 and parts[0] in jobs and jobs[parts[0]]['scope'] == 'full':
                require(ids.get(parts[0]) == parts[1], 'unreceipted scheduler log: ' + filename)
    for key in unknown:
        require(not output_exists(jobs[key]), 'unreceipted complete/partial output: ' + key)
    require(not os.path.lexists(collector[-1]), 'existing unreceipted strict collector output: ' + collector[-1])

    @lru_cache(maxsize=None)
    def succeeded(key):
        job = jobs[key]
        if job['scope'] == 'smoke':
            return True  # pinned, live, certified above
        if key not in ids or ids[key] in active_ids or not all(succeeded(dep) for dep in job['dependencies']):
            return False
        parents = [dep for dep in job['dependencies'] if jobs[dep]['scope'] == 'full']
        require(len(parents) <= 1, 'unexpected native DAG parents: ' + key)
        parent = parents[0] if parents else None
        return ready_report(job, ids[key], jobs.get(parent), ids.get(parent), not probe)

    if held <= set(receipts):
        if not all(succeeded(key) for key in jobs):
            return 'WAIT'
        if probe:
            return 'READY'
        dispatch(state, COLLECT, collector)
        return 'DONE'

    @lru_cache(maxsize=None)
    def check_parent(key):
        if jobs[key]['scope'] == 'full':
            checkpoint_gate(jobs[key], deep=not probe)

    verify = None
    for key, job in jobs.items():
        if key not in unknown:
            continue
        if not candidate(work, job):
            reasons[key] = 'missing asset candidate'
        elif not all(succeeded(dep) for dep in job['dependencies']):
            reasons[key] = 'waiting for certified predecessor success'
        elif probe:
            for dep in job['dependencies']:
                check_parent(dep)
            return 'READY'
        else:
            if verify is None:
                verify = validator(work)
            try:
                verify(job)
            except (ValueError, OSError, KeyError) as exc:
                reasons[key] = 'native asset gate: ' + str(exc)
                continue
            for dep in job['dependencies']:
                check_parent(dep)
            argv = checked_sbatch(job, work)
            # Decoding newly provisioned images can take a long time. Do not
            # dispatch on top of output or a same-name job that appeared meanwhile.
            require(not output_exists(job) and not any(directory.glob(key + '-*.log'))
                    and not any(name == key for _, name in active_jobs()),
                    'dispatch target became active or has output: ' + key)
            receipt = dispatch(state, key, argv)
            require(receipt['job_id'] not in ids.values(), 'duplicate Slurm job ID: ' + receipt['job_id'])
            ids[key] = receipt['job_id']
            # A newly dispatched parent must never unlock children in this pass.
            active_ids.add(receipt['job_id'])
            status['accepted_held_jobs'] += 1
            reasons[key] = 'accepted ' + receipt['job_id']
    return 'WAIT'


def run(work, probe):
    if not probe:
        require(re.fullmatch('[1-9][0-9]*', os.environ.get('SLURM_JOB_ID', '')) is not None
                and os.environ.get('SLURM_JOB_PARTITION') == 'dell_cpu', 'execution requires a dell_cpu Slurm job')
    state = work / ORIGINAL / 'auto-admit-v1'
    with controller_lock(state) as owned:
        if not owned:
            return 'WAIT'
        status = {'manifest_sha256': MANIFEST_SHA, 'controller': os.environ.get('SLURM_JOB_ID')}
        try:
            result = tick(work, state, probe, status)
        except Exception as exc:
            if not probe:
                write_status(state, dict(status, state='ERROR', error=str(exc)))
            raise
        if not probe:
            write_status(state, dict(status, state=result))
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    print(run(args.work_root.resolve(), args.probe))


if __name__ == '__main__':
    main()
