"""Read-only evidence projection for the single SCLAB3 G0–G4 watchdog.

The caller validates the host/workspace and seal, and supplies the frozen
``dispatch.status(base)`` result. No inference from GPU utilization, elapsed
silence, log contents, file sizes, or mere directory creation. A native marker
being present is *not* verification of its contents or successful phase exit.
"""
import hashlib
import json
import os
from pathlib import Path
import stat

CAMPAIGN = 'ours-xattn-o-comp-6666-v1'
SCIENCE = 'sclab3-nextqa-composition-warm-qv-cross-o-r8-a16-lr1e3-v1'
MANIFEST = '18cf7b7af7f3fb5cfc9575de8a2293290dea522901a806f36f7e27c8e4625c33'
FOLDS = ('G0', 'G1', 'G2', 'G3', 'G4')
TASKS = ('CW', 'TN', 'TC', 'DL', 'DB', 'DC', 'DO', 'CH')
ACTIVE = ('DISPATCHING', 'WAITING', 'WORKERS_ACTIVE', 'AGGREGATING')
STOP = ('PASSED', 'FAILED', 'BLOCKED', 'INTERRUPTED_INSPECT_ONLY')
NOT_STARTED = ('STAGED_NOT_DISPATCHED', 'INCOMPLETE_STAGING')
MARKERS = ('training.json', 'strict-reload.json', 'val-decisions.jsonl.gz',
           'validation-selection.json', 'frozen.json', 'evaluation.json', 'summary.json')


def _present(path, *, directory=False):
    # Fixed paths only. Never follow symlinks to report another job's evidence.
    try:
        s = path.lstat()
    except FileNotFoundError:
        return False
    return s.st_uid == os.getuid() and (stat.S_ISDIR(s.st_mode) if directory else stat.S_ISREG(s.st_mode))


def _fold(base, name, row):
    state = row['state']
    if state not in ('PENDING', 'LAUNCHING', 'WORKER_SPAWNED', 'FAILED', 'PASSED'):
        raise ValueError('Unknown frozen fold state: ' + str(state))
    if state in ('PASSED', 'FAILED'):
        worker = 'EXIT_RECORDED' if type(row.get('exit')) is int else 'EXIT_CODE_MISSING'
    elif state == 'WORKER_SPAWNED':
        alive = row.get('worker_alive')
        worker = 'ALIVE' if alive is True else 'NOT_ALIVE_EXIT_UNCONFIRMED' if alive is False else 'IDENTITY_UNCONFIRMED'
    else:
        worker = 'NO_WORKER_TOKEN'
    info = dict(state=state, worker=worker, pid=row.get('pid'), uuid=row.get('uuid'), minor=row.get('minor'),
                exit_code=row.get('exit'), optimizer_step_confirmed=row.get('optimizer_step_confirmed') is True,
                supervisor_summary_sha256=row.get('summary_sha256'), phase_log_seen=None, markers_seen=[],
                checkpoint_files_seen=[], test_trace_stages_seen=[])
    run = base / 'runs' / name
    if state == 'PENDING' or not _present(base/'runs', directory=True) or not _present(run, directory=True):
        return info
    info['phase_log_seen'] = next((s for s in ('test','validate','train') if _present(run/(s+'.log'))), None)
    info['markers_seen'] = [marker for marker in MARKERS if _present(run/marker)]
    snap = run/'snap'
    if _present(snap, directory=True):
        info['checkpoint_files_seen'] = [t for i,t in enumerate(TASKS) if _present(snap/f'ours_stage_{i:02}_{t}.pth')]
    info['test_trace_stages_seen'] = [t for i,t in enumerate(TASKS) if _present(run/f'decisions-{i:02}.jsonl.gz')]
    return info


def _aggregate(base, queue):
    path = base/'runs/aggregate.json'
    visible = _present(base/'runs', directory=True) and _present(path)
    result = dict(file_seen=visible, gate_confirmed=False)
    if queue['state'] != 'PASSED':
        return result
    # The queue only records PASSED after return code, aggregate gate and digest.
    # Check the small aggregate once on termination, without opening any banks,
    # traces, or fold outputs. Its per-fold hashes must match this queue's exits.
    if not visible:
        return dict(result, error='aggregate_missing_or_not_regular')
    limit = 256 * 1024
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(fd, 'rb') as stream:
            s = os.fstat(fd)
            if not stat.S_ISREG(s.st_mode) or s.st_uid != os.getuid() or s.st_size > limit:
                return dict(result, error='aggregate_invalid_file')
            raw = stream.read(limit + 1)
        checksum = hashlib.sha256(raw).hexdigest()
        if len(raw) > limit or checksum != queue.get('aggregate_sha256'):
            return dict(result, error='aggregate_digest_mismatch')
        value = json.loads(raw)
        if (not isinstance(value, dict) or value.get('gate') != 'passed' or value.get('campaign') != SCIENCE or
                not isinstance(value.get('folds'), dict) or set(value['folds']) != set(FOLDS)):
            return dict(result, error='aggregate_gate_or_scope_mismatch')
        for name, row in queue['folds'].items():
            sha = row.get('summary_sha256')
            if (row['state'] != 'PASSED' or type(row.get('exit')) is not int or row['exit'] != 0 or
                    not isinstance(sha, str) or len(sha) != 64 or not isinstance(value['folds'][name], dict) or
                    value['folds'][name].get('sha256') != sha):
                return dict(result, error='aggregate_fold_receipt_mismatch')
        return dict(result, gate_confirmed=True, sha256=checksum)
    except (OSError, ValueError, UnicodeError):
        return dict(result, error='aggregate_unreadable')


def observe(base: Path, queue: dict) -> dict:
    """Stable sample for change-only logging; terminal also means inspection-only stops."""
    state = queue['state']
    result = dict(campaign=CAMPAIGN, manifest=MANIFEST, state=state, terminal=True,
                  supervisor_alive=queue.get('supervisor_alive'), folds={}, aggregate={'file_seen':False, 'gate_confirmed':False})
    if state in NOT_STARTED:
        return result
    if (state not in ACTIVE + STOP or queue.get('manifest') != MANIFEST or
            set(queue.get('folds', {})) != set(FOLDS) or type(queue.get('supervisor_alive')) is not bool):
        raise ValueError('Not the sealed G0–G4 queue/status contract')
    if state in ACTIVE and not queue['supervisor_alive']:
        state = 'INTERRUPTED_INSPECT_ONLY'
    result.update(state=state, terminal=state in STOP,
                  folds={f:_fold(base, f, queue['folds'][f]) for f in FOLDS}, aggregate=_aggregate(base, queue))
    if state in ('FAILED','BLOCKED') and queue.get('detail'):
        result['queue_detail'] = str(queue['detail'])[:1024]
    return result
