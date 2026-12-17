"""Embedded in the operator's one SSH session. stdout is exclusively the frozen fetch stream."""
import fcntl
import os
import stat
import sys
import time

import dispatch
import receiver
from watchdog_control import PIN, context
from watchdog_evidence import ACTIVE, STOP
from wire import need

INTERVAL = 60


def terminal_collect():
    base = context()  # Ordinary host/uid, private mount/workspace and both copies of the seal.
    path = base / 'control/queue.lock'
    previous = None
    while True:
        q = dispatch.status(base)
        need(q.get('manifest') == PIN and q.get('state') in ACTIVE + STOP and
             set(q.get('folds', {})) == set(dispatch.FOLDS), 'No matching dispatched G0–G4 queue; not collecting')
        state = q['state']  # Live status projection, not necessarily the state stored in queue.json.
        workers = sum(r.get('worker_alive') is True for r in q['folds'].values())
        current = (state, q['supervisor_alive'], workers)
        if current != previous:
            print(f'SCLAB3 live queue view: {state}; supervisor_alive={current[1]}; live_workers={workers}', file=sys.stderr, flush=True)
            previous = current
        if state in STOP and current[1] is False and not workers:
            # Original supervisor and spawned workers inherit this exclusive lock. A shared read-only
            # lock also closes the status/fetch race with a separate, authorized operator continuation.
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            try:
                st = os.fstat(fd)
                need(stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid() and st.st_nlink == 1,
                     'Unexpected queue lock; not collecting')
                try:
                    fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    need(os.path.samestat(st, path.lstat()), 'Queue lock changed; not collecting')
                    # Recheck under the existing cooperative lock before frozen fetch performs its own check.
                    final = dispatch.status(base)
                    need(final.get('manifest') == PIN and set(final.get('folds', {})) == set(dispatch.FOLDS), 'Queue scope changed')
                    if final['state'] in STOP and final['supervisor_alive'] is False and not any(r.get('worker_alive') for r in final['folds'].values()):
                        print('Collecting terminal live queue view: ' + final['state'], file=sys.stderr, flush=True)
                        receiver.fetch(base)
                        return
            finally:
                os.close(fd)
        time.sleep(INTERVAL)
