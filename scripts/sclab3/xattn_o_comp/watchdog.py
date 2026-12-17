"""Attach the campaign observer, inspect its status, or follow live status into a local file."""
import argparse
import base64
import hashlib
import json
import shlex
import subprocess
import sys
import time
import zlib

from operator_cli import ART, HERE, SSH
from watchdog_evidence import ACTIVE, CAMPAIGN, FOLDS, NOT_STARTED, STOP
from wire import need

PIN='18cf7b7af7f3fb5cfc9575de8a2293290dea522901a806f36f7e27c8e4625c33'


def bootstrap(assets=ART):
    raw=(assets/'manifest.json').read_bytes();need(hashlib.sha256(raw).hexdigest()==PIN,'unexpected frozen manifest')
    entries=json.loads(raw)['entries'];sources={}
    for n in ('preflight','allocation','wire','dispatch'):
        rel=('scripts/sclab3/xattn_o_v1/' if n=='preflight' else 'scripts/sclab3/xattn_o_comp/')+n+'.py';data=(assets/'payload'/rel).read_bytes()
        need(hashlib.sha256(data).hexdigest()==entries[rel]['sha256'],'changed frozen helper: '+n);sources[n]=data.decode()
    for n in ('watchdog_evidence','watchdog_control'):sources[n]=(HERE/(n+'.py')).read_text()
    payload=base64.b64encode(zlib.compress(json.dumps(sources).encode(),9)).decode()
    return ("import base64,json,sys,types,zlib\n"
            f"for n,s in json.loads(zlib.decompress(base64.b64decode('{payload}'))).items():\n"
            " m=types.ModuleType(n);m.__file__='<embedded>/'+n+'.py';sys.modules[n]=m;exec(compile(s,m.__file__,'exec'),m.__dict__)\n")


def follow(argv):
    from watchdog_control import atomic
    path=ART/'latest-status.json'
    fold_fields={'state','worker','pid','uuid','minor','exit_code','optimizer_step_confirmed',
                 'supervisor_summary_sha256','phase_log_seen','markers_seen','checkpoint_files_seen','test_trace_stages_seen'}
    with subprocess.Popen(argv,stdout=subprocess.PIPE) as ssh:
        try:
            while True:
                line=ssh.stdout.readline(65537)
                need(line.endswith(b'\n') and len(line)<=65536,
                     'Follow stream ended before a complete terminal sample; last good snapshot unchanged')
                view=json.loads(line)
                need(isinstance(view,dict) and
                     {'observer_state','observer_alive','observer_pid','last_sample_ns','observer_error','evidence','observed_ns'}<=view.keys()
                     and type(view['observed_ns']) is int and view['observed_ns']>0,'Incomplete follow status view')
                e=view['evidence']
                need(isinstance(e,dict) and e.get('campaign')==CAMPAIGN and e.get('manifest')==PIN,'Wrong follow campaign or seal')
                state=e.get('state');folds=e.get('folds');gate=e.get('aggregate')
                need(state in ACTIVE+STOP+NOT_STARTED and e.get('terminal') is (state not in ACTIVE)
                     and 'supervisor_alive' in e and (state in NOT_STARTED or type(e['supervisor_alive']) is bool)
                     and isinstance(gate,dict) and type(gate.get('file_seen')) is bool and type(gate.get('gate_confirmed')) is bool
                     and isinstance(folds,dict) and set(folds)==(set() if state in NOT_STARTED else set(FOLDS))
                     and all(isinstance(row,dict) and fold_fields<=row.keys()
                             and row['state'] in ('PENDING','LAUNCHING','WORKER_SPAWNED','PASSED','FAILED')
                             and type(row.get('optimizer_step_confirmed')) is bool for row in folds.values()),
                     'Invalid campaign state, fold set or aggregate in follow status')
                view['received_ns']=time.time_ns()
                atomic(path,view)
                steps=sum(row['optimizer_step_confirmed'] for row in folds.values())
                print(f'queue={state} first_step={steps}/{len(folds)} aggregate_gate_confirmed={gate["gate_confirmed"]} {path}',flush=True)
                if e['terminal']:
                    return 0 if state=='PASSED' and gate['gate_confirmed'] else 1
        finally:
            ssh.stdout.close()
            # On malformed input or local cancellation, close only our foreground SSH client.
            if sys.exc_info()[0] is not None and ssh.poll() is None:ssh.terminate()


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',nargs='?',choices=('start','status','follow'),default='start');args=ap.parse_args()
    modules=bootstrap()
    program=(modules+f"try:sys.modules['watchdog_control'].main({args.action!r},{modules!r})\n"
             "except (OSError,ValueError,RuntimeError) as e:sys.exit(str(e))\n")
    argv=SSH+[shlex.join(['/usr/bin/python3','-ISB','-c',program])]
    return follow(argv) if args.action=='follow' else subprocess.call(argv)


if __name__=='__main__':
    try:sys.exit(main())
    except (OSError,ValueError) as exc:sys.exit(str(exc))
