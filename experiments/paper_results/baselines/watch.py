"""Install the independently pinned early-STD and accounting-outage collectors."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

root = Path(__file__).resolve().parents[1]
package = Path(__file__).resolve().parent
rows = [json.loads(line) for line in (root/'submissions.jsonl').read_text().splitlines()]
standard = [r['job'] for r in rows if r['kind']=='train' and r['label']=='std']
terminal, = [r['job'] for r in rows if r['kind']=='terminal']
collector = package/'collect.py'
expected = hashlib.sha256(collector.read_bytes()).hexdigest()
with (root/'watchers.jsonl').open('x', buffering=1) as ledger:
    for name,dep,extra in [('standard','afterany:'+':'.join(standard),' --standard-only'),('accounting-recovery','afternotok:'+terminal,'')]:
        cmd = ['sbatch','--parsable','--account=ys_ms','--partition=dell_cpu','--qos=cpu_qos','--nice=10000','--mem=2G',
               '--cpus-per-task=1','--time=0-04:00:00','--kill-on-invalid-dep=yes','--dependency='+dep,f'--chdir={root}',
               f'--job-name=pb-{name}',f'--output={root}/logs/%x-%j.log','--wrap',
               f'test "$(sha256sum {shlex.quote(str(collector))} | cut -d" " -f1)" = {expected} && exec python3 -B {shlex.quote(str(collector))} {shlex.quote(str(root))}{extra}']
        jid = subprocess.check_output(cmd,text=True).strip().split(';')[0]
        if not jid.isdigit():
            raise ValueError(jid)
        record = dict(job=jid, name=name, dependency=dep, collector_sha256=expected, argv=cmd)
        ledger.write(json.dumps(record)+'\n'); print(jid,name,flush=True)
