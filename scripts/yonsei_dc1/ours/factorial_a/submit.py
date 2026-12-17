"""Submit exactly two evaluation banks per real stream, anchored to native smoke parity."""
import json
from pathlib import Path
import subprocess
import sys

from pin import streams


def main(root, attempt, gates):
    package = root/'attempts'/attempt/'package'
    with (root/f'submissions-{attempt}.jsonl').open('x', buffering=1) as ledger:
        def submit(step, name, dependency, init=None):
            tag = f'fa-{step}-{name}'+('-'+init if init else '')
            args = ['sbatch','--parsable','--account=ys_ms',f'--chdir={root}',f'--job-name={tag}',f'--output={root}/logs/%x-%j.log',
                    '--dependency='+dependency,'--kill-on-invalid-dep=yes']
            if step == 'bank':
                args.extend(['--partition=base_suma_rtx3090,dell_rtx3090','--qos=base_qos','--exclude=node05,node24','--gres=gpu:1','--mem=48G','--cpus-per-task=4','--time=0-06:00:00'])
            else:
                args.extend(['--partition=dell_cpu','--qos=cpu_qos','--mem=2G','--cpus-per-task=1','--time=20'])
            args.extend([str(package/'worker.sbatch'),str(root),attempt,step,name]); args.extend([init] if init else [])
            jid = subprocess.check_output(args,text=True).strip().split(';')[0]
            if not jid.isdigit():
                raise ValueError('Unrecognized Slurm ID: '+jid)
            row = json.dumps({'job':jid,'step':step,'name':name,'init':init,'attempt':attempt,'dependency':dependency,'argv':args})
            ledger.write(row+'\n'); print(row,flush=True); return jid
        for name in streams():
            ids = [submit('bank',name,'afterok:'+gates[0 if name.startswith('A-VQA') else 1],init) for init in ['cold','warm']]
            submit('pair',name,'afterany:'+':'.join(ids))


if __name__ == '__main__':
    main(Path(sys.argv[1]),sys.argv[2],sys.argv[3:5])
