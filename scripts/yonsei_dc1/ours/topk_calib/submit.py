"""Submit the two warm controls first; each remaining bank requires its dataset's gate."""
import json
from pathlib import Path
import subprocess

from pin import streams


def main():
    package = Path(__file__).resolve().parent
    root = package.parent
    gates = {}
    with (root / 'submissions.jsonl').open('x', buffering=1) as ledger:
        def submit(name, init, gate=None):
            args = ['sbatch', '--parsable', '--account=ys_ms', f'--chdir={root}',
                    f'--job-name=cal-{name}-{init}', f'--output={root}/logs/%x-%j.log',
                    '--partition=base_suma_rtx3090,dell_rtx3090', '--qos=base_qos', '--exclude=node05,node24',
                    '--gres=gpu:1', '--mem=48G', '--cpus-per-task=4', '--time=0-06:00:00']
            dependency = 'afterok:' + gate if gate else None
            if dependency:
                args.extend(['--dependency=' + dependency, '--kill-on-invalid-dep=yes'])
            args.extend([str(package / 'worker.sbatch'), str(root), 'bank', name, init])
            job = subprocess.check_output(args, universal_newlines=True).strip().split(';')[0]
            if not job.isdigit():
                raise ValueError('Unrecognized Slurm ID: ' + job)
            row = json.dumps(dict(job=job, step='bank', name=name, init=init, dependency=dependency, argv=args))
            ledger.write(row + '\n')
            print(row, flush=True)
            return job

        for ds in ('VQA', 'NQA'):
            gates[ds] = submit(f'A-{ds}-STD', 'warm')
        for name in streams():
            for init in ('cold', 'warm'):
                if init == 'warm' and name.endswith('-STD'):
                    continue
                submit(name, init, gates[name.split('-')[1]])


if __name__ == '__main__':
    main()
