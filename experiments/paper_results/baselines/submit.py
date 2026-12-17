"""Only the standard controls are immediately eligible. Folds depend on their own guard."""
import json
from pathlib import Path
import subprocess


def main():
    root = Path(__file__).resolve().parents[1]
    with (root/'submissions.jsonl').open('x', buffering=1) as f:
        def submit(method, ds, label, dep=None):
            kind = 'terminal' if method is None else 'train'
            name = 'terminal' if method is None else f'{method}-{ds}-{label}'
            cmd = ['sbatch','--parsable','--account=ys_ms','--nice=10000',f'--chdir={root}',f'--job-name=pb-{name}',f'--output={root}/logs/%x-%j.log']
            if dep:
                cmd += ['--dependency='+dep,'--kill-on-invalid-dep=yes']
            if kind=='train':
                cmd += ['--partition=base_suma_rtx3090,dell_rtx3090','--qos=base_qos','--exclude=node05,node24','--gres=gpu:1','--cpus-per-task=4','--mem=48G','--time='+('0-12:00:00' if ds=='vqav2' else '0-06:00:00')]
            else:
                cmd += ['--partition=dell_cpu','--qos=cpu_qos','--cpus-per-task=1','--mem=2G','--time=0-04:00:00']
            cmd += [str(root/'package/baseline_worker.sbatch'),*([kind] if kind=='terminal' else [method,ds,label])]
            job = subprocess.check_output(cmd, text=True).strip().split(';')[0]
            if not job.isdigit():
                raise RuntimeError('Ambiguous sbatch response: '+job)
            row = dict(kind=kind,name=name,method=method,dataset=ds,label=label,job=job,dependency=dep,argv=cmd)
            f.write(json.dumps(row)+'\n'); print(job,name,flush=True); return job
        gates = {(method,ds):submit(method,ds,'std') for method in ('Vanilla','ER') for ds in ('vqav2','nextqa')}
        jobs = list(gates.values())
        for i in range(5):
            for (method,ds), gate in gates.items():
                jobs.append(submit(method,ds,'G'+str(i + (ds=='vqav2')), 'afterok:'+gate))
        submit(None,None,None,'afterany:'+':'.join(jobs))


if __name__=='__main__':
    main()
