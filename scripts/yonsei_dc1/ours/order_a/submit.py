"""Submit and journal the one-shot reverse-order train, replay and calibration DAG."""
import json
import subprocess

from pin import DATASETS, ROOT


GPU = ['--partition=base_suma_rtx3090,dell_rtx3090', '--qos=base_qos', '--exclude=node05,node24',
       '--gres=gpu:1', '--cpus-per-task=4', '--mem=48G']
CPU = ['--partition=dell_cpu', '--qos=cpu_qos', '--cpus-per-task=1', '--mem=16G']


def main(root=ROOT):
    with (root / 'submissions.jsonl').open('x', buffering=1) as ledger:
        def job(step, *, name=None, init=None, after=(), args=(), minutes=30):
            tag = '-'.join(part for part in ('order', step, name, init) if part)
            dependency = 'afterok:' + ':'.join(after) if after else None
            cmd = ['sbatch', '--parsable', '--account=ys_ms', f'--chdir={root}', f'--job-name={tag}',
                   f'--output={root}/logs/%x-%j.log', '--nice=10000', '--kill-on-invalid-dep=yes',
                   f'--time={minutes}']
            cmd.extend(GPU if step in ('train', 'reload', 'bank', 'calib') else CPU)
            if dependency:
                cmd.append('--dependency=' + dependency)
            cmd.extend([str(root / 'package/worker.sbatch'), step, *args])
            jid = subprocess.check_output(cmd, text=True).strip().split(';')[0]
            if not jid.isdigit():
                raise ValueError('Unrecognized Slurm receipt: ' + jid)
            row = json.dumps(dict(job=jid, step=step, name=name, init=init, dependency=dependency, argv=cmd))
            ledger.write(row + '\n')
            print(row, flush=True)
            return jid

        prepared = job('prepare')
        summaries = []
        for name, dataset in DATASETS.items():
            vqa = dataset == 'vqav2'
            reloaded = {}
            for init, directory in [('cold', root / 'a'), ('warm', root / 'warm')]:
                ready = str(directory / f'readiness-{dataset}.json')
                run = str(directory / 'runs' / name)
                train = job('train', name=name, init=init, after=[prepared], minutes=240 if vqa else 120,
                            args=['--readiness', ready, '--protocol', dataset + '-standard', '--mode', 'expand',
                                  '--scope', 'full', '--lr', '0.0001', '--eval-split', 'both' if vqa else 'test',
                                  '--task-order', 'reverse', '--output', run])
                reloaded[init] = job('reload', name=name, init=init, after=[train], minutes=120 if vqa else 60,
                                     args=['--readiness', ready, '--run', run, '--output', run + '-reload'])
            cold = job('summary', name=name, init='cold', after=[reloaded['cold']], args=[name])
            warm = job('warmcollect', name=name, init='warm', after=[reloaded['warm'], cold], args=[name])
            summaries.extend([cold, warm])

        pinned = job('pin', after=summaries)
        for name in DATASETS:
            banks = [job('bank', name=name, init=init, args=[name, init], after=[pinned], minutes=360)
                     for init in ('cold', 'warm')]
            paired = job('pair', name=name, args=[name], after=banks, minutes=20)
            for init in ('cold', 'warm'):
                job('calib', name=name, init=init, args=[name, init], after=[paired], minutes=360)


if __name__ == '__main__':
    main()
