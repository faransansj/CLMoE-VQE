"""Submit native baseline-matched profiles; preserve each acceptance before submitting the next."""
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    jobs = []
    streams = {}
    profiles = {}
    for path in sorted((ROOT / 'expected').glob('summary-*.json')):
        item, = json.loads(path.read_text())['runs']
        name = Path(item['run']).name
        if name in profiles or not (item['ok'] and item['reload_exact'] and item['frozen_experts_unchanged']):
            raise ValueError('Invalid original summary: ' + name)
        profiles[name] = (path.name, item['profile'])
    standard = ['A-VQA-STD', 'A-NQA-STD']
    folds = [f'A-{ds}-COMP-G{i}' for i in range(5) for ds, i in (('NQA', i), ('VQA', i + 1))]
    smokes = ['A-VQA-STD-smoke-r1', 'A-VQA-COMP-G1-smoke-r1']
    if set(profiles) != set(standard + folds + smokes):
        raise ValueError('Need 12 complete paired profiles plus two VQA promotion smokes')
    with (ROOT / 'submission-ledger.jsonl').open('x', buffering=1) as ledger:
        def job(step, name, after=None, arguments=(), minutes=30):
            gpu = step in ('train', 'reload')
            cmd = ['sbatch', '--parsable', '--account=ys_ms', '--chdir=' + str(ROOT), '--job-name=wA-' + step + '-' + name, '--time=' + str(minutes), '--output=' + str(ROOT / 'logs/%x-%j.log')]
            if gpu:
                cmd += ['--partition=base_suma_rtx3090,dell_rtx3090', '--exclude=node05', '--qos=base_qos', '--gres=gpu:1', '--cpus-per-task=4', '--mem=48G']
            else:
                cmd += ['--partition=dell_cpu', '--qos=cpu_qos', '--cpus-per-task=1', '--mem=16G']
            if after:
                cmd += ['--dependency=afterok:' + str(after), '--kill-on-invalid-dep=yes']
            cmd += [str(ROOT / 'package/worker.sbatch'), step, *arguments]
            jobid = subprocess.check_output(cmd, text=True).strip().split(';')[0]
            if not jobid.isdigit():
                raise ValueError('Invalid Slurm receipt: ' + jobid)
            obj = {'id': jobid, 'step': step, 'stream': name, 'afterok': after, 'argv': cmd}
            jobs.append(obj); ledger.write(json.dumps(obj) + '\n'); print(jobid, step, name, flush=True)
            return jobid

        prepare = job('prepare', 'shared')
        preflight = job('preflight', 'nextqa', prepare)
        for name in smokes + standard + folds:
            original, cfg = profiles[name]
            ready = str(ROOT / ('readiness-' + cfg['dataset'] + '.json'))
            run = str(ROOT / 'runs' / name)
            smoke = cfg['scope'] == 'smoke'
            gate = (prepare if smoke else preflight if cfg['dataset'] == 'nextqa' else streams[smokes[1 if cfg['has_composition'] else 0]]['summary_job'])
            args = ['--readiness', ready, '--protocol', cfg['protocol'], '--mode', 'expand', '--scope', cfg['scope'], '--lr', str(cfg['lr']), '--eval-split', cfg['eval_split'], '--output', run]
            if cfg['fold']:
                args += ['--fold', cfg['fold']]
            train = job('train', name, gate, args, 60 if smoke else 120 if cfg['dataset'] == 'nextqa' else 240)
            reload = job('reload', name, train, ['--readiness', ready, '--run', run, '--output', run + '-reload'], 60 if smoke or cfg['dataset'] == 'nextqa' else 120)
            summary = job('collect', name, reload, [name, original])
            streams[name] = {'baseline_summary': original, 'scope': cfg['scope'], 'train_job': train, 'reload_job': reload, 'summary_job': summary, 'gate': gate, 'summary': 'summary-' + name + '.json', 'run': run}
    with (ROOT / 'submissions.json').open('x') as handle:
        json.dump({'root': str(ROOT), 'prepare': prepare, 'nextqa_preflight': preflight, 'streams': streams, 'jobs': jobs}, handle, indent=2)
        handle.write('\n')


if __name__ == '__main__':
    main()
