"""Workstation listener: one Slurm terminal event per stream, no filesystem/status polling."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shlex
import subprocess
import sys

HOST = 'Yonsei-DC2'
ROOT = '/scratch2/faransansj/ours-factorial-20261123/a'
SSH = ['ssh','-o','BatchMode=yes','-o','ServerAliveInterval=60','-o','ServerAliveCountMax=5']


def receive(dest, attempt, rows):
    pair, = [x for x in rows if x['step'] == 'pair']
    name = pair['name']; job = pair['job']
    watch = ['sbatch','--parsable','--wait','--account=ys_ms','--qos=cpu_qos','--partition=dell_cpu','--cpus-per-task=1','--mem=256M','--time=3',
             f'--dependency=afterany:{job}',f'--job-name=fa-recv-{name}',f'--output={ROOT}/logs/%x-%j.log',
             '--wrap='+f'test -s {ROOT}/pairs/{name}.json']
    p = subprocess.Popen([*SSH,HOST,'stdbuf -oL '+' '.join(map(shlex.quote,watch))],stdout=subprocess.PIPE,text=True)
    receipt = p.stdout.readline().strip().split(';')[0]
    if not receipt.isdigit():
        raise RuntimeError('Listener registration failed '+repr(receipt))
    with (dest/f'receive-{attempt}-{name}.json').open('x') as f:
        json.dump({'name':name,'pair_job':job,'event_job':receipt,'command':watch},f,indent=2); f.write('\n')
    rc = p.wait(); print('A_PAIR_EVENT',name,job,receipt,rc,flush=True)
    spec = [f'{HOST}:{ROOT}/./pairs/{name}.json', f'{HOST}:{ROOT}/./logs/fa-recv-{name}-{receipt}.log']
    for r in rows:
        tag = f"fa-{r['step']}-{name}"+('-'+r['init'] if r['init'] else '')
        spec.append(f"{HOST}:{ROOT}/./logs/{tag}-{r['job']}.log")
        if r['init']:
            spec.append(f"{HOST}:{ROOT}/./attempts/{attempt}/{name}/{r['init']}/")
    subprocess.run(['rsync','--ignore-missing-args','--ignore-existing','-azR','--exclude=runtime-cache/','--exclude=scratch-snap/',
                    '-e',' '.join(SSH),*spec,str(dest)+'/'],check=True)
    if rc or not (dest/'pairs'/(name+'.json')).exists():
        raise RuntimeError('Failed or missing actual pair '+name+'; available evidence recovered')
    print('A_PAIR_RECOVERED',name,job,flush=True)


if __name__ == '__main__':
    dest = Path(sys.argv[1]); attempt = sys.argv[2]
    rows = [json.loads(line) for line in (dest/f'submissions-{attempt}.jsonl').read_text().splitlines()]
    names = [r['name'] for r in rows if r['step'] == 'pair']
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        tasks = [pool.submit(receive,dest,attempt,[r for r in rows if r['name'] == name]) for name in names]
        for future in tasks:
            future.result()
