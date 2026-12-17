"""Create two minimal, authenticated overlays on private copies of the exact A sources."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = Path('/scratch2/faransansj/ours-campaign-20261112')
TOOLS = OLD / 'repo/scripts/yonsei_dc1/ours'
sys.path.insert(0, str(TOOLS))
from ours_protocol import authenticate_readiness, file_hashes, require, sha256
from run_ours_vlt5 import dump


def main():
    require(os.environ.get('SLURM_JOB_ID'), 'Expected a CPU allocation')
    report = {'job': os.environ['SLURM_JOB_ID'], 'treatment': 'previous-task-qv-A-and-B',
              'package_sha256': file_hashes(HERE), 'datasets': {}}
    for dataset in ('nextqa', 'vqav2'):
        original = OLD / 'a' / f'readiness-{dataset}.json'
        ready = authenticate_readiness(original)
        destination = ROOT / 'sources' / dataset
        shutil.copytree(ready['code'], destination, symlinks=True)
        trainer = 'VL-T5/src/ours_trainer.py'
        helper = 'VL-T5/src/previous_qv.py'
        require(ready['files_sha256'][trainer] == 'a15a9228b5ae99ee65f7dc580f4331bd14c5575d4253d8405a05b3b5014dcb09', 'Unrecognized trainer')
        subprocess.run(['patch', '--batch', '--fuzz=0', '--forward', '-p1', '-i', str(HERE / 'trainer.patch')], cwd=destination, check=True)
        require(not (destination / helper).exists(), 'Overlay collision')
        shutil.copyfile(HERE / 'previous_qv.py', destination / helper)
        inventory = file_hashes(destination)
        require(set(inventory) - set(ready['files_sha256']) == {helper} and set(ready['files_sha256']) <= set(inventory), 'Unexpected source inventory')
        require({k for k, v in ready['files_sha256'].items() if inventory[k] != v} == {trainer}, 'Unexpected source edits')
        ready.update(code=str(destination), files_sha256=inventory)
        path = ROOT / original.name
        dump(path, ready)
        authenticate_readiness(path)
        report['datasets'][dataset] = {'original': str(original), 'original_sha256': sha256(original), 'new_sha256': sha256(path), 'trainer_sha256': inventory[trainer], 'helper_sha256': inventory[helper]}
    report['ok'] = True
    dump(ROOT / 'preparation.json', report)
    print('A_WARM_PREPARATION_PASS', flush=True)


if __name__ == '__main__':
    main()
