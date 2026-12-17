"""Prepare private reverse-order cold and warm sources in the order CPU allocation."""
import importlib
import os
from pathlib import Path
import shutil
import subprocess


ROOT = Path('/scratch2/faransansj/ours-order-20261124')
ORIGINAL = Path('/scratch2/faransansj/ours-campaign-20261112')
PACKAGE = ROOT / 'package'
REPO = ROOT / 'repo'
COLD = ROOT / 'a'
WARM = ROOT / 'warm'
TRAINER = 'VL-T5/src/ours_trainer.py'
METHOD = 'VL-T5/src/ours_vlt5.py'
HELPER = 'VL-T5/src/previous_qv.py'
SOURCE_SHA = {
    TRAINER: 'a15a9228b5ae99ee65f7dc580f4331bd14c5575d4253d8405a05b3b5014dcb09',
    METHOD: '4dad2bc6a2337eb59e8dfdf3d7af56e77ebf4a1ca3fa9d7a0d352059aad1616b',
}
TOOL_SHA = {
    'ours_protocol.py': '5fcb607ff1833beb834aa875600df317b49e53e91ad952cc3f587978679653e7',
    'run_ours_vlt5.py': '5e1e242208e6b4b490dc970fcb20f16527431a97e530e50b93bb8ea7e2d1da73',
    'reload_ours_vlt5.py': '8bd7c594d056243b2a49ec97751c31a066d07e1c7e491fe6563b8870e8c05dce',
}
WARM_SHA = {
    'trainer.patch': '33cee8c67ed8bb0ef30e650c791088c3bdb6916b1248d2b29cd9325464a14e4f',
    'previous_qv.py': 'a9d59d01d61ef8aa997beff1baed33b364977cd46d309b7867d2d2615598c7d1',
}


def apply_patch(destination, filename):
    subprocess.run(['patch', '--batch', '--forward', '--fuzz=0', '--no-backup-if-mismatch',
                    '-p1', '-i', str(PACKAGE / filename)], cwd=destination, check=True)


def publish_readiness(base, root, changed, added):
    from ours_protocol import authenticate_readiness, file_hashes, require
    from run_ours_vlt5 import dump

    dataset = base['dataset']
    destination = root / 'sources' / dataset
    before = base['files_sha256']
    after = file_hashes(destination)
    require(set(after) == set(before) | added and not added.intersection(before),
            f'Unexpected {dataset} file inventory: {destination}')
    require({name for name in before if after[name] != before[name]} == changed,
            f'Unexpected {dataset} file edits: {destination}')
    path = root / f'readiness-{dataset}.json'
    dump(path, {**base, 'code': str(destination), 'files_sha256': after})
    return authenticate_readiness(path)


def main():
    job = os.environ['SLURM_JOB_ID']
    shutil.copytree(ORIGINAL / 'repo', REPO, symlinks=True)
    # PYTHONPATH names this copy before it exists. Do not import execution tools
    # until their exact preimages are checked and the private patch has landed.
    importlib.invalidate_caches()
    from diagnose_scot_predictions import require, sha256

    tools = REPO / 'scripts/yonsei_dc1/ours'
    for name, expected in TOOL_SHA.items():
        path = tools / name
        require(path.resolve(strict=True) == REPO.resolve() / path.relative_to(REPO) and sha256(path) == expected,
                'Unrecognized tool preimage: ' + name)
    for name, expected in WARM_SHA.items():
        require(sha256(PACKAGE / name) == expected, 'Unrecognized warm treatment: ' + name)
    apply_patch(REPO, 'tools.patch')
    from ours_protocol import authenticate_readiness
    from run_ours_vlt5 import dump

    datasets = {}
    for dataset in ('vqav2', 'nextqa'):
        filename = f'readiness-{dataset}.json'
        original = authenticate_readiness(ORIGINAL / 'a' / filename)
        require(original['dataset'] == dataset, 'Readiness belongs to the wrong dataset')
        cold_src = COLD / 'sources' / dataset
        shutil.copytree(original['code'], cold_src, symlinks=True)
        for name, expected in SOURCE_SHA.items():
            path = cold_src / name
            require(original['files_sha256'][name] == expected and path.resolve(strict=True) == cold_src.resolve() / name
                    and sha256(path) == expected, 'Unrecognized source preimage: ' + str(path))
        apply_patch(cold_src, 'source.patch')
        cold = publish_readiness(original, COLD, set(SOURCE_SHA), set())

        warm_src = WARM / 'sources' / dataset
        shutil.copytree(cold_src, warm_src, symlinks=True)
        apply_patch(warm_src, 'trainer.patch')
        require(not os.path.lexists(warm_src / HELPER), 'Warm overlay helper collision')
        shutil.copyfile(PACKAGE / 'previous_qv.py', warm_src / HELPER)
        warm = publish_readiness(cold, WARM, {TRAINER}, {HELPER})
        require(warm['files_sha256'][HELPER] == WARM_SHA['previous_qv.py'], 'Warm helper hash differs')
        datasets[dataset] = {'new_sha256': sha256(WARM / filename), 'cold_sha256': sha256(COLD / filename)}
    dump(WARM / 'preparation.json', {'ok': True, 'datasets': datasets, 'job': job})
    print('ORDER_PREPARE_PASS', flush=True)


if __name__ == '__main__':
    main()
