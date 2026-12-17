#!/usr/bin/env python3
"""Restricted deployment only: verify the pinned public bundle or run one fixed fold's native worker."""
import json
import os
from pathlib import Path
import platform
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_scot_predictions import load_json, require
from native_assets import FOLDS, REFERENCE_SHA256, read_paths
from scot_protocol import configure_nextqa_resources

ROOT = Path('/opt/scot')
READINESS = ROOT / 'ready/readiness.json'
TRAIN = Path('/work/train')
RELOAD = Path('/work/train-reload')


class SystemdHost:
    def __init__(self, fold):
        self.fold = fold

    def allocation(self):
        invocation = os.environ.get('INVOCATION_ID', '')
        require(os.geteuid() != 0 and re.fullmatch('[0-9a-f]{32}', invocation)
                and invocation != '0' * 32, 'Unprivileged systemd service invocation required')
        require(not os.environ.get('SLURM_JOB_ID'), 'Unexpected Slurm environment on SCLAB3')
        require(os.statvfs(ROOT).f_flag & os.ST_RDONLY, 'The authenticated bundle must be mounted read-only')
        cgroup = Path('/proc/self/cgroup').read_text().strip()
        require(cgroup.startswith('0::/') and '\n' not in cgroup, 'Expected a unified cgroup v2 allocation')
        unit = f'scot-nextqa-{self.fold}.service'
        # A private cgroup namespace may expose only its root, not the host unit path.
        if cgroup != '0::/':
            require(unit in Path(cgroup[3:]).parts, f'Wrong systemd cgroup for {unit}: {cgroup}')
        require(platform.python_version() == '3.10.21', 'Require native Python 3.10.21')
        if self.fold != 'probe':
            require(tuple(os.environ.get(key) for key in ('WORLD_SIZE', 'RANK', 'LOCAL_RANK')) == ('1', '0', '0')
                    and os.environ.get('MASTER_ADDR') and os.environ.get('MASTER_PORT'), 'Require single-rank torchrun')
        return {'scheduler': 'systemd', 'expected_unit': unit, 'invocation_id': invocation, 'cgroup': cgroup,
                'effective_uid': os.geteuid(), 'effective_gid': os.getegid(),
                'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}

    @staticmethod
    def paths(path, variant):
        require(path == READINESS, 'Only the mounted public readiness is accepted')
        return read_paths(path, variant, verify_files=False)

    @staticmethod
    def authenticate(path, variant):
        require(path == READINESS, 'Only the mounted public readiness is accepted')
        ready = read_paths(path, variant, verify_files=True)
        configure_nextqa_resources(ready)
        # No fallback to a preinstalled substitute for the pinned Punkt/WordNet resources.
        import nltk
        code = Path(ready['sources']['public']['code'])
        nltk.data.path[:] = [ready['nltk_data'], str(code / 'VL-T5/nextqa/nltk_data')]
        return ready


def main(argv):
    if argv == ['authenticate']:
        host = SystemdHost('probe')
        allocation = host.allocation()
        ready = host.authenticate(READINESS, 'public')
        os.environ.update(ready['environment'])
        code = Path(ready['sources']['public']['code'])
        sys.path[:0] = [str(code / 'VL-T5/nextqa'), str(code)]
        from nextqa_data import get_wups
        similarity = get_wups('dog', 'cat', 0)
        require(0 < similarity < 1, 'Authenticated native tokenizer and WordNet WUPS unavailable')
        print(json.dumps({'authenticated': True, 'reference_sha256': REFERENCE_SHA256,
                          'allocation': allocation, 'nextqa_packages': ready['nextqa_packages'],
                          'wups_resource_probe': similarity}), flush=True)
        return 0
    require(len(argv) == 2 and argv[0] in ('train', 'reload') and argv[1] in FOLDS,
            'Expected authenticate or train|reload G0..G4')
    action, fold = argv
    host = SystemdHost(fold)
    require(Path.cwd() == Path('/work'), 'A private per-fold /work is required')
    host.allocation()
    if action == 'train':
        import run_scot_protocol
        return run_scot_protocol.main(['--readiness', str(READINESS), '--variant', 'public', '--protocol',
                                       'nextqa-composition', '--fold', fold, '--scope', 'full', '--output', str(TRAIN)],
                                      host=host)
    import reload_scot_protocol
    provenance = load_json(TRAIN / 'provenance.json')
    require((provenance['variant'], provenance['protocol'], provenance['fold'], provenance['scope'],
             provenance['readiness'], provenance['profile'].get('experiment', 'full')) ==
            ('public', 'nextqa-composition', fold, 'full', str(READINESS), 'full'), 'Wrong fold training provenance')
    return reload_scot_protocol.main(['--run', str(TRAIN), '--output', str(RELOAD)], host=host)


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
