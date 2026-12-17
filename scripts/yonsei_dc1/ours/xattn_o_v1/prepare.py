"""Authenticate baseline, then replace only the explicitly versioned adapter sources."""
import os
from pathlib import Path
import shutil
import sys

from train import READY, ROOT, SCRATCH, TOOLS
from ours_protocol import authenticate_readiness, file_hashes, sha256
from run_ours_vlt5 import dump


def main():
    assert os.environ['SLURM_JOB_ID'] and ROOT == Path.cwd() and ROOT.parent == SCRATCH
    original = SCRATCH / 'ours-improvements-20261120/a/readiness-nextqa.json'
    assert sha256(original) == '180e58bdeca700ccec15ef6790ece49d0e001b0f2321d9951336b26346ee00eb'
    ready = authenticate_readiness(original)
    old = ready['files_sha256']
    dest = ROOT / 'sources/nextqa'
    shutil.copytree(ready['code'], dest, symlinks=True)
    overlay = ROOT / 'runtime/overlay'
    changes = file_hashes(overlay)
    assert set(changes) == {'VL-T5/src/ours_trainer.py', 'VL-T5/src/ours_vlt5.py', 'VL-T5/src/warm_decoder_cross_o.py', 'ours_core/lora.py'}
    for path in changes:
        shutil.copyfile(overlay/path, dest/path)
    inventory = file_hashes(dest)
    assert inventory == {**old, **changes}
    ready.update(code=str(dest), files_sha256=inventory)
    dump(READY, ready)
    authenticate_readiness(READY)
    dump(ROOT/'preparation.json', {'job':os.environ['SLURM_JOB_ID'], 'original_sha256':sha256(original), 'new_sha256':sha256(READY), 'source_changes':changes})


if __name__ == '__main__':
    main()
