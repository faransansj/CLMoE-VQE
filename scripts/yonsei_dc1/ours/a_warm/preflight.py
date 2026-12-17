"""Run the native NExT-QA scorer and native CPU training/strict reload with warm expansion."""
import json
import math
import os
from pathlib import Path
import sys
import tempfile

from prepare import OLD, ROOT, TOOLS, authenticate_readiness, dump, require, sha256
from run_ours_vlt5 import configure
from scot_protocol import configure_nextqa_resources


def main():
    ready = authenticate_readiness(ROOT / 'readiness-nextqa.json')
    configure(ready, ROOT / 'preflight-cache')
    packages = configure_nextqa_resources(ready)
    import nextqa_data
    import torch
    import transformers
    import nltk
    require(torch.__version__ == '2.2.2+cu121' and transformers.__version__ == '4.30.2', 'Incorrect runtime')
    require(nltk.word_tokenize('cat') == ['cat'] and nltk.corpus.wordnet.synsets('cat')[0].name() == 'cat.n.01', 'Native NLTK resources failed')
    wup = nextqa_data.wup('cat', 'dog', 0.0)
    require(math.isfinite(wup) and wup > 0, 'Native WUP scorer failed')
    import check_ours_vlt5 as checker
    from ours_core.lora import ExpertBank
    from previous_qv import initialize_previous_qv
    native_add = ExpertBank.add_expert
    with tempfile.TemporaryDirectory() as directory:
        def checked_add(bank):
            idx = native_add(bank)
            initialize_previous_qv(bank, idx, directory, targets=12)
            return idx
        ExpertBank.add_expert = checked_add
        try:
            sys.argv = [str(TOOLS / 'check_ours_vlt5.py'), '--source', ready['code'], '--protocol', 'nextqa']
            checker.main()
        finally:
            ExpertBank.add_expert = native_add
        proofs = [json.loads(p.read_text()) for p in sorted(Path(directory).glob('warm_init_*.json'))]
        require([r['stage'] for r in proofs] == [0, 1], 'CPU expansion was not exercised')
    dump(ROOT / 'nextqa-preflight.json', {'ok': True, 'slurm_job': os.environ['SLURM_JOB_ID'], 'scorer_cat_dog_wup': wup, 'packages': packages, 'python': sys.executable, 'ordered_warm_stage_proofs': proofs, 'readiness_sha256': sha256(ROOT / 'readiness-nextqa.json')})
    print('NEXTQA_WARM_PREFLIGHT_PASS', flush=True)


if __name__ == '__main__':
    main()
