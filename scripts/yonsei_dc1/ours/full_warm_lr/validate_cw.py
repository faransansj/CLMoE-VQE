"""Strictly reload stage zero in a fresh process; no training RNG can be consumed."""
import json
import os
from pathlib import Path
import torch
from train import READY, SCRATCH, TOOLS, TASKS
from reload_ours_vlt5 import authenticate_readiness, build_evaluator
from run_ours_vlt5 import dump, sha256
from run_scot_initialization_control import require_worker


def main():
    require_worker()
    root = Path.cwd().resolve()
    run = root / 'runs/A-NQA-STD'
    out = root / 'cw-validation'
    ref = SCRATCH / 'first-task-capacity-cw-lr-bOixfvgH/nextqa-r8-2917089/provenance.json'
    assert sha256(ref) == '96e8c9789a6e686843c1cf631b13f752b7e9f9ea905e15cfceb144f88ae1458e'
    assert sha256(TOOLS / 'reload_ours_vlt5.py') == '8bd7c594d056243b2a49ec97751c31a066d07e1c7e491fe6563b8870e8c05dce'
    train = json.loads((run / 'provenance.json').read_text())
    assert train['ok'] and train['profile']['tasks'] == TASKS and train['profile']['lr'] == .001
    ckpt = run / 'snap/ours_stage_00_CW.pth'
    ckpt_hash = sha256(ckpt)
    assert train['checkpoint_writes'][0] == {'path': str(ckpt), 'sha256': ckpt_hash}
    ready = authenticate_readiness(READY)
    out.mkdir()
    orig = torch.cuda.amp.autocast
    torch.cuda.amp.autocast = lambda *a, **kw: orig(*a, **{**kw, 'dtype': torch.bfloat16})
    trainer = build_evaluator(ready, train, out)
    assert list(trainer.task_list) == TASKS and trainer.load_stage(ckpt)['idx'] == 0
    actual = json.loads(json.dumps(trainer.evaluate_stage(0, split='val')))
    result = json.loads(ref.read_text())['evaluation_rows'][0]['result']
    fields = {k: actual[k] == result[k] for k in result}
    assert fields['question_ids'] and actual['routing'] == {'CW': {'0': 1928}}
    dump(out / 'validation.json', dict(job=os.environ['SLURM_JOB_ID'], checkpoint_sha256=ckpt_hash,
         reference_provenance_sha256=sha256(ref), score=actual['scores']['CW'],
         reference_score=result['scores']['CW'], equal_fields=fields, exact=all(fields.values()), result=actual))
    print('CW_VALIDATION', actual['scores'], fields, flush=True)


if __name__ == '__main__':
    main()
