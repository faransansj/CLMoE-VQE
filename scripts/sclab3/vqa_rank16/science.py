"""Full VQAv2 warm Q/V rank-16 orchestrator. --check-only never trains or creates a run."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from science_inputs import DatasetReaders, identity
from science_runtime import NAME, Runtime, emit, get, require, sha

PHASES = ('train','reload','summary','primary','calibration','compare')
DISTRIBUTED = {'train','reload','calibration'}


def file_identity(path):
    return identity(path.stat())


def workspace(root, binding):
    """Private native source and independent backbone files. Never expose an external
    writable pathname through a link. All 41 datasets use read-only descriptors."""
    native = root/'native'; native.mkdir(mode=0o700)
    source = Path(binding['source']); ready = get(Path(binding['readiness']))
    for name,h in ready['files_sha256'].items():
        dest=native/name; dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/name,dest)
        require(sha(dest) == h,'Source copy differs: ' + name)
    for name,item in binding['inventory'].items():
        path=Path(item['path']); dest=native/name
        require(name.startswith(('models/t5-base/','datasets/')) and '..' not in Path(name).parts and
                path.resolve(strict=True) == path and not dest.exists() and file_identity(path) == item['stat'], 'Invalid authenticated input: ' + name)
        if name.startswith('models/'):
            # The Transformers/T5 tokenizer and checkpoint reader require an actual
            # model directory. Copy only five model files (~0.83 GiB), not the datasets.
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,dest)
            require(sha(dest) == item['sha256'] and not os.path.samefile(dest,path), 'Private model copy differs')
            item['private_stat'] = file_identity(dest)
    (native/'datasets').mkdir()
    return native


def check_workspace(rt,receipt):
    for name,h in rt.ready['files_sha256'].items():
        p=rt.source/name
        require(not p.is_symlink() and sha(p) == h, 'Authenticated native source changed: ' + name)
    for name,item in receipt['inventory'].items():
        private = rt.source/name
        require(file_identity(Path(item['path'])) == item['stat'], 'Input changed since content verification: '+name)
        if name.startswith('models/'):
            require(private.resolve(strict=True) == private and file_identity(private) == item['private_stat'],
                    'Private model copy changed: '+name)
        else:
            require(not os.path.lexists(private), 'Unexpected external dataset alias: '+name)
    if not hasattr(rt,'readers'):
        rt.readers = DatasetReaders(rt.source,receipt['inventory'])
    require(Path(sys.executable).resolve() == Path(receipt['packages']['python']).resolve(), 'Wrong CPython executable')


@contextmanager
def private_cpu(root):
    old_cwd = Path.cwd()
    os.environ.update(CUDA_VISIBLE_DEVICES='', HOME=str(root), XDG_CACHE_HOME=str(root/'cache'),
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                      PYTHONDONTWRITEBYTECODE='1')
    try:
        yield
    finally:
        os.chdir(old_cwd)


def check_only(bundle,binding):
    # Real input identities, original adapters and native loaders/scorer; no optimizer,
    # toy payload, generated predictions, rank-8 run or first-stage-as-full substitution.
    with tempfile.TemporaryDirectory(prefix='vqa-r16-check-') as d, private_cpu(Path(d)):
        root=Path(d)
        workspace(root,binding)
        rt=Runtime(bundle,root); check_workspace(rt,binding); rt.prepare()
        rt.runner.configure(rt.ready, root)
        import torch
        import vqacl_ours
        from ours_vlt5 import parse_ours_args
        from vqa_data_memory import VQAFineTuneDataset, VQADataset, VQAEvaluator
        from calibrate import RULES
        ours, native = parse_ours_args(rt.flags)
        saved=sys.argv; sys.argv=['vqacl_ours',*native]
        try:
            args=vqacl_ours.native.parse_args()
        finally:
            sys.argv=saved
        assert not torch.cuda.is_available() and (ours.ours_rank,ours.ours_alpha,ours.ours_router_memory)==(16,32,500)
        assert args.seed==66666 and args.batch_size==80 and args.valid_batch_size==100 and args.epochs==3 and args.lr==.0001
        assert not args.memory and args.train_topk==args.valid_topk==-1 and ours.ours_eval_split=='both' and len(RULES)==85
        task=rt.tasks[0]; refbase=bundle/'controls/artifacts/yonsei-dc1/first-task-capacity-20261126/vqav2-r16-2915292'
        archived,=get(refbase/'provenance.json')['evaluation_rows']; row=archived['result']
        raw=VQADataset(args.valid,verbose=False)
        ds=VQAFineTuneDataset(rt.tasks,[],args.valid,raw_dataset=raw,args=args,mode='val',task=task,
                              cates=[v for vs in rt.ready['groups'].values() for v in vs],verbose=False)
        ids=[r['question_id'] for r in ds.data]
        assert len(ids)==5570 and list(map(str,ids))==row['question_ids'][task]
        batch=ds.collate_fn([ds[0]])
        assert str(batch['question_ids'][0])==str(ids[0]) and batch['vis_feats'].shape==(1,36,2048)
        assert VQAEvaluator(raw).evaluate_raw({q:row['predictions'][str(q)] for q in ids})['overall']==row['scores'][task]
        print(json.dumps(dict(structural_preflight=True, training_started=False, new_result=False, scope='CPU only; archived answers scored, one native data batch read',
                              tasks=rt.tasks, archived_validation_questions=len(ids), calibration_rules=len(RULES), source_files=len(rt.ready['files_sha256']),
                              bound_inputs=len(binding['inventory']), package_differences=binding['packages']['differences'])),flush=True)


def event(path,phase,status,**detail):
    with path.open('a') as f:
        f.write(json.dumps(dict(phase=phase,status=status,time_ns=time.time_ns(),**detail), allow_nan=False)+'\n')
        f.flush(); os.fsync(f.fileno())


def phase_run(bundle,root,name):
    import allocation, remote
    row=get(root/'admission.json'); pid=row['worker']['pid']
    parent = os.getppid()
    if name in DISTRIBUTED:
        parent = int(Path(f'/proc/{parent}/stat').read_text().rsplit(')',1)[1].split()[1])
    require(root == bundle.parent/'run' == remote.WORK/'run' and Path.cwd()==root and
            row['state']=='WORKER_SPAWNED' and parent==pid and row['worker']==remote.token(pid, allocation) and
            row['uuid']==os.environ.get('CUDA_VISIBLE_DEVICES'), 'Phase is not a child of the admitted controller')
    receipt=get(root/'assets-bound.json'); rt=Runtime(bundle,root); check_workspace(rt,receipt); rt.prepare()
    emit(root/f'implementation-{name}.json',dict(adapted=rt.edits, controller=row['worker'],phase=name,pid=os.getpid()))
    run=root/'runs'/NAME; reload_dir=run.with_name(NAME+'-reload'); summary=root/f'summary-{NAME}.json'
    if name=='train':
        rt.train.main()
    elif name=='reload':
        sys.argv=['reload_ours_vlt5.py','--readiness',str(rt.ready_path),'--run',str(run),'--output',str(reload_dir)]
        rt.reload.main()
    elif name=='summary':
        sys.argv=['summarize_ours_vlt5.py','--run',str(run),'--reload',str(reload_dir/'reload.json'),'--output',str(summary)]
        rt.summary.main()
    elif name=='primary':
        from science_results import primary
        primary(rt)
    elif name=='calibration':
        rt.calibrated.main()
    elif name=='compare':
        from science_results import secondary
        secondary(rt)
    check_workspace(rt,receipt)


def main():
    from assets import resolve, REMOTE
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle',type=Path,required=True)
    ap.add_argument('--run',type=Path)
    ap.add_argument('--check-only',action='store_true')
    ap.add_argument('--local',action='store_true',help='use workstation exports only with --check-only')
    ap.add_argument('--phase',choices=PHASES,help=argparse.SUPPRESS)
    a=ap.parse_args(); bundle=a.bundle.resolve(strict=True)
    require(sys.flags.dont_write_bytecode and not sys.flags.optimize, 'Run native CPython with -B and without optimization')
    require(bundle==Path(__file__).resolve().parent, 'Use the staged/sealed science entry')
    if a.check_only:
        require(not a.phase,'No execution phases during preflight')
        return check_only(bundle,resolve(bundle,local=a.local))
    require(not a.local and bundle==REMOTE/'bundle' and a.run and a.run.resolve(strict=True)==REMOTE/'run', 'Training must use the admitted SCLAB3 work/run')
    root=a.run.resolve(strict=True)
    if a.phase:
        return phase_run(bundle,root,a.phase)
    require(Path.cwd()==root,'Launch through the operator controller')
    logs=root/'logs'; logs.mkdir(mode=0o700); timeline=root/'phase-events.jsonl'; timeline.touch(exist_ok=False)
    event(timeline,'inputs','started')
    binding=resolve(bundle); workspace(root,binding); emit(root/'assets-bound.json',binding)
    rt=Runtime(bundle,root); check_workspace(rt,binding); rt.prepare()
    event(timeline,'inputs','verified',receipt_sha256=sha(root/'assets-bound.json'))
    env=os.environ.copy()
    # The archived interpreter has its own site-packages -> sibling site link. Avoid
    # enumerating the same distribution twice and ignore ambient PYTHONPATH entries.
    env.pop('PYTHONPATH',None)
    env.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0', PYTHONUNBUFFERED='1')
    from remote import recheck_before_training
    for name in PHASES:
        cmd=[sys.executable,'-B','-s']
        if name in DISTRIBUTED:
            cmd += ['-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=1','--max_restarts=0','--']
        cmd += [str(bundle/'science.py'),'--phase',name,'--bundle',str(bundle),'--run',str(root)]
        event(timeline,name,'starting',argv=cmd)
        try:
            with (logs/(name+'.log')).open('xb', buffering=0) as f:
                if name=='train':
                    recheck_before_training()
                subprocess.run(cmd,env=env,cwd=root,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,check=True)
        except BaseException as exc:
            event(timeline,name,'failed',error=str(exc)); raise
        event(timeline,name,'completed',exit_code=0)


if __name__=='__main__':
    main()
