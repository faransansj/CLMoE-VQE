"""Offline operator entry for the standard paired ablations and reverse-order banks."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import shutil
import socket
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ROOT = REPO / 'results/rebuttal_experiments'
TOOLS = REPO / 'scripts/yonsei_dc1/ours'
ORDER = REPO / 'artifacts/yonsei-dc1/order-20261124'
PAYLOAD = Path('/data/midori/ours-xattn-o-comp-6666-v1/payload')
BUNDLE = Path('/data/midori/ours-vqa-rank16-66666-v1/bundle')
NQA_READY = '07b881ad52ece70bd6bab650e7692b8d59ac8c74625294fb090c8dbe64057062'
VQA_READY = '26b47bdfa7cb992a9f52b2361654c598a13ac57a9b4f106b3e5fa5290b70bcd1'
# (dataset, initialization): training certificate and the original reverse source manifest.
REVERSE = {
    ('nextqa','cold'): ('0baa1e96536643d17753ccc4b16981237c7a5bef585d83e6602ab8caae24d382','99070229d63bdd86208a0daa6d0165f27fdae81f762d2144a8f5ba33f05b107b'),
    ('vqav2','cold'): ('83addd71ac780576ee7247568e1e177e323ba45593547069079ad76f80c1d2b2','a3261fefdc9c12612fc2b4afd713d346f65a0bd74dc2ee41872510ab84e7057f'),
    ('vqav2','warm'): ('78493f12823d3f13de429cb085eb27d35dbff5c039314fdf014096ff65de91b9','e56da21b07287cff635136a7168c1e036fe6b9c72a0a968b58f58f36948fbfa6'),
}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def emit(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


def write_csv(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pinned(path, expected):
    need(sha(path) == expected, 'SHA256 mismatch: ' + str(path))
    return path


def paths():
    sys.path[:0] = list(map(str, (TOOLS, TOOLS.parent, TOOLS/'topk_calib', TOOLS/'factorial_a')))


def host():
    need(socket.gethostname().split('.')[0] == 'user-G5500-V7' and pwd.getpwuid(os.geteuid()).pw_name == 'user', 'Operator-only SCLAB3 ordinary-user worker')
    need(re.fullmatch(r'GPU-[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}', os.environ.get('CUDA_VISIBLE_DEVICES','')), 'Single operator-assigned L40S UUID required')
    need(Path(sys.executable).resolve() == (PAYLOAD/'python/bin/python3.10').resolve(strict=True) and __debug__, 'Use the sealed SCLAB3 Python without -O')


def admit(task):
    sys.path[:0] = [str(REPO/'scripts/sclab3/xattn_o_v1'),str(REPO/'scripts/sclab3/xattn_o_comp')]
    from preflight import check
    import allocation
    allocation.CAMPAIGN = 'rebuttal-standard-'+task
    allocation.RECEIPT = Path('/run')/(allocation.CAMPAIGN+'-allocation.json')
    report = check(receipt=allocation.accepted)
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    need(any(g['uuid']==uuid for g in report.get('idle_l40s',[])), 'Assigned UUID failed native idle/graphics check: '+json.dumps(report))
    available = next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    need(available>=56*(1<<30), 'Need 48 GiB plus 8 GiB host headroom')
    need(REPO.stat().st_dev==PAYLOAD.stat().st_dev and shutil.disk_usage(REPO).free>=25*(1<<30), 'Use /data checkout with at least 25 GiB free')
    return dict(uuid=uuid,report=report,scope=allocation.CAMPAIGN)


def outpath(task, dataset, seed, arm):
    label = 'nextqa-standard' if dataset == 'nextqa' else 'vqacl-standard'
    return ROOT / task / label / f'seed{seed}' / arm


def prerequisite(task, after_1b):
    if task=='task2':
        need(after_1b is not None, 'Task 2 requires --after-1b PATH/TO/comparison.json')
        path = after_1b.resolve(strict=True)
        need(path.name=='comparison.json' and path.parent.parent==ROOT/'1B_er_comp', 'Wrong ER comparison scope')
        comparison = read(path)
        need(comparison['status']=='verified' and comparison['seed']==6666 and comparison['lr']==.0001 and set(comparison['verification'])=={f'G{i}' for i in range(5)}, 'Incomplete 1B')
        for fold,v in comparison['verification'].items():
            pinned(path.parent/fold/'complete.json',v['complete_sha256'])
            parent = v['parent_1A']
            pinned(ROOT/parent['path'],parent['sha256'])
    else:
        need(after_1b is None,'Only Task 2 takes --after-1b')
        prior = 'task2' if task=='task3' else 'task3'
        path = ROOT/prior/'report/summary.json'
        report = read(path)
        expected = {(s,a) for s in ((10,20,30) if prior=='task2' else (66666,)) for a in ('qv','qv_o')}
        need(report['task']==prior and {(r['seed'],r['arm']) for r in report['sources']}==expected, 'Missing previous L40S pair(s)')
        for record in report['sources']:
            need(record['train_gpu']=='NVIDIA L40S','Prior mixed hardware')
            pinned(ROOT/record['path'],record['sha256'])
    return dict(path=str(path.relative_to(ROOT)),sha256=sha(path))


def materialize(out, a):
    """Copy real source files, bind only verified input bytes, never write to old runs."""
    paths()
    from ours_protocol import ours_config, ours_flags
    ds = a.dataset
    code = out/'native'
    code.mkdir()
    nr = PAYLOAD/'artifacts/yonsei-dc1/xattn-o-lr1e3-20261127/readiness-nextqa.json'
    nq = read(pinned(nr, NQA_READY))
    nsrc = PAYLOAD/'sources/nextqa'
    if ds == 'nextqa':
        ready = nq.copy()
        root = nsrc
        for old, spec in ready['inputs'].items():
            p = Path(old)
            for field, d in [('datasets',PAYLOAD/'datasets'),('nltk_data',PAYLOAD/'resources/nltk')]:
                if p.is_relative_to(ready[field]):
                    pinned(d/p.relative_to(ready[field]), spec['sha256'])
                    break
        (code/'datasets').symlink_to(PAYLOAD/'datasets')
        ready['nltk_data'] = str(PAYLOAD/'resources/nltk')
    else:
        sys.path.append(str(REPO/'scripts/sclab3/vqa_rank16'))
        from assets import inputs
        ready = read(pinned(BUNDLE/'readiness-vqav2.json', VQA_READY))
        root = BUNDLE/'source'
        for key, spec in inputs(BUNDLE,ready,False).items():
            if key.startswith('datasets/'):
                p = code/key
                p.parent.mkdir(exist_ok=True, parents=True)
                p.symlink_to(spec['path'])
    for name, digest in ready['model_files_sha256'].items():
        pinned(PAYLOAD/'model'/name,digest)
    (code/'models').mkdir()
    (code/'models/t5-base').symlink_to(PAYLOAD/'model')
    cfg = ours_config(ready, ds+'-standard', None, 'full', eval_split='test' if ds=='nextqa' else 'both', task_order='reverse' if a.task=='task4c' else 'native')
    cfg.update(seed=a.seed, lr=.001 if a.task=='task2' else .0001)
    if a.arm == 'qv_o':
        cfg['target_profile'] = 'qv-decoder-cross-o-v1'
    arch = a.order_export
    run = out/'run'
    snap = run/'snap'
    snap.mkdir(parents=True)
    if arch:
        init = 'cold' if a.arm=='cold_qv' else 'warm'
        folder = 'a' if init=='cold' else 'warm'
        name = 'A-NQA-STD' if ds=='nextqa' else 'A-VQA-STD'
        cert_sha, rd_sha = REVERSE[(ds,init)]
        cert = read(pinned(ORDER/folder/f'summary-{name}.json',cert_sha))
        original, = cert['runs']
        src = arch/folder
        old_ready = read(pinned(src/f'readiness-{ds}.json',rd_sha))
        prov = read(pinned(src/'runs'/name/'provenance.json',original['provenance_sha256']))
        need(cert['ok'] and original['reload_exact'] and original['frozen_experts_unchanged'] and prov['ok'] and cfg == prov['profile'] == original['profile'], 'Wrong reverse-order bank/profile')
        need(old_ready['selection'] == ready['selection'] and old_ready['model_files_sha256'] == ready['model_files_sha256'] and old_ready['files_sha256'] == prov['source_files_sha256'], 'Reverse population/backbone/source mismatch')
        root = src/'sources'/ds
        ready['files_sha256'] = old_ready['files_sha256']
        for item in original['checkpoint_hashes']:
            file = Path(item['path']).name
            (snap/file).symlink_to(pinned(src/'runs'/name/'snap'/file,item['sha256']))
        emit(run/'provenance.json',prov)
        emit(out/'reuse.json',dict(original_run=original['run'],training_gpu=prov['gpu'],summary_sha256=cert_sha,provenance_sha256=original['provenance_sha256'],checkpoint_hashes=original['checkpoint_hashes']))
    for name,digest in ready['files_sha256'].items():
        target = code/name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(pinned(root/name,digest), target)
    if ds == 'vqav2' and not arch:
        # Same version used for both arms; the flag alone enables the extra 12 branches.
        for name in ('VL-T5/src/ours_vlt5.py','VL-T5/src/ours_trainer.py','VL-T5/src/warm_decoder_cross_o.py','ours_core/lora.py'):
            digest = nq['files_sha256'][name]
            shutil.copyfile(pinned(nsrc/name,digest),code/name)
            ready['files_sha256'][name] = digest
    if a.task == 'task4c' and not arch:
        # New reverse warm run: use the released order patch's two operations on
        # the already-warm archive, without altering task order in any loader.
        for name, before, after in [
            ('ours_vlt5.py','    parser.add_argument("--ours_rank",','    parser.add_argument("--ours_task_order", choices=("native", "reverse"), default="native")\n    parser.add_argument("--ours_rank",'),
            ('ours_trainer.py','    return trainer_class(args, tasks,','    if ours_args.ours_task_order == "reverse":\n        tasks = list(reversed(tasks))\n    return trainer_class(args, tasks,')]:
            key = 'VL-T5/src/'+name
            p = code/key
            text = p.read_text()
            need(text.count(before)==1, 'Unrecognized reverse-order source')
            p.write_text(text.replace(before, after))
            ready['files_sha256'][key] = sha(p)
    ready.update(code=str(code), model=str(code/'models/t5-base'), datasets=str(code/'datasets'))
    emit(out/'readiness.json',ready)
    flags = ours_flags(cfg, snap)
    if a.arm=='qv_o':
        flags.append('--ours_decoder_cross_o')
    emit(out/'spec.json',dict(task=a.task,arm=a.arm,profile=cfg,native_train_argv=[cfg['module'],*flags],archive=bool(arch),readiness_sha256=sha(out/'readiness.json')))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('task',choices=['task2','task3','task4c'])
    p.add_argument('dataset',choices=['nextqa','vqav2'])
    p.add_argument('seed',type=int)
    p.add_argument('arm',choices=['qv','qv_o','cold_qv'])
    p.add_argument('--after-1b',type=Path,help='Task 2 only: verified five-fold ER comparison following 1A')
    p.add_argument('--order-export',type=Path,help='read-only relocated ours-order-20261124 directory, for certified existing reverse trajectories only')
    a = p.parse_args()
    is_new_reverse = a.task=='task4c' and (a.dataset,a.seed,a.arm)==('nextqa',10,'qv')
    is_reuse = a.task=='task4c' and (a.dataset, 'cold' if a.arm=='cold_qv' else 'warm') in REVERSE and a.arm!='qv_o' and a.seed==(10 if a.dataset=='nextqa' else 66666)
    need((a.task=='task2' and a.dataset=='nextqa' and a.seed in (10,20,30) and a.arm!='cold_qv') or
         (a.task=='task3' and a.dataset=='vqav2' and a.seed==66666 and a.arm!='cold_qv') or is_new_reverse or is_reuse, 'Not a requested standard/reverse run')
    need(bool(a.order_export)==is_reuse, 'Existing reverse banks require --order-export; new runs forbid it')
    host()
    parent = prerequisite(a.task,a.after_1b)
    if a.order_export:
        a.order_export = a.order_export.resolve(strict=True)
    os.umask(0o077)
    out = outpath(a.task,a.dataset,a.seed,a.arm)
    need(out.resolve()==out and not out.is_relative_to(PAYLOAD.parent), 'Use a private checkout; no symlink/old campaign output')
    admitted = admit(a.task)
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/('standard-'+admitted['uuid']+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir(parents=True,exist_ok=False)
        emit(out/'admission.json',admitted)
        emit(out/'prerequisite.json',parent)
        materialize(out,a)
        cache = out/'runtime-cache'; cache.mkdir()
        tmp = out/'tmp'; tmp.mkdir()
        env = dict(os.environ, HOME=str(cache), TMPDIR=str(tmp), XDG_CACHE_HOME=str(cache), TORCH_HOME=str(cache/'torch'), CUDA_CACHE_PATH=str(cache/'cuda'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1', PYTHONNOUSERSITE='1', PYTHONHASHSEED='0', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1')
        env.pop('PYTHONPATH',None)
        emit(out/'launch-admission.json',admit(a.task))
        for phase in (['validate','test'] if is_reuse else ['train','validate','test']):
            cmd = [sys.executable,'-B','-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=1','--max_restarts=0','--',str(HERE/'worker.py'),str(out),phase]
            with (out/f'{phase}.log').open('x') as log:
                subprocess.run(cmd, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(out/'summary.json')


if __name__ == '__main__':
    main()
