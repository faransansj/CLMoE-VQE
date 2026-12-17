"""Strict reload both banks at every native stage; archived final cold adaptive decisions are reused."""
import hashlib
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from collect_sema import checkpoint_evidence, reload_evidence, tensor_digest, validate_stages
from contract import AGGREGATE, I, N, PREREG, W, inputs, lines
from ours_sema.learner import Learner
from pair import stage, summarize
from top2_eval import predict
from top2_evidence import COUNTS, canonical_native, load, require, save, sha
from trainer import _set_device, _set_random
from utils.data_manager import DataManager


def ordered(path):
    with np.load(path,allow_pickle=False) as a: return {k:a[k] for k in a.files}


def run_model(args,manager,cp,data_root,prior):
    model=Learner.from_checkpoint(args,cp,manager)
    require(not any(p.requires_grad for p in model._network.parameters()), 'Reload did not freeze the network')
    require(model.class_order==prior['class_order'] and model.boundaries==prior['boundaries'][:model._cur_task+2] and model.base_identity['state_sha256']==prior['base_state_sha256'], 'Changed class order/boundaries/base')
    dataset=model.test_loader.dataset
    require(str(dataset.trsf)==prior['test_transform'], 'Different test transform')
    batches=defaultdict(list)
    for ids,images,y in model.test_loader:
        result=predict(model,images.to(model._device))  # Only pixels enter the frozen decision.
        if model._cur_task==0:
            # The published predictor masks the only column to -inf, so no runner is evaluated;
            # replace its unused argmax-of-all-minus-infinity index with the true absent sentinel.
            require(not result['second_evaluated'].any(), 'Unexpected second head for one expert')
            result['runner_up'].fill(-1)
        for k,v in result.items(): batches[k].append(v)
        batches['indices'].append(ids.numpy()); batches['targets'].append(y.numpy())
    a={k:np.concatenate(v) for k,v in batches.items()}
    a['test_paths']=np.asarray([str(Path(p).relative_to(data_root)) for p in dataset.images])
    memory=[{'task':label,'features':tensor_digest(x),'indices':ids} for (x,label),ids in zip(model.router.memory,model.router_indices)]
    require(len(memory)==model._cur_task+1, 'Router memory incomplete')
    coeff={k:tensor_digest(getattr(model.router,k)) for k in ('weight','center','prior')}
    return a,{'memory':memory,'coefficients':coeff}


def dump(path,a):
    with path.open('xb') as f: np.savez_compressed(f,**a)
    return sha(path)


def evaluate(index,trainjob):
    spec,cold,proof=inputs(index); rid=spec['run_id']; warm=N/'runs'/trainjob/rid
    out=N/'eval'/os.environ['SLURM_JOB_ID']/rid; out.mkdir(parents=True,exist_ok=False)
    cfg=load(cold/'config.json'); wc=load(warm/'config.json'); admission=load(warm/'admission.json')
    require(wc==dict(cfg, run_dir=str(warm)) and admission['train_job']==trainjob and sha(warm/'config.json')==admission['config_sha256'] and admission['native_config_sha256']==spec['config_sha256'], 'Unpaired training config')
    require(load(warm/'stage0-tensors.json')['equal'], 'Stage zero checkpoint mismatch')
    identity=proof['identity']; require(torch.cuda.device_count()==1 and torch.cuda.get_device_name()==identity['gpu']['name'], 'Wrong GPU')
    for base,key in ((W/'src/sema','source_files'),(W/'repo','overlay_files')):
        for name,digest in identity[key].items():
            if name.endswith('.py'): require(sha(base/name)==digest,'Source changed: '+name)
    require(Path(sys.modules['top2_eval'].__file__).resolve()==I/'code/top2_eval.py', 'Wrong adaptive evaluator')
    prior=load(I/'aggregate.json')['rows'][index]; r=load(I/'results'/rid/'result.json')
    require(prior['run_id']==rid and r['parity_exact'] and all(prior.get(k)==v for k,v in r.items()) and r['evaluator_sha256']==sha(I/'code/top2_eval.py'), 'Changed historical adaptive evidence')
    old_arrays=I/'results'/rid/'predictions.npz'; prev=ordered(old_arrays); require(sha(old_arrays)==prior['arrays_sha256'] and canonical_native(prev)==spec['native_prediction_sha256'], 'Wrong cold final decisions')
    expected=ordered(cold/'reload_predictions.npz'); require(all(np.array_equal(v,prev[k]) for k,v in expected.items()), 'Cold final native decisions do not match archived adaptive baseline')
    wr=validate_stages(warm,spec,wc); cr=lines(cold/'stage_metrics.jsonl'); we=checkpoint_evidence(warm,spec,wc,wr); wreload=reload_evidence(warm,wr,spec,we)
    require(wreload['checkpoint']==str(warm/we['checkpoints'][-1]['file']), 'Fresh process reloaded wrong warm file')
    save(out/'warm-checkpoints.json',we)
    args=dict(wc,seed=spec['seed'],device=[0]); _set_random(args['seed']); _set_device(args)
    manager=DataManager(args['dataset'],args['shuffle'],args['seed'],args['init_cls'],args['increment'],args)
    args['nb_classes'],args['nb_tasks']=manager.nb_classes,manager.nb_tasks
    require(args['nb_tasks']==spec['tasks'] and args['nb_classes']==spec['classes'], 'Wrong dataset stream')
    data=identity['dataset']; data_root=Path(data['path']); records=[]
    files={k:v['sha256'] for k,v in data['files'].items() if k.startswith('test/')}
    require(set(prev['test_paths'])==set(files) and len(files)==spec['n'], 'Dataset coverage mismatch')
    order=hashlib.sha256()
    for p in prev['test_paths']:
        h=sha(data_root/p); require(h==files[p],'Test input bytes changed'); order.update(p.encode()+b'\0'+bytes.fromhex(h))
    require(order.hexdigest()==r['ordered_test_image_sha256'], 'Historical test ordering changed')
    final_router=None
    for k,(cc,ww) in enumerate(zip(proof['checkpoint_evidence']['checkpoints'],we['checkpoints'])):
        cp=cold/cc['file']; wp=warm/ww['file']; require(sha(cp)==cc['sha256'] and cc['task']==ww['task']==k, 'Cold stage checkpoint identity changed')
        wi=load(warm/f'init-{k}.json'); require(wi['stage']==k and wi['detached_independent'] and wi['rng_unchanged'] and len(wi['native_zero_B'])==24 and set(wi['head_before_and_after'])=={'weight','bias'}, 'Initialization audit failed')
        if k:
            source=we['checkpoints'][k-1]['tensor_sha256']; keys={n for n in source if n.startswith('blocks.') and n.endswith(f'.{k-1}')}
            require(len(keys)==48 and wi['copied_from_prior']=={n:source[n] for n in keys}, 'Warm init does not match preceding trained factors')
        else: require(not wi['copied_from_prior'] and ww['tensor_sha256']==cc['tensor_sha256'], 'Stage zero was not cold')
        require(wr[k]['resources']['training']['func']['observed_batches']==cr[k]['resources']['training']['func']['observed_batches'] and wr[k]['resources']['training_parameter_counts']==cr[k]['resources']['training_parameter_counts'], 'Native step/parameter count changed')
        w,wrouter=run_model(args,manager,wp,data_root,prior)
        if k==spec['tasks']-1:
            c=prev
            state=torch.load(cp,map_location='cpu'); memory=[dict(task=l,features=tensor_digest(x),indices=ids) for (x,l),ids in zip(state['router']['memory'],state['router_indices'])]
            require(memory==wrouter['memory'], 'Warm router sampled different features')
            final_reload=ordered(warm/'reload_predictions.npz'); require(all(np.array_equal(w[t],v) for t,v in final_reload.items()), 'Warm native reload differs')
        else:
            c,crouter=run_model(args,manager,cp,data_root,prior); require(crouter==wrouter, 'Frozen router sample indices/features/refit coefficients changed')
        wa=ordered(warm/f'native-{k}.npz'); require(all(np.array_equal(w[t],v) for t,v in wa.items()), 'Warm training predictions differ from replay')
        bounds=prior['boundaries'][:k+2]; cells=stage(c,w,bounds,cr[k],wr[k]); mask=prev['targets']<bounds[-1]
        require(np.array_equal(c['targets'],prev['targets'][mask]) and np.array_equal(c['test_paths'],prev['test_paths'][mask]), 'Partial stage paths not the native full-test prefix')
        if k==spec['tasks']-1: require(all(cells['top2']['routing'][t]==r[t] for t in COUNTS), 'Final cold decisions differ from authenticated result')
        cold_path=old_arrays if k==spec['tasks']-1 else out/f'cold-{k}.npz'; warm_path=out/f'warm-{k}.npz'
        ch=r['arrays_sha256'] if k==spec['tasks']-1 else dump(cold_path,c); wh=dump(warm_path,w)
        save(out/f'router-{k}.json',wrouter)
        records.append(dict(stage=k,cells=cells,cold_checkpoint_sha256=cc['sha256'],warm_checkpoint_sha256=ww['sha256'],cold_native_sha256=cr[k]['prediction_sha256'],warm_native_sha256=wr[k]['prediction_sha256'],cold_arrays=str(cold_path),cold_arrays_sha256=ch,warm_arrays=str(warm_path),warm_arrays_sha256=wh,boundaries=bounds,init_sha256=sha(warm/f'init-{k}.json'),router_sha256=sha(out/f'router-{k}.json'),train_batches=wr[k]['resources']['training']['func']['observed_batches']))
        print(f'certified stage {k} {rid}',flush=True)
    require(len(records)==spec['tasks'], 'Missing stages')
    src=dict(native=spec['files'],native_run=str(cold),warm_run=str(warm),eval_dir=str(out),warm_config_sha256=sha(warm/'config.json'),warm_checkpoints_sha256=sha(out/'warm-checkpoints.json'),warm_stage_metrics_sha256=sha(warm/'stage_metrics.jsonl'),warm_reload_sha256=sha(warm/'reload.json'),historical_arrays_sha256=prior['arrays_sha256'],historical_aggregate_sha256=AGGREGATE,preregistration_sha256=PREREG,evaluator_sha256=sha(I/'code/top2_eval.py'),train_job=trainjob,eval_job=os.environ['SLURM_JOB_ID'],cold_job=proof['job_id'],cold_adaptive_job=r['slurm_job'],ordered_test_image_sha256=order.hexdigest(),test_transform=prior['test_transform'],class_order=prior['class_order'])
    report=summarize(spec,records,src)
    save(out/'pair.json',report)
    # Hardlink provides exclusive, complete publication; no partial reader can see a half-written JSON.
    os.link(out/'pair.json',N/'pairs'/f'{rid}.json')


if __name__=='__main__': evaluate(int(sys.argv[1]),sys.argv[2])
