"""Wrap the authenticated native main; the sole optimization change is post-allocation Q/V copying."""
import os
import runpy
import sys
from pathlib import Path

import numpy as np
import torch
from collect_sema import tensor_digest
from contract import N, W, authenticate_native, inputs, lines
from top2_evidence import load, require, save, sha


def main(index, dest):
    require(dest.resolve().is_relative_to(N/'runs') and dest.parent.name == str(os.environ['SLURM_JOB_ID']), 'Wrong isolated training output')
    dest.mkdir(parents=True, exist_ok=False); os.chdir(dest)
    spec, cold, proof = inputs(index)
    gates = authenticate_native(spec, proof)
    config = load(cold/'config.json'); require(config['run_dir'] == str(cold) and config['prefix'] == spec['run_id'] and config['seed'] == [spec['seed']], 'Wrong native config')
    config['run_dir'] = str(dest); save(dest/'config.json', config)
    save(dest/'admission.json', dict(smoke_gate=gates, source=spec['files'], native_config_sha256=spec['config_sha256'], config_sha256=sha(dest/'config.json'), effective_change={'run_dir':str(dest)}, train_job=os.environ['SLURM_JOB_ID'], node=os.environ['SLURMD_NODENAME']))
    # Only this process changes its allocator hook; native code, source, and cold banks remain untouched.
    from ours_sema.learner import Learner
    from ours_core.lora import ExpertBank
    from trainer import __file__ as trainer_file
    require(Path(trainer_file).resolve() == W/'src/sema/trainer.py', 'Unexpected trainer import')
    orig_add = ExpertBank.add_expert

    @torch.no_grad()
    def warm_add(bank):
        idx = orig_add(bank)  # Allocate head and all factors first, consuming native RNG draws.
        cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        heads = bank.modules['heads']; head = {k:tensor_digest(v) for k,v in heads[idx].state_dict().items()}
        require(len(bank.projections) == 24 and all(p.rank == 8 and p.alpha == 16 for p in bank.projections.values()), 'Wrong Q/V projection set')
        copied = {}; zero = []
        for name, projection in bank.projections.items():
            require(not bool(projection.B[idx].count_nonzero()), 'Native B was not zero-delta before copy')
            zero.append(name)
            if idx:
                for factor in ('A','B'):
                    v = getattr(projection, factor); a, b = v[idx-1], v[idx]
                    require(not a.requires_grad and b.requires_grad and a.data_ptr() != b.data_ptr(), 'Shared storage or wrong grad mask')
                    b.copy_(a.detach()); require(torch.equal(a, b), 'Copy changed factors')
                    copied[f'{name}.{factor}.{idx-1}'] = tensor_digest(b)
        require(head == {k:tensor_digest(v) for k,v in heads[idx].state_dict().items()} and all(not p.requires_grad for old in heads[:idx] for p in old.parameters()), 'Head changed or previous head not frozen')
        require(torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(gpu_rng,torch.cuda.get_rng_state()), 'Intervention consumed RNG')
        save(dest/f'init-{idx}.json', dict(stage=idx, detached_independent=True, head_before_and_after=head, native_zero_B=zero, copied_from_prior=copied, rng_unchanged=True))
        return idx

    ExpertBank.add_expert = warm_add
    old_save = Learner.save_checkpoint
    cold_rows = lines(cold/'stage_metrics.jsonl'); cps = proof['checkpoint_evidence']['checkpoints']
    def checkpoint(self, name):
        require(not Path(name).exists(), 'Checkpoint exists'); old_save(self, name)
        if self._cur_task == 0:
            cp = cps[0]; require(sha(cold/cp['file']) == cp['sha256'], 'Wrong stage0 cold checkpoint')
            cs = torch.load(cold/cp['file'], map_location='cpu'); ws = torch.load(name, map_location='cpu')
            def compare(a,b,path,diffs):
                if isinstance(a,torch.Tensor):
                    if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a,b):
                        diffs[path] = {'cold':tensor_digest(a), 'warm':tensor_digest(b), 'max_abs':float((a.float()-b.float()).abs().max()) if a.shape==b.shape else None}
                elif isinstance(a,dict):
                    require(a.keys() == b.keys(), 'Checkpoint keys differ: '+path)
                    for k in a: compare(a[k],b[k],f'{path}.{k}',diffs)
                elif isinstance(a,(list,tuple)):
                    require(len(a) == len(b), 'Checkpoint length differs: '+path)
                    for i,(x,y) in enumerate(zip(a,b)): compare(x,y,f'{path}.{i}',diffs)
                elif a != b: diffs[path] = {'cold':str(a),'warm':str(b)}
            diffs={}; compare(cs,ws,'state',diffs)
            save(dest/'stage0-tensors.json', dict(cold_sha256=cp['sha256'],warm_sha256=sha(name),equal=not diffs,differences=diffs))
            require(not diffs, 'Stage zero differs: see stage0-tensors.json')
    Learner.save_checkpoint = checkpoint
    old_predict = Learner.predict_scores
    def native_only(self, images, *, variant='native', **_unused):
        require(variant == 'native', 'Unexpected routing variant'); return old_predict(self,images,variant='native')
    Learner.predict_scores = native_only
    old_eval = Learner._eval_cnn
    def eval_cnn(self, loader):
        result = old_eval(self, loader); k = self._cur_task
        with (dest/f'native-{k}.npz').open('xb') as f: np.savez_compressed(f, **self.last_evaluation)
        if k == 0:
            require(self.last_prediction_sha256 == cold_rows[0]['prediction_sha256'], 'Stage zero native predictions differ')
        return result
    Learner._eval_cnn = eval_cnn
    sys.argv = [str(W/'src/sema/main.py'),'--config',str(dest/'config.json')]
    runpy.run_path(sys.argv[0], run_name='__main__')


if __name__ == '__main__': main(int(sys.argv[1]), Path(sys.argv[2]))
