"""The certified warm full stream with only Q/V width changed (fixed alpha/r)."""
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch import nn

from contract import NAME, READY, READY_SHA, TASKS, TOOLS, emit, fingerprint, get, sha


def main():
    root = Path.cwd().resolve()
    out = root / 'runs' / NAME
    ref = get(root / 'references.json'); baseline = ref['rank8']; first = ref['first_task']
    assert sha(READY) == READY_SHA
    for f in ('run_ours_vlt5.py', 'reload_ours_vlt5.py', 'summarize_ours_vlt5.py', 'ours_protocol.py'):
        assert sha(TOOLS/f) == baseline['runtime_tools_sha256']['ours/'+f]
    sys.path.insert(0, str(TOOLS)); import run_ours_vlt5 as native
    config, flags, configure = native.ours_config, native.ours_flags, native.configure

    def profile(*args, **kwargs):
        p = config(*args, **kwargs); assert p == baseline['profile']
        return dict(p, rank=16, alpha=32)

    def argv(p, snap):
        f = flags(p, snap); expected = baseline['native_train_argv'][1:].copy()
        expected[expected.index('--output')+1] = str(snap)
        assert expected == f and p['tasks'] == TASKS
        f[f.index('--ours_rank')+1] = '16'; f[f.index('--ours_alpha')+1] = '32'
        return f

    def setup(ready, output):
        configure(ready, output)
        assert ready['model_files_sha256'] == baseline['model_files_sha256'] and ready['files_sha256'] == baseline['source_files_sha256']
        native.importlib = SimpleNamespace(import_module=lambda name: instrument(name, ready))

    def instrument(name, ready):
        assert name == 'vqacl_ours' and torch.cuda.get_device_name(0) == baseline['gpu']
        entry = importlib.import_module(name); warm = importlib.import_module('previous_qv')
        # The original expansion hook hard-codes r=8 in its input guard. Use the
        # isolated rank-16 version; preparation permits exactly that one guard edit.
        from previous_qv_r16 import initialize_previous_qv
        warm.initialize_previous_qv = initialize_previous_qv
        make = entry.build_trainer
        def build(*args, **kwargs):
            trainer = make(*args, **kwargs); bank = trainer.bank
            assert not trainer.is_composition and not trainer.args.memory and list(trainer.task_list) == TASKS
            add = bank.add_expert
            def expand():
                # Consume identical *global* initialization RNG as the rank-8
                # control. Extra A rows use the paired first-task private stream.
                stage = bank.num_experts
                assert len(bank.projections) == 72
                for p in bank.projections.values():
                    assert (p.rank, p.alpha) == (16,32)
                    p.rank, p.alpha = 8,16
                idx = add(); assert idx == stage
                gen = torch.Generator(device=next(iter(bank.projections.values())).A[idx].device)
                gen.manual_seed(trainer.args.seed + 1 + stage)
                with torch.no_grad():
                    for p in bank.projections.values():
                        common = p.A[idx]; extra = torch.empty_like(common)
                        nn.init.kaiming_uniform_(extra, a=math.sqrt(5), generator=gen)
                        p.A[idx] = nn.Parameter(torch.cat((common, extra), dim=0))
                        p.B[idx] = nn.Parameter(p.B[idx].new_zeros(p.base.out_features,16))
                        p.rank, p.alpha = 16,32
                return idx
            bank.add_expert = expand
            load, opt, step, evaluate = trainer._loader, trainer.create_optimizer_and_scheduler, trainer.train_step, trainer.evaluate_stage
            by_loader, epochs, stream, targets, schedules, comparisons = {}, {}, {}, {}, [], []
            def loader(task, split, *, grouped):
                result = load(task, split, grouped=grouped)
                if split == 'train':
                    assert grouped and set(result) == set(ready['groups'])
                    for group, ld in result.items():
                        assert len(ld.dataset) == ready['selection']['train'][task]['groups'][group]['count']
                        by_loader[id(ld)] = (task, group)
                return result
            def key():
                ld = trainer.train_loader_cate
                task, group = by_loader[id(ld)]; return f'{task}:{group}:{ld.sampler.epoch}'
            def optimizer(*a, **kw):
                optim, sched = opt(*a, **kw); assert all(rate == 1e-4 for rate in sched.base_lrs)
                task, group = by_loader[id(trainer.train_loader_cate)]; schedules.append([task,group])
                def updated(*unused):
                    epochs[key()]['updates'] += 1
                optim.register_step_post_hook(updated)
                return optim, sched
            def observe(batch, *a, **kw):
                k = key(); assert not trainer.model.training
                if k not in epochs:
                    epochs[k] = dict(batches=0, updates=0, rows=0)
                    stream[k], targets[k] = hashlib.sha256(), hashlib.sha256()
                ids = list(map(str,batch['question_ids'])); rec = epochs[k]
                stream[k].update(json.dumps(ids,separators=(',', ':')).encode()+b'\n')
                for field in ('target_ids','scores'):
                    if isinstance(batch.get(field), torch.Tensor):
                        targets[k].update(batch[field].contiguous().numpy().tobytes())
                rec['rows'] += len(ids); rec['batches'] += 1
                return step(batch, *a, **kw)
            def inspect(stage, **kw):
                result = evaluate(stage, **kw); split = kw['split']; task = TASKS[stage]
                old, = [r for r in baseline['rows'] if (r['stage'],r['split']) == (stage,split)]
                assert fingerprint(result['question_ids']) == old['ordered_ids']
                comparisons.append({'stage':stage, 'split':split, 'rank8_routing_histograms_equal':result['routing']==old['routing']})
                if split == 'val':
                    observed = {}
                    for k, rec in epochs.items():
                        t, group, epoch = k.split(':')
                        if t != task: continue
                        assert rec['rows'] == ready['selection']['train'][t]['groups'][group]['count']
                        observed[group+':'+epoch] = dict(rec, ordered_batches_sha256=stream[k].hexdigest(), sampled_targets_sha256=targets[k].hexdigest())
                    assert set(observed) == {f'{g}:{e}' for g in ready['groups'] for e in range(3)}
                    if stage == 0:
                        assert list(observed) == first['group_epoch_order'] and observed == first['epochs'], 'First-task training stream differs'
                        assert all(fingerprint(result[k]) == digest for k,digest in first['validation_observables'].items()), 'First-task validation differs'
                    emit(out/f'epochs-{stage:02d}.json', observed)
                    if stage == 9:
                        assert len(schedules) == len(set(map(tuple,schedules))) == 50
                        assert sum(r['batches'] for r in epochs.values()) == baseline['loss_calls']
                        emit(out/'controls.json', dict(group_order=schedules, epochs=len(epochs), routing=comparisons))
                return result
            trainer._loader, trainer.create_optimizer_and_scheduler = loader, optimizer
            trainer.train_step, trainer.evaluate_stage = observe, inspect
            return trainer
        entry.build_trainer = build
        return entry
    native.ours_config, native.ours_flags, native.configure = profile, argv, setup
    sys.argv = ['run_ours_vlt5.py','--readiness',str(READY),'--protocol','vqav2-standard','--mode','expand','--scope','full','--lr','0.0001','--eval-split','both','--output',str(out)]
    native.main()


if __name__ == '__main__':
    main()
