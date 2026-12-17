"""First-stage-only width and CW rank-8 LR ablations on the certified warm runtime."""
import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys

import torch
from torch import nn


SCRATCH = Path('/scratch2/faransansj')
WARM = SCRATCH / 'ours-improvements-20261120/a'
TOOLS = SCRATCH / 'ours-campaign-20261112/repo/scripts/yonsei_dc1/ours'
sys.path.insert(0, str(TOOLS))
import run_ours_vlt5 as certified
from scot_protocol import ids_digest

TASK = {'vqav2': 'q_recognition', 'nextqa': 'CW'}
READY_SHA = {'vqav2': '26b47bdfa7cb992a9f52b2361654c598a13ac57a9b4f106b3e5fa5290b70bcd1',
             'nextqa': '180e58bdeca700ccec15ef6790ece49d0e001b0f2321d9951336b26346ee00eb'}


def digest(tensor):
    data = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(data.tobytes()).hexdigest()


def state_hashes(model):
    return {k: digest(v) for k, v in model.state_dict().items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=TASK)
    parser.add_argument('rank', type=int, choices=(8, 16))
    parser.add_argument('output', type=Path)
    parser.add_argument('--lr', type=float, choices=(1e-4, 3e-4, 1e-3), default=1e-4)
    args = parser.parse_args()
    dataset, width, output = args.dataset, args.rank, args.output.resolve()
    if args.lr != 1e-4 and (dataset, width) != ('nextqa', 8):
        parser.error('Non-primary rates are authorized only for standard CW rank 8/alpha 16')
    readiness = WARM / f'readiness-{dataset}.json'
    assert certified.sha256(readiness) == READY_SHA[dataset]
    task = TASK[dataset]
    trace = {'dataset': dataset, 'task': task, 'rank': width, 'alpha': width * 2,
             'readiness': str(readiness), 'readiness_sha256': READY_SHA[dataset],
             'driver_sha256': certified.sha256(Path(__file__)), 'job_id': os.environ['SLURM_JOB_ID']}
    native_profile, native_flags, native_configure = certified.ours_config, certified.ours_flags, certified.configure
    def profile(ready, protocol, fold, scope, lr, mode, eval_split):
        assert (protocol, fold, scope, lr, mode, eval_split) == (dataset + '-standard', None, 'full', args.lr, 'expand', 'val')
        # Authenticate the primary profile unchanged; override LR only in this single-stage profile.
        p = native_profile(ready, protocol, fold, scope, 1e-4, mode, eval_split)
        assert p['tasks'][0] == task and not p['has_composition'] and p['scope'] == 'full'
        assert p['epochs'] == 3 and p['train_topk'] == p['valid_topk'] == -1
        return dict(p, native_order=p['tasks'], tasks=[task], expected_group_segments=5,
                    rank=width, alpha=width * 2, first_task_only=True, lr=lr)

    def flags(p, snap):
        f = native_flags(p, snap)
        f[f.index('--ours_rank') + 1] = str(width)
        f[f.index('--ours_alpha') + 1] = str(width * 2)
        return f

    def configure(ready, out):
        native_configure(ready, out)
        # Import at the certified runner's original boundary: its BF16 wrapper must
        # already be installed when native binds `from torch.cuda.amp import autocast`.
        from types import SimpleNamespace
        certified.importlib = SimpleNamespace(import_module=lambda name: instrument(name, ready, out))

    def instrument(name, ready, out):
        assert name == ('vqacl_ours' if dataset == 'vqav2' else 'nextqa_ours')
        entry = importlib.import_module(name)
        warm = importlib.import_module('previous_qv')
        native_build, warm_init = entry.build_trainer, warm.initialize_previous_qv
        def build(*a, **kw):
            trainer = native_build(*a, **kw)
            assert list(trainer.task_list) == ready['tasks'] and not trainer.is_composition
            # Construct exactly the native full-size model and native task-specific state first.
            # Limit only the task iteration, never the examples, visual groups or validation.
            trainer.task_list = [task]
            for attr in ('result_matrix', 'result_matrix_comp', 'result_matrix_noncomp',
                         'val_result_matrix', 'val_result_matrix_comp', 'val_result_matrix_noncomp'):
                setattr(trainer, attr, {task: {}})
            bank = trainer.bank
            init = {'pretrained_and_task_initial_state': state_hashes(trainer.model)}
            for proj in bank.projections.values():
                assert (proj.rank, proj.alpha) == (width, width * 2)
                proj.rank, proj.alpha = 8, 16  # identical native allocation/RNG consumption in both arms

            def initialize(bank, stage, snap):
                assert stage == 0
                warm_init(bank, stage, snap)  # authentic full rank-8 warm recipe (stage zero = no predecessor)
                proj0 = next(iter(bank.projections.values()))
                generator = torch.Generator(device=proj0.A[0].device).manual_seed(trainer.args.seed + 1)
                init['visual_expert'] = state_hashes(bank.modules)
                init['common_factors'], init['extra_factors'] = {}, {}
                with torch.no_grad():
                    for name, proj in bank.projections.items():
                        if width == 16:
                            extra = torch.empty_like(proj.A[0])
                            nn.init.kaiming_uniform_(extra, a=math.sqrt(5), generator=generator)
                            proj.A[0] = nn.Parameter(torch.cat((proj.A[0], extra), dim=0))
                            proj.B[0] = nn.Parameter(proj.B[0].new_zeros(proj.base.out_features, width))
                            proj.rank, proj.alpha = width, width * 2
                            init['extra_factors'][name] = digest(proj.A[0][8:])
                        assert (proj.rank, proj.alpha) == (width, width * 2) and not torch.count_nonzero(proj.B[0])
                        init['common_factors'][name] = [digest(proj.A[0][:8]), digest(proj.B[0][:, :8])]
                init['post_init_global_rng'] = {'cpu': digest(torch.get_rng_state()), 'cuda': digest(torch.cuda.get_rng_state())}
                trace['qv_trainable'] = sum(proj.A[0].numel() + proj.B[0].numel() for proj in bank.projections.values())
                trace['visual_trainable'] = sum(p.numel() for p in bank.modules.parameters())
                certified.dump(out / 'initialization.json', init)
            warm.initialize_previous_qv = initialize
            loader_fn, optimizer_fn, step = trainer._loader, trainer.create_optimizer_and_scheduler, trainer.train_step
            groups, epoch_records, stream, targets = {}, {}, {}, {}
            def loader(t, split, *, grouped):
                assert t == task and split in ('train', 'val')
                result = loader_fn(t, split, grouped=grouped)
                if split == 'train':
                    assert grouped and set(result) == set(ready['groups'])
                    for group, ld in result.items():
                        assert len(ld.dataset) == ready['selection']['train'][task]['groups'][group]['count']
                        groups[id(ld)] = group
                return result
            def optimizer(*a, **kw):
                optim, sched = optimizer_fn(*a, **kw)
                if args.lr != 1e-4:
                    assert trainer.args.lr == args.lr and all(rate == args.lr for rate in sched.base_lrs)
                    segment = {'optimizer': type(optim).__name__, 'scheduler': type(sched).__name__,
                               'base_lrs': list(sched.base_lrs), 'used_lrs': []}
                    trace.setdefault('optimizer_schedule', []).append(segment)
                    def observe_rate(*unused):
                        segment['used_lrs'].append([g['lr'] for g in optim.param_groups])
                    optim.register_step_pre_hook(observe_rate)
                def update(*unused):
                    epoch_records[current_key()]['updates'] += 1
                optim.register_step_post_hook(update)
                return optim, sched
            def current_key():
                ld = trainer.train_loader_cate
                return f'{groups[id(ld)]}:{ld.sampler.epoch}'
            def step_observed(batch, *a, **kw):
                assert trainer.task_list == [task] and not trainer.model.training and not any(m.training for m in trainer.model.modules() if isinstance(m, nn.Dropout))
                key = current_key()
                if key not in epoch_records:
                    epoch_records[key] = dict(batches=0, rows=0, updates=0)
                    stream[key], targets[key] = hashlib.sha256(), hashlib.sha256()
                ids = list(map(str, batch['question_ids']))
                stream[key].update(json.dumps(ids, separators=(',', ':')).encode() + b'\n')
                for name in ('target_ids', 'scores'):
                    if isinstance(batch.get(name), torch.Tensor):
                        targets[key].update(batch[name].contiguous().numpy().tobytes())
                row = epoch_records[key]
                row['rows'] += len(ids)
                row['batches'] += 1
                return step(batch, *a, **kw)
            trainer._loader, trainer.create_optimizer_and_scheduler, trainer.train_step = loader, optimizer, step_observed
            evaluate = trainer.evaluate_stage
            def evaluate_observed(stage, **kw):
                assert stage == 0 and kw == {'split': 'val'}
                result = evaluate(stage, **kw)
                ids = result['question_ids'][task]
                val = ready['selection']['val'][task]['all']
                assert len(ids) == val['count'] and val['ids_sha256'] in (ids_digest(ids), ids_digest([int(v) for v in ids]) if dataset == 'vqav2' else '')
                trace.update(final_validation=val, final_score=result['scores'][task], epochs=epoch_records,
                             group_epoch_order=list(epoch_records), train_partition=ready['selection']['train'][task],
                             sampler=type(trainer.train_loader_cate.sampler).__name__)
                for key, rec in epoch_records.items():
                    rec['ordered_batches_sha256'] = stream[key].hexdigest()
                    rec['sampled_targets_sha256'] = targets[key].hexdigest()
                assert set(epoch_records) == {f'{g}:{e}' for g in ready['groups'] for e in range(3)}
                certified.dump(out / 'controls.json', trace)
                return result
            trainer.evaluate_stage = evaluate_observed
            return trainer
        entry.build_trainer = build
        return entry

    certified.ours_config, certified.ours_flags, certified.configure = profile, flags, configure
    sys.argv = ['run_ours_vlt5.py', '--protocol', dataset + '-standard', '--scope', 'full',
                '--readiness', str(readiness), '--mode', 'expand', '--lr', str(args.lr),
                '--eval-split', 'val', '--output', str(output)]
    certified.main()


if __name__ == '__main__':
    main()
