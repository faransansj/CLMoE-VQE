"""Run only the authorized full-stream warm NExT-QA 1e-3 profile; no shared edits."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

SCRATCH = Path('/scratch2/faransansj')
TOOLS = SCRATCH / 'ours-campaign-20261112/repo/scripts/yonsei_dc1/ours'
READY = SCRATCH / 'ours-improvements-20261120/a/readiness-nextqa.json'
TASKS = 'CW TN TC DL DB DC DO CH'.split()
sys.path.insert(0, str(TOOLS))
import run_ours_vlt5 as certified


def main():
    root = Path.cwd().resolve()
    assert root.parent == SCRATCH and root.name.startswith('full-warm-lr1e3-')
    out = root / 'runs/A-NQA-STD'
    assert certified.sha256(READY) == '180e58bdeca700ccec15ef6790ece49d0e001b0f2321d9951336b26346ee00eb'
    assert certified.sha256(TOOLS / 'run_ours_vlt5.py') == '5e1e242208e6b4b490dc970fcb20f16527431a97e530e50b93bb8ea7e2d1da73'
    assert certified.sha256(TOOLS / 'ours_protocol.py') == '5fcb607ff1833beb834aa875600df317b49e53e91ad952cc3f587978679653e7'
    native_config, native_configure = certified.ours_config, certified.configure
    def profile(ready, protocol, fold, scope, lr, mode, split):
        assert (protocol, fold, scope, lr, mode, split) == ('nextqa-standard', None, 'full', .001, 'expand', 'test')
        cfg = native_config(ready, protocol, fold, scope, .0001, mode, split)
        assert cfg['tasks'] == TASKS and cfg['seed'] == 10 and not cfg['memory'] and not cfg['has_composition']
        return dict(cfg, lr=lr)

    def configure(ready, output):
        native_configure(ready, output)
        # Native modules bind autocast at import. Defer instrumentation until after
        # the certified runner installs its BF16 override, exactly as in 2917089.
        certified.importlib = SimpleNamespace(import_module=lambda name: instrument(name, ready))

    def instrument(name, ready):
        assert name == 'nextqa_ours'
        entry = importlib.import_module(name)
        native_build = entry.build_trainer
        def build(*args, **kwargs):
            trainer = native_build(*args, **kwargs)
            loader, opt, step, evaluate = (trainer._loader, trainer.create_optimizer_and_scheduler,
                                           trainer.train_step, trainer.evaluate_stage)
            group_by_loader, schedules, epochs, ids, targets = {}, {}, {}, {}, {}
            def observe_loader(task, split, *, grouped):
                result = loader(task, split, grouped=grouped)
                if split == 'train':
                    assert grouped and set(result) == set(ready['groups'])
                    for group, ld in result.items():
                        assert len(ld.dataset) == ready['selection']['train'][task]['groups'][group]['count']
                        group_by_loader[id(ld)] = (task, group)
                return result
            def observe_opt(*a, **kw):
                optimizer, scheduler = opt(*a, **kw)
                tg = ':'.join(group_by_loader[id(trainer.train_loader_cate)])
                assert tg not in schedules and all(rate == .001 for rate in scheduler.base_lrs)
                trace = schedules[tg] = []
                optimizer.register_step_pre_hook(lambda *unused: trace.append([g['lr'] for g in optimizer.param_groups]))
                return optimizer, scheduler
            def observe_step(batch, *a, **kw):
                task, group = group_by_loader[id(trainer.train_loader_cate)]
                key = f'{task}:{group}:{trainer.train_loader_cate.sampler.epoch}'
                if key not in epochs:
                    epochs[key] = {'rows': 0, 'batches': 0}
                    ids[key], targets[key] = hashlib.sha256(), hashlib.sha256()
                qids = list(map(str, batch['question_ids']))
                ids[key].update(json.dumps(qids, separators=(',', ':')).encode() + b'\n')
                for field in ('target_ids', 'scores'):
                    if field in batch and hasattr(batch[field], 'numpy'):
                        targets[key].update(batch[field].contiguous().numpy().tobytes())
                epochs[key]['rows'] += len(qids)
                epochs[key]['batches'] += 1
                return step(batch, *a, **kw)
            def observe_eval(stage, **kw):
                result = evaluate(stage, **kw)
                if stage == len(TASKS)-1:
                    for key, rec in epochs.items():
                        rec.update(ordered_batches_sha256=ids[key].hexdigest(), sampled_targets_sha256=targets[key].hexdigest())
                    certified.dump(out / 'controls.json', {'job': os.environ['SLURM_JOB_ID'], 'ordered_epochs': list(epochs),
                                   'epochs': epochs, 'optimizer_used_lrs': schedules, 'selection': ready['selection']['train']})
                return result
            trainer._loader, trainer.create_optimizer_and_scheduler = observe_loader, observe_opt
            trainer.train_step, trainer.evaluate_stage = observe_step, observe_eval
            return trainer
        entry.build_trainer = build
        return entry
    certified.ours_config, certified.configure = profile, configure
    sys.argv = [str(TOOLS / 'run_ours_vlt5.py'), '--readiness', str(READY), '--protocol', 'nextqa-standard',
                '--mode', 'expand', '--scope', 'full', '--lr', '0.001', '--eval-split', 'test', '--output', str(out)]
    certified.main()


if __name__ == '__main__':
    main()
