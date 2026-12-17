"""Open certified full02 banks and freeze blind native-validation predictions."""
import gzip
import json
from pathlib import Path


def _load(path):
    with path.open() as stream:
        return json.load(stream)


def open_bank(name, init, F, out):
    import torch
    import decode
    from run_bank import (OLD, WARM, authenticate_readiness, build_evaluator, require,
                          require_worker, runtime_report, sha256)

    require_worker()
    out.mkdir(parents=True, exist_ok=False)
    pins = _load(F / 'source-pins.json')[name]
    pair_path = F / 'pairs' / f'{name}.json'
    pair = _load(pair_path)
    attempt = F / 'attempts/full02' / name / init
    bank_path = attempt / 'bank.json'
    pair_sha, bank_sha = sha256(pair_path), sha256(bank_path)
    require(pair['complete'] and pair['attempt'] == 'full02' and pair['run_id'] == name and
            pair['source'][init]['bank_sha256'] == bank_sha, 'Certified test pair/bank differs')
    bank = _load(bank_path)
    require(bank['complete'] and bank['run_id'] == name and bank['init'] == init and
            bank['summary'] == pins[init], 'Certified test bank identity differs')
    require(sha256(Path(decode.__file__)) == bank['implementation_sha256']['decode.py'],
            'Paired decoder differs from certified decoder')

    summary_path = Path(pins[init]['path'])
    require(sha256(summary_path) == pins[init]['sha256'], 'Certified summary SHA differs')
    summary = _load(summary_path)
    src, = summary['runs']
    cfg = src['profile']
    source_root = OLD / 'a' if init == 'cold' else WARM
    run_dir = source_root / 'runs' / name
    require(summary['ok'] and src['ok'] and src['reload_exact'] and src['frozen_experts_unchanged'] and
            src['run'] == str(run_dir) and cfg['scope'] == 'full' and cfg['mode'] == 'expand',
            'Uncertified training bank')
    require(cfg == bank['profile'] == pair['profile'], 'Archived profile differs from training')
    tasks = cfg['tasks']
    require(len(bank['stages']) == len(tasks), 'Incomplete archived test stages')
    for i, (task, stage) in enumerate(zip(tasks, bank['stages'])):
        trace_path = attempt / f'decisions-{i:02d}.jsonl.gz'
        require(stage['stage'] == i and stage['task'] == task and stage['decisions'] == str(trace_path) and
                sha256(trace_path) == stage['decisions_sha256'], f'Archived test trace differs: {i}/{task}')

    ready_path = source_root / f"readiness-{cfg['dataset']}.json"
    ready_sha = sha256(ready_path)
    require(ready_sha == bank['readiness_sha256'], 'Archived readiness SHA differs')
    if init == 'warm':
        require(summary['pairing']['baseline_summary_sha256'] == pins['cold']['sha256'] and
                summary['pairing']['readiness_sha256'] == ready_sha, 'Warm/start control identity')
    ready = authenticate_readiness(ready_path)
    prov_path = run_dir / 'provenance.json'
    require(sha256(prov_path) == src['provenance_sha256'] == bank['provenance_sha256'],
            'Training provenance SHA differs')
    prov = _load(prov_path)
    require(prov['ok'] and prov['profile'] == cfg and prov['source_files_sha256'] == ready['files_sha256'] and
            prov['model_files_sha256'] == ready['model_files_sha256'], 'Readiness not identical to training')

    # Only the output destination changes. Never let native constructors write into the bank.
    argv = list(prov['native_train_argv'])
    index = argv.index('--output') + 1
    require(argv[index] == str(run_dir / 'snap'), 'Original output argument differs')
    argv[index] = str(out / 'scratch-snap')
    amp = torch.cuda.amp.autocast
    torch.cuda.amp.autocast = lambda *a, **kw: amp(*a, **{**kw, 'dtype': torch.bfloat16})
    trainer = build_evaluator(ready, {**prov, 'native_train_argv': argv}, out)
    runtime = runtime_report(ready, cfg)
    archived_argv = list(bank['argv'])
    index = archived_argv.index('--output') + 1
    require(archived_argv[index] == str(attempt / 'scratch-snap'), 'Archived output argument differs')
    archived_argv[index] = str(out / 'scratch-snap')
    require(runtime['argv'] == archived_argv and list(trainer.task_list) == tasks and
            trainer.is_composition == cfg['has_composition'] and not trainer.model.training and
            not trainer.model.config.classifier and not trainer.model.generation_config.do_sample and
            trainer.model.generation_config.to_dict() == bank['generation_config'],
            'Native model, arguments or generation configuration differs from test')

    final = len(tasks) - 1
    ck = run_dir / 'snap' / f'ours_stage_{final:02d}_{tasks[final]}.pth'
    wanted, = [x['sha256'] for x in src['checkpoint_hashes'] if x['path'] == str(ck)]
    require(sha256(ck) == wanted == bank['stages'][final]['checkpoint_sha256'],
            'Final stage checkpoint SHA differs')
    meta = trainer.load_stage(ck)
    require(meta['idx'] == final and trainer.bank.num_experts == final + 1, 'Wrong final stage reconstruction')
    return trainer, ready, bank, pair_sha, bank_sha


def validation_loaders(trainer, ready, bank):
    """Yield the native scoring population, keeping only one task's loaders at a time."""
    from run_bank import require

    cfg = bank['profile']
    tasks = cfg['tasks']
    selection = ready['selection']['val']
    require(list(trainer.task_list) == tasks and set(selection) == set(tasks),
            'Unexpected validation task coverage')
    composition = cfg['has_composition']
    require(trainer.is_composition == composition and
            (cfg['fold'] in ready['groups'] if composition else cfg['fold'] is None),
            'Unexpected validation fold')
    for index, task in enumerate(tasks):
        if composition:
            loaders = trainer._loader(task, 'val', grouped=True)
            require(set(loaders) == set(selection[task]['groups']) == set(ready['groups']),
                    f'Incomplete native validation groups: {task}')
        else:
            loaders = {None: trainer._loader(task, 'val', grouped=False)}
        for group, loader in loaders.items():
            if composition and index > 0 and group == cfg['fold']:
                continue
            expected = selection[task]['all'] if group is None else selection[task]['groups'][group]
            require(len(loader.dataset) == expected['count'] > 0, f'Validation size differs: {task}/{group}')
            yield task, group, loader


def freeze_validation(trainer, ready, bank, out):
    from decode import paired_batch
    from run_bank import require, tensor_versions
    from scot_protocol import ids_digest

    versions = tensor_versions(trainer)
    mode = trainer.bank.mode, trainer.bank.active
    with gzip.open(out / 'val-decisions.jsonl.gz', 'xt', compresslevel=1) as stream:
        for task, group, loader in validation_loaders(trainer, ready, bank):
            records = []
            for batch in loader:
                decisions = paired_batch(trainer.model, trainer.bank, trainer.router,
                                         {k: batch[k] for k in ('input_ids', 'boxes', 'vis_feats')})
                ids = batch['question_ids']
                require(len(ids) == len(decisions), 'Incomplete blind validation decisions')
                records.extend([q, *d] for q, d in zip(ids, decisions))
            ids = [row[0] for row in records]
            row = ready['selection']['val'][task]
            expected = row['all'] if group is None else row['groups'][group]
            require(len(ids) == expected['count'] and
                    (ids_digest(ids) == expected['ids_sha256'] or
                     ids_digest(list(map(str, ids))) == expected['ids_sha256']),
                    f'Ordered native validation ID coverage differs: {task}/{group}')
            stream.write(json.dumps([task, group, records], separators=(',', ':'), allow_nan=False) + '\n')
    require(tensor_versions(trainer) == versions and (trainer.bank.mode, trainer.bank.active) == mode,
            'Validation prediction changed model parameters/selection')
