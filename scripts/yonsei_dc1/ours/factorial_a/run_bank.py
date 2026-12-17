"""Replay one certified Protocol A bank. Freeze every decision before consulting native scorers."""
import collections
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch

from decode import paired_batch

OLD = Path('/scratch2/faransansj/ours-campaign-20261112')
WARM = Path('/scratch2/faransansj/ours-improvements-20261120/a')
TOOLS = OLD / 'repo/scripts/yonsei_dc1/ours'
sys.path.insert(0, str(TOOLS))
from ours_protocol import authenticate_readiness, require, selected_ids, sha256
from reload_ours_vlt5 import build_evaluator
from run_ours_vlt5 import dump, runtime_report
from run_scot_initialization_control import require_worker


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def tensor_versions(trainer):
    return [(id(x), x._version) for x in trainer.model.parameters()]


def loader_groups(t, stage):
    for task in t.task_list[:stage + 1]:
        key = ('test', task)
        if key not in t._eval_loaders:
            t._eval_loaders[key] = t._loader(task, 'test', grouped=False)
        yield task, None, t._eval_loaders[key]
        if t.is_composition and task != t.task_list[0]:
            if key not in t._eval_group_loaders:
                t._eval_group_loaders[key] = t._loader(task, 'test', grouped=True)
            for group, loader in t._eval_group_loaders[key].items():
                yield task, group, loader


def run(root, attempt, name, init):
    require_worker()
    out = root / 'attempts' / attempt / name / init
    out.mkdir(parents=True, exist_ok=False)
    pins = json.loads((root / 'source-pins.json').read_text())[name]
    summary_path = Path(pins[init]['path'])
    require(sha256(summary_path) == pins[init]['sha256'], 'Certified summary SHA differs')
    summary = json.loads(summary_path.read_text()); src, = summary['runs']
    cfg = src['profile']; source_root = OLD / 'a' if init == 'cold' else WARM
    run_dir = source_root / 'runs' / name
    require(summary['ok'] and src['ok'] and src['reload_exact'] and src['frozen_experts_unchanged'] and
            src['run'] == str(run_dir) and cfg['scope'] == 'full' and cfg['mode'] == 'expand', 'Uncertified training bank')
    ready_path = source_root / ('readiness-' + cfg['dataset'] + '.json')
    if init == 'warm':
        require(summary['pairing']['baseline_summary_sha256'] == pins['cold']['sha256'] and
                summary['pairing']['readiness_sha256'] == sha256(ready_path), 'Warm/start control identity')
    ready = authenticate_readiness(ready_path)
    prov_path = run_dir / 'provenance.json'
    require(sha256(prov_path) == src['provenance_sha256'], 'Training provenance SHA differs')
    prov = json.loads(prov_path.read_text())
    require(prov['ok'] and prov['profile'] == cfg and prov['source_files_sha256'] == ready['files_sha256'] and
            prov['model_files_sha256'] == ready['model_files_sha256'], 'Readiness not identical to training')
    # Native constructors may mkdir the training output. Redirect only the output flag.
    argv = list(prov['native_train_argv']); pos = argv.index('--output') + 1
    require(argv[pos] == str(run_dir / 'snap'), 'Original output argument differs')
    argv[pos] = str(out / 'scratch-snap')
    amp = torch.cuda.amp.autocast
    torch.cuda.amp.autocast = lambda *a, **kw: amp(*a, **{**kw, 'dtype': torch.bfloat16})
    t = build_evaluator(ready, {**prov, 'native_train_argv': argv}, out)
    report = runtime_report(ready, cfg)
    require(list(t.task_list) == cfg['tasks'] and not t.model.training and not t.model.config.classifier and
            not t.model.generation_config.do_sample, 'Unexpected native model or generation configuration')
    report.update(run_id=name, init=init, summary=pins[init], provenance_sha256=src['provenance_sha256'],
                  generation_config=t.model.generation_config.to_dict(), native_test_step_extra_kwargs={},
                  readiness_sha256=sha256(ready_path), implementation_sha256={p.name:sha256(p) for p in Path(__file__).resolve().parent.glob('*.py')},
                  decisions_format=['question_id','first','answer1','r1','logp1','second','r2','logp2','answer2','chosen_sum','ids1','token_logp1','ids2','token_logp2','chosen_mean','needs_second_mean'],
                  stages=[], job=os.environ['SLURM_JOB_ID'], node=os.uname().nodename)
    if os.environ.get('A_NATIVE_PARITY_ONLY') == '1':
        from parity import gate
        return gate(t, cfg, prov, src, out, report, run_dir, ready)
    diagnostic = os.environ.get('A_SCORED_PATH_GATE') == '1'
    for stage, task in enumerate(t.task_list):
        if diagnostic and stage != 1:
            continue
        ck = run_dir / 'snap' / f'ours_stage_{stage:02d}_{task}.pth'
        wanted, = [x['sha256'] for x in src['checkpoint_hashes'] if x['path'] == str(ck)]
        require(sha256(ck) == wanted, 'Stage checkpoint SHA differs')
        meta = t.load_stage(ck)
        require(meta['idx'] == stage and t.bank.num_experts == stage + 1, 'Wrong stage reconstruction')
        versions = tensor_versions(t); mode = (t.bank.mode, t.bank.active)
        raw = out / f'decisions-{stage:02d}.jsonl.gz'
        with gzip.open(raw, 'xt', compresslevel=1) as f:
            for task_name, group, loader in loader_groups(t, stage):
                records = []
                expected = selected_ids(ready, task_name, 'all', cfg['fold'], cfg['scope'], group=group)
                for batch in loader:
                    decision = paired_batch(t.model, t.bank, t.router, {k:batch[k] for k in ('input_ids','boxes','vis_feats')})
                    ids = batch['question_ids']
                    require(len(ids) == len(decision), 'Incomplete blind decisions')
                    records.extend([[qid, *d] for qid,d in zip(ids, decision)])
                observed = [str(row[0]) for row in records]
                require(observed == list(map(str, expected)) and len(observed) == len(loader.dataset),
                        f'Ordered native ID coverage differs: {stage}/{task_name}/{group}')
                f.write(json.dumps([task_name,group,records], separators=(',', ':'), allow_nan=False) + '\n')
        require(tensor_versions(t) == versions and (t.bank.mode,t.bank.active) == mode, 'Prediction changed model parameters/selection')
        report['stages'].append({'stage':stage,'task':task,'checkpoint_sha256':wanted,'decisions':str(raw),'decisions_sha256':sha256(raw)})
        print('A_DECISIONS_FROZEN', name, init, stage, flush=True)
    dump(out / 'frozen.json', {'stages':report['stages'],'job':report['job'],'frozen_at':time.time()})
    # Only here, after the full trajectory is fixed, use native annotation scorers.
    for proof in report['stages']:
        stage = proof['stage']
        history, = [x['result'] for x in prov['evaluation_rows'] if x['args'] == [stage] and x['kwargs'].get('split','test') == 'test']
        labels = ['all','novel','seen'] if cfg['has_composition'] else ['all']
        scores = [{label:{} for label in labels} for _ in range(3)]
        stats = [{label:{'n':0,'second_evaluated':0,'second_physically_generated':0,'switched':0,
                         'selected_counts':[0]*(stage+1)} for label in labels} for _ in range(3)]
        disagreement = {label:{'different_expert':0,'different_answer':0,'by_candidate_lengths':{}} for label in labels}
        parts = []; weighted = [{},{},{}]; union = {}
        with gzip.open(proof['decisions'],'rt') as f:
            for task, group, loader in loader_groups(t, stage):
                expected_task, expected_group, records = json.loads(next(f))
                require((expected_task,expected_group) == (task,group), 'Decision stream order changed')
                subset = 'all' if group is None else ('novel' if group == cfg['fold'] else 'seen')
                hard, adaptive, mean, experts1, experts2, experts_m = {}, {}, {}, [], [], []
                for q,e,a,r,l,e2,r2,l2,a2,chosen,y1,lp1,y2,lp2,chosen_m,need_m in records:
                    require(q not in hard and len(y1) == len(lp1) > 0, 'Invalid ordered decision')
                    hard[q] = a; adaptive[q] = a if chosen == e else a2
                    mean[q] = a if chosen_m == e else a2
                    experts1.append(e); experts2.append(chosen); experts_m.append(chosen_m)
                    for k,(choice,used) in enumerate([(e,False),(chosen,l2 is not None),(chosen_m,need_m)]):
                        counts = stats[k][subset]; counts['n'] += 1
                        counts['second_evaluated'] += used; counts['switched'] += choice != e
                        counts['second_physically_generated'] += (k != 0 and l2 is not None)
                        counts['selected_counts'][choice] += 1
                    if chosen != chosen_m:
                        d = disagreement[subset]; d['different_expert'] += 1; d['different_answer'] += adaptive[q] != mean[q]
                        key = f'{len(y1)},{len(y2)}'
                        by_len = d['by_candidate_lengths'].setdefault(key,{'expert':0,'answer':0})
                        by_len['expert'] += 1; by_len['answer'] += adaptive[q] != mean[q]
                if group is None:
                    ids = list(map(str, hard))
                    require(ids == history['question_ids'][task] and
                            dict(collections.Counter(map(str,experts1))) == history['routing'][task], 'Historical native ordering/routing mismatch')
                    union.update({str(q):v for q,v in hard.items()})
                vals = [float(loader.evaluator.evaluate_raw(pred)['overall']) for pred in [hard,adaptive,mean]]
                require(all(map(math.isfinite,vals)), 'Nonfinite native metric')
                for k, value in enumerate(vals):
                    if subset == 'seen':
                        w = weighted[k].setdefault(task,[0.,0]); w[0] += value*len(records); w[1] += len(records)
                    else:
                        scores[k][subset][task] = value
                parts.append({'task':task,'group':group,'subset':subset,'n':len(hard),'ids_sha256':digest(list(map(str,hard))),
                              'answers_sha256':[digest(list(x.values())) for x in (hard,adaptive,mean)],
                              'ordered_experts_sha256':[digest(x) for x in (experts1,experts2,experts_m)],'scores':vals})
            require(not f.read(), 'Extra decisions outside native evaluator')
        for k in range(3):
            for task, (total,n) in weighted[k].items():
                scores[k]['seen'][task] = round(total/n,2)
        require(list(union.items()) == list(history['predictions'].items()), 'Historical native ordered answers differ')
        for label,key in zip(labels,('scores','scores_comp','scores_noncomp')):
            require(scores[0][label] == history[key] == src['matrices']['test'][label][proof['task']],
                    f'Historical native matrix differs: {stage}/{label}')
        require(stage or scores[0] == scores[1] == scores[2], 'Stage zero is not a one-expert control')
        proof.update(hard=scores[0], adaptive=scores[1], mean=scores[2], routing={'hard':stats[0],'adaptive':stats[1],'mean':stats[2]},
                     sum_mean_disagreement=disagreement, parts=parts,
                     ordered_hard_matches_training=True, score_hashes=list(map(digest,scores)))
        print('A_NATIVE_STAGE_PARITY', name, init, stage, flush=True)
    report.update(complete=not diagnostic, ended_at=time.time(), frozen_sha256=sha256(out / 'frozen.json'))
    if diagnostic:
        require(len(report['stages']) == 1 and report['stages'][0]['routing']['adaptive']['all']['second_evaluated'] > 0,
                'Scored native gate never generated a runner')
        report.update(diagnostic_only=True, scored_path_pass=True)
        dump(out / 'scored-gate.json',report)
        print('A_SCORED_PATH_PASS',name,init,flush=True)
    else:
        dump(out / 'bank.json', report)
        print('A_BANK_COMPLETE', name, init, flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve(strict=True), *sys.argv[2:])
