"""CPU-only evidence checks; never restores weights, generates answers, or submits a job."""
import argparse
import ast
import csv
import gzip
import json
import math
from pathlib import Path

from bank import ART, NAME, PAPER, ROOT, RULES, SIZES, WARM, digest, read, require, rule_values, sha, stage_file


def archive():
    for p in Path(__file__).resolve().parent.glob('*.py'):
        ast.parse(p.read_bytes(), str(p))
    catalog = read(PAPER/'configs/warm_banks.json')
    for ds, name in NAME.items():
        ready = read(WARM/f'readiness-{ds}.json.gz'); tasks = ready['tasks']
        pin, = [r for r in catalog if r['run'] == name]
        calfile = ROOT/pin['calibration']; cal = read(calfile); rule_values(cal['val']['chosen'])
        require(cal['complete'] and sha(calfile) == pin['calibration_sha256'] and cal['val']['chosen'] == pin['val_rule']
                and len(cal['val']['grid']) == len(RULES) == 85, 'Changed retrospective evidence')
        testbank = ART/'factorial-20261123/a/attempts/full02'/name/'warm/bank.json'
        tb = read(testbank); require(sha(testbank) == cal['test_bank_sha256'], 'Changed test bank')
        test_ids = {str(q) for t in tasks for q in ready['selection']['test'][t]['all']['ids']}
        valfile = calfile.parent/'val-decisions.jsonl.gz'; require(sha(valfile) == cal['val']['decisions_sha256'], 'Wrong validation trace')
        with gzip.open(valfile, 'rt') as f:
            seen = set()
            for task in tasks:
                label, group, rows = json.loads(next(f)); ids = [r[0] for r in rows]; txt = list(map(str, ids)); need = ready['selection']['val'][task]['all']
                require(label == task and group is None and len(ids) == need['count'] and need['ids_sha256'] in (digest(ids),digest(txt))
                        and seen.isdisjoint(txt) and test_ids.isdisjoint(txt), 'Archived validation isolation/coverage differs')
                seen.update(txt)
            require(not f.read(1), 'Extra validation blocks')
        require((len(tasks), len(seen), len(test_ids)) == SIZES[ds], 'Unexpected full split cardinalities')
        missing = []
        for i,t in enumerate(tasks):
            s = tb['stages'][i]; require(s['task'] == t and sha(testbank.parent/Path(s['decisions']).name) == s['decisions_sha256'],
                                        'Changed/missing archived test decisions')
            name_i = stage_file(i,t); h, = [x['sha256'] for x in pin['checkpoint_hashes'] if Path(x['path']).name == name_i]
            require(s['checkpoint_sha256'] == h, 'Stage trace and checkpoint differ')
            p = WARM/'runs'/name/'snap'/name_i
            if p.is_file():
                require(sha(p) == h, 'Changed checkpoint: '+str(p))
            else:
                missing.append(name_i)
        print(json.dumps(dict(dataset=ds, phase='archive-inputs-only', final_validation_ids=len(seen), test_ids=len(test_ids),
                              staged_test_traces=len(tasks), retrospective_rule=pin['val_rule']['rule'],
                              missing_local_checkpoints=missing, stored_causal_selections=False)))


def receipt(directory):
    data = read(directory/'summary.json'); ds = data['dataset']; tasks = data['tasks']; n_tasks, _, test_n = SIZES[ds]
    require(data['complete'] and data['device']['gpu'] == 'NVIDIA L40S' and len(tasks) == n_tasks, 'Incomplete or wrong GPU')
    if data['phase'] == '4a':
        m = data['matrices']; require(set(m) == {'online','retrospective','published_rule'}, 'Missing policies')
        for i,t in enumerate(tasks):
            stage = data['stage_files'][i]; lock = read(directory/stage['selection'])
            require(sha(directory/stage['selection']) == stage['selection_sha256'] and lock['tasks'] == tasks[:i+1] and
                    lock['stage'] == i and lock['split'] == 'val' and len(lock['grid']) == 85 and
                    sha(directory/f'val-decisions-{i:02d}.jsonl.gz') == lock['val_trace_sha256'] and
                    sha(directory/stage['test_trace']) == stage['test_trace_sha256'], 'Broken stage evidence')
            pred_n = 0
            with gzip.open(directory/f'predictions-{i:02d}.jsonl.gz','rt') as f:
                for line in f:
                    r = json.loads(line); require(r['stage'] == i and r['task'] in tasks[:i+1] and set(r['predictions']) == set(m), 'Invalid prediction')
                    pred_n += 1
            with (directory/'stage-scores.csv').open() as f:
                rows = [r for r in csv.DictReader(f) if int(r['stage']) == i and r['policy'] == 'online']
            require([r['task'] for r in rows] == tasks[:i+1] and pred_n == sum(int(r['n']) for r in rows), 'Incomplete stage raw outputs')
            for p, mat in m.items():
                require(list(mat[t]) == tasks[:i+1], 'Incomplete matrix')
                old = tasks[:i]; prefix = tasks[:i+1]
                metrics = dict(AP=sum(mat[t].values())/(i+1), acquisition=sum(mat[u][u] for u in prefix)/(i+1),
                               BWT=sum(mat[t][u]-mat[u][u] for u in old)/i if i else 0,
                               Forget=sum(max(mat[v][u] for v in old[j:])-mat[t][u] for j,u in enumerate(old))/i if i else 0)
                require(all(math.isclose(data['curves'][p][i][k], v, abs_tol=1e-10) for k,v in metrics.items()), 'Wrong prefix metrics')
        require(m['online'][tasks[-1]] == m['retrospective'][tasks[-1]], 'Unexpected final divergence')
    elif data['phase'] == '4b':
        policy = {'top1','calibrated'}; require({r['policy'] for r in data['rows']} == policy, 'Missing policies')
        seen = {t:set() for t in tasks}; ids = {t:[] for t in tasks}
        with gzip.open(directory/'full-predictions.jsonl.gz','rt') as f:
            for line in f:
                r = json.loads(line); t = r['task']; q = str(r['question_id'])
                require(r['stage'] == n_tasks-1 and q not in seen[t] and policy <= r.keys(), 'Invalid full prediction')
                seen[t].add(q); ids[t].append(q)
        require(sum(map(len, seen.values())) == test_n and data['timed_question_ids'] == {t:q[:100] for t,q in ids.items()}, 'Wrong cohorts')
        with (directory/'full-batches.csv').open() as f:
            full = list(csv.DictReader(f))
        for row in data['rows']:
            p = row['policy']; records = [r for r in data['timed_batch_records'] if r['policy'] == p]
            secs = sum(r['seconds'] for r in records); n = sum(r['n'] for r in records)
            require({(r['task'],r['repetition']) for r in records} == {(t,i) for t in tasks for i in (1,2,3)} and
                    len(records) == 3*n_tasks and all(r['n'] == 100 and r['seconds'] > 0 for r in records) and
                    math.isclose(row['ms_per_question'], 1000*secs/n) and math.isclose(row['questions_per_second'], n/secs), 'Wrong timing aggregation')
            batches = [r for r in full if r['policy']==p]
            require(row['full_questions'] == sum(int(r['n']) for r in batches) == test_n and
                    row['full_second_calls'] == sum(int(r['second_calls']) for r in batches) and
                    0 <= row['full_second_calls'] <= (test_n if p == 'calibrated' else 0), 'Invalid full-test calls')
    else:
        raise ValueError('Unknown receipt phase')
    print(json.dumps(dict(verified=str(directory), phase=data['phase'], dataset=ds, evaluation_gpu=data['device']['gpu'],
                          training_gpu=data['training_gpu'], seed=data['seed'], lr=data['learning_rate'], scorer=data['scorer'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True); g.add_argument('--archive',action='store_true'); g.add_argument('--receipt',type=Path)
    args = p.parse_args()
    archive() if args.archive else receipt(args.receipt)
