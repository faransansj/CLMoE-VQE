"""Fail closed on full native stage/ID coverage, historical parity and matched bank populations."""
import hashlib
import json
from pathlib import Path
import sys

OLD = Path('/scratch2/faransansj/ours-campaign-20261112/repo')
sys.path.insert(0, str(OLD))
from ours_core.metrics import ap_forget_bwt_max

SIX = ('q_location','q_count','q_action','q_color','q_type','q_subcategory')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(Path(path).read_text())


def publish(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False); f.write('\n')


def metric_curve(matrix, tasks, subset, dataset):
    kept = tasks if subset == 'all' else tasks[1:]
    curve = []
    for stage in tasks:
        if stage not in kept:
            need(not matrix[stage], 'Task zero cannot enter composition metric'); curve.append(None); continue
        seen = kept[:kept.index(stage)+1]
        prefix = {t:matrix[t] for t in seen}
        m = ap_forget_bwt_max(prefix, seen)
        m['acquisition'] = sum(matrix[t][t] for t in seen)/len(seen)
        m['n_tasks'] = len(seen); curve.append(m)
    final = dict(curve[-1]); final['per_task_BWT'] = {t:matrix[kept[-1]][t]-matrix[t][t] for t in kept[:-1]}
    if subset != 'all' and dataset == 'vqav2':
        final['supplementary_6type_AP'] = sum(matrix[kept[-1]][t] for t in SIX)/len(SIX)
    return final, curve


def pair(root, attempt, name):
    pins = read(root/'source-pins.json')[name]
    cells = {}; anchors = {}; ordered = []
    profile = None
    for init, hard, adaptive in [('cold','base','top2'),('warm','warm','both')]:
        p = root/'attempts'/attempt/name/init/'bank.json'; bank = read(p)
        need(bank['complete'] is True and bank['run_id'] == name and bank['init'] == init, 'Invalid bank identity')
        source = Path(pins[init]['path'])
        need(bank['summary'] == pins[init] and sha(source) == pins[init]['sha256'], 'Bank source summary changed')
        src, = read(source)['runs']; cfg = src['profile']; tasks = cfg['tasks']
        need(cfg == bank['profile'] and (profile is None or profile == cfg) and src['provenance_sha256'] == bank['provenance_sha256'], 'Profile/certificate differs')
        profile = cfg; labels = ['all','novel','seen'] if cfg['has_composition'] else ['all']
        coverage = []; rows = bank['stages']; need(len(rows) == len(tasks), 'Incomplete stage rows')
        need(sha(p.parent/'frozen.json') == bank['frozen_sha256'], 'Changed frozen checkpoint manifest')
        frozen = read(p.parent/'frozen.json')['stages']
        for i, row in enumerate(rows):
            task = tasks[i]; checkpoint = Path(src['run'])/'snap'/f'ours_stage_{i:02d}_{task}.pth'
            ck, = [x for x in src['checkpoint_hashes'] if x['path'] == str(checkpoint)]
            need(row['stage'] == i and row['task'] == task and row['checkpoint_sha256'] == ck['sha256'] and row['ordered_hard_matches_training'] is True, 'Stage native parity/checkpoint differs')
            need(all(row[k] == v for k,v in frozen[i].items()) and sha(row['decisions']) == row['decisions_sha256'], 'Decisions changed after freezing')
            need(set(row['hard']) == set(row['adaptive']) == set(row['mean']) == set(labels), 'Missing native subset')
            counts = {s:0 for s in labels}
            for part in row['parts']:
                counts[part['subset']] += part['n']
            for label in labels:
                need(row['hard'][label] == src['matrices']['test'][label][task], 'Uncertified native submatrix')
                for key in ('hard','adaptive','mean'):
                    need(list(row[key][label]) == list(row['hard'][label]), 'Incomplete submatrix')
                    ctr = row['routing'][key][label]
                    need(0 <= ctr['switched'] <= ctr['second_evaluated'] <= ctr['second_physically_generated'] <= ctr['n'] == counts[label] and
                         len(ctr['selected_counts']) == i+1 and sum(ctr['selected_counts']) == ctr['n'], 'Invalid routing counters')
                    if i == 0:
                        need(ctr['second_evaluated'] == 0 and row[key][label] == row['hard'][label], 'Single expert control failed')
            coverage.append([(k['task'],k['group'],k['n'],k['ids_sha256']) for k in row['parts']])
        ordered.append(coverage)
        anchors[init] = {'bank_path':str(p),'bank_sha256':sha(p),'summary':pins[init],'provenance_sha256':src['provenance_sha256'],'job':bank['job'],
                         'stages':[{k:r[k] for k in ('stage','task','checkpoint_sha256','decisions_sha256','score_hashes')} for r in rows]}
        anchors[init]['sum_mean_disagreement'] = rows[-1]['sum_mean_disagreement']
        for cell,key in [(hard,'hard'),(adaptive,'adaptive'),(adaptive+'_mean','mean')]:
            matrices = {s:{r['task']:r[key][s] for r in rows} for s in labels}
            metrics = {}; curves = {}
            for s, matrix in matrices.items():
                metrics[s], curves[s] = metric_curve(matrix,tasks,s,cfg['dataset'])
                if key == 'hard':
                    need(all(metrics[s][k] == v for k,v in src['metrics']['test'][s].items()), 'Native CL metrics differ')
            routing = [r['routing'][key] for r in rows]
            cells[cell] = {'metrics':metrics,'matrices':matrices,'curves':curves,'routing_by_stage':routing,'routing_final':routing[-1]['all']}
    need(ordered[0] == ordered[1], 'Cross-bank ordered native population differs')
    obj = {'complete':True,'run_id':name,'profile':profile,'cells':cells,'source':anchors,'paired_order_sha256':hashlib.sha256(json.dumps(ordered[0],separators=(',',':')).encode()).hexdigest(),'attempt':attempt}
    publish(root/'pairs'/(name+'.json'),obj)
    print('A_PAIR_COMPLETE',name,flush=True)


if __name__ == '__main__':
    pair(Path(sys.argv[1]),*sys.argv[2:])
