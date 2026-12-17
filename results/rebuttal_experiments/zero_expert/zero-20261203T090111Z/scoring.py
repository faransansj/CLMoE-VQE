"""Frozen CH composition evaluation. CLI: scoring.py ROOT > report.json."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path
from statistics import mean
import sys

EXPERTS = ('CW', 'TN', 'TC', 'DL', 'DB', 'DC', 'DO', 'CH')
TASKS = EXPERTS[1:]
FOLDS = tuple(f'G{i}' for i in range(5))
TAUS = (0.3, 0.5, 0.7, 0.85)
GAMMAS = (0.5, 1., 2., 4.)
MODES = ('base', 'top1', 'cal', 'oracle', 'mix', 'hard', 'soft')
TARGET = 'eligible validation Seen AP7; maximize, largest parameter on tie'
GAPS = {'route_native': ('oracle', 'cal'), 'route_mix': ('oracle', 'mix'),
        'adapter_gain': ('oracle', 'base'), 'hard_gain': ('hard', 'mix'), 'soft_gain': ('soft', 'mix')}


def soft_key(gamma):
    return f'soft_{gamma:g}'


@lru_cache(maxsize=1)
def _extra(native):
    return native.load_file(native.NEXTQA_ROOT / 'add_reference_answer_test.json')


@lru_cache(maxsize=65536)
def _wups(fn, answer, ref):
    return fn(answer, ref, 0)


def _normalize(s):
    return ' '.join(str(s).lower().split())


def sample(evaluator, *, bank, fold, split, task, group, question_id, probabilities, entropy, answers):
    """WUPS is the unrounded native per-question credit (0..1); EM is secondary.

    Use native normalization, additional-reference lookup and WUPS. Unlike calling
    evaluate_raw on singleton dictionaries this does not reload test references or
    start a tqdm progress bar for every candidate answer. DC/DB are not CC/CB.
    """
    p = list(map(float, probabilities)); h = float(entropy)
    if (len(p) != len(EXPERTS) or not all(0 <= v <= 1 for v in p)
            or not math.isclose(sum(p), 1, abs_tol=1e-5) or not 0 <= h <= 1):
        raise ValueError('Invalid router distribution or normalized entropy')
    native = sys.modules[type(evaluator).__module__]
    datum = evaluator.dataset.id2datum[question_id]
    if datum['type'] != task or task not in TASKS or fold not in FOLDS or group not in FOLDS:
        raise ValueError('Invalid official task/group')
    # Never consult test annotations during validation.
    refs = [datum['answer']]; extra = _extra(native) if split == 'test' else {}
    if datum['video'] in extra:
        refs.append(extra[datum['video']][datum['qid']])
    native_refs = [evaluator.remove_stop(r) for r in refs]
    em_refs = {_normalize(r) for r in refs}
    by_answer = {}
    for a in dict.fromkeys(answers.values()):
        normalized = a.replace('\n', ' ').replace('\t', ' ').strip()
        normalized = evaluator.remove_stop(evaluator.processDigitArticle(evaluator.processPunctuation(normalized)))
        wups = float(max(_wups(native.get_wups, normalized, r) for r in native_refs))
        if not 0 <= wups <= 1:
            raise ValueError('Invalid native WUPS')
        by_answer[a] = dict(answer=a, wups=wups, exact_match=_normalize(a) in em_refs)
    idx = p.index(max(p))
    return dict(bank=bank, fold=fold, split=split, group=group, panel='novel' if group == fold else 'seen',
                question_id=question_id, task=task, task_id=EXPERTS.index(task), probabilities=p, entropy=h,
                router_top1=idx, routing_correct=idx == EXPERTS.index(task), references=list(map(str, refs)),
                predictions={m:by_answer[a] for m,a in answers.items()})


def _hard(row, tau):
    return row['predictions']['base' if row['entropy'] > tau else 'mix']


def apply_hard(row, tau):
    row['fallback'] = row['entropy'] > tau
    row['predictions']['hard'] = _hard(row, tau)
    return row


def _parts(rows, split, panels):
    groups = defaultdict(list); seen = set(); identity = None
    for r in rows:
        fold, bank, task, group, q = (r[k] for k in ('fold','bank','task','group','question_id'))
        if identity is None:
            identity = bank,fold
        panel = 'novel' if group == fold else 'seen'
        if (identity != (bank,fold) or bank not in ('qv','qvo') or fold not in FOLDS or group not in FOLDS
                or task not in TASKS or r['panel'] != panel or panel not in panels or r['split'] != split or q in seen):
            raise ValueError(f'Wrong/duplicate {split} population: {q}')
        seen.add(q); groups[panel,task,group].append(r)
    if not identity:
        raise ValueError('Empty population')
    bank,fold = identity
    if set(groups) != {(p,t,g) for p in panels for t in TASKS for g in FOLDS if (p == 'novel') == (g == fold)}:
        raise ValueError('Incomplete official task/group population')
    return bank, fold, groups


def _panel(groups, panel, predict):
    totals = defaultdict(float); counts = defaultdict(int); db_em = 0.
    for (p,t,g), rows in groups.items():
        if p != panel:
            continue
        wups = 0.; hits = 0
        for r in rows:
            v = predict(r); wups += v['wups']; hits += v['exact_match']
        n = len(rows)
        # Match native evaluate_raw's floating-point operation order, then its
        # group-count weighted Seen aggregation (round per type, not per AP).
        value = wups / n * 100
        totals[t] += value * n if panel == 'seen' else value
        counts[t] += n
        if t == 'DB':
            db_em += hits
    vals = {t:round(totals[t]/counts[t], 2) if panel == 'seen' else totals[t] for t in TASKS}
    em = db_em / counts['DB'] * 100
    return dict(**vals, AP7=mean(vals.values()), AP6=mean(vals[t] for t in TASKS if t != 'DB'),
                DB_EM=round(em, 2) if panel == 'seen' else em)


def _diagnostics(groups, panel, tau):
    def stats(rows):
        n = high = correct = 0; delta = entropy = 0.
        for r in rows:
            n += 1; entropy += r['entropy']; correct += r['routing_correct']
            if r['entropy'] > tau:
                high += 1; pred = r['predictions']; delta += pred['base']['wups'] - pred['mix']['wups']
        return dict(n=n, fallback_n=high, fallback_rate=high/n, mean_entropy=entropy/n,
                    router_accuracy=correct/n, high_entropy_base_minus_mix_pp=delta/high*100 if high else None)
    return {label:stats(r for (p,t,g), rows in groups.items() if p == panel and (label == 'all' or t == label) for r in rows)
            for label in ('all', *TASKS)}


def select(val_rows):
    bank,fold,groups = _parts(val_rows, 'val', ('seen',))
    hard = [dict(tau=t, **_panel(groups,'seen',lambda r: _hard(r,t)),
                 entropy_diagnostics=_diagnostics(groups,'seen',t)) for t in TAUS]
    soft = [dict(gamma=g, **_panel(groups,'seen',lambda r:r['predictions'][soft_key(g)])) for g in GAMMAS]
    return dict(bank=bank, fold=fold, split='val', target=TARGET, hard_grid=hard, soft_grid=soft,
                tau=max(hard,key=lambda v:(v['AP7'],v['tau']))['tau'],
                gamma=max(soft,key=lambda v:(v['AP7'],v['gamma']))['gamma'])


def summarize(test_rows, lock):
    panels = ('novel','seen'); bank,fold,groups = _parts(test_rows,'test',panels)
    if (lock['bank'],lock['fold'],lock['target'],lock['split']) != (bank,fold,TARGET,'val'):
        raise ValueError('Wrong validation lock')
    scores = {p:{m:_panel(groups,p,lambda r:r['predictions'][m]) for m in MODES} for p in panels}
    gaps = {p:{k:{metric:s[a][metric]-s[b][metric] for metric in s[a]} for k,(a,b) in GAPS.items()}
            for p,s in scores.items()}
    return dict(bank=bank,fold=fold,stage='CH',seed=6666,expert_order=EXPERTS,selection=lock,scores=scores,gaps=gaps,
                diagnostics={p:_diagnostics(groups,p,lock['tau']) for p in panels})


def _mean_tree(nodes):
    if isinstance(nodes[0], dict):
        if any(n.keys() != nodes[0].keys() for n in nodes):
            raise ValueError('Inconsistent metric keys')
        return {k:_mean_tree([n[k] for n in nodes]) for k in nodes[0]}
    if not all(math.isfinite(n) for n in nodes):
        raise ValueError('Nonfinite reported metric')
    return mean(nodes)


def aggregate(root):
    folds = {}; macro = {}
    for bank in ('qv','qvo'):
        records = {}
        for f in FOLDS:
            r = json.loads((root/bank/f/'report.json').read_text())
            if (r['bank'],r['fold'],r['stage'],r['seed'],r['selection']['target']) != (bank,f,'CH',6666,TARGET):
                raise ValueError(f'Mismatched experiment {bank}/{f}')
            records[f] = r
        folds[bank] = records
        macro[bank] = {k:_mean_tree([r[k] for r in records.values()]) for k in ('scores','gaps')}
    return dict(folds=folds, equal_fold_mean=macro, units='WUPS/EM percent; differences in percentage points',
                interpretation='Five held-out groups at one seed. AP7 includes DB; inspect AP6 separately.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('root', type=Path)
    print(json.dumps(aggregate(parser.parse_args().root), indent=2, allow_nan=False))
