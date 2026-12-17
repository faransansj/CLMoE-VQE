"""Final-score sensitivity only. Pass the SCoT public standard strict-reload predictions directory."""
import csv
import gzip
import io
import json
import sys
import tarfile
from pathlib import Path
from statistics import mean

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parents[1]
ART = ROOT / 'artifacts/yonsei-dc1'
sys.path.insert(0, str(ROOT / 'scripts/yonsei_dc1/ours/topk_calib'))
from calibrate import DecisionEngine, require, sha

TYPES = ('DC', 'DB')


def annotations():
    with tarfile.open(ART / 'scot-remaining/next-oe-a83f8f5.tar.gz') as tar:
        def member(name):
            path, = [p for p in tar.getnames() if p.endswith('/dataset/nextqa/' + name)]
            return tar.extractfile(path)
        extra = json.load(member('add_reference_answer_test.json'))
        refs = {t: {} for t in TYPES}
        for row in csv.DictReader(io.TextIOWrapper(member('test.csv'), encoding='utf-8')):
            t, v, q = (row[k] for k in ('type', 'video', 'qid'))
            if t in refs:
                key = v + '_' + q
                require(key not in refs[t], 'Duplicate reference: ' + key)
                refs[t][key] = {normalize(a) for a in (row['answer'], extra.get(v, {}).get(q)) if a is not None}
        return refs


def normalize(s):
    return ' '.join(s.strip().lower().split())


def result(method, run, subset, native, predictions, refs):
    exact = native.copy()
    row = dict(method=method, run=run, subset=subset)
    for task in TYPES:
        chosen = predictions[task]
        hits = sum(normalize(ans) in refs[task][qid] for qid, ans in chosen.items())
        exact[task] = 100 * hits / len(chosen)
        row.update({task+'_n': len(chosen), task+'_hits': hits, task+'_native': native[task], task+'_exact': exact[task]})
    row.update(AP_native=mean(native.values()), AP_exact=mean(exact.values()))
    return row


def ours(run, refs):
    bankdir = ART / 'factorial-20261123/a/attempts/full02' / run / 'warm'
    bankpath = bankdir / 'bank.json'
    cal = json.loads((ART / 'topk-calib-20261123/banks' / run / 'warm/calib.json').read_bytes())
    bank = json.loads(bankpath.read_bytes())
    require(cal['complete'] and sha(bankpath) == cal['test_bank_sha256'], 'Wrong calibrated bank')
    last = bank['stages'][-1]
    trace = bankdir / Path(last['decisions']).name
    require(last['task'] == 'CH' and sha(trace) == last['decisions_sha256'], 'Wrong final-stage trace')
    engine = DecisionEngine(bank['generation_config'])
    rule = cal['val']['chosen']
    fold = bank['profile']['fold']
    matrices = cal['cells']['cal']['matrices']
    pred = {s: {t: {} for t in TYPES} for s in matrices}
    routing = dict(n=0, selected_counts=[0] * len(bank['profile']['tasks']), second_evaluated=0, switched=0)
    with gzip.open(trace, 'rt') as f:
        for part in last['parts']:
            t, g, records = json.loads(next(f))
            require((t, g, len(records)) == (part['task'], part['group'], part['n']), 'Invalid trace block')
            if g is not None and t not in TYPES:
                continue
            subset = 'all' if g is None else 'novel' if g == fold else 'seen'
            for rec in records:
                expert, answer, used = engine.decide(engine.checked(rec), rule['g'], rule['lam'], rule['tau'])
                if g is None:
                    routing['n'] += 1
                    routing['selected_counts'][expert] += 1
                    routing['second_evaluated'] += used
                    routing['switched'] += expert != rec[1]
                if t in TYPES:
                    answers = pred[subset][t]
                    q = rec[0]
                    require(q in refs[t] and q not in answers, 'Duplicate or missing question: '+q)
                    answers[q] = answer
        require(not f.read(), 'Unexpected trace blocks')
    require(routing == cal['cells']['cal']['routing_final'], 'Final calibrated routing differs: '+run)
    for t in TYPES:
        require(pred['all'][t].keys() == refs[t].keys(), 'Incomplete standard population')
        if 'novel' in pred:
            n, s = pred['novel'][t].keys(), pred['seen'][t].keys()
            require(n.isdisjoint(s) and n | s == refs[t].keys(), 'Invalid composition partition')
    for subset in (('novel', 'seen') if 'novel' in pred else ('all',)):
        yield result('Ours warm calibrated', run, subset, matrices[subset]['CH'], pred[subset], refs)


def scot_standard(directory, refs):
    run = 'nextqa-standard-full-2692482-public-standard'
    receipt = json.loads((PAPER / 'results/scot_archive' / run / 'provenance.json').read_bytes())
    pred = {}
    for t in TYPES:
        data = json.loads((directory / f'all-{t}-all.json').read_bytes())
        pred[t] = {r['question_id']: r['native_answer'] for r in data}
        require(len(data) == len(pred[t]) and pred[t].keys() == refs[t].keys(), 'Incomplete SCoT population')
    return result('SCoT public reproduction', run, 'all', receipt['matrices']['all']['final_stage_scores'], pred, refs)


if __name__ == '__main__':
    refs = annotations()
    rows = [r for run in ['A-NQA-STD']+[f'A-NQA-COMP-G{i}' for i in range(5)] for r in ours(run, refs)]
    rows.append(scot_standard(Path(sys.argv[1]), refs))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
