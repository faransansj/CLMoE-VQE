"""Table 8: online conditional generation only. Cached logits/answers cannot be timed."""
import gzip
import sys
import time

from bank import PAPER, SIZES, csv_rows, digest, inputs, line, require, rule_values, save, score

POLICIES = ('top1', 'calibrated')


def run(bank):
    import torch
    sys.path.append(str(PAPER))
    # Use the actual paper probe (not the factorial candidate union decoder, which
    # generates extra answers for rules other than the deployed policy).
    from efficiency_measure import predict
    final = len(bank.tasks)-1; ck = bank.load(final); t = bank.trainer
    def decode(x, policy):
        mode = 'hard' if policy == 'top1' or bank.rule['lam'] == 0 else 'cal'
        return predict(t, x, mode, bank.rule)

    records = []; prefixes = {}; expected = {}; calls = {}; batches = []
    for task, loader in bank.loaders(final, 'test'):
        batch = next(iter(loader)); ids = list(map(str, batch['question_ids']))
        require(len(ids) == 100 and ids == list(map(str, bank.selection['test'][task]['all']['ids'][:100])),
                'Wrong timing prefix or batch size')
        prefixes[task] = ids; batches.append((task, inputs(batch)))
    expected_n = 100 * SIZES[bank.dataset][0]
    require(sum(len(v) for v in prefixes.values()) == expected_n, 'Wrong timing population')
    for j, (task, x) in enumerate(batches):
        for p in POLICIES:
            a,c = decode(x,p); expected[task,p] = list(a); calls[task,p] = c
        for rep in range(3):
            order = POLICIES if (j+rep)%2 == 0 else POLICIES[::-1]
            for position, p in enumerate(order):
                torch.cuda.synchronize(); start = time.perf_counter()
                a, c = decode(x,p)
                torch.cuda.synchronize(); elapsed = time.perf_counter()-start
                require(elapsed > 0 and len(a) == 100 and a == expected[task,p] and c == calls[task,p]
                        and 0 <= c <= (100 if p == 'calibrated' else 0), 'Nondeterministic timed results')
                records.append(dict(task=task, policy=p, repetition=rep+1, position=position, n=len(a),
                                    seconds=elapsed, second_calls=c, answers_sha256=digest(a)))
    # Independent native candidate trace on this same L40S (never in the timer).
    # Reject an implementation that is repeatable but deploys the wrong calibrated rule.
    from decode import paired_batch
    rule = rule_values(bank.rule)
    for task, x in batches:
        union = paired_batch(t.model, t.bank, t.router, x)
        replayed = [bank.engine.decide(bank.engine.checked([q,*r]), *rule) for q,r in zip(prefixes[task],union)]
        require([r[1] for r in union] == expected[task,'top1'] and
                [answer for _,answer,_ in replayed] == expected[task,'calibrated'] and
                sum(used for _,_,used in replayed) == calls[task,'calibrated'], 'Online decoder disagrees with the native policy trace')
    # Separate, untimed full test. Count actual per-question runner generations (not batches,
    # switches, likelihood rescoring, test-cache replay or extrapolations from the timed prefix).
    tasks = []; full_batches = []; full_size = SIZES[bank.dataset][2]
    with gzip.open(bank.out/'full-predictions.jsonl.gz', 'xt', compresslevel=1) as out:
        for task, loader in bank.loaders(final, 'test'):
            ids = []; predictions = {p:{} for p in POLICIES}; totals = dict.fromkeys(POLICIES, 0)
            for j,batch in enumerate(loader):
                qs = batch['question_ids']; n = len(qs); x = inputs(batch); ids.extend(qs)
                for p in POLICIES:
                    answers,c = decode(x,p)
                    require(len(answers) == n and 0 <= c <= (n if p == 'calibrated' else 0), 'Missing answers/invalid count')
                    if j == 0:
                        require(list(map(str, qs)) == prefixes[task] and answers == expected[task,p] and c == calls[task,p],
                                'Timed and full-test prefix predictions differ')
                    totals[p] += c; predictions[p].update(zip(qs, answers))
                    full_batches.append(dict(task=task, batch=j, policy=p, n=n, second_calls=c))
                for q in qs:
                    line(out, dict(stage=final, task=task, question_id=q, **{p:predictions[p][q] for p in POLICIES}))
            bank.check_ids(ids, task, 'test')
            for p in POLICIES:
                tasks.append(dict(stage=final, task=task, policy=p, score=score(loader,predictions[p]), n=len(ids), second_calls=totals[p]))
    summaries = []; repetitions = []
    for p in POLICIES:
        timed = [r for r in records if r['policy'] == p]; total_time = sum(r['seconds'] for r in timed)
        for rep in range(1, 4):
            rows = [r for r in timed if r['repetition'] == rep]; n = sum(r['n'] for r in rows); sec = sum(r['seconds'] for r in rows)
            require(n == expected_n, 'Incomplete timing repetition')
            repetitions.append(dict(policy=p, repetition=rep, n=n, seconds=sec, ms_per_question=1000*sec/n,
                                    questions_per_second=n/sec, second_calls=sum(r['second_calls'] for r in rows)))
        full = [r for r in tasks if r['policy'] == p]; n = sum(r['n'] for r in full)
        require(n == full_size, 'Incomplete full-test population')
        summaries.append(dict(dataset=bank.dataset, method=bank.method, policy=p, seed=bank.seed, lr=bank.lr,
                              checkpoint_sha256=ck, AP=sum(r['score'] for r in full)/len(full), timed_questions_per_run=expected_n,
                              repetitions=3, timed_second_calls_per_run=sum(calls[t,p] for t in bank.tasks),
                              ms_per_question=1000*total_time/(3*expected_n), questions_per_second=3*expected_n/total_time,
                              full_questions=n, full_second_calls=sum(r['second_calls'] for r in full)))
    for filename, rows in [('timed-batches', records), ('timed-runs', repetitions), ('full-batches', full_batches),
                           ('final-stage-scores', tasks), ('summary', summaries)]:
        csv_rows(bank.out/(filename+'.csv'), rows)
    save(bank.out/'summary.json', dict(complete=True, phase='4b', **bank.meta, stage=final, checkpoint_sha256=ck,
         timed_question_ids=prefixes, timed_batch_records=records, repetitions=repetitions, final_stage_scores=tasks, rows=summaries))
