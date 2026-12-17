"""Replay both actual no-ID decisions from archived emitted-token traces (never import the model)."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct


def digest(value):
    return hashlib.sha256(json.dumps(value,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
        return h.hexdigest()


def f32(x):
    return struct.unpack('f',struct.pack('f',x))[0]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def tokens(y, lp, total, eos, cap):
    n = len(y)
    require(n == len(lp) and 1 <= n <= cap and
            ((eos not in y and n == cap) or (eos not in y[:-1] and y[-1] == eos)), 'Generated portion/EOS differs')
    require(all(type(k) is int and k >= 0 for k in y) and
            all(math.isfinite(x) and x <= 0 and f32(x) == x for x in lp), 'Not raw finite float32 token log probabilities')
    # The native sum is a CUDA float32 reduction; fsum is a separately computed
    # double reference. Bound rounding for arbitrary legal addition order.
    reference = math.fsum(lp)
    require(f32(total) == total and abs(reference-total) <= max(abs(reference),2**-126)*n*(2**-23),'Token sum inconsistent')
    return f32(total/n)


def verify(bank_path, *, diagnostic=False):
    bank = json.loads(bank_path.read_text())
    if diagnostic:
        require(bank['complete'] is False and bank.get('scored_path_pass') is True and bank['diagnostic_only'] is True
                and [s['stage'] for s in bank['stages']] == [1], 'Not the real scored path gate')
    else:
        require(bank['complete'] is True and not bank['diagnostic_only'] and
                [s['stage'] for s in bank['stages']] == list(range(len(bank['profile']['tasks']))), 'Bank incomplete')
    cfg = bank['generation_config']; eos = cfg['eos_token_id']; cap = cfg['max_length']-1
    require(type(eos) is int and cfg.get('max_new_tokens') is None, 'Unrecognized native generation bounds')
    out = []; nrows = 0
    lengths = {'n':0,'hard_first_content_1_to_3':0,'hard_first_content_hist':{},
               'different_expert':0,'sum_shorter':0,'sum_longer':0,'equal_scored_length':0,
               'equal_both_one_content_plus_eos':0,'both_scored_L1_evaluated':0,'both_scored_L1_disagree':0}
    for stage in bank['stages']:
        path = bank_path.parent/Path(stage['decisions']).name
        require(sha(path) == stage['decisions_sha256'], 'Frozen trace hash differs')
        examined = 0; subsets = list(stage['hard'])
        counts = {label:[[0,0,0,[0]*(stage['stage']+1)] for _ in range(3)] for label in subsets}
        diff = {label:{'different_expert':0,'different_answer':0,'by_candidate_lengths':{}} for label in subsets}
        with gzip.open(path,'rt') as f:
            for part in stage['parts']:
                task,g,rows = json.loads(next(f)); label = part['subset']; nrows += len(rows); examined += len(rows)
                require((task,g,len(rows)) == (part['task'],part['group'],part['n']), 'Native scorer group differs')
                answers = [[],[],[]]; routes = [[],[],[]]; qids = []
                for q,e,a,r,l,e2,r2,l2,a2,ch,y,p,y2,p2,mch,mneed in rows:
                    avg = tokens(y,p,l,eos,cap); j = f32(r+l); m = f32(r+avg)
                    need = e2 is not None and r2 > j
                    require(need == (l2 is not None) and mneed == (e2 is not None and r2 > m), 'Upper-bound decision differs')
                    choices = [e,e,e]; pred = [a,a,a]
                    if e2 is not None:
                        require(e2 != e and r2 <= r, 'Invalid runner rank')
                    if need:
                        avg2 = tokens(y2,p2,l2,eos,cap)
                        for i,switch in enumerate([f32(r2+l2)>j, mneed and f32(r2+avg2)>m],1):
                            if switch:
                                choices[i],pred[i] = e2,a2
                    else:
                        require(a2 is None and y2 is None and p2 is None and not mneed, 'Unnecessary runner decode')
                    require(choices == [e,ch,mch],'Joint selection not recovered')
                    if label == 'all' and stage is bank['stages'][-1]:
                        lengths['n'] += 1
                        content = len(y) - int(y[-1] == eos)
                        lengths['hard_first_content_1_to_3'] += 1 <= content <= 3
                        hist = lengths['hard_first_content_hist']
                        hist[str(content)] = hist.get(str(content),0)+1
                        if need and len(y) == len(y2) == 1:
                            lengths['both_scored_L1_evaluated'] += 1
                            lengths['both_scored_L1_disagree'] += ch != mch
                        if ch != mch:
                            sy,my = (y,y2) if ch == e else (y2,y)
                            lengths['different_expert'] += 1
                            if len(sy) == len(my):
                                lengths['equal_scored_length'] += 1
                                lengths['equal_both_one_content_plus_eos'] += len(sy)==2 and sy[-1]==my[-1]==eos
                            else:
                                lengths['sum_shorter' if len(sy) < len(my) else 'sum_longer'] += 1
                    qids.append(str(q))
                    for i,(expert,answer,needs) in enumerate(zip(choices,pred,(False,need,mneed))):
                        routes[i].append(expert); answers[i].append(answer)
                        c = counts[label][i]; c[0] += 1; c[1] += needs; c[2] += (expert != e); c[3][expert] += 1
                    if ch != mch:
                        d = diff[label]; d['different_expert'] += 1; d['different_answer'] += pred[1] != pred[2]
                        entry = d['by_candidate_lengths'].setdefault(f'{len(y)},{len(y2)}',{'expert':0,'answer':0})
                        entry['expert'] += 1; entry['answer'] += pred[1] != pred[2]
                require(digest(qids) == part['ids_sha256'] and list(map(digest,answers)) == part['answers_sha256'] and
                        list(map(digest,routes)) == part['ordered_experts_sha256'], 'Replayed native/sum/mean answer or route differs')
            require(not f.read(),'Unexpected extra trace parts')
        for i,key in enumerate(['hard','adaptive','mean']):
            for label in subsets:
                actual = stage['routing'][key][label]
                require([actual[k] for k in ('n','second_evaluated','switched','selected_counts')] == counts[label][i], 'Replayed counts differ')
                require(actual['second_physically_generated'] == (counts[label][1][1] if i else 0), 'Physical union counts differ')
        require(stage['sum_mean_disagreement'] == diff, 'Replayed length disagreement differs')
        out.append({'stage':stage['stage'],'trace_sha256':stage['decisions_sha256'],'records':examined})
    require(lengths['n'] == bank['stages'][-1]['routing']['hard']['all']['n'] and
            lengths['different_expert'] == bank['stages'][-1]['sum_mean_disagreement']['all']['different_expert'] ==
            sum(lengths[k] for k in ['sum_shorter','sum_longer','equal_scored_length']) and
            sum(lengths['hard_first_content_hist'].values()) == lengths['n'] and lengths['both_scored_L1_disagree'] == 0,
            'Inconsistent final-stage token length diagnostic')
    result = {'init':bank['init'],'run_id':bank['run_id'],'bank_sha256':sha(bank_path),'rows':nrows,'stages':out,
              'final_all_lengths':lengths}
    if not diagnostic:
        first = bank['stages'][0]
        part, = first['parts']
        require(len(set(part['answers_sha256'])) == len(set(part['ordered_experts_sha256'])) == 1 and
                len(set(part['scores'])) == 1 and part['group'] is None, 'Stage zero alternatives do not match hard routing')
        result['stage0_control'] = {'checkpoint_sha256':first['checkpoint_sha256'],'task':part['task'],'n':part['n'],
                                    'ordered_ids_sha256':part['ids_sha256'],'ordered_answers_sha256':part['answers_sha256'][0],
                                    'ordered_experts_sha256':part['ordered_experts_sha256'][0],'native_score':part['scores'][0]}
    return result


def main():
    argv = argparse.ArgumentParser(description=__doc__)
    argv.add_argument('stream_dir',type=Path); argv.add_argument('output',type=Path)
    args=argv.parse_args(); banks=[verify(args.stream_dir/i/'bank.json') for i in ('cold','warm')]
    require(banks[0]['run_id'] == banks[1]['run_id'] and banks[0]['rows'] == banks[1]['rows'], 'Pair population differs')
    require(banks[0]['stage0_control'] == banks[1]['stage0_control'], 'Paired first-task checkpoint or predictions differ')
    proof = {'complete':True,'banks':banks,'paired_stage0_control_verified':True}
    output = args.output
    if output.exists():
        old = json.loads(output.read_text())
        require(old.get('complete') is True and len(old['banks']) == 2 and
                all(all(b.get(k) == v for k,v in prior.items()) for b,prior in zip(banks,old['banks'])),
                'Existing replay is incompatible with frozen evidence')
        if old == proof:
            print('A_TRACE_REPLAY_ALREADY_VERIFIED', output, flush=True)
            return
        output = output.with_name(output.stem+'.lengths-v2'+output.suffix)
    with output.open('x') as f:
        json.dump(proof,f,indent=2);f.write('\n')
    print('A_TRACE_REPLAY_PASS',banks[0]['run_id'],sum(b['rows'] for b in banks),flush=True)


if __name__ == '__main__':
    main()
