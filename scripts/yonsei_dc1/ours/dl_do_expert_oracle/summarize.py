"""Summarize sealed VAL rows; all error categories below are question counts."""
import csv
import hashlib
import json
from pathlib import Path
import sys
from statistics import mean


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def describe(rows, policy):
    n = len(rows)
    own = [r[policy+'_wups'] for r in rows]
    best = [r['oracle_wups'] for r in rows]
    exact = [r['expert_exact'][r[policy]] for r in rows]
    any_exact = [any(r['expert_exact']) for r in rows]
    outcomes = dict(native_full=sum(v==100 for v in own), native_partial=sum(0<v<100 for v in own),
                    native_zero=own.count(0), literal_exact=sum(exact), any_native_full=best.count(100),
                    any_native_positive=sum(v>0 for v in best), any_literal_exact=sum(any_exact),
                    strictly_better=sum(a>b for a,b in zip(best,own)), no_better=sum(a==b for a,b in zip(best,own)),
                    missed_full=sum(a==100>b for a,b in zip(best,own)),
                    better_partial_only=sum(b<a<100 for a,b in zip(best,own)),
                    no_better_nonfull=sum(b==a<100 for a,b in zip(best,own)),
                    no_better_all_zero=best.count(0), no_better_at_partial=sum(0<a==b<100 for a,b in zip(best,own)),
                    nonfull_and_no_expert_full=sum(v<100 for v in best),
                    zero_to_positive=sum(b==0<a for a,b in zip(best,own)),
                    zero_to_full=sum(b==0 and a==100 for a,b in zip(best,own)),
                    partial_to_full=sum(0<b<100 and a==100 for a,b in zip(best,own)),
                    missed_literal_exact=sum(a and not b for a,b in zip(any_exact,exact)),
                    no_expert_literal_exact=n-sum(any_exact))
    assert outcomes['native_full']+outcomes['missed_full']+outcomes['better_partial_only']+outcomes['no_better_nonfull']==n
    assert outcomes['no_better_nonfull']==outcomes['no_better_all_zero']+outcomes['no_better_at_partial']
    assert sum(exact)+outcomes['missed_literal_exact']+outcomes['no_expert_literal_exact']==n
    gaps=[a-b for a,b in zip(best,own)]
    return dict(n=n, wups=mean(own), oracle_wups=mean(best), gap=mean(gaps),
                closed_by_perfect_selection_fraction=sum(gaps)/sum(100-v for v in own), **outcomes)


def main(out):
    cert=json.loads((out/'certificate.json').read_text())
    assert cert['complete'] and sha(out/'questions.jsonl')==cert['questions_sha256'] and sha(out/'blind-predictions.jsonl')==cert['blind_sha256']
    rows=[json.loads(x) for x in (out/'questions.jsonl').read_text().splitlines()]
    assert len(rows)==len({r['qid'] for r in rows})==651 and all(len(r['expert_answers'])==len(r['expert_exact'])==len(r['expert_wups'])==8 for r in rows)
    tasks=cert['tasks']; policies=('calibrated','top1'); results={}
    for task in ['DL','DO','pooled']:
        sub=[r for r in rows if task=='pooled' or r['task']==task]
        n=len(sub)
        experts={}
        for i,expert in enumerate(tasks):
            experts[expert]=dict(wups=mean(r['expert_wups'][i] for r in sub),native_full=sum(r['expert_wups'][i]==100 for r in sub),
                                 literal_exact=sum(r['expert_exact'][i] for r in sub), oracle_ties_included=sum(i in r['maximizing_experts'] for r in sub),
                                 improvements_over_calibrated=sum(r['expert_wups'][i]>r['calibrated_wups'] for r in sub),
                                 full_rescues_over_calibrated=sum(r['expert_wups'][i]==100>r['calibrated_wups'] for r in sub),
                                 top1_routed=sum(r['top1']==i for r in sub), calibrated_routed=sum(r['calibrated']==i for r in sub))
        results[task]=dict(n=n,policies={p:describe(sub,p) for p in policies}, experts=experts,
                           runner_calls=sum(r['second_called'] for r in sub), switches=sum(r['calibrated']!=r['top1'] for r in sub),
                           literal_exact_but_not_native_full=sum(any(e and w<100 for e,w in zip(r['expert_exact'],r['expert_wups'])) for r in sub),
                           native_full_but_no_literal_exact=sum(r['oracle_wups']==100 and not r['exact_experts'] for r in sub),
                           calibrated_improvable_only_beyond_top2=sum(r['oracle_wups']>r['calibrated_wups'] and max(r['expert_wups'][i] for i in [r['top1'],r['runner']])<=r['calibrated_wups'] for r in sub))
        for p in policies:
            if task!='pooled':
                stats=results[task]['policies'][p]
                assert abs(stats['wups']-cert['scores'][task][p])<1e-9 and abs(stats['oracle_wups']-cert['scores'][task]['oracle'])<1e-9
    with (out/'summary.json').open('x') as f:
        json.dump(dict(split='val',scores_scale='0..100',certificate_sha256=sha(out/'certificate.json'), results=results), f,indent=2,allow_nan=False); f.write('\n')
    # Human-readable question inventory; JSONL additionally carries every individual expert score and answer.
    columns=['task','qid','question','reference','policy','selected_expert','selected_answer','selected_wups','exact','oracle_wups','native_outcome','oracle_experts','oracle_answers','exact_experts']
    with (out/'nonfull-questions.tsv').open('x',newline='') as f:
        w=csv.writer(f,delimiter='\t'); w.writerow(columns)
        for r in rows:
            for p in policies:
                s,b=r[p+'_wups'],r['oracle_wups']
                if s==100: continue
                label=('full_rescue' if b==100 else 'partial_gain' if b>s else 'no_gain_all_zero' if b==0 else 'no_gain_partial')
                wins=r['maximizing_experts']; i=r[p]
                w.writerow([r['task'],r['qid'],r['question'],' | '.join(r['references']),p,tasks[i],r['expert_answers'][i],s,r['expert_exact'][i],b,label,
                            ','.join(tasks[j] for j in wins),' | '.join(dict.fromkeys(r['expert_answers'][j] for j in wins)),','.join(tasks[j] for j in r['exact_experts'])])
    lines=['# DL/DO: can another frozen expert answer better?', '',
           'Standard NExT-QA, final CH bank, validation only. Each question was presented to all eight individual experts using the original greedy decoder. The two policy predictions are from the locked VAL trace (hard top-1; calibrated `sum-0.1-0.2`). No new fit, policy search, training or test inference/scoring. Scores are native WUPS on 0–100. `Pooled` weights questions, not tasks.', '',
           '| VAL | Policy | N | WUPS | Oracle WUPS | Gap (pp) | Native zero / partial / full | Exact |', '|---|---|---:|---:|---:|---:|---|---:|']
    for task,item in results.items():
        for p,s in item['policies'].items():
            lines.append(f"| {task} | {p} | {s['n']} | {s['wups']:.3f} | {s['oracle_wups']:.3f} | +{s['gap']:.3f} | {s['native_zero']} / {s['native_partial']} / {s['native_full']} | {s['literal_exact']} |")
    lines += ['', '## What happens on routed answers below full credit?', '',
              'The three outcome columns after non-full partition those questions. A higher WUPS below 100 is partial credit, not a correct/exact rescue. Full is native WUPS = 100; literal exact separately uses case-insensitive whitespace-normalized matching to a reference. Neither an exact miss nor a partial score establishes a semantic error by human judgment.', '',
              '| VAL | Policy | Non-full | Another reaches full | Better, still partial | None better (all zero / partial tie) | Bank has no full | Missed exact / no bank exact |', '|---|---|---:|---:|---:|---|---:|---:|']
    for task,item in results.items():
        for p,s in item['policies'].items():
            lines.append(f"| {task} | {p} | {s['n']-s['native_full']} | {s['missed_full']} | {s['better_partial_only']} | {s['no_better_nonfull']} ({s['no_better_all_zero']} / {s['no_better_at_partial']}) | {s['nonfull_and_no_expert_full']} | {s['missed_literal_exact']} / {s['no_expert_literal_exact']} |")
    lines+=['','## Interpretation','']
    for task in ('DL','DO'):
        item=results[task]; s=item['policies']['calibrated']; n=s['n']; incorrect=n-s['native_full']
        lines.append(f"- **{task}**: {s['strictly_better']}/{incorrect} non-full calibrated answers can improve ({100*s['strictly_better']/incorrect:.1f}%), of which {s['missed_full']} reach full native credit. The bank can produce any positive / full native / literal exact answer on {s['any_native_positive']} / {s['any_native_full']} / {s['any_literal_exact']} of {n}. {item['calibrated_improvable_only_beyond_top2']} of its {s['strictly_better']} improvements require leaving the router's first two candidates. {item['runner_calls']} second calls yielded {item['switches']} switches. A label-informed choice closes {s['closed_by_perfect_selection_fraction']:.1%} of the gap from calibrated WUPS to 100.")
    lines+=['','The maximum is a reference-informed, per-question upper bound over **these eight emitted strings**, not a new deployable policy, a task-ID oracle, or an estimate of generalization. No full answer anywhere means selection among these strings cannot yield full credit; it does not prove that the model could never generate one with other decoding or training. The same VAL split was used earlier to calibrate the existing rule; this is descriptive, not held-out efficacy. Neither training loss nor another bank was compared.', '',
            '## Evidence', '',
            f"- Frozen #2985408 Q/V+decoder cross-O, rank 8 / alpha 16 / LR 0.001 / seed 10, ordered CW,TN,TC,DL,DB,DC,DO,CH. Strict final-stage checkpoint SHA-256 `{cert['files']['ours_stage_07_CH.pth']}`. Native FP32 greedy generation and scoring on {cert['device']} ({cert['torch']}, transformers {cert['transformers']}); the local source tree, backbone files, validation inputs and original action trace are SHA-checked. Trainer construction initializes the released split metadata; generation used only input IDs, features and boxes for DL/DO VAL. Original native scorer uses its published auxiliary-reference file; only VAL IDs were scored.",
            '- [certificate and aggregate native cross-check](certificate.json) · [archived top-1, calibrated and runner parity](parity.json) · [blind answers frozen before scoring](blind-predictions.jsonl) · [question-level answers, WUPS, exact flags and ties](questions.jsonl) · [all non-full questions and alternatives](nonfull-questions.tsv) · [full summary with per-expert attribution and coverage](summary.json). Expert indexes are zero-based in task order; ties include all maximizers. Native full and literal exact coverage are maximized independently; they need not pick the same string.',
            '- Protocol anchors: VQACL §5.1–5.2/Table 1 (released standard vs novel split; 16 video features, generative backbone); QUAD §4.2/Table 1 (NExT-QA standard reporting distinct from composition). This user-approved diagnostic is additional, not a replacement for either paper\'s main benchmark.']
    with (out/'report.md').open('x') as f: f.write('\n'.join(lines)+'\n')
    files=['blind-predictions.jsonl','questions.jsonl','parity.json','certificate.json','summary.json','nonfull-questions.tsv','report.md']
    with (out/'SHA256SUMS').open('x') as f:
        for name in files: f.write(f'{sha(out/name)}  {name}\n')


if __name__=='__main__': main(Path(sys.argv[1]))
