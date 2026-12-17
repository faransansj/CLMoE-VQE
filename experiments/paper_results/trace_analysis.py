"""Compute per-task routing and retention diagnostics directly from final warm blind traces."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
A = REPO/'artifacts/yonsei-dc1'
sys.path.insert(0, str(REPO/'scripts/yonsei_dc1/ours/topk_calib'))
from calibrate import DecisionEngine


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def run():
    task_rows, route_rows, configs = [], [], []
    pins = json.loads((A/'factorial-20261123/a/source-pins.json').read_text())
    for name, pin in sorted(pins.items()):
        cpath = A/'topk-calib-20261123/banks'/name/'warm/calib.json'
        bpath = A/'factorial-20261123/a/attempts/full02'/name/'warm/bank.json'
        report = json.loads(cpath.read_bytes()); bank = json.loads(bpath.read_bytes()); tasks = bank['profile']['tasks']
        pair = A/'factorial-20261123/a/pairs'/f'{name}.json'; summary = A/'improvements-20261120/a'/Path(pin['warm']['path']).name
        val_trace = cpath.with_name('val-decisions.jsonl.gz'); stage = bank['stages'][-1]
        raw = bpath.with_name(Path(stage['decisions']).name); rule = report['val']['chosen']; eng = DecisionEngine(bank['generation_config'])
        check(report['complete'] and sha(raw)==stage['decisions_sha256'] and sha(bpath)==report['test_bank_sha256'] and sha(pair)==report['pair_sha256'] and sha(summary)==pin['warm']['sha256'] and sha(val_trace)==report['val']['decisions_sha256'], 'Input hash mismatch: '+name)
        src = json.loads(summary.read_bytes())['runs'][0]; prov_file=A/'improvements-20261120/a/runs'/name/'provenance.json.gz'
        with gzip.open(prov_file,'rb') as f:
            payload=f.read()
        check(hashlib.sha256(payload).hexdigest()==src['provenance_sha256'],'Training provenance differs')
        prov=json.loads(payload)
        configs.append(dict(run=name, profile=src['profile'], train_job=prov['slurm_job_id'], native_train_argv=prov['native_train_argv'], generation=bank['generation_config'], python=prov['python'], torch=prov['torch'], transformers=prov['transformers'], gpu=prov['gpu'], checkpoint_hashes=src['checkpoint_hashes'], provenance=str(prov_file.relative_to(REPO)), provenance_sha256=src['provenance_sha256'], backbone_sha256=prov['model_files_sha256']['pytorch_model.bin'], pair=str(pair.relative_to(REPO)), pair_sha256=sha(pair), calibration=str(cpath.relative_to(REPO)), calibration_sha256=sha(cpath), val_rule=rule, test_trace_sha256=sha(raw)))
        origin=len(task_rows); counts=[0]*len(tasks)
        with gzip.open(raw,'rt') as stream:
            for s in stream:
                task, group, records=json.loads(s)
                if group is not None:
                    continue
                target=tasks.index(task); n=len(records); cand=sw=fr=to=other=same=hard_ok=cal_ok=0
                distribution=[0]*len(tasks)
                for rec in records:
                    inp=eng.checked(rec); e,ans,needed=eng.decide(inp, rule['g'],rule['lam'],rule['tau']); first=rec[1]; changed=e!=first
                    hard_ok+=first==target; cal_ok+=e==target; cand+=needed; sw+=changed; fr+=changed and first==target; to+=changed and e==target; same+=changed and ans==rec[2]; other+=changed and first!=target and e!=target; distribution[e]+=1; counts[e]+=1
                diag=dict(run=name,task=task,n=n,top1_correct_task=hard_ok,cal_correct_task=cal_ok,runner_calls=cand,switches=sw,from_correct=fr,to_correct=to,other_wrong=other,same_answer_switch=same)
                for v in ('hard','cal'):
                    mat=report['cells'][v]['matrices']['all'];diag[v+'_acquisition']=mat[task][task];diag[v+'_final']=mat[tasks[-1]][task];diag[v+'_final_minus_acquisition']=diag[v+'_final']-diag[v+'_acquisition']
                task_rows.append(diag)
                route_rows.extend(dict(run=name,true_task=task,selected_expert_task=t,count=c,share=c/n) for t,c in zip(tasks,distribution))
        rows=task_rows[origin:]; ctr=report['cells']['cal']['routing_final']; dr=report['switch_direction']['cal']
        check([r['task'] for r in rows]==tasks and counts==ctr['selected_counts'] and all(sum(r[k] for r in rows)==ctr[src_key] for k,src_key in [('n','n'),('runner_calls','second_evaluated'),('switches','switched')]) and all(sum(r[k] for r in rows)==dr[key] for k,key in [('from_correct','from_correct'),('to_correct','to_correct'),('other_wrong','other_wrong'),('same_answer_switch','same_answer')]),'Routing parity differs: '+name)
        for v in ('hard','cal'):
            check(math.isclose(sum(r[v+'_final'] for r in rows)/len(tasks),report['cells'][v]['metrics']['all']['AP'],abs_tol=1e-8),'AP parity differs')
    for filename,rows in [('task_routing_retention.csv',task_rows),('expert_selection.csv',route_rows)]:
        with (ROOT/'results'/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    (ROOT/'configs/warm_banks.json').write_text(json.dumps(configs,indent=2)+'\n')
    print('TRACE_DIAGNOSTICS_PASS',len(configs),'banks',len(task_rows),'task rows;',sum(r['n'] for r in task_rows),'test question-bank observations (not independent samples)')


if __name__=='__main__':
    run()
