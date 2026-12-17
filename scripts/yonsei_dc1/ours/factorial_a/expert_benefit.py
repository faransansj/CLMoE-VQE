"""Post-decision native scoring within fixed hard-first expert strata. Never a selection input."""
import gzip
import importlib
import json
import os
from pathlib import Path
import sys

OLD = Path('/scratch2/faransansj/ours-campaign-20261112')
sys.path.insert(0,str(OLD/'repo/scripts/yonsei_dc1/ours'))
from ours_protocol import authenticate_readiness, require, sha256
from run_ours_vlt5 import configure,dump


def main(root, name):
    pair_path = root/'pairs'/(name+'.json'); pair=json.loads(pair_path.read_text());cfg=pair['profile'];ds=cfg['dataset']
    require(pair['complete'] and name in ('A-NQA-STD','A-VQA-STD') and not cfg['has_composition'] and cfg['scope']=='full', 'Need complete native standard panel')
    out=root/'expert-benefit'/name;out.mkdir(exist_ok=False)
    ready=authenticate_readiness(OLD/'a'/f'readiness-{ds}.json'); configure(ready,out)
    module=importlib.import_module('nextqa_data' if ds=='nextqa' else 'vqa_data_memory');code=Path(module.__file__).resolve()
    require(sha256(code)==ready['files_sha256'][str(code.relative_to(ready['code']))], 'Unpinned native scorer')
    # Release-native evaluator, no model construction or GPU computation.
    evaluator=module.VQAEvaluator(module.VQADataset('test' if ds=='nextqa' else 'karpathy_test',False))
    def score(d):
        return float(evaluator.evaluate_raw(d)['overall'])
    report={}
    for init,cells in [('cold',['base','top2','top2_mean']),('warm',['warm','both','both_mean'])]:
        source=pair['source'][init]; p=Path(source['bank_path']);require(sha256(p)==source['bank_sha256'],'Bank identity differs')
        bank=json.loads(p.read_text()); stage=bank['stages'][-1]; ck=Path(stage['decisions']); require(sha256(ck)==stage['decisions_sha256'],'Decisions differ')
        first_strata=[[{} for _ in cells] for _ in cfg['tasks']]; exact_tasks=[]
        with gzip.open(ck,'rt') as f:
            for task in cfg['tasks']:
                actual,g,rows=json.loads(next(f));require((actual,g)==(task,None),'Wrong native test loader')
                views=[{} for _ in cells]
                for q,e,a,r,l,e2,r2,l2,a2,ch,y,lp,y2,lp2,mch,mneed in rows:
                    for i,ans in enumerate((a,a if ch==e else a2,a if mch==e else a2)):
                        views[i][q]=ans
                        require(q not in first_strata[e][i],'Repeated question ID in final native decision')
                        first_strata[e][i][q]=ans
                for cell,v in zip(cells,views):
                    require(score(v)==pair['cells'][cell]['matrices']['all'][cfg['tasks'][-1]][task], 'Independent task scorer differs from full result')
                exact_tasks.append(task)
            require(not f.read(),'Extra decisions in final standard trajectory')
        fixed=[]
        for expert,(task,v) in enumerate(zip(cfg['tasks'],first_strata)):
            n=len(v[0]);require(n==pair['cells'][cells[0]]['routing_final']['selected_counts'][expert] and list(v[0])==list(v[1])==list(v[2]),'Expert stratum membership changed')
            scores={cell:(score(group) if n else None) for cell,group in zip(cells,v)}
            fixed.append({'first_expert':expert,'training_task':task,'n':n,'native_micro_score':scores,
                          'difference_from_same_bank_hard':{c:(scores[c]-scores[cells[0]] if n else None) for c in cells[1:]}})
        report[init]={'native_tasks_exact':exact_tasks,'groups':fixed,'bank_sha256':source['bank_sha256'],'final_trace_sha256':stage['decisions_sha256']}
    dump(out/'native-expert-benefit.json',{'complete':True,'descriptive_only':True,'run_id':name,'job':os.environ['SLURM_JOB_ID'],'pair_sha256':sha256(pair_path),
         'axis':'original hard-first expert, identical question IDs for native/sum/mean; pooled micro score within stratum, not protocol task-macro AP',
         'source_scorer_sha256':sha256(code),'banks':report})
    print('A_NATIVE_EXPERT_BENEFIT_PASS',name,flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
