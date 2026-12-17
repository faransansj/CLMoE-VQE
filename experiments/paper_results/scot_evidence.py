"""Export measured SCoT matrices; never infer a trajectory from a paper or final score."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
A = REPO / 'artifacts/yonsei-dc1'


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def need(ok, message):
    if not ok:
        raise ValueError(message)


def export(summary, row, directory, ds, variant, fold, standard_legacy=False):
    path = directory / 'provenance.json'
    prov = read(path)
    tasks = prov['tasks']
    seed = read(directory/'parsed-args.json')['seed'] if standard_legacy else prov['profile']['seed']
    require_backbone = read(A / 'factorial-20261123/a/attempts/full02' /
                            ('A-VQA-STD' if ds == 'vqav2' else 'A-NQA-STD') / 'warm/bank.json')
    need(prov['precision'] == 'bf16' and prov['status'] == 'native_training_completed' and
         prov['initialization']['all_pretrained_tensors_preserved'] and prov['variant'] == variant and
         prov['initialization']['backbone_sha256'] == require_backbone['model_files_sha256']['pytorch_model.bin'] and
         tasks == require_backbone['profile']['tasks'] and row['reload_score_agreement'], str(path))
    need(standard_legacy or sha(path) == row['training_provenance_sha256'], 'Training provenance changed')
    files = {'all': 'results_matrix.json'}
    if fold:
        files.update(novel='results_matrix_comp.json', seen='results_matrix_noncomp.json')
    for subset, filename in files.items():
        source = directory/'snap'/filename
        h = sha(source)
        need(h == prov['artifacts_sha256']['snap/'+filename], 'Raw matrix SHA differs: '+str(source))
        matrix = read(source)
        metrics = row['metrics'] if standard_legacy else row['metrics'][subset]
        kept = tasks if subset == 'all' else tasks[1:]
        need(list(matrix) == tasks and all(set(matrix[t]) == set(kept).intersection(tasks[:i+1])
                                           for i,t in enumerate(tasks)), 'Non-native triangle')
        final = matrix[tasks[-1]]
        ap = sum(final.values())/len(kept)
        forget = sum(max(matrix[t][q] for t in tasks[tasks.index(q):-1])-final[q] for q in kept[:-1])/(len(kept)-1)
        need(math.isclose(ap, metrics['AP'], abs_tol=1e-8) and
             math.isclose(forget, metrics.get('AF', metrics.get('Forget')), abs_tol=1e-8), 'Published aggregate differs')
        output = dict(dataset=ds, method=f'SCoT ({variant})', tasks=tasks, matrix=matrix, subset=subset,
                      fold=fold, seed=seed, provenance=dict(summary=str(summary.relative_to(REPO)),
                      source=str(source.relative_to(REPO)), sha256=h, training_provenance_sha256=sha(path),
                      job=prov['slurm_job_id'], backbone_sha256=prov['initialization']['backbone_sha256'],
                      note='Pretrained-preserving BF16 port; same task order, native score and base; replay/full-weight updates differ.'))
        target = ROOT/'results/baselines'/f'scot-{ds}-{variant}-{fold or "std"}-{subset}.json'
        target.write_text(json.dumps(output, indent=2)+'\n')


def main():
    (ROOT/'results/baselines').mkdir(parents=True, exist_ok=True)
    basic = A/'scot-full-standard/full-summary-2671705.json'
    rows = read(basic); need(rows['ok'], 'Incomplete VQA standard')
    for variant, row in rows['variants'].items():
        export(basic,row,basic.parent/f"{variant}-{row['job_id']}",'vqav2',variant,None,True)
    for filename in ['composition-full-summary-2684983.json','nextqa-standard-matrix-full-summary-2692484.json']:
        path = A/'scot-remaining'/filename; doc = read(path)
        need(doc['ok'] and doc['experiment']=='full' and doc['scope']=='full','Incomplete SCoT comparison')
        for row in doc['runs']:
            export(path,row,ROOT/'results/scot_archive'/Path(row['run']).name,row['dataset'],row['variant'],row['fold'])
    print('SCOT_MATRIX_PASS: 14 training runs, 34 subset matrices')


if __name__ == '__main__':
    main()
