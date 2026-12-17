"""Verify a received native experiment without network, GPU, or model execution."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    root = parser.parse_args().evidence
    jobs = dict(line.split() for line in (root/'native-jobs.tsv').read_text().splitlines())
    assert set(jobs) == {'train','reload','cw','summary','certificate'} and len(set(jobs.values())) == 5
    for key, job in jobs.items():
        txt = (root/f'receipts/{key}-{job}.txt').read_text()
        assert all(v in txt for v in (f'JobId={job} ', 'JobState=COMPLETED ', 'ExitCode=0:0 ')), key
    for line in (root/'launch.sha256').read_text().splitlines():
        h, name = line.split(); assert sha(root/'runtime'/name)==h, name
    cert = load(root/'native-certificate.json'); summary=load(root/'summary-A-NQA-STD.json'); s, = summary['runs']
    run=root/'runs/A-NQA-STD'; reload=root/'runs/A-NQA-STD-reload'; remote=Path((root/'remote-root.txt').read_text().strip())
    p=load(run/'provenance.json'); rr=load(reload/'reload.json'); rp=load(reload/'provenance.json'); v=load(root/'cw-validation/validation.json')
    frozen=root/'frozen-runtime'
    for line in (root/'frozen-runtime.sha256').read_text().splitlines():
        h, name=line.split(); assert sha(frozen/name)==h, name
    with gzip.open(frozen/'readiness-nextqa.json.gz','rb') as handle:
        rd=handle.read()
    assert hashlib.sha256(rd).hexdigest()==cert['readiness_sha256']=='180e58bdeca700ccec15ef6790ece49d0e001b0f2321d9951336b26346ee00eb'
    ready=json.loads(rd); assert ready['files_sha256']==p['source_files_sha256'] and ready['model_files_sha256']==p['model_files_sha256']
    for f in frozen.glob('*.py'):
        assert sha(f) in {v for hashes in (ready['files_sha256'],p['runtime_tools_sha256']) for k,v in hashes.items() if k.endswith('/'+f.name)}, f.name
    assert cert['ok'] and cert['job']==jobs['certificate'] and cert['train_job']==jobs['train']==p['slurm_job_id']
    assert cert['strict_summary_sha256']==sha(root/'summary-A-NQA-STD.json') and summary['ok'] and s['ok'] and s['reload_exact'] and s['frozen_experts_unchanged']
    assert cert['training_provenance_sha256']==sha(run/'provenance.json')==s['provenance_sha256']==rp['training_provenance_sha256']
    assert cert['controls_sha256']==sha(run/'controls.json') and cert['validation_sha256']==sha(root/'cw-validation/validation.json')
    assert rp['ok'] and rr['exact'] and rp['slurm_job_id']==rr['slurm_job_id']==jobs['reload'] and rp['result_sha256']==sha(reload/'reload.json')
    assert v['job']==jobs['cw'] and v['score']==cert['cw_validation_score'] and v['exact']==cert['cw_validation_exact']
    assert p['profile']==s['profile'] and p['profile']['lr']==.001 and p['profile']['eval_split']=='test'
    tasks='CW TN TC DL DB DC DO CH'.split(); assert p['profile']['tasks']==tasks
    assert Path(s['run'])==remote/'runs/A-NQA-STD' and p['checkpoint_writes']==s['checkpoint_hashes']
    files = [f'ours_stage_{i:02}_{t}.pth' for i,t in enumerate(tasks)] + ['ours_final.pth']
    assert len(p['checkpoint_writes'])==len(files)
    for file, entry in zip(files, p['checkpoint_writes']):
        assert Path(entry['path'])==Path(s['run'])/'snap'/file and entry['sha256']==sha(run/'snap'/file), file
    assert sha(run/'snap/ours_final.pth')==rr['checkpoint_sha256'] and sha(run/'snap'/files[0])==v['checkpoint_sha256']
    for file, digest in p['json_artifacts_sha256'].items(): assert sha(run/'snap'/file)==digest, file
    assert rr['results']['test']==p['evaluation_rows'][-1]['result'] and len(p['evaluation_rows'])==8
    matrix=load(run/'snap/results_matrix.json'); assert matrix==s['matrices']['test']['all']
    for i,row in enumerate(p['evaluation_rows']):
        result=row['result']; assert row['args']==[i] and row['kwargs']=={'split':'test'} and matrix[tasks[i]]==result['scores']
        assert list(result['scores'])==tasks[:i+1] and result['question_ids']==load(run/f'snap/question_ids_stage_{i:02}.json')
        assert result['predictions']==load(run/f'snap/predictions_stage_{i:02}.json') and result['routing']==load(run/f'snap/routing_stage_{i:02}.json')
    final=matrix[tasks[-1]]; acq={t:matrix[t][t] for t in tasks}; assert acq==cert['acquisition']
    metrics=s['metrics']['test']['all']; assert cert['metrics']==metrics
    expected={'AP':sum(final.values())/8,'BWT':sum(final[t]-acq[t] for t in tasks[:-1])/7,
              'Forget':sum(max(matrix[s][t] for s in tasks[i:-1])-final[t] for i,t in enumerate(tasks[:-1]))/7}
    for k,val in expected.items(): assert math.isclose(metrics[k],val,abs_tol=1e-12), (k,metrics[k],val)
    assert math.isclose(cert['mean_acquisition'],sum(acq.values())/8,abs_tol=1e-12)
    print('NATIVE_ARCHIVE_PASS',jobs,'WUPS',expected,'mean_acquisition',cert['mean_acquisition'],'CW_val',v['score'])


if __name__=='__main__':
    main()
