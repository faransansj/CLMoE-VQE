"""Extract separately classified SCLAB3 evidence; do not emit main-table inputs."""
import hashlib
import json
from pathlib import Path
import tarfile

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parents[1]
S = ROOT/'artifacts/sclab3'
PILOTS = {'ER':S/'er-full-20261027-211948-591833-collect-hzAhfP/er-collect-u9qr020j.tar.gz',
          'QUAD paper_acd':S/'quad-full-20261029-095229-006161-collect-l3KBuq/quad-collect-jb4apk5s.tar.gz'}


def main():
    rows = []
    for method,path in PILOTS.items():
        with tarfile.open(path) as t:
            def member(name):
                return t.extractfile(name).read()
            data=json.loads(member('results_matrix.json')); manifest=json.loads(member('manifest.json')); ref=json.loads(member('analysis.json'))
            files={n:hashlib.sha256(member(n)).hexdigest() for n in ('results_matrix.json','analysis.json','manifest.json','reload-verification.json')}
        tasks=list(data); final=data[tasks[-1]]; ap=sum(final.values())/len(tasks)
        forget=sum(max(data[r][task] for r in tasks[i:-1])-final[task] for i,task in enumerate(tasks[:-1]))/(len(tasks)-1)
        if not ('--from_scratch' in manifest['argv'] and len(tasks)==10 and all(set(data[s])==set(tasks[:i+1]) for i,s in enumerate(tasks)) and
                abs(ap-ref['AP'])<1e-9 and abs(forget-ref['Forget'])<1e-9):
            raise RuntimeError('Pilot archive mismatch: '+method)
        rows.append(dict(method=method,dataset='vqav2',scope='standard only, scratch; excluded from controlled tables',tasks=tasks,
                         matrix=data, AP=ap, Forget=forget, duration_seconds=ref['duration_seconds'], argv=manifest['argv'],
                         source=str(path.relative_to(ROOT)), archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), files_sha256=files,
                         revision=manifest['revision'], source_patch_sha256=manifest['source_patch_sha256']))
    with (PAPER/'baselines/scratch_pilots.json').open('w') as f:
        json.dump(rows,f,indent=2,allow_nan=False); f.write('\n')


if __name__=='__main__':
    main()
