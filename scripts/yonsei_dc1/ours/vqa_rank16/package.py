"""Make one immutable, content-addressed upload from verified historical inputs."""
from pathlib import Path
import shutil
import sys
import tarfile
from contract import get, sha


def main(dest):
    here = Path(__file__).resolve().parent; ours=here.parent; repo=ours.parents[2]
    refs=get(dest/'references.json'); package=dest/'launch'; package.mkdir()
    runtime=package/'runtime'; runtime.mkdir(); code=package/'calibration-code'; code.mkdir()
    for f in ('cluster-submit.sh','worker.sh','contract.py','train.py','calibrated.py','certify.py'):
        shutil.copy2(here/f,runtime/f)
    shutil.copy2(dest/'references.json',package/'references.json')
    source=ours/'a_warm/previous_qv.py'; assert sha(source)==refs['rank8']['source_files_sha256']['VL-T5/src/previous_qv.py']
    text=source.read_text(); guard='(proj.rank, proj.alpha) != (8, 16)'; assert text.count(guard)==1
    (runtime/'previous_qv_r16.py').write_text(text.replace(guard,'(proj.rank, proj.alpha) != (16, 32)'))
    for f,digest in refs['rank8']['calibration_code'].items():
        if f in ('submit.py','pin.py'): continue
        p=(ours/'topk_calib'/f); p=p if p.is_file() else ours/'factorial_a'/f
        assert sha(p)==digest; shutil.copy2(p,code/f)
    bank=repo/'artifacts/yonsei-dc1/factorial-20261123/a/attempts/full02/A-VQA-STD/warm/bank.json'
    assert sha(bank)=='778712db17e16e3e2aec6e26d96c840b982f2fb7825335281d825d20d590e917'
    shutil.copy2(bank,package/'rank8-bank.json')
    files=sorted(p for p in package.rglob('*') if p.is_file())
    with (package/'launch.sha256').open('x') as f:
        for p in files: f.write(f'{sha(p)}  {p.relative_to(package)}\n')
    upload=dest/'launch.tar.gz'
    with tarfile.open(upload,'x:gz') as tar:
        for p in [*files,package/'launch.sha256']: tar.add(p,arcname=str(p.relative_to(package)))
    with (dest/'upload.sha256').open('x') as f: f.write(sha(upload)+'  launch.tar.gz\n')


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
