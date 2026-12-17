"""The login filter is not a substitute for complete, pinned native inputs."""
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/yonsei_dc1/ours'))
import c_admission_assets as admission
import c_protocol as native


OCR = 'OCR-VQA/images/1421539896.jpg'
IM_TRAIN = 'ImageNet_withlabel/train/n01514668/n01514668_10004.JPEG'
IM_VAL = 'ImageNet_withlabel/val/ILSVRC2012_val_00000014.JPEG'
PL_5 = 'Places/train_256/a/airfield/00001196.jpg'
PL_10 = 'Places/train_256/a/airfield/00002126.jpg'
PL_VAL = 'Places/val_256/Places365_val_00000001.jpg'


def missing(dataset, *refs):
    return {'ok': False, 'reason': f'{dataset} has {len(refs)} missing images; first={list(refs)!r}'}


def put_image(root, rel):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', (7, 5), 'navy').save(path, format='JPEG')
    return path


def test_named_probes_are_per_job_follow_symlinks_and_do_not_scan(tmp_path):
    root = tmp_path / 'data/llava'
    root.mkdir(parents=True)
    external = tmp_path / 'approved-originals'
    # A dangling directory symlink becomes a valid data source in place.
    (root / 'Places').symlink_to(external / 'Places', target_is_directory=True)
    five = {'required_assets': [missing('Places365', PL_5), missing('Places365', PL_VAL)]}
    ten = {'required_assets': [missing('Places365', PL_10), missing('Places365', PL_VAL)]}
    assert not admission.candidate(tmp_path, five)
    put_image(external, PL_5)
    assert not admission.candidate(tmp_path, five)
    put_image(external, PL_VAL)
    assert admission.candidate(tmp_path, five) and not admission.candidate(tmp_path, ten)
    put_image(external, PL_10)
    assert admission.candidate(tmp_path, ten)

    stage4 = {'required_assets': [missing('ImageNet', IM_TRAIN), missing('ImageNet', IM_VAL)]}
    routing = {'required_assets': [missing('ImageNet', IM_VAL), missing('Places365', PL_VAL),
                                   missing('OCRVQA', OCR, OCR, OCR)]}
    put_image(root, IM_VAL)
    assert not admission.candidate(tmp_path, stage4)
    put_image(root, IM_TRAIN)
    assert admission.candidate(tmp_path, stage4)
    put_image(root, 'OCR-VQA/images/different.jpg')
    assert not admission.candidate(tmp_path, routing)
    (root / OCR).touch()
    assert not admission.candidate(tmp_path, routing)
    put_image(root, OCR)
    assert admission.candidate(tmp_path, routing)


def places_fixture(work, monkeypatch):
    rows = []
    paths = []
    # Use the real native gate on a tiny version of both original splits. The
    # second training image is not among the probe's representative examples.
    for mode in ('single', 'multi'):
        for shot, refs in ((5, (PL_5, 'Places/train_256/a/airfield/extra.jpg')), (None, (PL_VAL,))):
            path = native.annotation(work, mode, 'Places365', bool(shot), shot)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps([{'question_id': i, 'image': ref} for i, ref in enumerate(refs)]))
            rows.append({'mode': path.parent.parent.name, 'dataset': 'Places365', 'split': path.stem,
                         'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
            paths.append(path)
    audit = work / admission._AUDIT
    audit.write_text(json.dumps({'files': rows}))
    monkeypatch.setattr(admission, '_AUDIT_SHA256', hashlib.sha256(audit.read_bytes()).hexdigest())
    job = {'kind': 'train', 'method': 'ours', 'stage': 6, 'shot': 5, 'instruction_mode': 'single',
           'id': 'branch', 'required_assets': [missing('Places365', PL_5), missing('Places365', PL_VAL)]}
    return job, paths[0]


def test_full_native_coverage_rejects_partial_upload_and_corrupt_images(tmp_path, monkeypatch):
    job, train = places_fixture(tmp_path, monkeypatch)
    root = tmp_path / 'data/llava'
    put_image(root, PL_5)
    put_image(root, PL_VAL)
    assert admission.candidate(tmp_path, job)
    verify = admission.validator(tmp_path)
    with pytest.raises(ValueError, match='1 missing images'):
        verify(job)
    ref = json.loads(train.read_text())[1]['image']
    target = root / ref
    for contents in (b'', b'<html>access denied</html>'):
        target.write_bytes(contents)
        with pytest.raises(ValueError, match='invalid native image'):
            admission.validator(tmp_path)(job)
    put_image(root, ref)
    with pytest.raises(ValueError, match='1 missing images'):
        verify(job)  # A failed gate is memoized only within this CPU pass.
    admission.validator(tmp_path)(job)

    train.write_text(json.dumps(json.loads(train.read_text())[:1]))
    with pytest.raises(ValueError, match='changed original annotation'):
        admission.validator(tmp_path)(job)
    (tmp_path / admission._AUDIT).write_text('{}')
    with pytest.raises(ValueError, match='changed original C annotation audit'):
        admission.validator(tmp_path)


def test_native_embedding_and_image_gates_are_cached_per_mode(tmp_path, monkeypatch):
    job, train = places_fixture(tmp_path, monkeypatch)
    root = tmp_path / 'data/llava'
    for item in json.loads(train.read_text()):
        put_image(root, item['image'])
    put_image(root, PL_VAL)
    calls, embeddings = [], []
    original_gate = native.assets_gate

    def count_assets(work, *args):
        calls.append(args)
        return original_gate(work, *args)

    def embedding(work, mode):
        embeddings.append(mode)
        if mode == 'multi':
            raise ValueError('invalid certified multi tensor')
        return {key: {'sha256': key} for key in ('tensor', 'provenance', 'source')}

    monkeypatch.setattr(native, 'assets_gate', count_assets)
    monkeypatch.setattr(native, 'embedding_gate', embedding)
    smolora = dict(job, method='smolora', required_assets=job['required_assets'] + [
        {'ok': True, 'evidence': {k: {'sha256': k} for k in ('tensor', 'provenance', 'source')}}])
    verify = admission.validator(tmp_path)
    for row in (job, smolora, smolora):
        verify(row)
    multi = dict(smolora, instruction_mode='multi')
    for _ in range(2):
        with pytest.raises(ValueError, match='invalid certified multi tensor'):
            verify(multi)
    assert calls == [(mode, 'Places365', train, shot) for mode in ('single', 'multi')
                     for train, shot in ((True, 5), (False, None))]
    assert embeddings == ['single', 'multi']


@pytest.mark.parametrize(('kind', 'stage', 'evaluation'), [
    ('train', 4, native.TASKS[:4]), ('train', 6, native.TASKS),
    ('zero-shot', 6, native.ZERO_SHOT), ('qualitative', 6, ('ScienceQA', 'Flickr30k')),
    ('ablation', 6, native.TASKS), ('routing', 6, native.DATASETS),
])
def test_operation_uses_each_original_split(kind, stage, evaluation):
    required = list(admission._requirements(native, {'kind': kind, 'stage': stage, 'shot': None}))
    training = [(native.TASKS[stage - 1], True, None)] if kind == 'train' else []
    assert required == training + [(dataset, False, None) for dataset in evaluation]
