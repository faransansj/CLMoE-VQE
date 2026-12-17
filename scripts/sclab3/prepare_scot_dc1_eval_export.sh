#!/usr/bin/env bash
# User-operated DC03 export: no assistant SCLAB access; no model execution.
set -euo pipefail
LOG='NOT_CREATED (local preflight)'
trap 'rc=$?; echo "LOCAL_LOG: $LOG"; echo "DONE DC03_LOCAL exit=$rc"' EXIT
ROOT=/home/midori/Projects/CLMoE-VQE
if [ "$(hostname)" = 'user-G5500-V7' ] || [ ! -d "$ROOT/artifacts/sclab3" ]; then
  echo 'WRONG_MACHINE: 로컬 프로젝트 PC에서 실행하세요.'; exit 2
fi
if [ ! -t 0 ]; then
  echo 'INTERACTIVE_TERMINAL_REQUIRED: 로컬 터미널에서 직접 실행하세요.'; exit 4
fi
LOG=$(mktemp "$ROOT/artifacts/sclab3/DC03-eval-export-XXXXXX.log")
echo 'SCLAB 원본 자산의 해시를 읽습니다. GPU·학습·데이터 수정 없음. 비밀번호는 인증 프롬프트에만 입력하세요.' | tee "$LOG"
ssh -T -o BatchMode=no -o PreferredAuthentications=password -o PubkeyAuthentication=no   -o NumberOfPasswordPrompts=1 -o ConnectTimeout=15 user@165.132.172.62 'bash -s' <<'REMOTE' 2>&1 | tee -a "$LOG"
bash <<'BASH'
# DC03-scot-eval-assets — 변경: 새 해시 manifest·로그만 생성; 데이터/모델 수정·학습 없음
set -euo pipefail
LOG='NOT_CREATED (preflight)'
trap 'rc=$?; echo "LOG: $LOG"; echo "DONE DC03 exit=$rc"' EXIT
if [ "$(hostname)" != 'user-G5500-V7' ] || [ "$HOME" != '/home/user' ]; then
  echo 'WRONG_MACHINE: 원본 자산이 있는 SCLAB3에서 실행하세요.'; exit 2
fi
EXPORT=$(mktemp -d "$HOME/midori/logs/DC03-scot-eval-assets-$(date +%Y%m%d-%H%M%S)-XXXXXX")
LOG="$EXPORT/prepare.log"
/home/user/midori/vqa-paper-baselines/.venv-scot/bin/python -I -B - "$EXPORT" <<'PY' 2>&1 | tee "$LOG"
import hashlib, json, sys
from collections import Counter
from pathlib import Path
pair = Path('/home/user/midori/runs/scot-dual-amp-smoke-20261102-183711-dflye373').resolve()
meta = json.loads((pair / 'pair.json').read_text())
run = json.loads((pair / 'public/manifest.json').read_text())
args = json.loads((pair / 'public/parsed-args.json').read_text())
assert args['test'] == 'karpathy_test' and args['valid_topk'] == 100
assert len(meta['tasks']) == 10 and len(set(meta['tasks'])) == 10
data = Path(run['datasets']).resolve()
model = Path(run['model']['path']).resolve()
categories = json.loads((data / 'ImgId_cate_map.json').read_text())
paths = {}
for name in ('QuesId_task_map.json', 'ImgId_cate_map.json'):
    paths['datasets/' + name] = data / name
for name in ('karpathy_train.json', 'karpathy_val.json', 'karpathy_test.json',
             'v2_mscoco_train2014_annotations.json', 'v2_mscoco_val2014_annotations.json',
             'trainval_ans2label.json', 'trainval_label2ans.json'):
    paths['datasets/vqa/' + name] = data / 'vqa' / name
selected = {}
sources = Counter()
for task in meta['tasks']:
    name = 'vqa/Partition_Q/karpathy_test_' + task + '.json'
    path = data / name
    paths['datasets/' + name] = path
    rows = json.loads(path.read_text())
    rows = [r for r in rows if categories.get(r['img_id']) in range(80)][:100]
    assert len(rows) == 100, ('Unexpected native evaluation size', task, len(rows))
    selected[task] = [r['question_id'] for r in rows]
    for row in rows:
        image = row['img_id']
        source = 'train2014' if 'train2014' in image else 'val2014' if 'val2014' in image else None
        assert source is not None, ('Unexpected image source', image)
        sources[source] += 1
for source in sources:
    name = 'COCO/features/' + source + '_obj36.h5'
    paths['datasets/' + name] = data / name
for name in run['model']['files_sha256']:
    paths['models/t5-base/' + name] = model / name
for variant in ('public', 'paper'):
    for name in ('parsed-args.json', 'runtime-packages.json', 'preflight-model-config.json'):
        paths['provenance/' + variant + '/' + name] = pair / variant / name
def identity(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
before = {name: identity(path) for name, path in paths.items()}
print('HASHING_FILES:', len(paths), 'TOTAL_BYTES:', sum(x[2] for x in before.values()), flush=True)
files = []
for name, path in paths.items():
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    files.append(dict(path=name, source=str(path), bytes=before[name][2], sha256=digest.hexdigest()))
if before != {name: identity(path) for name, path in paths.items()}:
    raise SystemExit('SOURCE_CHANGED_DURING_HASHING')
record = dict(kind='SCoT-DC1-native-evaluation-assets', source_pair=str(pair), files=files,
              test='karpathy_test', valid_topk=100, tasks=meta['tasks'], selected_question_ids=selected,
              feature_source_counts=dict(sources), scope='Same native smoke evaluation; full selected feature files, no new subset')
manifest = Path(sys.argv[1]) / 'manifest.json'
with manifest.open('x') as stream:
    json.dump(record, stream, indent=2); stream.write('\n')
print('EXPORT_MANIFEST:', manifest)
print('MANIFEST_SHA256:', hashlib.sha256(manifest.read_bytes()).hexdigest())
print('FEATURE_SOURCES:', dict(sources))
print('FILES:', len(files), 'TOTAL_BYTES:', sum(item['bytes'] for item in files))
print('SOURCE_UNCHANGED: yes; no GPU, model execution or data modification')
PY
BASH
REMOTE
