#!/usr/bin/env bash
# User-operated DC05: hash missing training assets; never train or use a GPU.
set -euo pipefail
LOG='NOT_CREATED (local preflight)'
trap 'rc=$?; echo "LOCAL_LOG: $LOG"; echo "DONE DC05_LOCAL exit=$rc"' EXIT
ROOT=/home/midori/Projects/CLMoE-VQE
if [ "$(hostname)" = 'user-G5500-V7' ] || [ ! -d "$ROOT/artifacts/sclab3" ]; then
  echo 'WRONG_MACHINE: 로컬 프로젝트 PC에서 실행하세요.'; exit 2
fi
if [ ! -t 0 ]; then
  echo 'INTERACTIVE_TERMINAL_REQUIRED: 로컬 터미널에서 직접 실행하세요.'; exit 4
fi
LOG=$(mktemp "$ROOT/artifacts/sclab3/DC05-train-export-XXXXXX.log")
echo '추가 학습 자산의 해시만 읽습니다. GPU·학습·원본 수정 없음. 비밀번호는 인증 프롬프트에만 입력하세요.' | tee "$LOG"
ssh -T -o BatchMode=no -o PreferredAuthentications=password -o PubkeyAuthentication=no -o NumberOfPasswordPrompts=1 -o ConnectTimeout=15 user@165.132.172.62 'bash -s' <<'REMOTE' 2>&1 | tee -a "$LOG"
bash <<'BASH'
set -euo pipefail
LOG='NOT_CREATED (remote preflight)'
trap 'rc=$?; echo "LOG: $LOG"; echo "DONE DC05 exit=$rc"' EXIT
if [ "$(hostname)" != 'user-G5500-V7' ] || [ "$HOME" != '/home/user' ]; then
  echo 'WRONG_MACHINE: 원본 자산이 있는 SCLAB3에서 실행하세요.'; exit 2
fi
EXPORT=$(mktemp -d "$HOME/midori/logs/DC05-scot-train-assets-$(date +%Y%m%d-%H%M%S)-XXXXXX")
LOG="$EXPORT/prepare.log"
/home/user/midori/vqa-paper-baselines/.venv-scot/bin/python -I -B - "$EXPORT" <<'PY' 2>&1 | tee "$LOG"
import hashlib, json, sys
from collections import Counter
from pathlib import Path

PAIR = '/home/user/midori/runs/scot-dual-amp-smoke-20261102-183711-dflye373'
EVAL_MANIFEST = '/home/user/midori/logs/DC03-scot-eval-assets-20261103-152608-QIgMuw/manifest.json'
EVAL_SHA256 = '2fc08dcfc26df7f6dd316600076efc45c4de042fb1e992815b9116b4b7114231'

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def identity(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)

pair = Path(PAIR).resolve()
eval_path = Path(EVAL_MANIFEST)
assert digest(eval_path) == EVAL_SHA256, 'Prior evaluation manifest changed'
evaluation = json.loads(eval_path.read_text())
assert evaluation['source_pair'] == str(pair)
meta = json.loads((pair / 'pair.json').read_text())
tasks = meta['tasks']
assert len(tasks) == len(set(tasks)) == 10 and tasks == evaluation['tasks']
runs = {}
args = {}
watched = [eval_path, pair / 'pair.json']
for variant in ('public', 'paper'):
    manifest_path = pair / variant / 'manifest.json'
    args_path = pair / variant / 'parsed-args.json'
    runs[variant] = json.loads(manifest_path.read_text())
    args[variant] = json.loads(args_path.read_text())
    assert digest(args_path) == runs[variant]['native_preflight_sha256']['parsed-args.json']
    for key, value in dict(train='karpathy_train', valid='karpathy_val', test='karpathy_test',
                           train_topk=160, valid_topk=100, epochs=1, seed=66666,
                           from_scratch=True).items():
        assert args[variant][key] == value, (variant, key)
    assert runs[variant]['tasks'] == tasks
    watched.extend((manifest_path, args_path))
data = Path(runs['public']['datasets']).resolve()
assert Path(runs['paper']['datasets']).resolve() == data
paths = {'datasets/COCO/features/train2014_obj36.h5': data / 'COCO/features/train2014_obj36.h5'}
for split in ('karpathy_train', 'karpathy_val'):
    for task in tasks:
        name = 'datasets/vqa/Partition_Q/' + split + '_' + task + '.json'
        paths[name] = data / name.removeprefix('datasets/')
# These existing assets will be reused on DC1, not downloaded again.
context_names = ('datasets/ImgId_cate_map.json', 'datasets/QuesId_task_map.json',
                 'datasets/vqa/karpathy_train.json', 'datasets/vqa/karpathy_val.json')
context = {entry['path']: entry for entry in evaluation['files'] if entry['path'] in context_names}
assert set(context) == set(context_names)
watched.extend(data / name.removeprefix('datasets/') for name in context)
watched.extend(paths.values())
before = {str(path): identity(path) for path in watched}
for name, entry in context.items():
    path = data / name.removeprefix('datasets/')
    assert digest(path) == entry['sha256'], ('Prior evaluation context changed', name)
counts = {}
for split in ('karpathy_train', 'karpathy_val'):
    for task in tasks:
        name = 'datasets/vqa/Partition_Q/' + split + '_' + task + '.json'
        rows = json.loads(paths[name].read_text())
        assert rows, ('Empty partition', name)
        sources = Counter()
        for row in rows:
            image = row['img_id']
            source = 'train2014' if 'train2014' in image else 'val2014' if 'val2014' in image else None
            assert source is not None, ('Unsupported feature source', image)
            sources[source] += 1
        counts[name] = dict(rows=len(rows), feature_source_counts=dict(sources))
print('HASHING_FILES:', len(paths), 'TOTAL_BYTES:', sum(before[str(p)][2] for p in paths.values()), flush=True)
files = [dict(path=name, source=str(path), bytes=before[str(path)][2], sha256=digest(path))
         for name, path in paths.items()]
assert before == {str(path): identity(path) for path in watched}, 'SOURCE_CHANGED_DURING_EXPORT'
record = dict(kind='SCoT-DC1-native-training-assets', source_pair=str(pair), tasks=tasks, files=files,
              prerequisite_evaluation_manifest_sha256=EVAL_SHA256,
              original_run_manifest_sha256={v: digest(pair / v / 'manifest.json') for v in runs},
              partitions=counts, training_contract={k: args['public'][k] for k in
                  ('train', 'valid', 'test', 'train_topk', 'valid_topk', 'epochs', 'seed')},
              scope='Full original train/validation partitions and missing full train2014 feature file; no new subset or training',
              provenance_limit='Original run did not record partition content hashes; these authenticate current source files, not historical byte equality')
manifest = Path(sys.argv[1]) / 'manifest.json'
with manifest.open('x') as stream:
    json.dump(record, stream, indent=2); stream.write('\n')
print('EXPORT_MANIFEST:', manifest)
print('MANIFEST_SHA256:', digest(manifest))
print('FILES:', len(files), 'TOTAL_BYTES:', sum(item['bytes'] for item in files))
print('SOURCE_UNCHANGED: yes; no GPU, training or original data modification')
PY
BASH
REMOTE
