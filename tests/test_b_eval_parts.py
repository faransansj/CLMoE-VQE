"""CPU evidence-parser tests only; synthetic records are not model/scorer proof."""
import copy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/yonsei_dc1/ours'))
from collect_llava_matrix import generation_resources, sha256, verify_generation_shards
from run_b_eval import generation_command, part_ranges
from run_b_stage import TASKS


def put_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def put_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))


@pytest.mark.parametrize('count,size,expected', [
    (2, 1000, [(0, 2)]),
    (1000, 1000, [(0, 1000)]),
    (1001, 1000, [(0, 500), (500, 1001)]),
    (2001, 1000, [(0, 667), (667, 1334), (1334, 2001)]),
    (7, 4, [(0, 3), (3, 7)]),
])
def test_balanced_parts(count, size, expected):
    assert part_ranges(count, size) == expected
    assert max(stop - start for start, stop in expected) <= size


@pytest.mark.parametrize('count,size', [(0, 1000), (1, 1000), (3, 2), (3, 1), (10, 0), (-1, 2), (2, True)])
def test_parts_reject_empty_rank_or_invalid_size(count, size):
    with pytest.raises(ValueError):
        part_ranges(count, size)


@pytest.fixture
def evidence(tmp_path):
    """Small, explicitly synthetic filesystem evidence for adversarial parser tests."""
    stage = 10
    stage_root = tmp_path / 'run' / f'stage-{stage:02d}-{TASKS[stage - 1]}'
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    (checkpoint / 'adapter.bin').write_bytes(b'parser-fixture-not-a-model')
    train_path = stage_root / 'stage-report.json'
    train = {'ok': True, 'scope': 'full', 'method': 'vanilla', 'direction': 'forward',
             'stage': stage, 'task': TASKS[stage - 1], 'checkpoint': str(checkpoint),
             'checkpoint_sha256': {'adapter.bin': sha256(checkpoint / 'adapter.bin')}}
    put_json(train_path, train)
    source = tmp_path / 'data/cl4vqa/test/test_q_recognition.json'
    questions = [{'question_id': index, 'text': f'question {index}', 'image': f'{index}.jpg',
                  'answer': str(index)} for index in range(7)]
    put_json(source, questions)
    cell = {'task': 'recognition', 'stage': stage, 'part_size': 4, 'questions': len(questions),
            'question_file': str(source), 'source_question_sha256': sha256(source),
            'evaluated_question_sha256': sha256(source), 'training_report': str(train_path),
            'training_report_sha256': sha256(train_path), 'generation_shards': []}
    ranges = part_ranges(len(questions), 4)
    for index, (start, stop) in enumerate(ranges):
        directory = stage_root / 'eval-native/recognition/parts' / f'part-{index:06d}'
        question_path = directory / 'questions.json'
        subset = questions[start:stop]
        put_json(question_path, subset)
        part = {**train, 'protocol': 'B', 'diagnostic_only': False, 'variant': 'native',
                'task': 'recognition', 'part_index': index, 'part_count': len(ranges), 'part_size': 4,
                'range_start': start, 'range_stop': stop, 'questions': stop - start,
                'source_questions': len(questions), 'source_question_file': str(source),
                'source_question_sha256': sha256(source), 'question_file': str(question_path),
                'evaluated_question_sha256': sha256(question_path), 'training_report': str(train_path),
                'training_report_sha256': sha256(train_path), 'started_at': 1, 'ended_at': 20,
                'wall_seconds': 19, 'reload_exact': True}
        for stream in ('predictions', 'reload-predictions'):
            executions, sidecars, merged_rows = [], [], []
            chunk = (len(subset) + 1) // 2
            for rank in range(2):
                rank_path = directory / stream / f'2_{rank}.jsonl'
                selected = subset[rank * chunk:(rank + 1) * chunk]
                rows = [{'question_id': row['question_id'], 'text': f"answer {row['question_id']}"} for row in selected]
                put_rows(rank_path, rows)
                merged_rows.extend(rows)
                command = generation_command('', Path('.'), checkpoint, question_path,
                                             rank_path.parent, tmp_path, 'vanilla')
                argv = command[command.index('--') + 1:] + ['--answers-file', str(rank_path),
                                                          '--num-chunks', '2', '--chunk-idx', str(rank)]
                execution = {'ok': True, 'rank': rank, 'local_rank': rank, 'world_size': 2,
                             'answers_sha256': sha256(rank_path), 'answer_count': len(rows),
                             'question_file_sha256': sha256(question_path), 'native_argv': argv,
                             'variant': 'native', 'ours_bank': None,
                             'generator': 'llava.eval.CLMoE.model_vqa_cc_instruction',
                             'observer_sha256': sha256(Path(__file__).resolve().parents[1] /
                                                       'scripts/yonsei_dc1/ours/run_llava_generator.py'),
                             'generation_calls': len(rows), 'generation_seconds': len(rows) * 2.0,
                             'started_at': 10 if stream == 'reload-predictions' else 2,
                             'ended_at': 18 if stream == 'reload-predictions' else 8,
                             'gpu': 'synthetic-parser-fixture', 'peak_allocated_bytes': 100,
                             'peak_reserved_bytes': 200}
                execution_path = rank_path.with_suffix('.execution.json')
                put_json(execution_path, execution)
                executions.append(execution)
                sidecars.extend({'path': str(path), 'sha256': sha256(path)} for path in (rank_path, execution_path))
            merged = directory / stream / 'merge.jsonl'
            put_rows(merged, merged_rows)
            proof = {'answers': str(merged), 'answers_sha256': sha256(merged),
                     'rank_resources': executions, 'sidecars': sidecars}
            if stream == 'predictions':
                part.update(proof)
            else:
                part['reload_proof'] = proof
        report_path = directory / 'part-report.json'
        put_json(report_path, part)
        cell['generation_shards'].append({'part_index': index, 'range_start': start, 'range_stop': stop,
                                          'part_report': str(report_path), 'part_report_sha256': sha256(report_path),
                                          'stream': 'predictions'})
    return cell


def update_part(cell, index, mutate):
    shard = cell['generation_shards'][index]
    path = Path(shard['part_report'])
    part = json.loads(path.read_text())
    mutate(part)
    put_json(path, part)
    shard['part_report_sha256'] = sha256(path)


def test_certifies_each_real_file_and_sums_all_ranks(evidence):
    rows, resources = verify_generation_shards(evidence, 'vanilla')
    assert [row['question_id'] for row in rows] == list(range(7))
    assert resources['questions'] == 7
    assert resources['inference_seconds'] == 14
    assert resources['inference_ms_per_question'] == 2000
    assert [(row['part_index'], row['rank'], row['questions']) for row in resources['per_rank']] == [
        (0, 0, 2), (0, 1, 1), (1, 0, 2), (1, 1, 2)]
    reload_cell = copy.deepcopy(evidence)
    for shard in reload_cell['generation_shards']:
        shard['stream'] = 'reload-predictions'
    assert verify_generation_shards(reload_cell, 'vanilla', reload=True)[0] == rows


@pytest.mark.parametrize('corruption', ['missing', 'overlap', 'reordered', 'duplicate'])
def test_rejects_incomplete_or_ambiguous_partition(evidence, corruption):
    shards = evidence['generation_shards']
    if corruption == 'missing':
        shards.pop()
    elif corruption == 'overlap':
        shards[1]['range_start'] = 2
    elif corruption == 'reordered':
        shards.reverse()
    else:
        shards[1] = copy.deepcopy(shards[0])
    with pytest.raises(ValueError):
        verify_generation_shards(evidence, 'vanilla')


def test_rejects_subset_content_tampering_even_with_updated_digest(evidence):
    def tamper(part):
        path = Path(part['question_file'])
        rows = json.loads(path.read_text())
        rows[0]['answer'] = 'changed-reference-with-same-question-id'
        put_json(path, rows)
        part['evaluated_question_sha256'] = sha256(path)
    update_part(evidence, 0, tamper)
    with pytest.raises(ValueError, match='exact original ordered contents'):
        verify_generation_shards(evidence, 'vanilla')


def test_rejects_modified_rank_sidecar(evidence):
    report = json.loads(Path(evidence['generation_shards'][0]['part_report']).read_text())
    path = Path(report['answers']).parent / '2_0.execution.json'
    execution = json.loads(path.read_text())
    execution['generation_seconds'] = 0.01
    put_json(path, execution)
    with pytest.raises(ValueError, match='sidecar evidence changed'):
        verify_generation_shards(evidence, 'vanilla')


def test_rejects_merged_answer_forgery_even_with_updated_digest(evidence):
    def tamper(part):
        path = Path(part['answers'])
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]['text'] = 'forged-answer-with-same-question-id'
        put_rows(path, rows)
        part['answers_sha256'] = sha256(path)
    update_part(evidence, 0, tamper)
    with pytest.raises(ValueError, match='actual rank outputs'):
        verify_generation_shards(evidence, 'vanilla')


def test_rejects_checkpoint_mutation(evidence):
    train = json.loads(Path(evidence['training_report']).read_text())
    (Path(train['checkpoint']) / 'adapter.bin').write_bytes(b'changed')
    with pytest.raises(ValueError, match='trained checkpoint changed'):
        verify_generation_shards(evidence, 'vanilla')


def test_rejects_final_reload_from_wrong_part(evidence):
    other = json.loads(Path(evidence['generation_shards'][1]['part_report']).read_text())
    update_part(evidence, 0, lambda part: part.update(reload_proof=other['reload_proof']))
    for shard in evidence['generation_shards']:
        shard['stream'] = 'reload-predictions'
    with pytest.raises(ValueError, match='another part/stream'):
        verify_generation_shards(evidence, 'vanilla', reload=True)


def test_existing_two_rank_evidence_remains_supported(evidence):
    part = json.loads(Path(evidence['generation_shards'][0]['part_report']).read_text())
    resources = generation_resources(part, 'vanilla')
    assert resources['questions'] == 3
    assert resources['inference_seconds'] == 6
    assert [row['questions'] for row in resources['per_rank']] == [2, 1]


def test_rejects_missing_actual_part_report(evidence):
    Path(evidence['generation_shards'][1]['part_report']).unlink()
    with pytest.raises(FileNotFoundError):
        verify_generation_shards(evidence, 'vanilla')


def test_rejects_reordered_rank_output_with_consistent_hashes(evidence):
    def tamper(part):
        path = Path(part['answers']).parent / '2_0.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        put_rows(path, list(reversed(rows)))
        execution = part['rank_resources'][0]
        execution['answers_sha256'] = sha256(path)
        execution_path = path.with_suffix('.execution.json')
        put_json(execution_path, execution)
        for sidecar in part['sidecars']:
            sidecar['sha256'] = sha256(sidecar['path'])
    update_part(evidence, 0, tamper)
    with pytest.raises(ValueError, match='rank ordered question coverage'):
        verify_generation_shards(evidence, 'vanilla')


def test_rejects_forged_full_merge_despite_consistent_full_digest(evidence, tmp_path):
    rows, _ = verify_generation_shards(evidence, 'vanilla')
    rows[0]['text'] = 'forged-full-answer'
    merged = tmp_path / 'assembled.jsonl'
    put_rows(merged, rows)
    evidence.update(answers=str(merged), answers_sha256=sha256(merged))
    with pytest.raises(ValueError, match='actual ordered part answers'):
        generation_resources(evidence, 'vanilla')
