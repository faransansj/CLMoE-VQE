"""Stage 0-0 only: run one native dataset per process; combine both receipts before 0-A."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

if __package__ in ('', None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Native all-category populations (not raw COCO, test, or a held-out group).
STANDARDS = {
    'nextqa': (10, 62, 37231, 5289, ('CW', 'TN', 'TC', 'DL', 'DB', 'DC', 'DO', 'CH')),
    'vqav2': (66666, 500, 537503, 23719, tuple('q_' + task for task in
              'recognition location judge commonsense count action color type subcategory causal'.split())),
}
# Compact commitments from scot-remaining/{nextqa-readiness-2692481,readiness-2684550}.json.
# Bind offline combination to the actual per-task ordered ID lists and T5 weights/tokenizer,
# not an expected count or ID hash supplied by the report being checked.
INPUT_PINS = {
    'nextqa': '74858660bca8dda6c53525ee82019b18d9c20e07b22aeb0915020458bcb67493',
    'vqav2': 'ee088c107dcde0fd1d1ff9c126a81c09edcf262668ed4530433d6811cdbfccc3',
}
SCHEMA = 'come-stage0-0/1'
ROUTER = {'modality': 'joint', 'feature_dim': 2816, 'ridge': 1.0}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def id_digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def input_digest(provenance):
    inputs = {k: provenance[k] for k in ('selection', 'model_files_sha256')}
    return hashlib.sha256(json.dumps(inputs, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def record_id(dataset, row):
    return f"{row['video']}_{row['qid']}" if dataset == 'nextqa' else row['question_id']


def sample_ids(dataset, records, budget, seed, previous):
    """Uniform over distinct native IDs in partition order, not duplicate annotations.

    Use the first native row for a repeated ID and never reuse an earlier task's exemplar.
    No native partition or annotation is rewritten.
    """
    import torch

    first = {}
    for i, record in enumerate(records):
        qid = record_id(dataset, record)
        if qid not in previous:
            first.setdefault(qid, i)
    require(len(first) >= budget, 'Insufficient distinct train IDs for the fixed memory budget')
    perm = torch.randperm(len(first), generator=torch.Generator().manual_seed(seed))[:budget].tolist()
    rows = list(first.values())
    return [rows[i] for i in perm]


def paired_batches(ds, indices, dataset, args):
    """Prove the native collator actually delivered the requested IDs, once, in order."""
    from torch.utils.data import DataLoader, Subset

    loader = DataLoader(Subset(ds, indices), batch_size=args.batch_size, num_workers=args.num_workers,
                        shuffle=False, collate_fn=ds.collate_fn)
    offset = 0
    for batch in loader:
        actual = batch['question_ids']
        ids = [record_id(dataset, ds.data[i]) for i in indices[offset:offset + len(actual)]]
        require(len(actual) and list(map(str, actual)) == list(map(str, ids)),
                'Collated question IDs differ from the selected native rows')
        offset += len(ids)
        yield ids, batch
    require(offset == len(indices), 'Incomplete native ID coverage')


def accuracy(n, encoder, embedding):
    return dict(n=n, encoder_correct=encoder, embedding_correct=embedding,
                encoder_accuracy_pct=100 * encoder / n, embedding_accuracy_pct=100 * embedding / n,
                delta_pp=100 * (embedding - encoder) / n)


def summarize(report):
    """Recompute from paired per-question predictions; never trust a submitted pass flag."""
    dataset = report['dataset']
    seed, budget, ntrain, nval, tasks = STANDARDS[dataset]
    require(report['schema'] == SCHEMA and report['protocol'] == 'standard'
            and report['device'] == 'cpu' and report['seed'] == seed and report['memory_per_task'] == budget
            and report['router'] == ROUTER and report['tasks'] == list(tasks), 'Nonstandard gate configuration')
    provenance = report['provenance']
    from scripts.stage0_come.native_gate_inputs import READINESS_SHA256
    require(provenance['readiness_sha256'] == READINESS_SHA256[dataset], 'Wrong native readiness digest')
    require(input_digest(provenance) == INPUT_PINS[dataset], 'Unrecognized native population or model digest')
    selection = provenance['selection']
    parts = report['parts']
    require(set(parts) == set(tasks) == set(selection['train']) == set(selection['val']), 'Incomplete task set')
    require(sum(selection['train'][task]['count'] for task in tasks) == ntrain, 'Incomplete train population')
    memory, validation, scores = set(), set(), {}
    enc_total = emb_total = 0
    for label, task in enumerate(tasks):
        part = parts[task]
        ids = part['memory_ids']
        require(len(ids) == len(set(ids)) == budget and memory.isdisjoint(ids), 'Invalid train memory IDs')
        require(part['sampling_seed'] == seed + label, 'Wrong task sampling seed')
        memory.update(ids)
        rows = part['validation']  # [native question ID, encoder expert index, embedding expert index]
        ids = [r[0] for r in rows]
        pop = selection['val'][task]
        require(len(ids) == len(set(ids)) == pop['count'] and len(ids) > 0 and validation.isdisjoint(ids)
                and id_digest(ids) == pop['ids_sha256'], 'Wrong validation ID coverage: ' + task)
        validation.update(ids)
        enc = emb = 0
        for _, encoder, embedding in rows:
            require(all(type(x) is int and 0 <= x < len(tasks) for x in (encoder, embedding)),
                    'Prediction outside the native task set')
            enc += encoder == label
            emb += embedding == label
        scores[task] = accuracy(len(ids), enc, emb)
        enc_total += enc
        emb_total += emb
    require(len(validation) == nval and memory.isdisjoint(validation), 'Incomplete val or train/val leakage')
    # Exact integer test: equality at -1.0 percentage point passes. Pool questions, not tasks.
    return dict(**accuracy(nval, enc_total, emb_total), per_task=scores, tolerance_pp=1.0,
                passed=100 * (enc_total - emb_total) <= nval)


def evaluate(args, model, bank, encoder_features, datasets):
    import torch
    from ours_core.router import RidgeRouter
    from ours_vlt5.src.come_vlt5 import embedding_router_features

    seed, budget, _, _, tasks = STANDARDS[args.dataset]
    require(tuple(datasets) == tasks, 'Unexpected native task order')
    require(all(p.device.type == 'cpu' for p in model.parameters()), 'Stage 0-0 is CPU-only')
    model.eval()
    routers = [RidgeRouter(2816, budget, seed=seed, ridge=ROUTER['ridge'], modality=ROUTER['modality'])
               for _ in range(2)]
    parts = {}
    selected = set()
    selection = args.gate_provenance['selection']

    def features(batch, size):
        pair = encoder_features(model, bank, batch), embedding_router_features(model, batch)
        require(all(x.shape == (size, 2816) and x.device.type == 'cpu' for x in pair),
                'Feature pairs must cover exactly the same native IDs on CPU')
        return pair

    with torch.inference_mode():
        for label, (task, (train, _)) in enumerate(datasets.items()):
            task_seed = seed + label
            require(len(train) == len(train.data) == selection['train'][task]['count'], 'Incomplete train loader')
            indices = sample_ids(args.dataset, train.data, budget, task_seed, selected)
            part = parts[task] = dict(sampling_seed=task_seed, memory_ids=[], validation=[])
            chunks = [[], []]
            for ids, batch in paired_batches(train, indices, args.dataset, args):
                for bucket, x in zip(chunks, features(batch, len(ids))):
                    bucket.append(x)
                part['memory_ids'].extend(ids)
            selected.update(part['memory_ids'])
            for router, bucket in zip(routers, chunks):
                router.observe(torch.cat(bucket), label, seed=task_seed)
        for router in routers:
            router.fit(len(tasks), 'cpu')
        for task, (_, val) in datasets.items():
            require(len(val) == len(val.data) == selection['val'][task]['count'], 'Incomplete validation loader')
            for ids, batch in paired_batches(val, range(len(val)), args.dataset, args):
                a, b = (r.predict(x).tolist() for r, x in zip(routers, features(batch, len(ids))))
                parts[task]['validation'].extend([q, u, v] for q, u, v in zip(ids, a, b))
    report = dict(schema=SCHEMA, dataset=args.dataset, protocol='standard', device='cpu', tasks=list(tasks),
                  seed=seed, memory_per_task=budget, router=ROUTER, provenance=args.gate_provenance, parts=parts)
    report['summary'] = summarize(report)
    return report


def combine(paths):
    datasets = {}
    for path in paths:
        raw = Path(path).read_bytes()
        report = json.loads(raw)
        dataset = report['dataset']
        require(dataset in STANDARDS and dataset not in datasets, 'Need one receipt for each dataset')
        summary = summarize(report)
        require(report['summary'] == summary, 'Receipt summary does not match paired predictions')
        datasets[dataset] = dict(receipt_sha256=hashlib.sha256(raw).hexdigest(), summary=summary)
    require(set(datasets) == set(STANDARDS), 'Both certified datasets are required')
    passed = all(row['summary']['passed'] for row in datasets.values())
    return dict(schema=SCHEMA, datasets=datasets, passed=passed,
                router_for_all_s0_arms='embedding' if passed else 'w0_encoder',
                efficiency_gate='5.12M deployment parameters' if passed else 'deployment storage <= S0-0')


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dataset', choices=STANDARDS)
    mode.add_argument('--combine', type=Path, nargs=2, metavar=('NEXTQA_JSON', 'VQAV2_JSON'))
    parser.add_argument('--output', type=Path, required=True, help='New JSON receipt; existing files are not replaced')
    if '--combine' not in argv:
        from scripts.stage0_come import native_gate_inputs
        parser.add_argument('--batch-size', type=int, default=32)
        parser.add_argument('--num-workers', type=int, default=0)
        native_gate_inputs.add_arguments(parser)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists():
        parser.error('output already exists: ' + str(output))
    if args.combine:
        report = combine(args.combine)
    else:
        if args.batch_size < 1 or args.num_workers < 0:
            parser.error('batch-size must be positive and num-workers nonnegative')
        report = evaluate(args, *native_gate_inputs.load(args))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as f:
        json.dump(report, f, separators=(',', ':'), allow_nan=False)
        f.write('\n')
    print(json.dumps(report if args.combine else report['summary']))


if __name__ == '__main__':
    main()
