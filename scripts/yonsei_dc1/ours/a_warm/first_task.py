"""Test the no-treatment control: entire task-zero checkpoint bytes, predictions and routing."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from recover import DEST


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workstation-vqa', action='store_true')
    args = parser.parse_args()
    submits = json.loads((DEST / 'submissions-node24.json').read_text())
    sources = DEST.parents[1] / 'ours-campaign'
    proof = {}
    for name, stream in submits['streams'].items():
        if stream['scope'] != 'full':
            continue
        summary = DEST / stream['summary']
        if args.workstation_vqa and name.startswith('A-VQA-'):
            summary = DEST / 'workstation-verification' / (name + '.json')
        comparison = json.loads(summary.read_text())
        baseline = sources / stream['baseline_summary']
        old, = json.loads(baseline.read_text())['runs']
        new, = comparison['runs']
        assert comparison['ok'] is True and comparison['pairing']['baseline_summary_sha256'] == digest(baseline)
        stages = [r['checkpoint_hashes'][0]['sha256'] for r in (old, new)]
        task = new['profile']['tasks'][0]
        assert all(Path(r['checkpoint_hashes'][0]['path']).name == f'ours_stage_00_{task}.pth' for r in (old, new))
        equality = {s: new['matrices'][s]['all'][task] == old['matrices'][s]['all'][task] for s in new['matrices']}
        record = {'treatment_summary_sha256': digest(summary), 'baseline_summary_sha256': digest(baseline),
                  'task': task, 'baseline_checkpoint_sha256': stages[0], 'treatment_checkpoint_sha256': stages[1],
                  'stage_zero_checkpoint_bitwise_identical': stages[0] == stages[1], 'scores_identical': equality}
        record['treatment_summary'] = str(summary.relative_to(DEST))
        # These archived standard baseline provenance files also authenticate exact answers/routes.
        base_raw = sources / name / 'provenance.json'
        if base_raw.is_file():
            assert digest(base_raw) == old['provenance_sha256']
            treatment = gzip.decompress((DEST / 'runs' / name / 'provenance.json.gz').read_bytes())
            assert hashlib.sha256(treatment).hexdigest() == new['provenance_sha256']
            def first_rows(raw):
                return {r['result']['split']: {k: r['result'][k] for k in ('predictions', 'routing', 'question_ids')} for r in raw['evaluation_rows'] if r['args'] == [0]}
            record['stage_zero_outputs_identical'] = first_rows(json.loads(base_raw.read_text())) == first_rows(json.loads(treatment))
        proof[name] = record
    if len(proof) != 12:
        raise ValueError('The first-task control requires all twelve full paired streams')
    output = ('first-task-control-workstation-vqa.json' if args.workstation_vqa else 'first-task-control.json')
    with (DEST / output).open('x') as handle:
        json.dump({'runs': proof}, handle, indent=2, allow_nan=False); handle.write('\n')


if __name__ == '__main__':
    main()
