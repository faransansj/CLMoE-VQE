"""Render the manuscript's composition comparisons. Inputs are verified worker products, not training logs."""
import argparse
import json
from hashlib import sha256
from booktabs import grouped_table, table
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
HIST = ROOT / 'artifacts/sclab3/xattn-o-comp-20261130/composition-baseline-comparison.json'
FOLDS = tuple(f'G{i}' for i in range(5))
PANELS = ('novel', 'seen')


def load(path):
    return json.loads(path.read_text())


def ap(flat, fold):
    return tuple(x for panel in PANELS for x in flat[fold][panel])


def report(warm_path, er_path):
    reference = load(HIST)['per_fold_AP']
    archived = {'ER (RTX 3090)': reference['ER'], 'Public SCoT (L40S)': reference['scot_public'],
                'Q/V+O top-1 (L40S)': reference['ours_hard'], 'Q/V+O cal. (L40S)': reference['ours_cal']}
    if warm_path is None:
        methods = archived
        caption = 'Historical reference only (Table 7); no new rebuttal runs. Equal-weight means over G0--G4.'
    else:
        warm = load(warm_path)
        if warm.get('status') != 'verified' or warm.get('method') != 'warm_qv' or set(warm['folds']) != set(FOLDS):
            raise ValueError('1A needs the verified five-fold Q/V summary')
        methods = {}
        for policy, label in [('hard', 'Q/V top-1'), ('cal', 'Q/V cal.')]:
            methods[label] = {f: {p: [warm['folds'][f]['metrics'][policy][p][k] for k in ('AP7', 'AP6')]
                                  for p in PANELS} for f in FOLDS}
        comparison = load(er_path)
        if (comparison['status'], comparison['scope'], comparison['seed'], comparison['lr']) != ('verified', '1B_er_comp', 6666, 1e-4):
            raise ValueError('1B comparison is not a verified 6666/1e-4 ER run')
        warm_sha = sha256(warm_path.read_bytes()).hexdigest()
        if any(comparison['verification'][f]['parent_1A']['sha256'] != warm_sha for f in FOLDS):
            raise ValueError('1B was not admitted from this verified 1A attempt')
        er = comparison['per_fold_AP']['ER_L40S']
        if set(er) != set(FOLDS):
            raise ValueError('1B needs the five-fold L40S comparison')
        methods.update({'ER': er, **{k: v for k, v in archived.items() if k != 'ER (RTX 3090)'}})
        caption = 'L40S composition comparison. Experts use $10^{-3}$ and replay/merging use $10^{-4}$. AP$_7$ omits CW; AP$_6$ also omits DB.'
    headers = ('System / policy', 'Novel AP$_7$', 'Novel AP$_6$', 'Seen AP$_7$', 'Seen AP$_6$')
    table(caption, headers, [(n, list(map(mean, zip(*(ap(data, f) for f in FOLDS), strict=True))))
                             for n, data in methods.items()], [3] * 4)
    if warm_path is None:
        return
    # Compare methods WITHIN a fold; a high-scoring fold is not a better treatment.
    for panel in PANELS:
        groups = []
        for fold in (*FOLDS, 'Mean'):
            rows = []
            for policy, label in [('hard', 'Q/V top-1'), ('cal', 'Q/V cal.')]:
                m = warm['macro_mean'] if fold == 'Mean' else warm['folds'][fold]['metrics']
                rows.append((f'{fold}: {label}', [m[policy][panel][k] for k in ('AP7', 'AP6', 'BWT')]))
            groups.append(rows)
        grouped_table(f'Warm Q/V, {panel.title()} compositions: full folds and equal-fold mean. Both policies use the same bank.',
                      ('Fold / policy', 'AP$_7$', 'AP$_6$', 'BWT'), groups, [3] * 3)
    grouped_table('ER hardware control, seed 6666. Within-fold comparison at the same learning rate.',
                  ('Fold / device', *headers[1:]), [[(f'{f}: RTX 3090', ap(reference['ER'], f)),
                                                     (f'{f}: L40S', ap(er, f))] for f in FOLDS], [3] * 4)
    rows = [(f, [x-y for x, y in zip(ap(er, f), ap(reference['ER'], f), strict=True)]) for f in FOLDS]
    print('ER L40S minus historical RTX 3090 (percentage points; fold differences are not ranked):\n')
    print('| Fold | Novel AP₇ | Novel AP₆ | Seen AP₇ | Seen AP₆ |\n|---|---:|---:|---:|---:|')
    for name, values in [*rows, ('Mean', list(map(mean, zip(*(r for _, r in rows), strict=True))))]:
        print('| ' + ' | '.join([name, *(f'{v:+.4f}' for v in values)]) + ' |')
    print(f"\nAll paired ER stage-matrix cells exactly equal: {comparison['all_matrix_cells_exact']}. "
          f"Largest absolute cell difference: {comparison['max_abs_matrix_difference_pp']:.6g} pp. "
          "This compares scores, not per-question answer identity.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--historical-only', action='store_true', help='Render historical anchors, not rebuttal evidence')
    source.add_argument('--verified', type=Path, nargs=2, metavar=('WARM_SUMMARY', 'ER_COMPARISON'))
    args = parser.parse_args()
    report(*(args.verified or (None, None)))
