"""CPU-only comparison of a recovered C1 attempt to the verified L40S Q/V+O control."""
import argparse
from collections import Counter
from fractions import Fraction
import gzip
import hashlib
import json
import math
from pathlib import Path
import tarfile


HERE = Path(__file__).resolve().parent
DONOR = HERE.parents[2] / 'artifacts/sclab3/xattn-o-comp'
REPORT_SHA = '0e0dda3f421b870974e75476eda19e03e5a0001ef6ced206a95a94a0f8f31b23'
POLICIES = ('hard', 'cal')
PANELS = ('novel', 'seen')
DESCRIPTIVE = ('DL', 'DB', 'DC', 'DO')
VISUAL = 1_581_312
LORA = 1_032_192


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def decision(novel, seen, positive_folds):
    """First matching rule wins; no rounding or secondary outcomes enter the decision."""
    if seen < -1:
        return 'large_seen_loss'
    if novel >= 0.5 and positive_folds >= 4 and seen >= -0.5:
        return 'recovery'
    if novel >= 0.5 and seen < -0.5:
        return 'tradeoff'
    if novel <= -0.5:
        return 'novel_decline'
    return 'inconclusive'


def historical(p):
    # The pinned VERIFIED report authenticates each summary, which authenticates each
    # consumed member. Never extract or deserialize weights, nor trust an archive path.
    report_path = DONOR / 'results-report.json'
    need(p.sha(report_path) == REPORT_SHA, 'Changed verified historical report')
    report = p.read(report_path)
    need(report['state'] == 'VERIFIED' and report['science_campaign'] == p.METHOD and
         set(report['folds']) == set(p.FOLDS), 'Wrong historical comparator')
    names = ('summary.json', 'evaluation.json', 'training.json', 'population.json', 'validation-selection.json')
    wanted = {f'runs/{fold}/{name}': (fold, name) for fold in p.FOLDS for name in names}
    # Its first post-CW expansion records the trained CW hashes as source tensors.
    first_expansion = 'snap/warm_init_01.json'
    wanted.update({f'runs/{f}/{first_expansion}': (f, first_expansion) for f in p.FOLDS})
    old = {fold: {} for fold in p.FOLDS}
    with tarfile.open(DONOR / 'results.tar.gz', mode='r|gz') as archive:
        for entry in archive:
            if entry.name not in wanted:
                continue
            fold, name = wanted[entry.name]
            need(entry.isfile() and name not in old[fold] and 0 < entry.size <= 16 << 20,
                 'Unexpected historical member: ' + entry.name)
            data = archive.extractfile(entry).read()
            old[fold][name] = (hashlib.sha256(data).hexdigest(), json.loads(data))
    for fold, files in old.items():
        need(set(files) == {*names, first_expansion}, 'Missing historical members: ' + fold)
        sha, summary = files['summary.json']
        need(sha == report['folds'][fold]['sha256'] and summary['fold'] == fold and
             summary['gate'] == 'passed' and summary['campaign'] == p.METHOD, 'Wrong control summary: ' + fold)
        for name in names[1:]:
            need(files[name][0] == summary['evidence_sha256'][name], 'Changed control evidence: ' + fold + '/' + name)
        need(files[first_expansion][0] == files['training.json'][1]['warm_receipts']['warm_init_01.json'],
             'Changed historical trained CW tensor fingerprints: ' + fold)
        old[fold] = {n: pair[1] for n, pair in files.items()}
        old[fold]['summary_sha256'] = sha
    return report, old


def verify_stage(p, ready, out, i, stage, reference, matrices, history, engine, rule):
    fold = out.name
    name = p.TASKS[i]
    trace = out / f'decisions-{i:02}.jsonl.gz'
    answers = out / f'predictions-{i:02}.jsonl.gz'
    need((stage['stage'], stage['task']) == (i, name) and stage['trace_sha256'] == p.sha(trace) and
         stage['predictions_sha256'] == p.sha(answers), 'Wrong C1 test traces: ' + str(trace))
    expected = list(p.parts(fold, 'test', i))
    need(len(stage['parts']) == len(reference['parts']) == len(expected), 'Wrong number of native test blocks')
    native = {policy: {} for policy in POLICIES}
    with gzip.open(trace, 'rt') as decisions, gzip.open(answers, 'rt') as predictions:
        for (task, group), proof, control in zip(expected, stage['parts'], reference['parts']):
            t, g, records = json.loads(next(decisions))
            population = p.population(ready, 'test', task, group)
            ids = [r[0] for r in records]
            ident = (task, group, len(ids), p.digest(ids))
            for record in (proof, control):
                need(ident == tuple(record[k] for k in ('task', 'group', 'n', 'ids_sha256')),
                     f'Wrong matched test IDs: {fold}/{name}/{task}/{group}')
            need((t, g) == (task, group) and len(set(ids)) == len(ids) == population['count'] and
                 ident[-1] == population['ids_sha256'], 'Wrong native item order, group or coverage')
            panel = 'all' if group is None else 'novel' if group == fold else 'seen'
            hard, cal, first, chosen = [], [], [], []
            for r in records:
                expert, ans, _ = engine.decide(engine.checked(r), *rule)
                row = json.loads(next(predictions))
                need((row['fold'], row['stage'], row['task'], row['group'], row['panel'], row['question_id'],
                      row['top1_expert'], row['top1'], row['calibrated_expert'], row['calibrated']) ==
                     (fold, i, task, group, panel, r[0], r[1], r[2], expert, ans), 'Question/policy replay mismatch')
                hard.append(r[2]); cal.append(ans); first.append(r[1]); chosen.append(expert)
            for key, values in [('hard_answers', hard), ('cal_answers', cal), ('hard_routes', first), ('cal_routes', chosen)]:
                need(p.digest(values) == proof[key + '_sha256'], 'Changed ordered ' + key)
            if group is None:
                need(ids == history['question_ids'][task] and hard == [history['predictions'][q] for q in ids] and
                     Counter(map(str, first)) == history['routing'][task], 'Native hard test history differs')
            if i == 0:
                need(all(proof[k] == control[k] for k in ('hard_answers_sha256', 'hard_routes_sha256')),
                     'CW top-1 predictions/routes differ from verified control')
            for policy in POLICIES:
                score = proof['native_scores'][policy]
                need(math.isfinite(score) and 0 <= score <= 100, 'Invalid native WUPS')
                native[policy][task, group] = (score, len(ids))
        need(not decisions.read(1) and not predictions.read(1), 'Extra test blocks or predictions')
    for policy in POLICIES:
        blocks = native[policy]
        for task in p.TASKS[:i+1]:
            need(matrices[policy]['all'][name][task] == blocks[task, None][0], 'Wrong all-panel cell')
            if task == 'CW':
                continue
            # score_stage weights the four native group scores by question count, in
            # native group order, then rounds Seen ONLY, to two decimal places.
            total = 0.
            n = 0
            for group in p.FOLDS:
                if group != fold:
                    value, count = blocks[task, group]
                    total += value * count
                    n += count
            need(matrices[policy]['novel'][name][task] == blocks[task, fold][0] and
                 matrices[policy]['seen'][name][task] == round(total/n, 2), 'Wrong official Novel/Seen score')
    for panel, key in zip(p.LABELS, ('scores', 'scores_comp', 'scores_noncomp')):
        need(matrices['hard'][panel][name] == history[key], 'Hard matrix differs from chronological native evaluation')


def check_selection(p, ready, out, tr, val, old):
    p.verify_selection(val)
    fold = out.name
    counts = {t + ':' + g: p.population(ready, 'val', t, g)['count'] for t, g in p.parts(fold, 'val')}
    trace = out / 'val-decisions.jsonl.gz'
    need((val['split'], val['fold']) == ('val', fold) and val['counts'] == counts == old['counts'] and
         val['n'] == sum(counts.values()) and val['generation'] == old['generation'] and
         val['decisions_sha256'] == p.sha(trace) and val['training_sha256'] == p.sha(out / 'training.json') and
         val['checkpoint_sha256'] == tr['checkpoints']['ours_stage_07_CH.pth'], 'Invalid validation-only policy lock')
    with gzip.open(trace, 'rt') as stream:
        for task, group in p.parts(fold, 'val'):
            t, g, rows = json.loads(next(stream))
            population = p.population(ready, 'val', task, group)
            need((t, g) == (task, group) and len(rows) == population['count'] and
                 p.digest([r[0] for r in rows]) == population['ids_sha256'], 'Wrong eligible calibration population')
        need(not stream.read(1), 'Extra validation records')


def fold_evidence(p, ready, out, marker, old):
    from calibrate import DecisionEngine
    from run import profile

    fold = out.name
    pop, tr, strict, val, ev, freeze, exited, adm = [p.read(out / n) for n in (
        'population.json', 'training.json', 'strict-reload.json', 'validation-selection.json', 'evaluation.json',
        'visual-freeze.json', 'exit.json', 'launch-admission.json')]
    base = old['training.json']
    heval = old['evaluation.json']
    control_pop = old['population.json']
    summary = old['summary.json']
    need(pop['identity'] == marker and pop['fold'] == fold and pop['profile'] == tr['profile'] == profile(p, fold) and
         all(pop[k] == control_pop[k] for k in ('dimensions', 'input_sha256', 'readiness_sha256')) and
         pop['readiness_sha256'] == p.READINESS_SHA, 'Wrong treatment or native input set: ' + fold)
    uuid = marker['assigned'][fold]
    need(exited == dict(fold=fold, returncodes={'train': 0, 'validate': 0, 'test': 0}, uuid=uuid) and
         adm['device']['uuid'] == tr['device_uuid'] == uuid and tr['gpu'] == base['gpu'] == 'NVIDIA L40S',
         'Wrong fold exit or device: ' + fold)
    expected = base['native_train_argv'].copy()
    output_flag = expected.index('--output') + 1
    expected[output_flag] = tr['native_train_argv'][output_flag]
    need(tr['native_train_argv'] == expected and tr['env_freeze'] == base['env_freeze'], 'Changed native flags or training environment')
    need(tr['epochs'] == base['epochs'] and tr['optimizer_lrs'] == base['optimizer_lrs'], 'Unmatched update budget: ' + fold)
    need(len(tr['history']) == len(ev['stages']) == len(freeze['stages']) == len(p.TASKS) and ev['fold'] == fold and
         ev['strict_hard_stage_parity'] is True and ev['selection_sha256'] == p.sha(out / 'validation-selection.json'),
         'Incomplete chronological evaluation')
    need(strict['exact'] is True and strict['result_sha256'] == p.digest(tr['history'][-1]) and
         strict['checkpoint_sha256'] == tr['checkpoints']['ours_final.pth'] == p.sha(out / 'snap/ours_final.pth'),
         'Wrong final strict reload')
    check_selection(p, ready, out, tr, val, old['validation-selection.json'])
    chosen = val['chosen']; engine = DecisionEngine(val['generation'])
    rule = (chosen['g'], chosen['lam'], chosen['tau'])
    need(freeze['fold'] == fold and all(freeze[k] is True for k in ('cw_bank_exact', 'cw_router_exact', 'cw_top1_exact')) and
         freeze['control_summary_sha256'] == pop['control_summary_sha256'] == old['summary_sha256'] and
         freeze['control_training_sha256'] == summary['evidence_sha256']['training.json'] and
         freeze['control_cw_checkpoint_sha256'] == base['checkpoints']['ours_stage_00_CW.pth'] and
         freeze['cw_prediction_sha256'] == p.digest(base['history'][0]['predictions']) and
         tr['history'][0]['predictions'] == base['history'][0]['predictions'], 'Pre-treatment CW parity failed: ' + fold)
    cw = old['snap/warm_init_01.json']
    cw_visual = cw['visual_initialized']
    need(len(cw['targets']) == 84 and cw_visual and
         freeze['stages'][0]['shared_visual_sha256'] == p.digest(dict(sorted(cw_visual.items()))),
         'CW visual fingerprint differs from the verified control')
    frozen = p.read(out / 'frozen.json')
    need(ev['visual_freeze_sha256'] == p.sha(out / 'visual-freeze.json') and
         ev['frozen_sha256'] == p.sha(out / 'frozen.json') and frozen['selection_sha256'] == ev['selection_sha256'] and
         len(frozen['stages']) == len(p.TASKS), 'Changed treatment or pre-score decode receipts')
    matrices = ev['matrices']
    p.cells_from(matrices)
    for i, task in enumerate(p.TASKS):
        stage = ev['stages'][i]
        audit = freeze['stages'][i]
        ck = f'ours_stage_{i:02}_{task}.pth'
        warm = f'warm_init_{i:02}.json'
        need(stage['checkpoint_sha256'] == tr['checkpoints'][ck] == p.sha(out / 'snap' / ck) and
             tr['warm_receipts'][warm] == p.sha(out / 'snap' / warm), 'Changed stage bank/expansion receipt: ' + task)
        init = p.read(out / 'snap' / warm)
        need(init['stage'] == i and init['source_stage'] == (i-1 if i else None) and
             init['older_frozen'] is True and init['independent_storage'] is bool(i) and init['targets'].keys() == cw['targets'].keys(),
             'Wrong LoRA expansion receipt: ' + task)
        if i:
            need(init['visual_initialized'] == cw_visual and
                 all(r[f]['initialized'] == r[f]['source'] for r in init['targets'].values() for f in 'AB'),
                 'Changed shared visual or non-warm LoRA expansion: ' + task)
        if i == 1:
            need(all(r[f]['source'] == cw['targets'][n][f]['source'] for n,r in init['targets'].items() for f in 'AB'),
                 'Trained CW LoRA tensor fingerprints differ from verified control')
        need(frozen['stages'][i] == {k: stage[k] for k in ('stage','task','checkpoint_sha256','trace','trace_sha256')} and
             stage['trace'] == f'decisions-{i:02}.jsonl.gz', 'Frozen stage trace differs from scored stage')
        need((audit['stage'], audit['task']) == (i, task) and audit['visual_slots'] == 1 and
             audit['visual_trainable'] is (i == 0) and audit['visual_elements'] == VISUAL and
             audit['lora_elements'] == (i+1)*LORA and audit['trainable_elements'] == LORA + (0 if i else VISUAL) and
             len(audit['shared_visual_sha256']) == 64 and
             audit['shared_visual_sha256'] == freeze['stages'][0]['shared_visual_sha256'], 'Invalid frozen shared bank: ' + task)
        verify_stage(p, ready, out, i, stage, heval['stages'][i], matrices, tr['history'][i], engine, rule)
    evidence = {n: p.sha(out / n) for n in ('evaluation.json', 'visual-freeze.json', 'population.json', 'strict-reload.json',
                                            'launch-admission.json', 'exit.json')}
    evidence.update(control_summary_sha256=old['summary_sha256'], control_evaluation_sha256=summary['evidence_sha256']['evaluation.json'],
                    training_sha256=val['training_sha256'], selection_sha256=ev['selection_sha256'])
    return matrices, evidence


def outcomes(matrices, tasks):
    # Use exact arithmetic on the recorded decimal cells for threshold decisions.
    # No displayed/rounded APs or pooled counts enter the fold-level differences.
    result = {}
    for policy in POLICIES:
        for panel in PANELS:
            mat = matrices[policy][panel]
            cells = {t: Fraction(str(mat['CH'][t])) for t in tasks}
            result[policy, panel, 'AP7'] = sum(cells.values()) / len(tasks)
            result[policy, panel, 'AP6_no_DB'] = sum(cells[t] for t in tasks if t != 'DB') / (len(tasks)-1)
            previous = tasks[:-1]
            result[policy, panel, 'BWT'] = sum(cells[t] - Fraction(str(mat[t][t])) for t in previous) / len(previous)
            for t in DESCRIPTIVE:
                result[policy, panel, t + '_diagonal'] = Fraction(str(mat[t][t]))
                result[policy, panel, t + '_final'] = cells[t]
    return result


def compare(folds, tasks, pairs):
    need(len(folds) == len(set(folds)) == 5 and set(pairs) == set(folds), 'Need five distinct paired folds')
    rows, deltas = [], []
    macro = {}
    for fold in folds:
        control, c1 = (outcomes(mat, tasks) for mat in pairs[fold])
        for key in c1:
            values = (control[key], c1[key], c1[key] - control[key])
            macro[key] = tuple(a+b for a,b in zip(macro.get(key, (0,0,0)), values))
            if key == ('hard', 'novel', 'AP7'):
                deltas.append(values[2])
            rows.append(row(fold, key, values))
    macro = {k: tuple(x/len(folds) for x in values) for k, values in macro.items()}
    rows.extend(row('five-fold mean', key, values) for key, values in macro.items())
    n, s = (macro['hard', panel, 'AP7'][2] for panel in PANELS)
    positive = sum(d > 0 for d in deltas)
    return dict(decision=decision(n, s, positive), delta_novel_ap7_pp=float(n), delta_seen_ap7_pp=float(s),
                positive_novel_folds=positive), rows


def row(fold, key, values):
    return dict(fold=fold, policy=key[0], panel=key[1], metric=key[2], control=float(values[0]),
                c1=float(values[1]), delta_pp=float(values[2]))


def main():
    from run import dependencies, program_id
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attempt', type=Path)
    parser.add_argument('--verify', action='store_true', help='Verify an existing comparison without writing')
    args = parser.parse_args()
    out = args.attempt.resolve(strict=True)
    need(out.parent.name == 'visual_freeze' and out.parent.parent.name == 'results', 'Expected results/visual_freeze/<attempt>')
    dest = out / 'comparison.json'
    need(args.verify or not dest.exists(), 'Comparison already exists; use --verify')
    p = dependencies(DONOR / 'payload')
    ready = p.reference()
    marker, exit_record = p.read(out / 'attempt.json'), p.read(out / 'exit.json')
    need(marker['attempt'] == out.name and marker['scope'] == 'visual_freeze' and marker['method'] == 'cw_shared_frozen_visual_qv_o' and
         marker['program_sha256'] == program_id() and set(marker['assigned']) == set(p.FOLDS) and
         len(set(marker['assigned'].values())) == 5, 'Stale program identity or wrong treatment/assignment')
    need(exit_record == dict(status='completed', attempt=out.name, fold_exit_sha256={f: p.sha(out / f / 'exit.json') for f in p.FOLDS}),
         'Missing or mixed successful fold exits')
    reference, old = historical(p)
    need(marker['input_manifest'] == reference['manifest'] and marker['control_report_sha256'] == REPORT_SHA,
         'Wrong input manifest or historical control report')
    pairs, receipts = {}, {}
    for f in p.FOLDS:
        c1, receipts[f] = fold_evidence(p, ready, out / f, marker, old[f])
        pairs[f] = old[f]['evaluation.json']['matrices'], c1
    primary, rows = compare(p.FOLDS, p.TASKS[1:], pairs)
    report = dict(status='verified', attempt=out.name, input_manifest=marker['input_manifest'], seed=6666, lr=.001,
                  control_report_sha256=REPORT_SHA, attempt_sha256=p.sha(out / 'attempt.json'), fold_evidence=receipts,
                  primary=primary, comparison=rows, training_tasks=p.TASKS, official_tasks=p.TASKS[1:],
                  scoring='Native NExT-QA WUPS percent, same ordered items; Seen is question-count weighted across eligible '
                          'group scores and rounded to two decimals before AP. Equal task and fold weights; C1 minus control.',
                  policies={'hard': 'Primary: fixed native top-1, final AP7 Novel and Seen.',
                            'cal': 'Secondary: each arm locks its own rule on fold-eligible final-stage validation.'},
                  secondary='AP6 excludes only the DB evaluation column; diagonal and final Descriptive results are per task. '
                            'Secondary outcomes do not change the primary decision.')
    if args.verify:
        need(p.read(dest) == report, 'Changed comparison product')
    else:
        p.publish(dest, report)
    print(dest, primary)


if __name__ == '__main__':
    main()
