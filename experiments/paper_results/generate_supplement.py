"""Build supplementary Tables 1 and 3–8 from audited paper cells and local run evidence."""
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from table_records import (ART, HERE, RESULTS, TABLES, ap_forget_bwt_max, digest, load,
                           rel, require)

PUBLISHED = HERE / 'sources/published_results.csv'
FACTORIAL = ART / 'factorial-20261123/a'
ORDER = ART / 'order-20261124'
WARM = ART / 'warm-eval-20261124'
WARM_RECEIPTS = HERE / 'logs/warm_eval_submissions.jsonl'
ORDER_RECEIPTS = ORDER / 'submissions.jsonl'
DATASETS = {'vqav2': 'VQAv2', 'nextqa': 'NExT-QA'}
TASKS = {'vqav2': tuple('q_' + x for x in 'recognition location judge commonsense count action color type subcategory causal'.split()),
         'nextqa': tuple('CW TN TC DL DB DC DO CH'.split())}
ABBREV = ('Rec.', 'Loc.', 'Jud.', 'Com.', 'Cou.', 'Act.', 'Col.', 'Typ.', 'Sub.', 'Cau.')
# Stream, dataset, held-out group, full cold routing and memory summary jobs.
STREAMS = (('A-VQA-STD', 'vqav2', '', '2757723', '2757731'),
           ('A-VQA-COMP-G1', 'vqav2', 'G1', '2757725', '2757733'),
           ('A-NQA-STD', 'nextqa', '', '2758437', '2758441'),
           ('A-NQA-COMP-G0', 'nextqa', 'G0', '2758439', '2758443'))


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def csv_output(stem, rows):
    require(rows, 'No rows for ' + stem)
    fields = dict.fromkeys(k for row in rows for k in row)
    with (TABLES / (stem + '.csv')).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


_ESCAPE = str.maketrans({'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$',
                         '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}',
                         '^': r'\textasciicircum{}', '↑': r'$\uparrow$', '↓': r'$\downarrow$',
                         '—': '---', '−': '$-$'})


def tex(value):
    return '---' if value in (None, '', '-') else ' '.join(str(value).split()).translate(_ESCAPE)


def num(value):
    if value is None or value == '':
        return '—'
    if isinstance(value, str):  # Preserve printed numbers, including trailing zeros and missing cells.
        return value
    require(math.isfinite(value), f'Nonfinite metric: {value}')
    return f'{value:.3f}'


def line(*cells):
    return ' & '.join(tex(c) for c in cells) + r' \\'


def heading(n, text):
    return r'\midrule\multicolumn{' + str(n) + r'}{l}{\textbf{' + tex(text) + r'}} \\*'


def tex_output(stem, caption, columns, alignment, body, note=''):
    # Exactly one caption per exhibit; repeat the header rather than shrinking multipage tables.
    header = r'\toprule ' + line(*columns) + r' \midrule'
    parts = [r'\begingroup\small\setlength{\tabcolsep}{3pt}', r'\begin{longtable}{' + alignment + '}',
             r'\caption{' + tex(caption) + r'}\label{tab:' + stem.replace('_', '-') + r'}\\',
             header, r'\endfirsthead', header, r'\endhead', r'\midrule\endfoot',
             r'\bottomrule\endlastfoot', *body, r'\end{longtable}']
    if note:
        parts.append(r'\noindent ' + tex(note) + r'\par')
    parts.append(r'\endgroup')
    (TABLES / (stem + '.tex')).write_text('\n'.join(parts) + '\n', encoding='utf-8')


def pub_groups(rows, paper, table):
    groups = defaultdict(list)
    for row in rows:
        if (row['paper'], row['table']) == (paper, table) and row['method'] != 'split statistics':
            groups[row['version'], row['dataset'], row['method'], row['variant']].append(row)
    require(groups, f'Missing audited cells: {paper} {table}')
    return groups.values()


def printed(cells):
    row = cells[0]
    return dict(measurement_source='published', dataset=row['dataset'], method=row['method'],
                protocol_id=row['protocol_id'], paper=row['paper'], version=row['version'],
                table=row['table'], printed_row=row['row'], variant=row['variant'], page=row['page'],
                pdf_url=row['pdf_url'], pdf_sha256=row['pdf_sha256'], source=rel(PUBLISHED))


def unique_cells(cells, key):
    result = {r[key]: r['value'] for r in cells}
    require(len(result) == len(cells), f'Duplicate printed {key} in {cells[0]}')
    return result


def taskwise(pub):
    stem = 'supp_table1_taskwise'
    methods = ('Vanilla', 'ER', 'SCoT (public)', 'SCoT (paper)', 'Ours (warm, top-1)',
               'Ours (warm, calibrated top-2)')
    task_path = RESULTS / 'taskwise_final.csv'
    final = defaultdict(list)
    for row in read_csv(task_path):
        if row['fold'] == 'NA' and row['subset'] == 'all' and row['method'] in methods:
            final[row['dataset'], row['method']].append(row)
    manifest = load(RESULTS / 'table_matrix_sources.json')
    rows, body = [], []
    for ds, table in [('vqav2', 'Table 5'), ('nextqa', 'Table 6')]:
        tasks = TASKS[ds]
        display = ABBREV if ds == 'vqav2' else tasks
        for block in ('published', 'measured'):
            body += [heading(12, DATASETS[ds] + (' — VQACL, ' + table if block == 'published' else ' — measured, pretrained VL-T5')),
                     line('Method', *display, *([''] * (10 - len(tasks))), 'AP ↑')]
            if block == 'published':
                data = []
                for cells in pub_groups(pub, 'VQACL', table):
                    record = printed(cells)
                    vals = unique_cells(cells, 'column')
                    record.update(dataset=ds, AP=vals['AP'])
                    record.update({t: vals[t[2:].capitalize() if ds == 'vqav2' else t] for t in tasks})
                    data.append(record)
            else:
                data = []
                for method in methods:
                    cells = sorted(final[ds, method], key=lambda r: int(r['task_number']))
                    require(tuple(r['task'] for r in cells) == tasks and len({r['matrix_id'] for r in cells}) == 1,
                            f'Incomplete or ambiguous standard matrix: {ds}/{method}')
                    mid = cells[0]['matrix_id']
                    m = manifest[mid]
                    scores = {r['task']: float(r['final_score']) for r in cells}
                    data.append(dict(measurement_source='measured', dataset=ds, method=method, AP=mean(scores.values()),
                                     matrix_id=mid, source=rel(task_path), raw_source=m['source'] + '#' + m['json_pointer'],
                                     raw_sha256=m['source_sha256'], **scores))
            for row in data:
                rows.append(row)
                label = row['method'].replace('Ours (warm, calibrated top-2)', 'Ours warm cal.').replace('Ours (warm, top-1)', 'Ours warm top-1')
                body.append(line(label, *(num(row[t]) for t in tasks), *([''] * (10 - len(tasks))), num(row['AP'])))
    csv_output(stem, rows)
    tex_output(stem, 'Final standard scores by task (VQAv2 accuracy; NExT-QA WUPS).',
               ['Method', *[str(i) for i in range(1, 11)], 'AP ↑'], 'l' + 'r' * 11, body,
               'AP is the unweighted task mean. Published AP is transcribed, not recomputed. Task columns follow acquisition order; NExT-QA has eight tasks.')


def receipt_rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def evidence(path, field=''):
    return dict(source=rel(path), source_sha256=digest(path), field=field)


def absent_evidence(ledger, jobs, logs):
    """A submission is not a scheduler state. Report terminal errors only from attributable evidence."""
    require(jobs, f'Missing submission in {ledger}')
    ids = [str(j['job']) for j in jobs]
    snapshot = HERE / 'configs/exhibit_campaign_status.json'
    states = load(snapshot)['jobs'] if snapshot.exists() else {}
    def receipt(i, status):
        return dict(status=status, job=i, requested_job=ids[-1], ledger=rel(ledger),
                    **evidence(snapshot, '/jobs/' + i))
    def terminal_failure(i):
        entry = states.get(i, {})
        state = entry.get('state', 'UNKNOWN').split('+')[0].split()[0].upper()
        reason = entry.get('reason', '')
        return state in ('FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL',
                         'DEADLINE', 'BOOT_FAIL') or 'DependencyNeverSatisfied' in reason
    for job in ids:
        for path in sorted(logs.glob(f'*{job}*.log')):
            if not re.search(r'(?<!\d)' + re.escape(job) + r'(?!\d)', path.name):
                continue
            errors = [text.strip() for text in path.read_text(errors='replace').splitlines()
                      if re.search(r'^(?:\w*(?:Error|Exception):|slurmstepd: error:.*(?:CANCELLED|oom.kill|time limit))',
                                   text, re.I)]
            if errors:
                return dict(status='failed: ' + errors[0][:160], job=job, requested_job=ids[-1],
                            ledger=rel(ledger), **evidence(path))
        if terminal_failure(job):
            entry = states[job]
            return receipt(job, f"{entry['state'].lower()}: {entry.get('reason', '')}".rstrip(': '))
    # Show the first unfinished dependency. COMPLETED alone is not a result certificate.
    for i in ids:
        state = states.get(i, {}).get('state', 'UNKNOWN').upper()
        if state not in ('COMPLETED', 'UNKNOWN'):
            return receipt(i, state.lower() + '; not certified')
    if states.get(ids[-1], {}).get('state') == 'COMPLETED':
        return receipt(ids[-1], 'completed; not certified')
    return dict(status='submitted; not certified', job=ids[-1], **evidence(ledger))


def evaluations(mode):
    variants = ('native', 'oracle', 'image', 'question', 'random', 'uniform')
    tickets = receipt_rows(WARM_RECEIPTS)
    for name, ds, fold, routing_job, memory_job in STREAMS:
        pair = load(FACTORIAL / 'pairs' / (name + '.json'))
        require(pair['complete'] is True and pair['run_id'] == name and pair['attempt'] == 'full02', name)
        limits = (100, 200, 300, 400, 500) if ds == 'vqav2' else (12, 25, 37, 50, 62)
        for init in ('cold', 'warm'):
            job = routing_job if mode == 'routing' else memory_job
            if init == 'warm':
                jobs = sorted((r for r in tickets if (r['name'], r['mode']) == (name, mode)), key=lambda r: r['kind'])
                require([r['kind'] for r in jobs] == ['gpu', 'summary'], f'{name}/{mode}: missing warm job receipts')
                job = str(jobs[-1]['job'])
                path = WARM / f'warm-{name}-{mode}/evaluation-summary.json'
            else:
                path = ART / f'ours-campaign/evaluation-summary-{job}.json'
            info = dict(dataset=ds, fold=fold, stream=name, init=init, method=f'Ours ({init}, top-1)', role='ours_' + init)
            if init == 'warm' and not path.exists():
                yield {**info, **absent_evidence(WARM_RECEIPTS, jobs, WARM/'logs')}, None
                continue
            doc = load(path)
            if init == 'warm' and doc.get('ok') is False:
                yield dict(**info, **evidence(path), job=job, status='failed: ' + str(doc.get('errors') or doc.get('error') or 'summary rejected')), None
                continue
            require(doc['ok'] is True and doc['kind'] == 'a_evaluation' and doc['diagnostic_only'] is False
                    and doc['profile'] == pair['profile'] and doc['mode'] == mode
                    and doc['training_provenance_sha256'] == pair['source'][init]['provenance_sha256'], str(path))
            series = doc['series']
            keys = [(r['variant'], r['limit']) for r in series]
            expected = [(v, None) for v in variants] if mode == 'routing' else [('native', lim) for lim in limits]
            require(len(keys) == len(expected) and set(keys) == set(expected), f'{path}: incomplete evaluation series')
            native = series[keys.index(expected[0] if mode == 'routing' else expected[-1])]['metrics']
            anchor = pair['cells']['base' if init == 'cold' else 'warm']['metrics']
            require(set(native) == set(anchor) and all(math.isclose(native[s][k], anchor[s][k], abs_tol=1e-8)
                    for s in native for k in ('AP', 'Forget')), f'{path}: native full-memory result differs')
            yield dict(**info, **evidence(path), job=job, status='certified',
                       training_provenance_sha256=doc['training_provenance_sha256'], evaluation_sha256=doc['evaluation_sha256']), series


def ours_memory_rows():
    for base, series in evaluations('memory'):
        row = dict(**base, unit='router_features_per_task')
        if series is None:
            yield dict(**row, subset='all', budget=None, metric='', value=None)
            continue
        for i, point in enumerate(series):
            for subset, scores in point['metrics'].items():
                for metric in ('AP', 'Forget'):
                    yield {**row, 'budget': point['limit'], 'subset': subset, 'metric': metric, 'value': scores[metric],
                           'field': f'/series/{i}/metrics/{subset}/{metric}'}


def scot_replay_rows():
    """Figure 2 and S4 share admitted VQAv2 standard replay measurements (not per-task features)."""
    path5 = ART / 'scot-full-standard/full-summary-2671705.json'
    points = {5000: (path5, load(path5))}
    for path in sorted((ART/'scot-remaining/watchdog/collected').glob('*.json')):
        doc = load(path)
        if doc.get('protocol') == 'vqav2-standard' and doc.get('experiment', '').startswith('memory-'):
            n = int(doc['experiment'].removeprefix('memory-'))
            require(n not in points and doc['full_protocol_claim'] is True and doc['scope'] == 'full', str(path))
            points[n] = path, doc
    require(set(points) == {1000, 2000, 3000, 4000, 5000}, 'Incomplete SCoT replay sweep')
    for budget, (path, doc) in sorted(points.items()):
        require(doc['ok'] is True and not doc['errors'] and set(doc['variants']) == {'public', 'paper'}, str(path))
        ref = evidence(path)
        for v in ('public', 'paper'):
            variant = doc['variants'][v]
            if budget == 5000:
                require(variant['reload_score_agreement'] and variant['collected_evidence_hashes_verified'], str(path))
                prefix, scores = 'metrics', variant['metrics']
            else:
                run, = variant['runs']
                require(run['reload_score_agreement'] and run['precision'] == 'bf16' and run['variant'] == v, str(path))
                prefix, scores = 'fold_mean_metrics/all', variant['fold_mean_metrics']['all']
            for metric, field in [('AP', 'AP'), ('Forget', 'AF' if budget < 5000 else 'Forget')]:
                yield {**ref, 'field': f'/variants/{v}/{prefix}/{field}', 'dataset': 'vqav2', 'fold': '',
                       'method': f'SCoT ({v})', 'role': 'scot_' + v, 'subset': 'all', 'status': 'certified',
                       'budget': budget, 'unit': 'replay_examples', 'metric': metric, 'value': scores[field]}


def routing_table():
    stem = 'supp_table3_routing'
    rows, body = [], []
    for base, series in evaluations('routing'):
        stream = DATASETS[base['dataset']] + ' / ' + (base['fold'] or 'standard') + ' / ' + base['init']
        body.append(heading(5, stream))
        if series is None:
            rows.append(dict(**base, variant='', AP=None, Forget=None, novel_AP=None, routing_accuracy_pct=None))
            body.append(line(base['status'], '', '', '', ''))
            continue
        for i, point in enumerate(series):
            metric = point['metrics']
            route = point['routing_accuracy_by_stage']
            variant = point['variant']
            require(len(route) == len(TASKS[base['dataset']]), stream)
            acc = None if variant == 'uniform' else 100 * route[-1]
            require(acc is None or 0 <= acc <= 100, stream)
            novel = metric['novel']['AP'] if base['fold'] else None
            rows.append({**base, 'variant': variant, 'AP': metric['all']['AP'], 'Forget': metric['all']['Forget'],
                         'novel_AP': novel, 'routing_accuracy_pct': acc, 'field': f'/series/{i}'})
            body.append(line(variant, num(metric['all']['AP']), num(metric['all']['Forget']), num(novel),
                             'n/a' if acc is None else num(acc)))
    csv_output(stem, rows)
    tex_output(stem, 'Router-input ablation on standard streams and one composition group per dataset.',
               ['Input / status', 'All AP ↑', 'All Forget ↓', 'Novel AP ↑', 'Final routing (%) ↑'],
               'p{.31\\linewidth}rrrr', body, 'Routing accuracy is the percentage of final-stage examples assigned to their task expert. '
               'Uniform routing has no unique prediction. Novel AP uses native composition populations (9 VQAv2 or 7 NExT-QA tasks), not five-fold means.')


def memory_table():
    stem = 'supp_table4_router_memory'
    rows = [*ours_memory_rows(), *scot_replay_rows()]
    panels = defaultdict(dict)
    for row in rows:
        panel = (row['dataset'], row['fold'], row['method'], row['unit'])
        values = panels[panel].setdefault(row['budget'], {})
        key = (row['subset'], row['metric'])
        require(key not in values, 'Duplicate memory point: ' + str((panel, row['budget'], key)))
        values[key] = row['value'] if row['metric'] else row['status']
    body = []
    for (ds, fold, method, unit), budgets in panels.items():
        title = 'router features per task' if unit == 'router_features_per_task' else 'total replay examples'
        body.append(heading(7, f'{DATASETS[ds]} / {fold or "standard"} / {method}: {title}'))
        for n, v in sorted(budgets.items()):
            if n is None:
                body.append(line(v['all', ''], '', '', '', '', '', ''))
            else:
                body.append(line(n, *(num(v.get((s, k))) for s in ('all', 'novel', 'seen') for k in ('AP', 'Forget'))))
    csv_output(stem, rows)
    tex_output(stem, 'Router features and replay budgets: numerical results for Figure 2 and composition streams.',
               ['Budget / status', 'All AP ↑', 'Forget ↓', 'Novel AP ↑', 'Forget ↓', 'Seen AP ↑', 'Forget ↓'],
               'p{.24\\linewidth}rrrrrr', body, 'Router budgets count features per task; SCoT budgets count replay examples across tasks. '
               'Forget is the previous-task mean of the best pre-final score minus the final score (called AF in the SCoT sweep). '
               'Composition scores use native populations in the displayed fold only.')


def validated_metrics(report, matrix, tasks):
    actual = ap_forget_bwt_max(matrix, tasks)
    require(all(math.isclose(actual[k], report[k], abs_tol=1e-8) for k in ('AP', 'Forget')),
            'Reported AP/Forget do not match the certified test triangle')
    return {k: report[k] for k in ('AP', 'Forget')}


def order_profile(profile, ds, order):
    tasks = TASKS[ds] if order == 'forward' else TASKS[ds][::-1]
    require(profile['dataset'] == ds and profile['protocol'] == ds + '-standard' and profile['fold'] is None
            and profile['scope'] == 'full' and profile['mode'] == 'expand'
            and profile.get('task_order', 'native') == ('native' if order == 'forward' else 'reverse')
            and profile['seed'] == (66666 if ds == 'vqav2' else 10)
            and profile['eval_split'] == ('both' if ds == 'vqav2' else 'test')
            and tuple(profile['tasks']) == tasks, f'Incorrect {ds}/{order} profile')
    return tasks


def order_jobs(ledger, name, init, step):
    final, = [r for r in ledger if (r['step'], r['name'], r['init']) == (step, name, init)]
    required = {str(final['job'])}
    for r in reversed(ledger):
        if str(r['job']) in required and r['dependency']:
            prefix, *ids = r['dependency'].split(':')
            require(prefix == 'afterok', f'Unknown order dependency: {r}')
            required.update(ids)
    return [r for r in ledger if str(r['job']) in required]


def certified_reverse_summary(path, name, ds, init, jobs):
    doc = load(path)
    require(doc['ok'] is True and len(doc['runs']) == 1, 'Training summary incomplete')
    run = doc['runs'][0]
    tasks = order_profile(run['profile'], ds, 'reverse')
    run_dir = Path('/scratch2/faransansj/ours-order-20261124') / ('a' if init == 'cold' else 'warm') / 'runs' / name
    require(run['ok'] is True and run['reload_exact'] is True and run['frozen_experts_unchanged'] is True
            and run['diagnostic_only'] is False and Path(run['run']) == run_dir
            and re.fullmatch(r'[0-9a-f]{64}', run['provenance_sha256']), 'Uncertified training/reload identity')
    checkpoints = {str(run_dir / 'snap' / f'ours_stage_{i:02d}_{task}.pth') for i, task in enumerate(tasks)}
    checkpoints.add(str(run_dir / 'snap' / 'ours_final.pth'))
    require(len(run['checkpoint_hashes']) == len(checkpoints) and checkpoints == {x['path'] for x in run['checkpoint_hashes']}
            and all(re.fullmatch(r'[0-9a-f]{64}', x['sha256']) for x in run['checkpoint_hashes']),
            'Incomplete stage checkpoint evidence')
    if init == 'warm':
        pair = doc['pairing']
        cold = ORDER / 'a' / f'summary-{name}.json'
        require(pair['treatment'] == 'previous-task-qv-A-and-B' and pair['baseline_summary_sha256'] == digest(cold)
                and str(pair['slurm_job']) == str(jobs[-1]['job']) and [x['task'] for x in pair['stage_proofs']] == list(tasks),
                'Missing warm control pairing')
    return {**validated_metrics(run['metrics']['test']['all'], run['matrices']['test']['all'], tasks),
            **evidence(path, '/runs/0/metrics/test/all'), 'job': str(jobs[-1]['job']), 'status': 'certified top-1'}


def calibrated_order_cells(path, factorial, ds, name, init, order, jobs=()):
    doc = load(path)
    pair_path = factorial / 'pairs' / (name + '.json')
    bank_path = factorial / 'attempts/full02' / name / init / 'bank.json'
    pair = load(pair_path)
    profile = doc['profile']
    require(doc['complete'] is True and (doc['run_id'], doc['init']) == (name, init)
            and pair['complete'] is True and pair['attempt'] == 'full02' and pair['run_id'] == name
            and pair['profile'] == profile and digest(pair_path) == doc['pair_sha256']
            and digest(bank_path) == doc['test_bank_sha256'] == pair['source'][init]['bank_sha256'],
            'Calibration/pair/bank certification differs')
    tasks = order_profile(profile, ds, order)
    if order == 'reverse':
        require(str(doc['job']) == str(jobs[-1]['job']), 'Calibration job differs from receipt')
        summary = ORDER / ('a' if init == 'cold' else 'warm') / f'summary-{name}.json'
        require(digest(summary) == pair['source'][init]['summary']['sha256'], 'Paired training summary changed')
    grid = doc['val']['grid']
    chosen = doc['val']['chosen']
    require(len({r['rule'] for r in grid}) == len(grid) == 85 and doc['val']['n'] > 0
            and chosen == min(grid, key=lambda r: (-r['objective'], r['runner_rate'], r['lam'],
                    math.inf if r['tau'] is None else r['tau'], r['g'] != 'sum')), 'Not a validation-selected rule')
    native = pair['cells']['base' if init == 'cold' else 'warm']['matrices']['all']
    require(doc['cells']['hard']['matrices']['all'] == native, 'Top-1 differs from certified bank')
    cells = {}
    ref = evidence(path)
    for decoder in ('hard', 'cal'):
        cell = doc['cells'][decoder]
        cells[decoder] = {**validated_metrics(cell['metrics']['all'], cell['matrices']['all'], tasks), **ref,
                          'field': f'/cells/{decoder}/metrics/all', 'status': 'certified', 'job': str(doc['job']),
                          'validation_rule': chosen['rule'] if decoder == 'cal' else '', 'pair_sha256': doc['pair_sha256'],
                          'test_bank_sha256': doc['test_bank_sha256']}
    return cells


def measured_orders():
    ledger = receipt_rows(ORDER_RECEIPTS)
    for ds, name in [('vqav2', 'A-VQA-STD'), ('nextqa', 'A-NQA-STD')]:
        for init in ('cold', 'warm'):
            for order in ('forward', 'reverse'):
                base = dict(measurement_source='measured', dataset=ds, method='Ours', backbone='VL-T5', init=init,
                            order=order, AP=None, Forget=None, AF_diagonal=None)
                if order == 'forward':
                    path = ART / 'topk-calib-20261123/banks' / name / init / 'calib.json'
                    cells = calibrated_order_cells(path, FACTORIAL, ds, name, init, order)
                else:
                    jobs = order_jobs(ledger, name, init, 'calib')
                    path = ORDER / 'calib/banks' / name / init / 'calib.json'
                    cells = {}
                    if path.exists():
                        try:
                            cells = calibrated_order_cells(path, ORDER/'factorial', ds, name, init, order, jobs)
                        except (OSError, ValueError, KeyError, TypeError) as exc:
                            cells['cal'] = dict(**evidence(path), status='not certified: ' + str(exc), job=jobs[-1]['job'])
                    else:
                        cells['cal'] = absent_evidence(ORDER_RECEIPTS, jobs, ORDER/'logs')
                    if 'hard' not in cells:
                        jobs = order_jobs(ledger, name, init, 'summary' if init == 'cold' else 'warmcollect')
                        path = ORDER / ('a' if init == 'cold' else 'warm') / f'summary-{name}.json'
                        if path.exists():
                            try:
                                cells['hard'] = certified_reverse_summary(path, name, ds, init, jobs)
                            except (OSError, ValueError, KeyError, TypeError) as exc:
                                cells['hard'] = dict(**evidence(path), status='not certified: ' + str(exc), job=jobs[-1]['job'])
                        else:
                            cells['hard'] = absent_evidence(ORDER_RECEIPTS, jobs, ORDER/'logs')
                for decoder in ('hard', 'cal'):
                    yield {**base, 'decoder': decoder, **cells[decoder]}


def order_table(pub):
    stem = 'supp_table5_task_order'
    rows = list(measured_orders())
    alt = {}
    main = []
    for cells in pub_groups(pub, 'CL-MoE', 'Table 4'):
        row = printed(cells)
        vals = unique_cells([r for r in cells if r['metric'] in ('AP', 'AF')], 'metric')
        order = row['variant'].split()[0].lower()
        key = row['method'], order
        if row['version'] == 'CVPR 2025 supplement':
            alt[key] = dict(alternate_AF_diagonal=vals['AF'], alternate_pdf_sha256=row['pdf_sha256'],
                            alternate_pdf_url=row['pdf_url'], alternate_version=row['version'])
        else:
            require(row['version'] == '2503.00413v1', 'Unknown CL-MoE Table 4 version')
            main.append(dict(**{**row, 'dataset': 'vqav2'}, backbone='LLaVA-7B', order=order,
                             AP=vals['AP'], AF_diagonal=vals['AF'], status='published'))
    require(len(main) == 4, 'Incomplete CL-MoE v1 order comparison')
    rows.extend({**r, **alt.get((r['method'], r['order']), {})} for r in main)
    for cells in pub_groups(pub, 'SCoT', 'Table 8'):
        row = printed(cells)
        if row['printed_row'] not in ('O1', 'O2'):
            continue
        vals = unique_cells(cells, 'metric')
        ds, = [k for k, label in DATASETS.items() if label == row['dataset']]
        rows.append({**row, 'dataset': ds, 'backbone': 'VL-T5', 'order': row['printed_row'],
                     'AP': vals['AP'], 'Forget': vals['AF'], 'status': 'published'})
    body = []
    for block in ('measured', 'published'):
        body.append(heading(8, 'Measured: pretrained VL-T5' if block == 'measured' else 'Published: CL-MoE Table 4 (LLaVA-7B); SCoT Table 8 (VL-T5)'))
        for r in rows:
            if r['measurement_source'] != block:
                continue
            label = r['init'] if block == 'measured' else r['method']
            body.append(line(DATASETS[r['dataset']], label, {'hard': 'top-1', 'cal': 'cal. top-2'}.get(r.get('decoder'), ''),
                             r['order'], num(r.get('AP')), num(r.get('Forget')), num(r.get('AF_diagonal')), r['status']))
    csv_output(stem, rows)
    tex_output(stem, 'Task-order robustness: original and reversed acquisition sequences.',
               ['Dataset', 'Method / init.', 'Decoder', 'Order', 'AP ↑', 'Forget ↓', 'Diag. AF ↓', 'Evidence'],
               'llllrrrp{.21\\linewidth}', body, 'For SCoT, O1 is original and O2 reversed. Forget uses the pre-final maximum; '
               'CL-MoE AF uses acquisition minus final. The four CL-MoE rows are from v1; the official supplement instead prints '
               'reverse CL-MoE AF as −1.14 (v1: −1.44), with the same AP. Uncertified jobs do not supply scores.')


def external_backbones(pub):
    stem = 'supp_table6_external_backbones'
    rows, body = [], []
    for paper, table in [('CL-MoE', 'Table 1'), ('QUAD', 'Table 5'), ('QUAD', 'Table 6'), ('SCoT', 'Table 7A')]:
        groups = pub_groups(pub, paper, table)
        panels = defaultdict(list)
        for cells in groups:
            r = printed(cells)
            backbone, _, memory = r['variant'].partition(' / replay ')
            vals = unique_cells(cells, 'column')
            row = {**r, 'dataset': 'vqav2', 'backbone': backbone, 'replay_examples_as_printed': memory,
                   'AP': vals['AP'], 'Forget': vals.get('AF' if paper == 'SCoT' else 'Forget'),
                   'AF_diagonal': vals.get('AF') if paper == 'CL-MoE' else None}
            row.update({t: vals[a] for a, t in zip(ABBREV, TASKS['vqav2']) if a in vals})
            panels[backbone].append(row)
        for backbone, panel in panels.items():
            body.append(heading(5, f'{paper} {table} / {backbone}'))
            for row in panel:
                rows.append(row)
                body.append(line(row['method'], row['replay_examples_as_printed'], row['AP'],
                                 row['Forget'], row['AF_diagonal']))
    csv_output(stem, rows)
    tex_output(stem, 'Published VQAv2 results across backbone and protocol panels.',
               ['Method', 'Replay (SCoT T7A)', 'AP ↑', 'Forget ↓', 'Diag. AF ↓'], 'llrrr', body,
               'Do not pool these panels. CL-MoE reports diagonal-minus-final AF, not max-pre-final-minus-final Forget. '
               'QUAD Table 6 prints no forgetting statistic. Task-specific cells, where printed, are retained in the CSV.')


def scratch_pilots():
    stem = 'supp_table7_scratch_pilots'
    path = HERE / 'baselines/scratch_pilots.json'
    ref = evidence(path)
    rows, body = [], []
    for i, r in enumerate(load(path)):
        require(r['dataset'] == 'vqav2' and tuple(r['tasks']) == TASKS['vqav2'] and '--from_scratch' in r['argv'],
                'Not a VQAv2 scratch pilot')
        metrics = validated_metrics(r, r['matrix'], r['tasks'])
        rows.append({**ref, 'field': f'/{i}', 'dataset': r['dataset'], 'method': r['method'],
                     'measurement_source': 'measured', 'scope': r['scope'], **metrics,
                     'duration_seconds': r['duration_seconds'], 'raw_source': r['source'],
                     'archive_sha256': r['archive_sha256'], 'matrix_sha256': r['files_sha256']['results_matrix.json'],
                     'revision': r['revision'], 'source_patch_sha256': r['source_patch_sha256']})
        body.append(line(r['method'], num(metrics['AP']), num(metrics['Forget']), num(r['duration_seconds']/3600)))
    csv_output(stem, rows)
    tex_output(stem, 'Scratch pilots on SCLAB3: VQAv2 standard protocol.', ['Pilot', 'AP ↑', 'Forget ↓', 'Duration (h)'],
               'lrrr', body, 'These runs used scratch initialization, not the pretrained VL-T5 initialization of the controlled comparisons. '
               'Duration is archived elapsed time, not a comparable GPU-hour measurement.')


def qualitative():
    stem = 'supp_table8_qualitative'
    path = RESULTS / 'qualitative_examples.csv'
    rows = read_csv(path)
    require(all(sum(r['dataset'] == ds for r in rows) == n for ds, n in [('vqav2', 10), ('nextqa', 13)])
            and len(rows) == len({(r['dataset'], r['question_id']) for r in rows}) == 23,
            'Qualitative selection does not contain 10 + 13 distinct examples')
    body = []
    for row in rows:
        ds = row['dataset']
        gold = row['gold']
        if ds == 'vqav2':
            labels = json.loads(gold)
            gold = '; '.join(f'{a} ({weight:g})' for a, weight in labels.items())
        # One bounded, unbroken row per example. Paragraph cells wrap instead of scaling question text.
        label = f"{DATASETS[ds]} / {row['panel']} / {row['question_id']}"
        left = (r'\textbf{' + tex(label) + r'}\par ' + tex(row['question']) +
                r'\par\textit{Gold:} ' + tex(gold))
        controls = (r'\textit{Cold:} ' + tex(row['cold']) + r'\par\textit{Single:} ' + tex(row['single']))
        warm = (r'\textit{Top-1 (' + tex(row['top1_expert']) + r'):} ' + tex(row['warm_top1']) +
                r'\par\textit{Cal. (' + tex(row['cal_expert']) + r'):} ' + tex(row['warm_cal']))
        body.append(left + ' & ' + controls + ' & ' + warm + r' \\[.6ex]')
    csv_output(stem, rows)
    tex_output(stem, 'Qualitative final-stage predictions and selected warm experts.',
               ['Dataset, panel, question ID and reference', 'Control predictions', 'Warm predictions (expert ID)'],
               'p{.41\\linewidth}p{.25\\linewidth}p{.27\\linewidth}', body,
               'VQAv2: first five standard Recognition and first five held-out G1 Location records; label weights in parentheses. '
               'NExT-QA: first record of each of eight tasks, then five additional records where calibration changed the expert, '
               'in native loader order. No selection uses answer correctness. Full selection rules and raw sources accompany the CSV.')


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    pub = read_csv(PUBLISHED)
    taskwise(pub)
    routing_table()
    memory_table()
    order_table(pub)
    external_backbones(pub)
    scratch_pilots()
    qualitative()


if __name__ == '__main__':
    main()
