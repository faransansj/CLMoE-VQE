"""Join native full-run certificates and final-checkpoint measurements for Table 4."""
import base64
from collections import OrderedDict
import csv
from datetime import datetime
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import pickle
import re

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'experiments/paper_results'
ART = ROOT / 'artifacts/yonsei-dc1'
COLD = ART / 'ours-campaign'
WARM = ART / 'improvements-20261120/a'
F = ART / 'factorial-20261123/a'
C = ART / 'topk-calib-20261123/banks'
SINGLE = {'A-VQA-STD': 'summary-2758634.json', 'A-NQA-STD': 'summary-2758430.json'}
METHODS = [('single', 'single', 'Single LoRA (shared)'), ('cold', 'hard', 'Multi-LoRA (cold, ridge top-1)'),
           ('warm', 'hard', 'Multi-LoRA (warm, ridge top-1)'), ('warm', 'cal', 'Ours (warm, calibrated)')]
LOG = OUT / 'logs'
STAT = LOG / 'efficiency_checkpoint_stat.tsv'
SCOT_META = LOG / 'efficiency_scot_checkpoint_metadata.tsv'
SCOT_COUNTS = LOG / 'efficiency_scot_native_counts.log'
SCOT_OPT = LOG / 'efficiency_scot_optimizer_source.log'


def checkpoint_sizes():
    return {name: int(n) for name, n, _ in
            (line.split('\t') for line in STAT.read_text().splitlines())}


def elapsed(s):
    days, _, hms = s.rpartition('-')
    parts = list(map(int, hms.split(':')))
    need(2 <= len(parts) <= 3, 'Invalid scheduler duration: ' + s)
    return int(days or 0)*86400 + sum(v * 60**i for i, v in enumerate(reversed(parts)))


def scheduler_evidence():
    """Exact terminal parent-job records only. Current running times never enter GPU-hours."""
    out = {}

    def add(job, seconds, tres, ref):
        # Aggregate GRES is authoritative; do not add the subtype again.
        counts = dict(s.split('=', 1) for s in tres.split(',') if '=' in s)
        if 'gres/gpu' not in counts:
            return
        gpus = int(counts['gres/gpu'])
        need(seconds > 0 and gpus > 0, 'Invalid completed GPU allocation')
        key = str(job)
        if key in out:
            need(out[key][:2] == (seconds, gpus), 'Conflicting scheduler records: ' + key)
        else:
            out[key] = seconds, gpus, relative(ref)

    def controller(line, ref):
        fields = dict(x.split('=', 1) for x in line.split() if '=' in x)
        if fields.get('JobState') == 'COMPLETED' and fields.get('ExitCode') == '0:0':
            add(fields['JobId'], elapsed(fields['RunTime']), fields.get('AllocTRES', ''), ref)

    def sacct(line, ref):
        columns = line.rstrip('|').split('|')
        if len(columns) == 6:
            job, state, code, seconds, tres, _ = columns
            if job.isdecimal() and state == 'COMPLETED' and code == '0:0':
                add(job, int(seconds), tres, ref)

    for p in sorted(LOG.glob('efficiency_allocation_*.log')):
        for line in p.read_text().splitlines():
            if line.startswith('JobId='):
                controller(line, p)
            else:
                sacct(line, p)
    for p in sorted(LOG.glob('efficiency_allocation_observer_*.jsonl')):
        with p.open('rb') as f:
            for line in f:
                if line.endswith(b'\n'):  # A running observer may be appending one last record.
                    controller(json.loads(line).get('scontrol', ''), p)
    for p in sorted((LOG/'baseline_archive').glob('*/terminal-*.json')):
        for line in (read_json(p)[0].get('accounting') or '').splitlines():
            sacct(line, p)
    # Independently transcribed terminal records agree with the preserved paired controller export.
    audit = read_json(ART/'scot-full-standard/analysis.json')[0]
    for variant in ('public', 'paper'):
        stage = audit['scheduler'][variant]
        need(out[str(stage['job_id'])][:2] == (elapsed(stage['runtime_training_and_reload']), 1),
             'SCoT training+reload scheduler receipts disagree')
    return out


class _DescriptorReader(pickle.Unpickler):
    """Read only tensor shapes/storage keys from trusted ZIP data.pkl; never load weights or invoke torch."""
    def find_class(self, module, name):
        return {('collections', 'OrderedDict'): OrderedDict,
                ('torch', 'FloatStorage'): 'float32',
                ('torch._utils', '_rebuild_tensor_v2'):
                    lambda storage, offset, shape, stride, *rest: (storage, offset, shape)}[module, name]

    def persistent_load(self, storage):
        return storage


def scot_parameters(path, prov):
    match, = [data for name, data in (s.split('\t') for s in SCOT_META.read_text().splitlines())
              if path == name]
    descriptors = _DescriptorReader(io.BytesIO(base64.b64decode(match, validate=True))).load()
    unique = {}
    aliases = {}
    for name, (storage, offset, shape) in descriptors.items():
        kind, dtype, key, _, n = storage
        need(name.endswith(('.weight', '.bias')) and (kind, dtype, offset) == ('storage', 'float32', 0)
             and math.prod(shape) == n, 'Unexpected non-parameter or tensor view in SCoT checkpoint')
        unique[key] = n
        aliases.setdefault(key, set()).add(name.removeprefix('module.'))
    tied = {a['name'] for a in prov['initialization']['embedding_aliases'] if a['shared_storage']}
    need([s for s in aliases.values() if len(s) > 1] == [tied], 'Unexpected SCoT parameter aliasing')
    return sum(unique.values())


def stage_fields(tasks, params, disk, replay_n, replay_bytes):
    need(all(len(x) == len(tasks) for x in (params, disk, replay_n, replay_bytes)), 'Cost trajectory length mismatch')
    deltas = [b-a for a, b in zip(params, params[1:])]
    need(len(set(deltas)) == 1, 'Unexpected non-uniform neural budget; retain stage-specific increments')
    return dict(stage_tasks=tasks, stage_unique_nn_params=params, post_first_neural_growth_params_per_task=deltas[0],
                stage_checkpoint_file_bytes=disk, stage_answer_replay_examples=replay_n,
                stage_answer_replay_file_bytes=replay_bytes, final_answer_replay_examples=replay_n[-1],
                final_checkpoint_file_bytes=disk[-1])


def need(condition, msg):
    if not condition:
        raise ValueError(msg)


def read_json(path):
    raw = path.read_bytes()
    if path.suffix == '.gz':
        raw = gzip.decompress(raw)
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def relative(p):
    return str(p.relative_to(ROOT))


def file_span(name):
    events = {p: (int(b), int(m)) for p, b, m in (line.split('\t') for line in
              (OUT/'logs/efficiency_calibration_stat.tsv').read_text().splitlines())}
    key = '/scratch2/faransansj/ours-topk-calib-20261123/banks/' + name + '/warm'
    start = events[key][0]; end = events[key + '/calib.json'][1]
    need(0 < start <= end, 'Missing filesystem event timestamps')
    return end - start


def measurement(name, init):
    # A failed probe can leave inventory.json but never latency.json. Never
    # mix an older inventory with the benchmark of a repaired attempt.
    paths = list((OUT/'results/efficiency_jobs').glob(f'*/{name}-{init}/latency.json'))
    need(len(paths) == 1, f'Expected one complete probe for {name}/{init}: {paths}')
    return paths[0].with_name('inventory.json'), paths[0]


def make_row(name, init, variant, method, pin):
    src_path = COLD / SINGLE[name] if init == 'single' else (
        WARM if init == 'warm' else COLD) / Path(pin[init]['path']).name
    summary, shash = read_json(src_path)
    s, = summary['runs']
    p = s['profile']; tasks = p['tasks']
    need(summary['ok'] and s['ok'] and s['reload_exact'] and s['frozen_experts_unchanged'] and
         p['scope'] == 'full' and p['mode'] == ('no_expansion' if init == 'single' else 'expand') and
         not p['memory'] and p['fold'] is None, 'Invalid source training certificate')
    prov_path = {'single': OUT/f'results/efficiency_training/{name}-NOEXP.json.gz',
                 'cold': COLD/f'{name}/provenance.json', 'warm': WARM/f'runs/{name}/provenance.json.gz'}[init]
    prov, phash = read_json(prov_path)
    need(prov['ok'] and phash == s['provenance_sha256'] and prov['profile'] == p, 'Wrong training source')
    cfg = prov['native_train_argv']
    need(cfg[cfg.index('--ours_rank')+1] == '8' and cfg[cfg.index('--ours_alpha')+1] == '16', 'LoRA rank changed')
    r = s['resources']
    need(all(r[k] == prov[k] for k in r), 'Resource receipt differs from training')
    ck = next(d for d in s['checkpoint_hashes'] if Path(d['path']).name == f'ours_stage_{len(tasks)-1:02d}_{tasks[-1]}.pth')
    fit_span = None; caljob = None
    if init == 'single':
        ap = s['metrics']['test']['all']['AP']; ap_source = src_path
    else:
        need(shash == pin[init]['sha256'], 'Pin differs from measured summary')
        ap_source = C / name / init / 'calib.json'
        cal, _ = read_json(ap_source)
        bankfile = F/'attempts/full02'/name/init/'bank.json'; bank, bhash = read_json(bankfile)
        pair, pairhash = read_json(F/'pairs'/f'{name}.json')
        need(cal['complete'] and bank['complete'] and pair['complete'] and cal['profile'] == p and
             bhash == cal['test_bank_sha256'] == pair['source'][init]['bank_sha256'] and
             pairhash == cal['pair_sha256'] and bank['provenance_sha256'] == phash and
             bank['stages'][-1]['checkpoint_sha256'] == ck['sha256'], 'Unpaired AP and training resource data')
        need(math.isclose(cal['cells']['hard']['metrics']['all']['AP'], s['metrics']['test']['all']['AP']),
             'Hard routing differs from native stage')
        ap = cal['cells'][variant]['metrics']['all']['AP']
        if variant == 'cal':
            caljob = cal['job']; fit_span = file_span(name)
    inventory, latency = measurement(name, init)
    inv = read_json(inventory)[0]
    package = inventory.parent.parent
    code = package/'efficiency_measure.py'
    need(hashlib.sha256(code.read_bytes()).hexdigest() == inv['worker_sha256'] and
         (inv['worker_sha256'] + '  efficiency_measure.py') in (package/'package.sha256').read_text().splitlines(),
         'Executed benchmark source differs from preserved source')
    need(inv['name'] == name and inv['init'] == init and inv['profile'] == p and
         inv['summary_sha256'] == shash and inv['training_provenance_sha256'] == phash and
         inv['checkpoint_sha256'] == ck['sha256'] and inv['trainable_parameters'] == r['trainable_parameters'] and
         inv['stored_expert_parameters'] == r['stored_parameters'] and inv['feature_memory_logical_bytes'] == r['router_memory_bytes'],
         'Probe inventory not bound to measured bank')
    lat = read_json(latency)[0]
    need(lat['answers_match'] and lat['job'] == inv['job'] and lat['checkpoint_sha256'] == ck['sha256'], 'Unpaired latency receipt')
    records = lat['records'][variant]
    need({(z['task'], z['repetition']) for z in records} == {(t, i) for t in tasks for i in range(3)} and
         len(records) == 3*len(tasks), 'Incomplete timing probe')
    n = sum(z['n'] for z in records); distinct = sum(map(len, lat['task_question_ids'].values()))
    need(n == 3*distinct, 'Throughput denominator mismatch')
    ms = 1000 * sum(z['seconds'] for z in records) / n
    n_exp = 1 if init == 'single' else len(tasks)
    need(r['stored_parameters'] == n_exp * r['trainable_parameters'], 'Bank storage not equal to expert sum')
    sizes = checkpoint_sizes()
    checkpoints = {Path(x['path']).name: x for x in s['checkpoint_hashes']}
    stage_ck = [checkpoints[f'ours_stage_{i:02d}_{t}.pth']['path'] for i, t in enumerate(tasks)]
    stage_disk = [sizes[path] for path in stage_ck]
    need(stage_disk[-1] == inv['checkpoint_file_bytes'], 'Final bank stat/inventory mismatch')
    total = inv['unique_nn_parameters']
    growth = 0 if init == 'single' else r['trainable_parameters']
    stage = stage_fields(tasks, [total - (len(tasks)-1-i)*growth for i in range(len(tasks))],
                         stage_disk, [0]*len(tasks), [0]*len(tasks))
    return dict(dataset=p['dataset'], method=method, seed=p['seed'], final_ap_pct=ap, final_experts=n_exp,
                gradient_trainable_params=r['trainable_parameters'], stored_expert_params=r['stored_parameters'],
                unique_nn_params=inv['unique_nn_parameters'], fitted_router_scalars=inv['ridge_fit_scalars'],
                train_run_peak_allocated_bytes=r['peak_allocated'], train_run_peak_reserved_bytes=r['peak_reserved'],
                answer_replay_bytes=inv['answer_replay_bytes'], router_feature_memory_logical_bytes=r['router_memory_bytes'],
                serialized_router_file_bytes=inv['router_serialized_bytes'], checkpoint_without_backbone_bytes=inv['checkpoint_file_bytes'],
                train_batches=prov['loss_calls'], mean_training_step_s=r['mean_train_step_seconds'],
                summed_training_step_wall_s=r['mean_train_step_seconds']*prov['loss_calls'],
                train_run_wall_s=r['wall_seconds'], stage_eval_split=p['eval_split'], train_gpu=prov['gpu'],
                calibration_job=caljob, calibration_workflow_file_span_s=fit_span,
                final_decode_batched_ms_per_question=ms, latency_distinct_questions=distinct,
                latency_question_decodes=n, probe_gpu=inv['gpu'], probe_job=inv['job'],
                training_job=prov['slurm_job_id'], checkpoint_sha256=ck['sha256'], ap_source=relative(ap_source),
                training_summary=relative(src_path), training_provenance=relative(prov_path),
                measurement_receipt=relative(inventory), latency_receipt=relative(latency),
                implementation='official', checkpoint_scope='expert and router bank; frozen backbone excluded',
                stage_storage_source=relative(STAT), training_workflow_scope='native train, stage evaluation, checkpoints; no separate reload',
                calibration_scope='validation fit + test replays/diagnostics; file span only' if caljob else 'not used',
                missing_resource_reason='FLOPs and per-phase calibration peaks/timers not instrumented.',
                **stage)


def export_row(path):
    data, _ = read_json(path)
    ref = data['provenance']; tasks = data['tasks']
    source = ROOT / ref['source']
    raw, digest = read_json(source)
    need(digest == ref['sha256'] and data['fold'] is None and data['subset'] == 'all',
         'Unmatched standard matrix source: ' + str(path))
    final = data['matrix'][tasks[-1]]
    need(set(final) == set(tasks), 'Incomplete final task coverage')
    result = dict(dataset=data['dataset'], method=data['method'], seed=data['seed'], implementation='adapted',
                  final_ap_pct=sum(final.values())/len(tasks), ap_source=relative(path), training_job=str(ref['job']),
                  stage_eval_split='test', calibration_scope='not used')
    return data, ref, source, raw, result


def scot_row(path):
    data, ref, source, matrix, row = export_row(path)
    prov_path = source.parent.parent/'provenance.json'
    prov, phash = read_json(prov_path)
    tasks = data['tasks']; prefix = prov['run'] + '/snap/'
    final = 'final_model_tv.pth'; sizes = checkpoint_sizes()
    need(phash == ref['training_provenance_sha256'] and matrix == data['matrix'] and
         str(prov['slurm_job_id']) == row['training_job'] and prov['tasks'] == tasks and
         prov['status'] == 'native_training_completed' and prov['artifacts_sha256']['snap/results_matrix.json'] == ref['sha256'],
         'SCoT matrix not bound to completed training')
    legacy = data['dataset'] == 'vqav2'
    args = read_json(prov_path.parent/'parsed-args.json')[0] if legacy else prov['trainer_args']
    trainer = 'VL-T5/' + ('src' if legacy else 'nextqa') + '/trainer_base.py'
    need(args['memory'] and not args['freeze'] and args['optim'] == 'adamw' and
         prov['source_files_sha256'][trainer] + '  ' + prov['code'] + '/' + trainer in SCOT_OPT.read_text(),
         'SCoT optimizer source or run flags differ')
    params = scot_parameters(prefix + final, prov)
    snap = [t + '_ft.pth' for t in tasks[:-1]] + [final]
    need(all('snap/'+f in prov['artifacts_sha256'] for f in snap), 'Missing stage hash')
    counts = SCOT_COUNTS.read_text().split('# ' + prov['run'] + '/native.log\n')[1].split('# /')[0]
    replay = [0, *map(int, re.findall(r'^# The size of the cate Memory: (\d+)$', counts, re.M))]
    event_path = LOG/'efficiency_scot_events.log'
    events = event_path.read_text().split('# ' + prov['run'] + '/progress.jsonl\n')[1].splitlines()
    first, last = (json.loads(line) for line in events[:2])
    need(first['event']=='parsed_args_authenticated' and
         (last['event']=='native_stage_completed' and last['stage']==tasks[-1] if legacy else
          last['event']=='execution_finished' and last['status']=='native_training_completed'), 'Unexpected timing event')
    span = (datetime.fromisoformat(last['utc']) - datetime.fromisoformat(first['utc'])).total_seconds()
    row.update(stage_fields(tasks, [params]*len(tasks), [sizes[prefix+f] for f in snap], replay, [0]+[None]*(len(tasks)-1)))
    row.update(gradient_trainable_params=params, unique_nn_params=params, stored_expert_params=0,
               fitted_router_scalars=0, router_feature_memory_logical_bytes=0, serialized_router_file_bytes=0,
               train_batches=prov['loss_observation']['calls'], train_gpu=prov['runtime']['gpu'],
               train_run_peak_allocated_bytes=prov['cuda_memory']['max_allocated_bytes'],
               train_run_peak_reserved_bytes=prov['cuda_memory']['max_reserved_bytes'],
               training_event_span_s=span, training_event_span_source=relative(event_path),
               checkpoint_sha256=prov['artifacts_sha256']['snap/'+final],
               checkpoint_scope='full consolidated backbone; _ft stages then final_model_tv.pth',
               training_summary=ref['summary'], training_provenance=relative(prov_path), measurement_receipt=relative(SCOT_META),
               stage_storage_source=relative(STAT), replay_source=relative(SCOT_COUNTS),
               training_workflow_scope='training and separate native reload inside same Slurm parent allocation',
               missing_resource_reason='Replay example count logged, native in-memory replay bytes not measured. No matched step/online latency or FLOP meter. Event span is not whole training time.')
    return row


def baseline_row(path):
    data, ref, source, doc, row = export_row(path)
    setup_path = source.with_name('setup.json')
    setup, sha = read_json(setup_path)
    cert = read_json(ROOT/ref['raw_certificate'])[0]
    tasks = data['tasks']
    need(doc['complete'] and doc['strict_reload'] and cert['raw_verified'] and
         cert['complete_sha256'] == ref['sha256'] and str(cert['job']) == str(doc['job']) == str(setup['slurm_job_id']) == row['training_job'] and
         doc['setup_sha256'] == sha and doc['profile'] == setup['profile'] and doc['tasks'] == tasks and
         doc['matrices']['all'] == data['matrix'] and setup['profile']['method'] == data['method'] and
         setup['profile']['memory'] == (data['method'] == 'ER'), 'Mismatched replay/full-finetuning receipt')
    stages = []
    for i,t in enumerate(tasks):
        p = source.with_name(f'stage-{i:02d}.json')
        stage, sha = read_json(p)
        need(doc['stage_sha256'][p.name] == sha and stage['task'] == t, 'Unbound stage: '+str(p))
        stages.append(stage)
    params = setup['trainable_parameters']
    row.update(stage_fields(tasks, [params]*len(stages), [s['checkpoint_bytes'] for s in stages],
                            [s['replay']['count'] for s in stages], [s['replay']['bytes'] for s in stages]))
    row.update(gradient_trainable_params=params, unique_nn_params=params, stored_expert_params=0,
               fitted_router_scalars=0, router_feature_memory_logical_bytes=0, serialized_router_file_bytes=0,
               answer_replay_bytes=stages[-1]['replay']['bytes'], train_run_peak_allocated_bytes=doc['peak_allocated'],
               train_run_peak_reserved_bytes=doc['peak_reserved'], train_run_wall_s=doc['ended_at']-doc['started_at'],
               train_batches=sum(e['steps'] for s in stages for e in s['epochs']), train_gpu=setup['gpu'],
               stage_train_eval_wall_s=[s['wall_seconds'] for s in stages],
               checkpoint_sha256=stages[-1]['checkpoint_sha256'], checkpoint_scope='full shared model state_dict',
               training_summary=relative(source), training_provenance=relative(setup_path), measurement_receipt=ref['raw_certificate'],
               stage_storage_source=relative(source)+'#/stage_sha256', replay_source=relative(source)+'#/stage_sha256',
               training_workflow_scope='setup timestamp after model initialization to completion after strict reload; stage wall includes eval and I/O',
               missing_resource_reason='Optimization-only wall time, FLOPs and matching online latency not instrumented.')
    return row


def training_rows(dataset):
    folder = OUT/'results/baselines'
    for name in ('public', 'paper'):
        yield scot_row(folder/f'scot-{dataset}-{name}-std-all.json')
    for method in ('Vanilla', 'ER'):
        p = folder/f'{method}-{dataset}-std-all.json'
        if p.exists():
            yield baseline_row(p)
            continue
        ledger = next(LOG.glob('baseline_submissions_*.jsonl'))
        sub, = [d for d in map(json.loads, ledger.read_text().splitlines())
                if d['name'] == f'{method}-{dataset}-std']
        yield dict(dataset=dataset, method=method, implementation='adapted', training_job=sub['job'],
                   status='no certified standard matrix received', training_summary=relative(ledger),
                   missing_resource_reason='No complete authenticated standard matrix in results/baselines; no partial run admitted.')


def add_allocation(row, allocation):
    row.update(measurement_source='local', protocol_id='A-local-standard')
    row.setdefault('status', 'certified')
    for block in ('training', 'calibration'):
        job = str(row.get(block+'_job') or '')
        receipt = allocation.get(job)
        if receipt is not None and row['status'] == 'certified':
            seconds, gpus, ref = receipt
            row.update({block+'_scheduler_elapsed_s': seconds, block+'_allocated_gpus': gpus,
                        block+'_gpu_h': seconds*gpus/3600, block+'_allocation_source': ref})
        else:
            row.update({block+'_scheduler_elapsed_s': None, block+'_allocated_gpus': None, block+'_gpu_h': None,
                        block+'_allocation_source': 'not applicable' if not job else
                        'No joined successful terminal ElapsedRaw/RunTime and AllocTRES receipt. See logs/efficiency_allocation*, logs/efficiency_jobcomp.log and baseline_archive/*/terminal-*.json.'})


def tex_table(rows):
    labels = {'Single LoRA (shared)': 'Single LoRA',
              'Multi-LoRA (cold, ridge top-1)': 'Cold top-1',
              'Multi-LoRA (warm, ridge top-1)': 'Ours warm top-1',
              'Ours (warm, calibrated)': 'Ours warm calibrated'}
    columns = [
        ('AP', 'final_ap_pct', 1, 3),
        (r'\shortstack{Total params\\(M)}', 'unique_nn_params', 1e6, 2),
        (r'\shortstack{Trainable\\(M)}', 'gradient_trainable_params', 1e6, 2),
        (r'\shortstack{$\Delta$Params/task\\(M)}', 'post_first_neural_growth_params_per_task', 1e6, 2),
        (r'\shortstack{Replay/aux storage\\(MiB)}', 'replay_aux', 2**20, 3),
        (r'\shortstack{Peak alloc.\\(GiB)}', 'train_run_peak_allocated_bytes', 2**30, 2),
        (r'\shortstack{Train\\GPU-h}', 'training_gpu_h', 1, 3),
        (r'\shortstack{ms/\\question}', 'final_decode_batched_ms_per_question', 1, 2),
    ]
    lines = [
        r'\begin{table}[t]',
        r'\centering\small\setlength{\tabcolsep}{3pt}',
        r'\caption{Measured efficiency on the Protocol A standard streams (one seed per dataset).}',
        r'\label{tab:protocol-a-efficiency}',
        r'\begin{tabular}{l' + 'r'*len(columns) + '}',
        r'\toprule',
        'Method & ' + ' & '.join(c[0] for c in columns) + r' \\',
    ]
    for dataset, title in (('vqav2', 'VQAv2'), ('nextqa', 'NExT-QA')):
        lines.extend([r'\midrule', r'\multicolumn{9}{l}{\emph{'+title+r'}} \\'])
        for row in rows:
            if row['dataset'] != dataset:
                continue
            payload = (row.get('answer_replay_bytes'), row.get('serialized_router_file_bytes'))
            values = row | {'replay_aux': sum(payload) if None not in payload else None}
            cells = ['---' if values.get(key) is None else f'{values[key]/scale:.{digits}f}'
                     for _, key, scale, digits in columns]
            method = row['method']
            lines.append(' & '.join([labels.get(method, method), *cells]) + r' \\')
    lines.extend([
        r'\bottomrule', r'\end{tabular}', r'\par\smallskip',
        r'\begin{minipage}{0.98\linewidth}\footnotesize',
        r'Growth is neural parameters added per task after the first. Replay/aux storage sums serialized answer replay data and router files; an unmeasured component leaves the total blank. Peak allocation is the CUDA allocator high-water mark. Train GPU-h uses observed completed scheduler elapsed $\times$ allocated GPUs; SCoT training allocations include reload. Warm top-1 and calibrated share one training bank. Time per question is synchronized batched decoding, not end-user latency. Dashes denote unavailable or inapplicable values. The CSV preserves separate components and measurement receipts.',
        r'\end{minipage}', r'\end{table}', '',
    ])
    return '\n'.join(lines)


def main():
    pins, _ = read_json(F/'source-pins.json')
    rows = [make_row(n, i, v, m, pins[n]) for n in SINGLE for i, v, m in METHODS]
    # Same warm training bank, not independent training replicates.
    for dataset in ('vqav2','nextqa'):
        batch = [r for r in rows if r['dataset'] == dataset]
        one, cold, hard, cal = batch
        need(len({r['seed'] for r in batch}) == len({r['train_batches'] for r in batch}) == 1 and
             hard['checkpoint_sha256'] == cal['checkpoint_sha256'] != cold['checkpoint_sha256'] and
             cold['stored_expert_params'] == hard['stored_expert_params'], 'Budget/control mismatch')
        rows.extend(training_rows(dataset))
    rows.sort(key=lambda row: ('vqav2','nextqa').index(row['dataset']))
    allocation = scheduler_evidence()
    for row in rows:
        add_allocation(row, allocation)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    dest = OUT/'tables'; dest.mkdir(exist_ok=True)
    with (dest/'table4_efficiency.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fields, lineterminator='\n'); w.writeheader()
        for row in rows:
            w.writerow({k: 'NA' if row.get(k) is None else json.dumps(row[k], separators=(',', ':'))
                        if isinstance(row[k], list) else row[k] for k in fields})
    (dest/'table4_efficiency.tex').write_text(tex_table(rows))
    print(f'TABLE4_ROWS={len(rows)} CERTIFIED={sum(r["status"] == "certified" for r in rows)} '
          f'TRAINING_ALLOCATIONS={sum(r["training_gpu_h"] is not None for r in rows)} '
          f'LATENCY_RECEIPTS={sum(r.get("latency_receipt") is not None for r in rows)}')


if __name__ == '__main__':
    main()
