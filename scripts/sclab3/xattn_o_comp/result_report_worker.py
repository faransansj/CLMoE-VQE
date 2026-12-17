"""Offline, CPU-only verifier for the original sealed SCLAB3 Ours NExT-QA archive.

True: verified scientific report. False: structurally valid diagnostic archive,
no scores. Invalid evidence raises without creating or replacing a report.
Never imports archive code, loads model weights, or consults workstation PIDs.
"""
import json
import os
from pathlib import Path
import sys

# -I omits the caller's module path. The executable lives in the authenticated
# payload; protocol resolves all scientific imports and readiness within it.
PAYLOAD = Path(sys.executable).resolve().parents[2]
sys.path.insert(0,str(PAYLOAD/'scripts/sclab3/xattn_o_comp'))
import protocol as p
sys.path.append(str(Path(__file__).resolve().parent))  # local report code, never an archive member
from result_report import ScientificMismatch
from watchdog_evidence import ACTIVE, CAMPAIGN, MANIFEST




def _scores(root, certificate):
    folds, excluded = {}, {}
    for fold, record in certificate['folds'].items():
        summary = p.read(root/fold/'summary.json')
        curves, by_task = {}, {}
        excluded[fold] = {}
        for policy, cell in summary['cells'].items():
            curves[policy] = cell['curves']
            by_task[policy], excluded[fold][policy] = {}, {}
            for panel, matrix in cell['matrices'].items():
                tasks = p.TASKS if panel == 'all' else p.TASKS[1:]
                final = matrix[p.TASKS[-1]]
                by_task[policy][panel] = task_rows = {}
                for i, task in enumerate(tasks):
                    row = task_rows[task] = {'acquisition':matrix[task][task], 'final':final[task]}
                    if task != tasks[-1]:  # No prior-task backward transfer/forgetting for the final task.
                        row.update(BWT=final[task]-matrix[task][task],
                                   Forget=max(matrix[s][task] for s in tasks[i:-1])-final[task])
                if panel != 'all':
                    six = [task for task in tasks if task != 'DB']
                    excluded[fold][policy][panel] = sum(final[t] for t in six)/len(six)
        folds[fold] = dict(**record, curves=curves, per_task=by_task)

    def mean(values):
        return sum(values)/len(p.FOLDS)

    macro_curves, macro_tasks, excluded_macro = {}, {}, {}
    for policy in ('hard','cal'):
        macro_curves[policy], macro_tasks[policy], excluded_macro[policy] = {}, {}, {}
        for panel in p.LABELS:
            points = [folds[f]['curves'][policy][panel] for f in p.FOLDS]
            macro_curves[policy][panel] = [None if group[0] is None else
                {k:(group[0][k] if k=='n_tasks' else mean([r[k] for r in group])) for k in group[0]}
                for group in zip(*points)]
            rows = [folds[f]['per_task'][policy][panel] for f in p.FOLDS]
            macro_tasks[policy][panel] = {t:{k:mean([r[t][k] for r in rows]) for k in row} for t,row in rows[0].items()}
            if panel != 'all':
                excluded_macro[policy][panel] = mean([excluded[f][policy][panel] for f in p.FOLDS])
    return dict(folds=folds, macro_mean=certificate['macro_mean'], macro_curves=macro_curves, macro_per_task=macro_tasks,
                same_stream_final_ap_excluding_db=dict(folds=excluded,macro_mean=excluded_macro,
                    evaluated_tasks=[t for t in p.TASKS[1:] if t!='DB'],training_tasks=p.TASKS,
                    meaning='Only the DB evaluation column is excluded. All eight tasks were trained; this is not retraining.'))


def _difference(expected, actual, path):
    """First exact difference in JSON values. Report structure without dumping matrices."""
    def short(x):
        return f'{type(x).__name__}({len(x)})' if isinstance(x,(dict,list)) else repr(x)[:160]
    if type(expected) is type(actual):
        if isinstance(expected,dict):
            for key in expected:
                if key not in actual:return f'{path}.{key}: missing from archive'
            for key in actual:
                if key not in expected:return f'{path}.{key}: unexpected in archive'
            for key,value in expected.items():
                delta=_difference(value,actual[key],path+'.'+key)
                if delta:return delta
            return None
        if isinstance(expected,list) and len(expected)==len(actual):
            for i,(left,right) in enumerate(zip(expected,actual)):
                delta=_difference(left,right,f'{path}[{i}]')
                if delta:return delta
            return None
        if json.dumps(expected,allow_nan=False)==json.dumps(actual,allow_nan=False):return None
    return f'{path}: recomputed={short(expected)}, archived={short(actual)}'


def _bound_receipts(runs, queue, aggregate):
    """Only byte-intact, correctly scoped inputs may produce a quarantine verdict."""
    p.require(aggregate['campaign']==p.METHOD and aggregate['gate']=='passed' and set(aggregate['folds'])==set(p.FOLDS),
              'Wrong archived aggregate scope')
    ready=p.reference()
    for f in p.FOLDS:
        path=runs/f; summary=p.read(path/'summary.json')
        p.require(aggregate['folds'][f]['sha256']==queue['folds'][f]['summary_sha256']
                  and summary['campaign']==p.METHOD and summary['fold']==f and summary['gate']=='passed'
                  and summary['profile']==p.profile(ready,f) and summary['dimensions']==p.dimensions(ready,f)
                  and set(summary['evidence_sha256'])==set(p.EVIDENCE), 'Wrong summary receipt or scope: '+f)
        for name in p.EVIDENCE:
            p.require(p.sha(path/name)==summary['evidence_sha256'][name], 'Changed fold evidence: '+f+'/'+name)


def _canonical(runs, queue, supplied):
    try:
        certificate=p.aggregate(runs)
    except ValueError:
        # Never replace the canonical gate. On rejection, inspect its paired
        # inputs to distinguish identity, parity, matrix structure and values.
        _bound_receipts(runs,queue,supplied)
        for f in p.FOLDS:
            path=runs/f; evaluation=p.read(path/'evaluation.json')
            p.require(evaluation['fold']==f, f'{f}.evaluation.fold: expected {f!r}, archived {evaluation["fold"]!r}')
            if evaluation['strict_hard_stage_parity'] is not True:
                raise ScientificMismatch(f'{f}.evaluation.strict_hard_stage_parity: expected True, archived {evaluation["strict_hard_stage_parity"]!r}')
            try:cells=p.cells_from(evaluation['matrices'])
            except ValueError as exc:raise ValueError(f'{f}.evaluation.matrices: {exc}') from exc
            delta=_difference(cells,p.read(path/'summary.json')['cells'],f'{f}.summary.cells')
            if delta:raise ScientificMismatch(delta)
        raise
    delta=_difference(certificate,supplied,'aggregate')
    if delta:
        _bound_receipts(runs,queue,supplied)
        raise ScientificMismatch('Archive aggregate differs from canonical offline aggregate: '+delta)
    return certificate


def _report(root, digest):
    seal = p.read(root/'control/sealed.json'); queue = p.read(root/'control/queue.json')
    p.require(seal['sha256']==queue['manifest']==MANIFEST and set(queue['folds'])==set(p.FOLDS), 'Wrong result archive seal or folds')
    states = ('PENDING','LAUNCHING','WORKER_SPAWNED','PASSED','FAILED')
    state = queue['state']; fields = ('state','exit','uuid','minor','spawn_ns','ended_ns','summary_sha256','worker')
    p.require(state in ACTIVE+('PASSED','FAILED','BLOCKED','INTERRUPTED_INSPECT_ONLY') and
              all(row['state'] in states for row in queue['folds'].values()), 'Invalid archived queue or fold state')
    result = dict(campaign=CAMPAIGN,manifest=MANIFEST,science_campaign=p.METHOD,archive_sha256=digest,
                  queue_state=state,queue_detail=queue.get('detail'),queue_folds={
                      f:{k:queue['folds'][f][k] for k in fields if k in queue['folds'][f]} for f in p.FOLDS})
    runs = root/'runs'
    for fold, record in queue['folds'].items():
        if record['state']=='PASSED':
            p.require(type(record.get('exit')) is int and record['exit']==0 and
                      record['summary_sha256']==p.sha(runs/fold/'summary.json'), 'Bad fold exit or summary receipt: '+fold)
    if state!='PASSED':
        result['state'] = 'INCONCLUSIVE' if state in ACTIVE else 'NOT_PASSED'
        if state in ACTIVE:
            result['note'] = 'Raw queue only; live receiver status can synthesize an interruption. Current liveness is unknown.'
        return result
    p.require(all(r['state']=='PASSED' for r in queue['folds'].values()), 'PASSED queue has non-passing folds')
    agg_path = runs/'aggregate.json'
    p.require(p.sha(agg_path)==queue['aggregate_sha256'], 'Aggregate queue digest mismatch')
    # Re-run *the sealed scientific gate*: includes every evidence digest, native IDs,
    # validation grid + winner, strict reload, matched hard/cal triangles, all five folds.
    certificate = _canonical(runs,queue,p.read(agg_path))
    ready = p.reference()
    for fold, record in queue['folds'].items():
        path = runs/fold; step = p.read(path/'first-optimizer-step.json'); population = p.read(path/'population.json')
        p.require(population['campaign']==step['campaign']==p.METHOD and population['fold']==step['fold']==fold and
                  population['readiness_sha256']==p.READINESS_SHA and population['profile']==p.profile(ready,fold) and
                  population['dimensions']==certificate['folds'][fold]['dimensions'] and
                  step['population_sha256']==p.sha(path/'population.json') and isinstance(record['uuid'],str) and
                  record['uuid'].startswith('GPU-') and step['device_uuid']==record['uuid'] and
                  step['task']=='CW' and type(step['stage']) is int and step['stage']==0 and
                  type(step['completed_optimizer_steps']) is int and step['completed_optimizer_steps']==1,
                  'Invalid population/first optimizer step binding: '+fold)
    result.update(state='VERIFIED',aggregate_sha256=queue['aggregate_sha256'],**_scores(runs,certificate),
                  conventions=dict(stage_order=p.TASKS,official_panels=['novel','seen'],official_evaluated_tasks=p.TASKS[1:],
                      all='Diagnostic native all-question panel; includes the CW anchor.',
                      policies={'hard':'native rank-one','cal':'fold-validation-selected calibrated policy'},
                      averaging='Equal task means within a panel; equal weights across the five folds.',
                      acquisition='Mean diagonal score.', Forget='Mean old-task best prior score minus final; not clipped.',
                      BWT='Mean old-task final minus diagonal.',
                      scope='This model/seed 6666 only; no cross-O effect or LR-matched comparison is inferred.'))
    return result




if __name__=='__main__':
    try:
        from metrics import __file__ as metric_source
        p.require(sys.implementation.name=='cpython' and sys.version_info[:3]==(3,10,21) and
                  p.REPO==PAYLOAD and Path(metric_source)==PAYLOAD/'ours_core/metrics.py',
                  'Verifier is not using the sealed CPython and scientific sources')
        root, digest, destination, hashes = sys.argv[1:]
        try:
            root=Path(root); result=_report(root,digest)
            result['verifier']=dict(implementation=sys.implementation.name,version=sys.version.split()[0],sha256=json.loads(hashes))
            path=root/'report.json'; p.publish(path,result); path.chmod(0o600); os.replace(path,destination)
            verified=result['state']=='VERIFIED'
        except (KeyError, IndexError, TypeError, AttributeError, OverflowError, RecursionError) as exc:
            raise ValueError(f'Invalid campaign evidence: {type(exc).__name__}: {exc}') from exc
        print('VERIFIED' if verified else 'DIAGNOSTIC')
        sys.exit(0 if verified else 1)
    except ScientificMismatch as exc:
        print(str(exc),file=sys.stderr);sys.exit(3)
    except (OSError,ValueError) as exc:
        print(str(exc),file=sys.stderr);sys.exit(2)
