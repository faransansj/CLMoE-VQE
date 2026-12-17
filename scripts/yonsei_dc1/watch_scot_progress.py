#!/usr/bin/env python3
"""Observe recorded SCoT jobs without changing or cancelling remote work."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import inspect
import json
from pathlib import Path
import subprocess
import time
from scot_verdict_collection import collect_verdicts


def remote_snapshot(jobs, verdicts):
    import json
    from pathlib import Path
    import subprocess
    import time
    queue = subprocess.run(['squeue','--array','--me','--noheader','--format=%i|%T|%M|%R'],
                           capture_output=True,text=True,timeout=30,check=True)
    states = {}
    for line in queue.stdout.splitlines():
        fields = line.split('|',3)
        if len(fields) == 4:
            states[fields[0].strip()] = dict(zip(('state','elapsed','reason'),fields[1:]))
    results = []
    for job in jobs:
        run = Path(job['run'])
        item = dict(job)
        item.update(states.get(str(job['job_id']),{'state':'NOT_IN_QUEUE','elapsed':None,'reason':None}))
        item['files'] = {}
        for path in (run/'progress.jsonl',run/'native.log',run/'amp-step-audit.jsonl',
                     Path(str(run)+'-reload')/'native.log',Path(str(run)+'-reload')/'diagnosis.json'):
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            item['files'][str(path)] = {'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}
        progress = run/'progress.jsonl'
        item['last_event'] = None
        if progress.is_file():
            with progress.open('rb') as stream:
                size = stream.seek(0,2)
                stream.seek(max(0,size-16384))
                lines = stream.read().splitlines()
            for line in reversed(lines):
                try:
                    item['last_event'] = json.loads(line)
                    break
                except (ValueError,UnicodeDecodeError):
                    continue
        item['latest_artifact_age_seconds'] = (max(0,time.time()-max(
            value['mtime_ns'] for value in item['files'].values())/1e9) if item['files'] else None)
        results.append(item)
    collected = []
    for verdict in verdicts:
        item = {'job_id':verdict['job_id'],
                'state':states.get(str(verdict['job_id']),{}).get('state','NOT_IN_QUEUE')}
        if item['state'] == 'NOT_IN_QUEUE' and not verdict.get('cached'):
            try:
                path = Path(verdict['path'])
                if path.stat().st_size > 16 * 1024 * 1024:
                    raise ValueError('Summary exceeds 16 MiB retrieval limit')
                item['summary'] = path.read_text(encoding='utf-8')
            except FileNotFoundError:
                pass
            except (OSError,ValueError) as error:
                item['error'] = str(error)
        collected.append(item)
    return {'jobs':results,'verdicts':collected}


def observe(options, jobs, previous, verdicts):
    report = {'utc':datetime.now(timezone.utc).isoformat(),'observed':False,
              'read_only':True,'interval_seconds':options.interval,'alerts':[]}
    code = inspect.getsource(remote_snapshot)+'\nimport json,sys\np=json.load(sys.stdin)\nprint(json.dumps(remote_snapshot(p["jobs"],p["verdicts"])))'
    # Prefer a separately authenticated monitoring connection when supplied by the operator.
    ssh = ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15']
    if options.control_socket and options.control_socket.exists():
        ssh += ['-S',str(options.control_socket)]
    import shlex
    ssh += [options.host,shlex.join(['python3','-c',code])]
    try:
        request = {'jobs':jobs,'verdicts':[
            dict(v,cached=(options.output/'collected'/f'{v["job_id"]}.json').is_file())
            for v in verdicts]}
        result = subprocess.run(ssh,input=json.dumps(request),capture_output=True,text=True,timeout=90,check=True)
        payload = json.loads(result.stdout)
        observations = payload['jobs']
        summaries = collect_verdicts(verdicts,payload['verdicts'],options.output)
        report['verdicts'] = summaries
        covered = {run for summary in summaries if summary['status'] == 'passed'
                   for run in summary['covered_runs']}
        resolved = {old for spec,summary in zip(verdicts,summaries)
                    if summary['status'] == 'passed' for old in spec.get('replaces',[])}
        pending_runs = {run['run'] for spec,summary in zip(verdicts,summaries)
                        if summary['status'] in ('pending','running') for run in spec['runs']}
        for summary in summaries:
            if summary['status'] in ('failed','invalid','awaiting_verdict'):
                report['alerts'].append({'job_id':summary['job_id'],
                    'kind':'verification_'+summary['status'],'errors':summary['errors']})
        report.update(observed=True,jobs=observations,states=dict(Counter(item['state'] for item in observations)))
        for item in observations:
            old = previous.get(str(item['job_id']))
            item['artifact_changed_since_previous_observation'] = (item['files'] != old['files']) if old else None
            event = item['last_event'] or {}
            age = item['latest_artifact_age_seconds']
            if item['run'] in covered:
                item['verification'] = 'passed'
                continue
            if str(item['job_id']) in resolved:
                item['verification'] = 'superseded_by_verified_replacement'
                continue
            if event.get('event') == 'execution_finished' and event.get('exit_code') != 0:
                report['alerts'].append({'job_id':item['job_id'],'kind':'training_failed','event':event})
            elif item['state'] == 'RUNNING' and age is not None and age > options.stale_seconds:
                report['alerts'].append({'job_id':item['job_id'],'kind':'no_recent_artifact_update',
                    'age_seconds':age,'note':'Possible stall; long evaluation or consolidation also requires inspection.'})
            elif item['state'] == 'NOT_IN_QUEUE' and item['run'] not in pending_runs:
                report['alerts'].append({'job_id':item['job_id'],'kind':'scheduler_history_or_verdict_required',
                    'note':'Disappearance from squeue is not proof of success.'})
        report['status'] = 'attention_required' if report['alerts'] else 'observed'
    except (subprocess.SubprocessError,ValueError,OSError) as error:
        detail = getattr(error,'stderr',None)
        if isinstance(detail,bytes):
            detail = detail.decode(errors='replace')
        report.update(status='observation_failed',error=str(error),
                      detail=detail,last_successful_observation_available=bool(previous))
        report['alerts'].append({'kind':'monitoring_unavailable','note':'Training progress is unknown, not healthy.'})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifests',type=Path,nargs='+',required=True)
    parser.add_argument('--verdict-manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--host',default='Yonsei-DC1')
    parser.add_argument('--control-socket',type=Path)
    parser.add_argument('--interval',type=int,default=300)
    parser.add_argument('--stale-seconds',type=int,default=1800)
    parser.add_argument('--once',action='store_true')
    options = parser.parse_args()
    if options.interval < 30 or options.stale_seconds < options.interval:
        parser.error('Require interval >=30s and stale-seconds >= interval')
    jobs = {}
    for path in options.manifests:
        for item in json.loads(path.read_text())['jobs']:
            if 'job_id' in item and 'run' in item:
                key = str(item['job_id'])
                if key in jobs and jobs[key]['run'] != item['run']:
                    raise ValueError('Conflicting run paths for '+key)
                jobs[key] = {name:item[name] for name in ('job_id','run','variant','protocol','experiment','fold') if name in item}
    if not jobs:
        parser.error('No submitted jobs in manifests')
    verdicts = json.loads(options.verdict_manifest.read_text())['verdicts']
    if len({str(v['job_id']) for v in verdicts}) != len(verdicts):
        parser.error('Duplicate verification job IDs')
    for verdict in verdicts:
        for run in verdict['runs']:
            if str(run['job_id']) not in jobs or jobs[str(run['job_id'])]['run'] != run['run']:
                parser.error('Verification manifest does not match submitted training jobs')
    options.output.mkdir(parents=True,exist_ok=True)
    previous = {}
    prior_status = None
    while True:
        report = observe(options,list(jobs.values()),previous,verdicts)
        temporary = options.output/'latest.json.tmp'
        temporary.write_text(json.dumps(report,indent=2)+'\n')
        temporary.replace(options.output/'latest.json')
        with (options.output/'observations.jsonl').open('a') as stream:
            stream.write(json.dumps(report)+'\n')
        if report['observed']:
            previous = {str(item['job_id']):item for item in report['jobs']}
        signature = (report['status'],tuple((s['job_id'],s['status']) for s in report.get('verdicts',[])))
        if signature != prior_status:
            print(json.dumps({'utc':report['utc'],'status':report['status'],'states':report.get('states'),
                              'verdict_states':dict(Counter(s['status'] for s in report.get('verdicts',[]))),
                              'alerts':report['alerts']}),flush=True)
        if prior_status is None:
            print('WATCHDOG_READY',flush=True)
        prior_status = signature
        if options.once:
            return 0 if report['observed'] else 2
        time.sleep(options.interval)


if __name__ == '__main__':
    raise SystemExit(main())
