"""Snapshot the existing baseline campaign. Never infer failure from absence in squeue."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = 'paper-baselines-20261123.Jp3xMl'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receive', action='store_true', help='Mirror existing receipts before joining live queue')
    args = parser.parse_args()
    if args.receive:
        subprocess.run(['bash', str(ROOT/'baselines/receive.sh'), CAMPAIGN], check=True)
    archive = ROOT/'logs/baseline_archive'/CAMPAIGN
    ledger = [json.loads(s) for s in (archive/'submissions.jsonl').read_text().splitlines()]
    jobs = [r for r in ledger if r['kind']=='train']
    queue = subprocess.check_output(['ssh','-o','BatchMode=yes','-S','none','Yonsei-DC2',
            'squeue -u "$USER" -h -o "%i|%T|%M|%R"'],text=True)
    live = {r[0]:r[1:] for line in queue.splitlines() if len(r:=line.split('|'))==4}
    terminal = {}
    for p in sorted((ROOT/'logs').glob('efficiency_allocation_observer_*.jsonl')):
        with p.open('rb') as f:
            for line in f:
                if not line.endswith(b'\n'): continue
                fields=dict(w.split('=',1) for w in json.loads(line).get('scontrol','').split() if '=' in w)
                if fields.get('JobState') in {'COMPLETED','FAILED','CANCELLED','TIMEOUT','NODE_FAIL','OUT_OF_MEMORY','PREEMPTED','BOOT_FAIL'}:
                    terminal[fields['JobId']] = fields['JobState'], str(p.relative_to(ROOT))
    rows = []
    for job in jobs:
        jid, name = job['job'], job['name']
        d = archive/'runs'/name; complete = d/'complete.json'; fail = d/'failure.json'
        certificate = archive/('certificate-'+name+'.json')
        if fail.exists():
            state, evidence = 'FAILED', str(fail.relative_to(ROOT))
        elif jid in live:
            state, evidence = live[jid][0], 'squeue'
        elif jid in terminal:
            state, evidence = terminal[jid]
        elif complete.exists() and json.loads(complete.read_bytes())['strict_reload']:
            state, evidence = 'COMPLETED', str(complete.relative_to(ROOT))
        else:
            state, evidence = 'UNKNOWN', 'submitted; absent from current queue, no terminal evidence'
        rows.append(dict(method=job['method'], dataset=job['dataset'], fold=None if job['label']=='std' else job['label'],job=jid,state=state,evidence=evidence,raw_certified=certificate.exists(), stages_with_receipts=len(list(d.glob('stage-*.json'))),queue=live.get(jid)))
    snap=dict(observed_at=datetime.now(timezone.utc).isoformat(), campaign=CAMPAIGN, jobs=rows)
    (ROOT/'configs/campaign_status.json').write_text(json.dumps(snap,indent=2)+'\n')
    print('CAMPAIGN_SNAPSHOT',snap['observed_at'],dict(Counter(r['state'] for r in rows)), 'raw-certified',sum(r['raw_certified'] for r in rows))


if __name__=='__main__':
    main()
