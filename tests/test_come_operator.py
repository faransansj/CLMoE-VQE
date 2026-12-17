import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import types

import pytest

from scripts.stage0_come import operator_remote as remote


UUID = 'GPU-12345678-1234-1234-1234-123456789abc'


def test_no_substitution_for_allocated_device(monkeypatch):
    monkeypatch.setitem(sys.modules, 'allocation', types.SimpleNamespace(accepted=lambda *_: False))
    other = {'idle_l40s': [{'uuid': UUID[:-1]+'d'}]}
    monkeypatch.setitem(sys.modules, 'preflight', types.SimpleNamespace(check=lambda **_:other))
    with pytest.raises(ValueError, match='allocated L40S did not pass'):
        remote.admit(UUID, 0)


def test_collection_excludes_old_resources_and_live_runs(tmp_path, monkeypatch):
    base = tmp_path/'private'; base.mkdir(); monkeypatch.setattr(remote,'BASE',base)
    outside = tmp_path/'sealed'; outside.mkdir(); (outside/'secret').write_text('old')
    (base/'runs').mkdir(); (base/'runs'/'old').symlink_to(outside,target_is_directory=True)
    (base/'runs'/'model').symlink_to(outside/'secret'); (base/'runs'/'score').write_text('new')
    (base/'status.json').write_text('{"state":"RUNNING"}')
    with pytest.raises(ValueError,match='changing outputs'): remote.collect(io.BytesIO())
    (base/'status.json').write_text('{"state":"COMPLETE"}')
    data = io.BytesIO(); remote.collect(data); data.seek(0)
    with tarfile.open(fileobj=data) as tar:
        assert set(tar.getnames()) == {'runs/score','status.json'}
        assert tar.extractfile('runs/score').read() == b'new'


def test_resume_never_retrains_completed_arm_or_mixes_checkpoint(tmp_path, monkeypatch):
    base=tmp_path/'private'; base.mkdir(mode=0o700); monkeypatch.setattr(remote,'BASE',base)
    monkeypatch.setattr(remote,'PARENT',tmp_path)
    (base/'runs').mkdir(); (base/'job.json').write_text(json.dumps({'uuid':UUID,'arm_budget':1}))
    remote.save('status.json',{'state':'BLOCKED','completed':list(remote.ARMS[:3])})
    calls=[]
    def run(cmd, **kw):
        calls.append(cmd)
        if '--output' in cmd and 'scripts.stage0_come.scoring' in cmd: Path(cmd[-1]).write_text('{}')
    monkeypatch.setattr(remote.subprocess,'run',run); monkeypatch.setattr(remote,'admit',lambda *_:{})
    remote.supervisor()
    assert [cmd[cmd.index('--arm')+1] for cmd in calls[:-1]] == ['S0-3','S0-4']
    assert calls[1][calls[1].index('--source')+1] == str(base/'runs/S0-3')
    assert json.loads((base/'status.json').read_text())['state']=='COMPLETE'


def test_adaptive_launch_and_resume_isolated_from_legacy(tmp_path, monkeypatch):
    monkeypatch.setattr(remote,'PARENT',tmp_path)
    monkeypatch.setattr(remote,'BASE',tmp_path/remote.CAMPAIGN)
    legacy = remote.BASE
    legacy.mkdir(mode=0o700)
    legacy_status = '{"state":"COMPLETE","completed":["S0-0"]}'
    (legacy/'status.json').write_text(legacy_status)
    monkeypatch.setattr(remote,'host',lambda:None)
    monkeypatch.setattr(remote.os,'umask',lambda _:0)
    for key in ('PATH','LC_ALL'): monkeypatch.setenv(key,'test')
    monkeypatch.setattr(remote,'verify_seal',lambda:remote.GIB)
    budgets = []
    monkeypatch.setattr(remote,'admit',lambda uuid,budget: budgets.append((uuid,budget)) or {})
    dispatch = []
    monkeypatch.setattr(remote,'spawn',lambda adaptive:dispatch.append((adaptive,remote.BASE)))
    payload = b'{"example.py":"# checkout"}'
    monkeypatch.setattr(sys,'stdin',types.SimpleNamespace(buffer=io.BytesIO(payload)))
    remote.remote('launch',UUID,hashlib.sha256(payload).hexdigest(),True)
    base = tmp_path/remote.ADAPTIVE_CAMPAIGN
    assert dispatch == [(True,base)]
    assert budgets == [(UUID,32*remote.GIB + remote.CHECKOUT_BUDGET)]
    assert (base/'checkout/example.py').read_bytes() == b'# checkout'
    with pytest.raises(ValueError,match='existing campaign'):
        remote.remote('launch',adaptive=True)

    # Admission failure immediately before the first adaptive arm; do not repeat S0-0..4.
    remote.save('status.json',{'state':'BLOCKED','completed':list(remote.ARMS)})
    remote.remote('continue',adaptive=True)
    assert dispatch == [(True,base)]*2
    with pytest.raises(ValueError,match='only admission-blocked'):
        remote.remote('continue')
    calls = []
    def run(cmd, **kw):
        calls.append(cmd)
        if 'scripts.stage0_come.scoring' in cmd:
            Path(cmd[cmd.index('--output')+1]).write_text('{}')
    monkeypatch.setattr(remote.subprocess,'run',run)
    remote.supervisor(True)
    assert [cmd[cmd.index('--arm')+1] for cmd in calls[:-1]] == ['S0-5','S0-6','S0-7']
    for cmd in calls[:-1]:
        assert '--source' not in cmd
        assert Path(cmd[cmd.index('--output')+1]).parent == base/'runs'
    assert '--adaptive' in calls[-1] and calls[-1][calls[-1].index('--root')+1] == str(base/'runs')
    assert budgets[1:] == [(UUID,i*7*remote.GIB) for i in (3,2,1)]
    assert (legacy/'status.json').read_text() == legacy_status
    assert json.loads((base/'status.json').read_text())['completed'] == [*remote.ADAPTIVE_ARMS,'report']


def test_checkout_receipts_plan_and_download_are_campaign_specific(monkeypatch):
    from scripts.stage0_come import operator_cli as cli
    plan = 'docs/adaptive-come-lora-research-plan.md'
    key = 'scripts/stage0_come/allocation.py'
    destinations = []
    monkeypatch.setattr(cli,'fetch',lambda cmd,dest:destinations.append(dest))
    for adaptive, folder in [(False,'come-stage0-a'),(True,'come-stage0-adaptive')]:
        package = cli.sources(adaptive)
        assert (plan in package) == adaptive
        receipt = {'__name__':'allocation'}
        exec(package[key],receipt)
        assert receipt['RECEIPT'] == Path('/run')/(remote.campaign(adaptive)+'-allocation.json')
        monkeypatch.setattr(sys,'argv',['operator_cli.py',*(['--adaptive'] if adaptive else []),'fetch'])
        cli.main()
        assert destinations[-1] == cli.REPO/'artifacts/sclab3'/folder/'results.tar.gz'
