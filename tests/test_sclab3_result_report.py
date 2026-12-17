"""Offline protocol/transport fixtures, not experimental data. Never stage under ART."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from unittest.mock import Mock, patch
import unittest

HERE = Path(__file__).resolve().parents[1]/'scripts/sclab3/xattn_o_comp'
sys.path.insert(0,str(HERE))
import result_report as report
import protocol as p


def packed(path, root, extra=None):
    with tarfile.open(path,'w:gz') as tar:
        for file in sorted(root.rglob('*')):
            if file.is_file():tar.add(file,arcname=file.relative_to(root),recursive=False)
        if extra:
            tar.addfile(extra,io.BytesIO(b''))


def emit(path, obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(obj,allow_nan=False))


def fixture(root, fold, index, matrices=None):
    # Exercise the actual aggregate gate (rules, native population counts/ID digests,
    # links and stage triangles). No model inference: all scores here are test constants.
    ready = p.reference(); path = root/'runs'/fold; cfg = p.profile(ready,fold)
    dims = p.dimensions(ready,fold)
    emit(path/'population.json',dict(campaign=p.METHOD,fold=fold,readiness_sha256=p.READINESS_SHA,profile=cfg,dimensions=dims))
    emit(path/'first-optimizer-step.json',dict(campaign=p.METHOD,fold=fold,stage=0,task='CW',completed_optimizer_steps=1,
        device_uuid=f'GPU-0000000{index}-0000-0000-0000-000000000000',population_sha256=p.sha(path/'population.json')))
    emit(path/'training.json',{'unit_test':True});emit(path/'strict-reload.json',{'exact':True})
    (path/'val-decisions.jsonl.gz').write_bytes(gzip.compress(b'[]\n',mtime=0))
    rows = [dict(rule=r,g=g,lam=l,tau=tau,objective=float(i==0),runner_rate=0) for i,(r,g,l,tau) in enumerate(p.RULES)]
    counts = {t+':'+g:p.population(ready,'val',t,g)['count'] for t,g in p.parts(fold,'val')}
    emit(path/'validation-selection.json',dict(fold=fold,split='val',grid=rows,chosen=rows[0],counts=counts,n=sum(counts.values()),
        decisions_sha256=p.sha(path/'val-decisions.jsonl.gz'),training_sha256=p.sha(path/'training.json')))
    stages=[]
    for i,t in enumerate(p.TASKS):
        trace = path/f'decisions-{i:02}.jsonl.gz';trace.write_bytes(gzip.compress(b'[]\n',mtime=0))
        stages.append(dict(task=t,stage=i,trace_sha256=p.sha(trace),parts=[dict(task=a,group=b,
            n=p.population(ready,'test',a,b)['count'],ids_sha256=p.population(ready,'test',a,b)['ids_sha256'])
            for a,b in p.parts(fold,'test',i)]))
    emit(path/'frozen.json',dict(stages=stages))
    mats = {policy:{label:{t:{a:float(index+2*i+j+(20 if a=='DB' else 0)+(5 if label=='seen' else 0)+(1 if policy=='cal' else 0))
                             for j,a in enumerate(p.TASKS[:i+1]) if a!='CW' or label=='all'}
                          for i,t in enumerate(p.TASKS)} for label in p.LABELS} for policy in ('hard','cal')}
    if matrices is not None:mats=matrices
    emit(path/'evaluation.json',dict(fold=fold,strict_hard_stage_parity=True,stages=stages,matrices=mats,
        selection_sha256=p.sha(path/'validation-selection.json'),frozen_sha256=p.sha(path/'frozen.json')))
    emit(path/'summary.json',dict(campaign=p.METHOD,fold=fold,gate='passed',profile=cfg,dimensions=dims,
        evidence_sha256={n:p.sha(path/n) for n in p.EVIDENCE},cells=p.cells_from(mats)))
    return dict(state='PASSED',exit=0,summary_sha256=p.sha(path/'summary.json'),uuid=f'GPU-0000000{index}-0000-0000-0000-000000000000')


class ResultReport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        parent=Path(tmp.name);self.root=parent/'source';self.tar=parent/'results.tar.gz';self.out=parent/'report.json'
        self.queue = dict(manifest=report.MANIFEST,state='BLOCKED',folds={f:{'state':'PENDING'} for f in p.FOLDS})
        emit(self.root/'control/sealed.json',dict(sha256=report.MANIFEST))
        self.qp=self.root/'control/queue.json';emit(self.qp,self.queue)

    def test_full_canonical_gate_and_metric_conventions(self):
        self.queue['folds']={f:fixture(self.root,f,j) for j,f in enumerate(p.FOLDS)}
        agg=self.root/'runs/aggregate.json';emit(agg,p.aggregate(self.root/'runs'))
        self.queue.update(state='PASSED',aggregate_sha256=p.sha(agg));emit(self.qp,self.queue);packed(self.tar,self.root)
        self.assertTrue(report.write_report(self.tar,self.out)); got=json.loads(self.out.read_bytes())
        self.assertEqual(got['archive_sha256'],hashlib.sha256(self.tar.read_bytes()).hexdigest())
        hard=got['folds']['G0']['metrics']['hard']['novel']
        self.assertAlmostEqual(hard['AP'],18+20/7);self.assertAlmostEqual(hard['acquisition'],12+20/7)
        self.assertEqual(hard['Forget'],-2);self.assertEqual(hard['BWT'],7)
        no_db=got['same_stream_final_ap_excluding_db'];self.assertEqual(no_db['folds']['G0']['hard']['novel'],18)
        self.assertEqual(no_db['macro_mean']['cal']['seen'],26)
        self.assertAlmostEqual(got['macro_mean']['hard']['novel']['AP'],hard['AP']+2)
        self.assertIsNone(got['macro_curves']['hard']['novel'][0]);self.assertIsNotNone(got['macro_curves']['hard']['all'][0])
        self.assertEqual(got['macro_per_task']['hard']['novel']['TN']['BWT'],12)
        self.assertEqual(got['folds']['G0']['curves']['hard']['novel'][-1]['n_tasks'],7)
        original = self.out.read_bytes()
        self.assertEqual(self.out.stat().st_mode & 0o777,0o600)
        altered = p.read(agg);altered['macro_mean']['cal']['novel']['AP']+=1
        emit(agg,altered);self.queue['aggregate_sha256']=p.sha(agg);emit(self.qp,self.queue);packed(self.tar,self.root)
        with self.assertRaisesRegex(ValueError,'canonical offline aggregate'):
            report.write_report(self.tar,self.out)
        self.assertEqual(original,self.out.read_bytes())
        # Genuine outer digest, corrupt inner evidence; verifier runs canonical gate, not just aggregate gate field.
        (self.root/'runs/G3/decisions-04.jsonl.gz').write_bytes(b'wrong')
        packed(self.tar,self.root)
        with self.assertRaisesRegex(ValueError,'Changed fold evidence'):
            report.write_report(self.tar,self.out)
        self.assertEqual(original,self.out.read_bytes())

    def test_fractional_receipts_are_checked_in_the_producer_runtime(self):
        # Older-method measured matrix, not current campaign measurements.
        bank=HERE.parents[2]/'artifacts/yonsei-dc1/topk-calib-20261123/banks/A-NQA-COMP-G0/warm/calib.json'
        self.assertEqual(p.sha(bank),'6a3e152d2aa0b95dcf71f3564d19ed7d0b203acaad561ad1db4af657d225fede')
        exe,hashes=report._runtime()
        # Generate synthetic receipts with the producer runtime, then call
        # the production verifier from an independent workstation interpreter.
        prepare='''
import runpy,sys
from pathlib import Path
root,bank,helpers=map(Path,sys.argv[1:])
sys.path.insert(0,str(Path(sys.executable).resolve().parents[2]/'scripts/sclab3/xattn_o_comp'))
import protocol as p
ns=runpy.run_path(str(helpers)); emit=ns['emit']
cells=p.read(bank)['cells']; mats={k:cells[k]['matrices'] for k in ('hard','cal')}
q=p.read(root/'control/queue.json')
q['folds']={f:ns['fixture'](root,f,i,mats) for i,f in enumerate(p.FOLDS)}
a=root/'runs/aggregate.json';emit(a,p.aggregate(root/'runs'))
q.update(state='PASSED',aggregate_sha256=p.sha(a));emit(root/'control/queue.json',q)
'''
        subprocess.run([str(exe),'-ISB','-c',prepare,str(self.root),str(bank),str(Path(__file__).resolve())],check=True)
        g0=self.root/'runs/G0'; summary=p.read(g0/'summary.json')
        self.assertEqual(summary['cells']['hard']['metrics']['seen']['AP'],39.02714285714286)
        if sys.version_info[:2]>=(3,12) and sys.implementation.name=='cpython':
            host=p.cells_from(p.read(g0/'evaluation.json')['matrices'])
            self.assertEqual(host['hard']['metrics']['seen']['AP'],39.027142857142856)
        packed(self.tar,self.root)
        received=self.tar.with_name('received-only.tar.gz')
        # Moving the source at receipt proves the real child only reads staged
        # evidence. Capture, but actually run, its restricted-environment command.
        with patch.object(report.subprocess,'run',wraps=subprocess.run) as launched:
            self.assertTrue(report.write_report(self.tar,self.out,on_received=lambda:self.tar.rename(received)))
        launched.assert_called_once()
        self.assertEqual(launched.call_args.args[0][0],str(exe))
        self.assertEqual(launched.call_args.kwargs['env'],{'LC_ALL':'C'})
        result=p.read(self.out)
        self.assertEqual(result['archive_sha256'],p.sha(received))
        self.assertEqual(result['verifier'],dict(version='3.10.21',implementation='cpython',sha256=hashes))
        self.assertEqual(result['folds']['G0']['metrics']['hard']['seen']['AP'],39.02714285714286)
        # A single-ULP mutation is still a mismatch after rebinding all enclosing hashes.
        summary['cells']['hard']['metrics']['seen']['AP']=39.027142857142856
        emit(g0/'summary.json',summary);q=p.read(self.qp);agg=self.root/'runs/aggregate.json';a=p.read(agg)
        a['folds']['G0']['sha256']=q['folds']['G0']['summary_sha256']=p.sha(g0/'summary.json')
        emit(agg,a);q['aggregate_sha256']=p.sha(agg);emit(self.qp,q);packed(self.tar,self.root)
        with self.assertRaisesRegex(report.ScientificMismatch,r'G0\.summary\.cells\.hard\.metrics\.seen\.AP: recomputed=39\.02714285714286, archived=39\.027142857142856'):
            report.write_report(self.tar,self.out)
        # A later fold integrity failure must not be classified as quarantine-safe.
        (self.root/'runs/G4/training.json').write_bytes(b'broken');packed(self.tar,self.root)
        with self.assertRaisesRegex(ValueError,'Changed fold evidence: G4/training.json') as cm:
            report.write_report(self.tar,self.out)
        self.assertNotIsInstance(cm.exception,report.ScientificMismatch)

    def test_transport_receipt_precedes_local_failures(self):
        self.assertEqual(set(report.FOLD_FILES),{'summary.json',*p.EVIDENCE})
        packed(self.tar,self.root);original=self.tar.read_bytes()
        calls=[]
        def received():
            calls.append('received')
            self.assertEqual(self.tar.read_bytes(),original)
        def no_runtime():
            self.assertEqual(calls,['received']);raise OSError('cannot start sealed runtime')
        with patch.object(report,'_runtime',side_effect=no_runtime),self.assertRaisesRegex(OSError,'sealed runtime'):
            report.write_report(self.tar,self.out,on_received=received)
        self.assertEqual(calls,['received']);self.assertFalse(self.out.exists())
        # Staging ENOSPC is not a transport error: drain to EOF, check the
        # control identity, fire the receipt, then surface the staging error.
        calls.clear()
        old_open=Path.open
        def no_write(path,mode,*args,**kwargs):
            if mode=='xb':raise OSError('private staging disk full')
            return old_open(path,mode,*args,**kwargs)
        with patch.object(Path,'open',new=no_write),patch.object(report,'_runtime') as runtime,self.assertRaisesRegex(OSError,'disk full'):
            report.write_report(self.tar,self.out,on_received=received)
        runtime.assert_not_called()
        self.assertEqual(calls,['received']);self.assertFalse(self.out.exists())
        calls.clear()
        with patch.object(report.tempfile,'TemporaryDirectory',side_effect=OSError('cannot allocate workdir')),self.assertRaisesRegex(OSError,'workdir'):
            report.write_report(self.tar,self.out,on_received=received)
        self.assertEqual(calls,['received'])
        self.queue['state']='PASSED';emit(self.qp,self.queue);packed(self.tar,self.root)
        real_receipt=Mock()
        with self.assertRaisesRegex(ValueError,'non-passing folds'):
            report.write_report(self.tar,self.out,on_received=real_receipt)
        real_receipt.assert_called_once_with();self.assertFalse(self.out.exists())

    def test_missing_fold_blocks_receipt_and_runtime(self):
        del self.queue['folds']['G1'];emit(self.qp,self.queue);packed(self.tar,self.root)
        with patch.object(report,'_runtime') as runtime,self.assertRaisesRegex(ValueError,'seal or folds'):
            report.write_report(self.tar,self.out,on_received=lambda:self.fail('wrong scope was receipted'))
        runtime.assert_not_called();self.assertFalse(self.out.exists())

    def test_diagnostics_are_not_scores_or_liveness(self):
        for state in ('BLOCKED','FAILED','INTERRUPTED_INSPECT_ONLY','WORKERS_ACTIVE'):
            self.queue['state']=state;emit(self.qp,self.queue);packed(self.tar,self.root)
            self.assertFalse(report.write_report(self.tar,self.out));obj=json.loads(self.out.read_bytes())
            self.assertEqual(obj['queue_state'],state);self.assertNotIn('macro_mean',obj)
            self.assertEqual(obj['state'],'INCONCLUSIVE' if state=='WORKERS_ACTIVE' else 'NOT_PASSED')
        self.queue['manifest']='wrong';emit(self.qp,self.queue);packed(self.tar,self.root)
        with self.assertRaisesRegex(ValueError,'seal'):
            report.write_report(self.tar,self.out)

    def test_unsafe_duplicate_and_damaged_trailers_do_not_publish(self):
        for name,kind in [('../escape',tarfile.REGTYPE),('runs/G2/summary.json',tarfile.SYMTYPE),
                          ('control/sealed.json',tarfile.REGTYPE)]:
            info=tarfile.TarInfo(name);info.type=kind;info.linkname='../escape' if kind==tarfile.SYMTYPE else ''
            packed(self.tar,self.root,info)
            with self.assertRaisesRegex(ValueError,'Unsafe or duplicate'):
                report.write_report(self.tar,self.out,on_received=lambda:self.fail('unsafe member was receipted'))
        packed(self.tar,self.root);good=self.tar.read_bytes();unpacked=gzip.decompress(good)
        with tarfile.open(self.tar) as tar:
            last=tar.getmembers()[-1];end=last.offset_data+((last.size+511)//512)*512
        for bad in (good[:-4],good[:-8]+bytes([good[-8]^0xff])+good[-7:],gzip.compress(unpacked[:end+512]),gzip.compress(unpacked+b'X'*512)):
            self.tar.write_bytes(bad)
            with self.assertRaises((ValueError,OSError)):
                report.write_report(self.tar,self.out,on_received=lambda:self.fail('corrupt transport was receipted'))
            self.assertFalse(self.out.exists())


if __name__=='__main__':unittest.main()
