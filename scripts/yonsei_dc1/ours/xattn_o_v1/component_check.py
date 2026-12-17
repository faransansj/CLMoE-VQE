"""CPU-only contract check on the actual immutable, full-size pretrained NExT-QA model. No dataset training."""
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import torch
from train import READY, ROOT, SCRATCH, TOOLS
from ours_protocol import authenticate_readiness, sha256
from run_ours_vlt5 import configure, dump


def main():
    assert os.environ['SLURM_JOB_ID'] and not torch.cuda.is_available() and torch.__version__ == '2.2.2+cu121'
    old = SCRATCH/'full-warm-lr1e3-20261126.x5Z6Mzvl/runs/A-NQA-STD'
    assert sha256(old/'provenance.json') == '062675d1eeb48cd4aed4a9eff1405680fdfc0a2dd3a9438f3ad723ed9eec44be'
    source = json.loads((old/'provenance.json').read_text())
    prep = json.loads((ROOT/'preparation.json').read_text()); assert sha256(READY) == prep['new_sha256']
    ready = authenticate_readiness(READY)
    first = old/'snap/ours_stage_00_CW.pth'; assert sha256(first) == source['checkpoint_writes'][0]['sha256']
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        path = Path(tmp); configure(ready, path)
        import nextqa_ours as entry
        import param
        from ours_vlt5 import parse_ours_args
        from warm_decoder_cross_o import tensor_digest as digest, initialize_warm
        def build(new):
            flags = source['native_train_argv'][1:].copy(); flags[flags.index('--output')+1] = tmp
            if new: flags.append('--ours_decoder_cross_o')
            ours, native = parse_ours_args(flags); sys.argv = ['nextqa_ours', *native]; args = param.parse_args()
            args.gpu = 'cpu'; args.multiGPU = args.distributed = False; args.world_size = 1; args.rank = 0
            return entry.build_trainer(args, ours, train=False)
        def output(trainer):
            feats = torch.linspace(0, 1, 16*2048).reshape(1,16,2048); boxes = torch.zeros(1,16,4)
            return trainer.model(input_ids=torch.tensor([[15, 12, 1]]), labels=torch.tensor([[10, 1]]), vis_inputs=(feats, boxes), return_dict=True)
        def visual(bank):
            return {f'{name}.{k}':digest(v) for name, experts in bank.modules.items() for k,v in experts[0].state_dict().items()}
        original = build(False); original.bank.add_expert()
        assert len(original.bank.projections) == 72
        old_qv = {n: (digest(p.A[0]),digest(p.B[0])) for n,p in original.bank.projections.items()}
        old_vis = visual(original.bank); rng = digest(torch.get_rng_state())
        with torch.no_grad(): control_logits = output(original).logits
        original.load_stage(first)
        del original; gc.collect()
        new = build(True); bank = new.bank; bank.add_expert()
        assert old_vis == visual(bank) and rng == digest(torch.get_rng_state())
        assert all((digest(bank.projections[n].A[0]),digest(bank.projections[n].B[0]))==v for n,v in old_qv.items())
        names = {f'decoder.block.{i}.layer.1.EncDecAttention.o' for i in range(12)}
        assert set(bank.projections) == names | old_qv.keys()
        assert all(torch.count_nonzero(bank.projections[n].B[0])==0 for n in names)
        assert len({digest(bank.projections[n].A[0]) for n in names})==12
        trainable = sum(x.numel() for x in bank.trainable_parameters()); assert trainable == 2466048 + 147456
        initialize_warm(bank, 0, path)
        out = output(new); assert torch.equal(control_logits, out.logits)
        out.loss.mean().backward()
        norms = {n:float(bank.projections[n].B[0].grad.norm()) for n in sorted(names)}
        assert all(0 < x < float('inf') for x in norms.values())
        opt = torch.optim.SGD(bank.trainable_parameters(), lr=.01); opt.step(); opt.zero_grad(set_to_none=True)
        assert all(torch.count_nonzero(bank.projections[n].B[0]) for n in names)
        bank.add_expert(); initialize_warm(bank, 1, path)
        assert all(torch.equal(f[0],f[1]) and f[0].data_ptr()!=f[1].data_ptr() and not f[0].requires_grad and f[1].requires_grad for p in bank.projections.values() for f in (p.A,p.B))
        with torch.no_grad(): trained = output(new).logits
        state = bank.bank_state_dict(); del new,bank,out,opt; gc.collect()
        new = build(True); new.bank.load_bank_state_dict(state, strict=True)
        with torch.no_grad(): assert torch.equal(trained,output(new).logits)
        try: new.load_stage(first)
        except ValueError as ex: assert 'target profile' in str(ex)
        else: raise AssertionError('Accepted Q/V-only checkpoint on opt-in model')
        del new; gc.collect(); original = build(False)
        try: original.bank.load_bank_state_dict(state, strict=True)
        except RuntimeError as ex: assert 'projection keys differ' in str(ex)
        else: raise AssertionError('Accepted expanded checkpoint on original model')
        dump(ROOT/'component-check.json',dict(ok=True,job=os.environ['SLURM_JOB_ID'],readiness_sha256=sha256(READY),source_changes=prep['source_changes'],legacy_checkpoint_sha256=sha256(first),legacy_strict_load=True,mismatch_both_directions_rejected=True,expanded_strict_bank_roundtrip_logits_exact=True,canonical_qv_count=72,target_count=84,trainable_parameters=trainable,all_144_shared_factor_initials_exact=True,post_allocation_cpu_rng_equal=True,stage0_visual_initials_reconstructed=old_vis,zero_initial_logit_max_delta=0.,output_grad_norm=norms,distinct_warm_storage_and_frozen_old=True,fixture='CPU full-width real pretrained native model, synthetic one-row component check; not training/evaluation metrics'))
        print('XATTNO_COMPONENT_PASS',flush=True)


if __name__ == '__main__': main()
