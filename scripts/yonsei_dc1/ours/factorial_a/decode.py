"""Paired generative inference. Neither IDs, split memberships nor references enter paired_batch."""
from inspect import unwrap

import torch


class UnusedNativeField:
    # Both native test_step implementations call .to() before distinguishing
    # classifier/generation. In generation neither field is passed to the model.
    def to(self, device):
        return self


def sequence_likelihood(model, subset, tokens):
    device = tokens.device
    emitted = tokens[:, 1:]
    if not (tokens[:, 0] == model.config.decoder_start_token_id).all() or not emitted.size(1):
        raise ValueError('Unexpected generated decoder prefix/empty sequence')
    eos = emitted.eq(model.config.eos_token_id)
    keep = eos.long().cumsum(1) - eos.long() == 0
    if not torch.all(keep | emitted.eq(model.config.pad_token_id)):
        raise ValueError('Nonpadding tokens follow first generated EOS')
    # Same encoder mask as generation, all decoder positions causal/visible;
    # the mask never removes a generated PAD before EOS (it is a real emission).
    inp = subset['input_ids'].to(device)
    logits = model(input_ids=inp, attention_mask=inp.ne(model.config.pad_token_id).long(),
                   vis_inputs=(subset['vis_feats'].to(device), subset['boxes'].to(device)),
                   decoder_input_ids=tokens[:, :-1], use_cache=False, return_dict=True).logits
    lp = logits.float().log_softmax(-1).gather(-1, emitted.unsqueeze(-1)).squeeze(-1)
    seq = lp.masked_fill(~keep, 0).sum(-1, dtype=torch.float32)
    if not torch.isfinite(seq).all() or (seq > 0).any():
        raise ValueError('Invalid sequence likelihood')
    lengths = keep.sum(-1).tolist()
    ids = emitted.tolist(); per_token = lp.tolist()
    return (seq.cpu(), (seq / keep.sum(-1)).cpu(),
            [(y[:n], s[:n]) for y,s,n in zip(ids, per_token, lengths)])


class ObservedRouter:
    def __init__(self, router):
        self.router = router

    def predict(self, features):
        r = self.router
        native_first = r.predict(features)
        x = r._features(features)
        scores = (x - r.center.to(x.device)) @ r.weight.to(x.device)
        scores += r.prior.to(x.device)
        if not scores.isfinite().all():
            raise ValueError('Nonfinite router score')
        self.order = scores.argsort(dim=1, descending=True, stable=True)[:, :2]
        if not torch.equal(self.order[:, 0], native_first):
            raise ValueError('Rank one differs from native predict')
        self.values = scores.gather(1, self.order)
        return native_first


@torch.no_grad()
def paired_batch(model, bank, router, inputs):
    from ours_vlt5 import routed_test_step
    native = unwrap(routed_test_step).__globals__
    if set(inputs) != {'input_ids', 'vis_feats', 'boxes'} or model.config.classifier:
        raise ValueError('Only native generative input features may enter prediction')
    blind = dict(inputs, cate_labels=UnusedNativeField(), ques_labels=UnusedNativeField())
    probe = ObservedRouter(router)
    first = routed_test_step(model, bank, probe, blind)
    a1, e1 = first['pred_ans'], first['expert_ids']
    ranks = probe.order.cpu(); values = probe.values.cpu()
    if not torch.equal(ranks[:, 0], e1):
        raise ValueError('Native grouped decode changed rank-one order')
    size = len(a1)
    records = [[int(e1[j]), a1[j], float(values[j,0]), None, None, None, None, None, int(e1[j]),
                None,None,None,None,int(e1[j]),False] for j in range(size)]
    mode, active = bank.mode, bank.active
    try:
        l1 = torch.empty(size, dtype=torch.float32); m1 = torch.empty_like(l1)
        for expert in e1.unique(sorted=True).tolist():
            idx = torch.where(e1 == expert)[0]
            bank.set_active(expert)
            subset = native['_slice_batch'](blind, idx, size)
            ids = first['token_ids'].index_select(0, idx.to(first['token_ids'].device))
            seq, avg, traces = sequence_likelihood(model, subset, ids)
            l1[idx], m1[idx] = seq, avg
            for j, trace in zip(idx.tolist(),traces):
                records[j][9:11] = trace
                records[j][3] = float(l1[j])
        if bank.num_experts == 1:
            return records
        e2 = ranks[:, 1]
        joint1 = values[:, 0] + l1; mean1 = values[:,0] + m1
        need = values[:, 1] > joint1; mean_need = values[:,1] > mean1
        if torch.any(mean_need & ~need):
            raise ValueError('Mean-only extra generation violates union bound')
        for j, row in enumerate(records):
            row[4:6] = [int(e2[j]), float(values[j,1])]
            row[14] = bool(mean_need[j])
        for expert in e2[need].unique(sorted=True).tolist():
            idx = torch.where(need & (e2 == expert))[0]
            bank.set_active(expert)
            subset = native['_slice_batch'](blind, idx, size)
            result = model.test_step(subset)
            l2, m2, traces = sequence_likelihood(model, subset, result['token_ids'])
            switch = values[idx,1] + l2 > joint1[idx]
            mean_switch = mean_need[idx] & (values[idx,1] + m2 > mean1[idx])
            for k, j in enumerate(idx.tolist()):
                records[j][6:8] = [float(l2[k]), result['pred_ans'][k]]
                records[j][11:13] = traces[k]
                if mean_switch[k]:
                    records[j][13] = expert
                if switch[k]:
                    records[j][8] = expert
    finally:
        native['_restore_selection'](bank, mode, active)
    return records
