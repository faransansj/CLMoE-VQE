"""S0-21: teacher-forced distillation from the best prior expert on each current answer."""
import torch
from torch.nn import functional as F


_TEMPERATURE = 2.
_KL_WEIGHT = .25


def _distilled_batch(bank, token_outputs, labels, scores):
    current = bank.num_experts - 1
    if current < 1:
        raise ValueError('Answer distillation requires a prior expert')
    valid = labels.ne(-100)
    lengths = valid.sum(1).clamp_min_(1)

    def evaluate():
        logits, token_ce = token_outputs()
        # Native unreduced CrossEntropyLoss(ignore_index=-100) already zeros padding.
        return logits, token_ce.view_as(labels).float().sum(1) / lengths

    try:
        # Preserve the caller's CUDA BF16 mode but never cache a no-grad weight cast
        # for reuse in the student's differentiable forward under the outer autocast.
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16,
                                             enabled=torch.is_autocast_enabled(), cache_enabled=False):
            bank.set_active(0)
            best_logits, best_nll = evaluate()
            for expert in range(1, current):
                bank.set_active(expert)
                logits, nll = evaluate()
                better = nll < best_nll  # strictly lower: keep the earlier expert on a tie
                torch.where(better[:, None, None], logits, best_logits, out=best_logits)
                torch.where(better, nll, best_nll, out=best_nll)
                del logits, nll
    finally:
        bank.set_active(current)

    student, nll = evaluate()
    gated = best_nll < nll.detach()
    # Gather before expanding to fp32: no vocabulary-sized KL tensors for weak
    # teachers or padding, and an empty selection simply contributes a zero sum.
    rows, tokens = (gated[:, None] & valid).nonzero(as_tuple=True)
    log_q = F.log_softmax(student[rows, tokens].float().div_(_TEMPERATURE), dim=-1)
    p = F.softmax(best_logits[rows, tokens].float().div_(_TEMPERATURE), dim=-1)
    token_kl = F.kl_div(log_q, p, reduction='none').sum(-1)
    kl = (token_kl * (scores / lengths)[rows]).sum() * _TEMPERATURE**2
    ce = (nll * scores).sum()
    loss = (ce + _KL_WEIGHT * kl) / len(labels)
    stats = torch.stack((gated.sum(), ce.detach(), kl.detach()))
    return loss, stats


def distilled_loss(model, bank, batch):
    """Return (loss, detached sums [gated examples, scored CE, scored gated T² KL]).

    Caller uses eval mode with gradients enabled and the newest expert trainable.
    Only the supplied batch is used; the first task uses native train_step instead.
    """
    device = next(model.parameters()).device
    inputs = batch['input_ids'].to(device)
    visual = (batch['vis_feats'].to(device), batch['boxes'].to(device))
    labels = batch['target_ids'].to(device)
    scores = batch['scores'].to(device)

    def token_outputs():
        # Same label shift and unreduced CE as VLT5VQA.train_step. With
        # proto_update=False, the task/category metadata does not affect forward.
        output = model(input_ids=inputs, vis_inputs=visual, labels=labels, return_dict=True,
                       reduce_loss=False, proto_update=False, use_cache=False)
        return output['logits'], output['loss']

    return _distilled_batch(bank, token_outputs, labels, scores)
