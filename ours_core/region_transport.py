"""Anchor-local entropic transport with a shared departure budget per old expert."""

import torch


def _probabilities(x, name):
    p = x.to(torch.float64)
    # Input rounding (not the precision of the solver) limits the row-sum check.
    tol = max(1e-6, torch.finfo(x.dtype).eps)
    valid = ((p >= 0) & (p <= 1)).all() & ((p.sum(1) - 1).abs() <= tol).all()
    if not valid:
        raise ValueError(f"{name} must contain finite probabilities with unit row sums")
    return p


@torch.no_grad()
def region_targets(old, proposal):
    """Return per-anchor targets and diagnostics for a K -> K+1 router expansion.

    The diagonal (staying with the source expert) is free; every other destination
    pays the old top-two margin and the source's nonnegative budget multiplier.
    Floors of 1e-12 on the proposal keep its log finite. Only source budgets are
    shared across anchors. Flows and budgets in the report use mass per anchor,
    so each flow row sums to its old expert's *mean* probability, not to one.
    """
    if not all(isinstance(p, torch.Tensor) and p.ndim == 2 and p.is_floating_point()
               for p in (old, proposal)):
        raise ValueError("old and proposal must be floating-point probability matrices")
    n, k = old.shape
    if n == 0 or k == 0 or proposal.shape != (n, k + 1):
        raise ValueError("Expected nonempty old [N,K] and proposal [N,K+1]")
    if proposal.device != old.device:
        raise ValueError("old and proposal must be on the same device")
    supply = _probabilities(old, "old")
    q = _probabilities(proposal, "proposal").clamp_min(1e-12)
    q.div_(q.sum(1, keepdim=True))
    if k == 1:
        margin = supply.new_zeros((n, 1))
    else:
        top = supply.topk(2, dim=1).values
        margin = top[:, :1] - top[:, 1:]
    budget = (supply * (1 - margin)).sum(0)

    # Complementary proposal mass for each source. Sum the dominant entry's
    # complement directly to avoid cancellation for nearly one-hot proposals.
    peak = q.argmax(1, keepdim=True)
    other = 1 - q
    other.scatter_(1, peak, q.scatter(1, peak, 0.).sum(1, keepdim=True))
    other = other[:, :k]
    log_odds = other.log() - q[:, :k].log() - margin
    unconstrained = (supply * log_odds.sigmoid()).sum(0)
    active = (unconstrained > budget) & (budget > 0)
    dual = torch.zeros_like(budget)
    if active.any():
        odds, mass, cap = log_odds[:, active], supply[:, active], budget[active]
        # sigmoid(x) <= exp(x), so this upper endpoint is feasible without a
        # heuristic bracket or any assumption on the minimum nonzero budget.
        hi = odds.amax(0) + mass.sum(0).log() - cap.log()
        lo = torch.zeros_like(hi)
        for _ in range(48):
            mid = (lo + hi) * 0.5
            over = (mass * (odds - mid).sigmoid()).sum(0) > cap
            lo, hi = torch.where(over, mid, lo), torch.where(over, hi, mid)
        dual[active] = hi

    # Each conditional is a mixture of q_i and a point mass on its source j:
    # its unnormalized weights are exp(-cost) and q_ij * (1-exp(-cost)).
    # Thus the full flow reduces to one matrix product, no [N,K,K+1] tensor.
    neg_cost = -(margin + dual)
    weight = neg_cost.exp()
    base = supply * (weight / (weight - q[:, :k] * neg_cost.expm1()))
    base.masked_fill_(budget == 0, 0.)  # exact stay, even if the proposal is zero there
    stay = supply - base
    target = q * base.sum(1, keepdim=True)
    target[:, :k] += stay
    flows = base.T @ q
    flows.diagonal().add_(stay.sum(0))

    stats = {
        "flows": (flows / n).tolist(),
        "budget": (budget / n).tolist(),
        "outgoing": ((base * other).sum(0) / n).tolist(),
        "unconstrained_outgoing": (unconstrained / n).tolist(),
        "margin": margin[:, 0].tolist(),
    }
    return target.to(proposal.dtype), stats
