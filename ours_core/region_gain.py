"""Paired WUPS gain regression and departure budgets for a frozen top-two gate."""
import torch


_FEATURES = 2816
_EXPERTS = 8
# Joint feature, padded gate, ranked expert IDs, conditional weights, intercept.
_WIDTH = _FEATURES + 3 * _EXPERTS + 2 + 1


def _top_two(prob):
    if not (isinstance(prob, torch.Tensor) and prob.is_floating_point() and prob.ndim == 2
            and prob.shape[0] and 1 <= prob.shape[1] <= _EXPERTS):
        raise ValueError('Expected nonempty floating-point prob [N,1..8]')
    p = prob.double()
    tol = max(1e-6, torch.finfo(prob.dtype).eps)
    if not (((p >= 0) & (p <= 1)).all() & ((p.sum(1) - 1).abs() <= tol).all()):
        raise ValueError('Gate probabilities must be finite, nonnegative and sum to one')
    ids = p.argsort(dim=1, descending=True, stable=True)[:, :2]
    mass = p.gather(1, ids)
    mass /= mass.sum(1, keepdim=True)
    return ids, mass


def _design(features, prob):
    ids, mass = _top_two(prob)
    n, k = prob.shape
    if (features.shape != (n, _FEATURES) or not features.is_floating_point()
            or features.device != prob.device or not torch.isfinite(features).all()):
        raise ValueError('Expected finite floating-point features [N,2816] on the gate device')
    x = torch.empty((n, _WIDTH), device=prob.device, dtype=torch.float64)
    x[:, :_FEATURES] = features
    gates, first, second, weights = x[:, _FEATURES:-1].split((_EXPERTS, _EXPERTS, _EXPERTS, 2), 1)
    gates[:, :k] = prob
    gates[:, k:].zero_()
    first.zero_().scatter_(1, ids[:, :1], 1.)
    second.zero_()
    weights[:, :mass.shape[1]] = mass
    if k > 1:
        second.scatter_(1, ids[:, 1:], 1.)
    else:
        weights[:, 1].zero_()
    x[:, -1] = 1.
    return x


@torch.no_grad()
def predict(features, prob, weight):
    """Predict gains relative to keep; needs only a frozen fit and label-free inputs."""
    if (weight.shape != (_WIDTH, 3) or weight.device != prob.device
            or weight.dtype != torch.float64):
        raise ValueError('Expected FP64 fitted weights [D+1,3] on the gate device')
    x = _design(features, prob)
    result = x.new_zeros((len(x), 4))
    if prob.shape[1] > 1:
        torch.mm(x, weight, out=result[:, 1:])
    return result


class GainRidge:
    """Streaming unit-ridge fit. Only the FP64 regularized Gram and cross product persist."""

    def __init__(self, device):
        self._gram = torch.eye(_WIDTH, device=device, dtype=torch.float64)
        self._gram[-1, -1] = 0.  # The intercept is not penalized.
        self._cross = self._gram.new_zeros((_WIDTH, 3))

    @torch.no_grad()
    def observe(self, features, prob, scores):
        """Accumulate a current-training batch; scores are in [keep, first, equal, second] order."""
        if prob.ndim != 2 or prob.shape[1] < 2 or prob.device != self._gram.device:
            raise ValueError('Training requires at least two experts on the ridge device')
        if (scores.shape != (prob.shape[0], 4) or scores.device != prob.device
                or not scores.is_floating_point() or not ((scores >= 0) & (scores <= 1)).all()):
            raise ValueError('Expected four paired WUPS fractions per training row')
        x = _design(features, prob)
        scores = scores.double()
        self._gram.addmm_(x.T, x)
        self._cross.addmm_(x.T, scores[:, 1:] - scores[:, :1])

    @torch.no_grad()
    def fit(self):
        if self._gram[-1, -1] == 0:
            raise ValueError('Cannot fit without training observations')
        return torch.linalg.solve(self._gram, self._cross)


def _proposal(prob, gains):
    ids, weights = _top_two(prob)
    if (gains.shape != (len(prob), 4) or not gains.is_floating_point()
            or gains.device != prob.device or not torch.isfinite(gains).all()):
        raise ValueError('Expected four finite predicted gains per row on the gate device')
    if prob.shape[1] == 1:
        zero = ids[:, 0]  # The sole expert is always 0, as is the sole action.
        return ids, weights, zero, zero, weights.new_zeros(len(prob)), weights.new_zeros(len(prob))

    first, second = weights.unbind(1)
    # Departure mass by action (positive iff action differs from the base).
    moves = torch.stack((second, (first - second) / 2, first), dim=1)
    values = gains[:, 1:].double().masked_fill(moves == 0, -torch.inf)
    gain, index = values.max(dim=1)  # First action in the declared order wins a tie.
    active = gain > 0
    action = torch.where(active, index + 1, 0)
    moved = torch.where(active, moves.gather(1, index[:, None])[:, 0], 0.)
    donor = torch.where(index == 0, ids[:, 1], ids[:, 0])
    ratio = torch.where(active, gain / moved, 0.)
    return ids, weights, action, donor, moved, ratio


@torch.no_grad()
def select(prob, gains, prices=None):
    """Choose by raw positive gain, then veto that one proposal if its donor is too costly."""
    _, _, action, donor, _, ratio = _proposal(prob, gains)
    if prices is None:
        return action
    if (prices.shape != (prob.shape[1],) or prices.device != prob.device
            or not prices.is_floating_point() or not (prices >= 0).all()):
        raise ValueError('Expected one nonnegative price per expert on the gate device')
    # Compare the same FP64 ratio used to calibrate prices. Multiplying a price
    # back by mass can round below the original gain and break a strict cutoff tie.
    return torch.where(ratio > prices[donor], action, 0)


@torch.no_grad()
def budget_prices(prob, gains):
    """Calibrate on seen training memory only. Mass statistics are per anchor, not per proposal."""
    ids, weights, action, donor, moved, ratio = _proposal(prob, gains)
    n, k = prob.shape
    budget = weights.new_zeros(k)
    if k > 1:
        # 1 - (first - second) = 2*second, including nearly one-hot rows.
        supply = weights * (2 * weights[:, 1:])
        budget.scatter_add_(0, ids.reshape(-1), supply.reshape(-1))
    prices = torch.zeros_like(budget)
    proposed = torch.zeros_like(budget).scatter_add_(0, donor, moved)
    for source in (proposed > budget).nonzero().flatten().tolist():
        mask = (donor == source) & (action != 0)
        ranked, order = ratio[mask].sort(descending=True)
        prefix = moved[mask][order].cumsum(0)
        over = prefix > budget[source]
        if over.any():
            prices[source] = ranked[over.nonzero()[0, 0]]
    accepted = (action != 0) & (ratio > prices[donor])
    actual = torch.zeros_like(budget).scatter_add_(0, donor, moved * accepted)
    return prices, dict(budget=(budget / n).tolist(), proposed_outflow=(proposed / n).tolist(),
                        actual_outflow=(actual / n).tolist(), accepted=int(accepted.sum()),
                        rejected=int(((action != 0) & ~accepted).sum()))
