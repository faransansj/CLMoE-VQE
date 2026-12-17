"""Inference only, using the sealed NExT-QA trainer and its native candidate decoder."""
from contextlib import ExitStack, contextmanager
import math

import torch
from torch.nn import functional as F

TASKS = 'CW TN TC DL DB DC DO CH'.split()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def distribution(scores):
    """Unit-temperature softmax of raw ridge scores (not the historical answer calibration)."""
    require(scores.ndim == 2 and scores.size(1) > 1 and torch.isfinite(scores).all(), 'Invalid ridge scores')
    # Work in double before the final activation cast, including for underflow/one-hot rows.
    p = scores.double().softmax(1)
    entropy = -torch.special.xlogy(p, p).sum(1) / math.log(p.size(1))
    return p, entropy.clamp_(0, 1)


class _Capture:
    """Keep the frozen features already computed by native paired_batch; never route a second batch."""
    def __init__(self, router):
        self.router = router

    def __getattr__(self, name):
        return getattr(self.router, name)

    def predict(self, features):
        self.features = features
        return self.router.predict(features)

    def scores(self):
        r = self.router
        x = r._features(self.features)
        scores = (x - r.center.to(x.device)) @ r.weight.to(x.device)
        scores += r.prior.to(x.device)
        return scores


class ResidualMixer:
    """Packed A/B are immutable copies for two GEMMs, not averaged weights (no cross-expert terms)."""
    def __init__(self, bank, visual):
        self.bank, self.visual = bank, visual
        self.factors = [(proj, torch.cat(tuple(proj.A)), torch.cat(tuple(proj.B), dim=1))
                        for proj in bank.projections.values()]

    @contextmanager
    def applied(self, p, retain=None):
        # The only supported decoder is greedy (no beams/reordering). Native VL-T5 feeds
        # [batch, sequence, hidden] to every Q/V/O, including single-position cached decoding.
        require(self.bank.mode == 'off' and p.ndim == 2 and p.size(1) == self.bank.num_experts,
                'Mixing requires an off bank and aligned [batch, experts] probabilities')
        if retain is not None:
            require(retain.shape == (p.size(0),), 'Retention is per question')
        weights = p.float()[:, None, :, None]
        keep = None if retain is None else retain.float()[:, None, None]

        def add_residual(proj, a, b):
            def hook(module, args, base):
                x, = args
                require(x.ndim == 3 and x.size(0) == p.size(0), 'Generation reordered or expanded batch')
                hidden = F.linear(x, a).unflatten(-1, (self.bank.num_experts, proj.rank))
                hidden = (hidden * weights.to(hidden.dtype)).flatten(-2)
                delta = F.linear(hidden, b) * (proj.alpha / proj.rank)
                if keep is not None:
                    delta = delta * keep.to(delta.dtype)
                return base + delta
            return hook

        def mix_visual(module, args, kwargs, base):
            # Average complete outputs of the native visual path (including nonlinear norms,
            # positions and shared object-order embedding), never the individual module tensors.
            require(base.ndim == 3 and base.size(0) == p.size(0), 'Invalid visual embedding batch')
            mix = None
            for i in range(self.bank.num_experts):
                value = module._expert_forward(i, *args, **kwargs)
                term = value * weights[:, :, i].to(value.dtype)
                mix = term if mix is None else mix + term
            if keep is None:
                return mix
            k = keep.to(base.dtype)
            return base * (1 - k) + mix * k

        with ExitStack() as cleanup:
            for proj, a, b in self.factors:
                cleanup.callback(proj.register_forward_hook(add_residual(proj, a, b)).remove)
            cleanup.callback(self.visual.register_forward_hook(mix_visual, with_kwargs=True).remove)
            yield


class Model:
    def __init__(self, ready, training, checkpoint, bank, fold, out, selection):
        from calibrate import DecisionEngine, RULES
        from reload_ours_vlt5 import build_evaluator
        cfg = training['profile']
        cross = bank == 'qvo'
        target = 'qv-decoder-cross-o-v1' if cross else 'qv'
        require(bank in ('qv', 'qvo') and cfg['tasks'] == TASKS and cfg['seed'] == 6666 and cfg['fold'] == fold and
                cfg['protocol'] == 'nextqa-composition' and cfg['scope'] == 'full' and cfg['mode'] == 'expand' and
                cfg['router_memory'] == 62 and not cfg['memory'] and cfg['lr'] == .001 and cfg['target_profile'] == target,
                'Wrong historical composition profile')
        argv = list(training['native_train_argv'])
        require(('--ours_decoder_cross_o' in argv) == cross and argv.count('--output') == 1, 'Wrong historical argv')
        argv[argv.index('--output') + 1] = str(out / 'scratch-native')
        self.trainer = t = build_evaluator(ready, dict(profile=cfg, native_train_argv=argv), out)
        gen = t.model.generation_config.to_dict()
        require(not t.model.training and not t.model.config.classifier and t.is_composition and
                not gen['do_sample'] and gen['num_beams'] == 1 and gen['num_return_sequences'] == 1 and
                gen['max_length'] == 20 and gen['eos_token_id'] == 1 and gen == selection['generation'] and
                selection['fold'] == fold and selection['split'] == 'val', 'Wrong generation/validation lock')
        winner = selection['chosen']
        self.rule = tuple(winner[k] for k in ('g', 'lam', 'tau'))
        require((winner['rule'], *self.rule) in RULES, 'Not a historical policy')
        self.engine = DecisionEngine(gen)
        # Caller authenticates checkpoint bytes against the fold-specific training/selection receipts
        # before native load_stage deserializes. It uses strict=True for every projection and visual bank.
        meta = t.load_stage(checkpoint)
        require(meta['idx'] == 7 and meta['task_list'] == TASKS and meta['rank'] == 8 and meta['alpha'] == 16 and
                meta['seed'] == 6666 and meta.get('target_profile', 'qv') == target and
                t.bank.num_experts == t.router.num_experts == 8 and t.router.modality == 'joint' and
                t.router.per_task_limit is None and t.router.feature_dim == 2816 and t.router.memory_per_task == 62 and
                len(t.bank.projections) == (84 if cross else 72) and t.decoder_cross_o == cross,
                'Wrong final CH bank/router')
        visual = t.model.encoder.visual_embedding
        require(visual.bank is t.bank and set(visual.names) == set(t.bank.modules) and
                all(len(modules) == 8 for modules in t.bank.modules.values()), 'Incomplete visual expert dispatch')
        t.model.requires_grad_(False)
        t.bank.set_active(None)
        self.mixer = ResidualMixer(t.bank, visual)

    @torch.no_grad()
    def batch(self, batch, task, gammas=(), check_endpoints=False, include_oracle=True):
        from decode import UnusedNativeField, paired_batch
        t = self.trainer
        inputs = {k: batch[k] for k in ('input_ids', 'vis_feats', 'boxes')}
        capture = _Capture(t.router)
        rows = paired_batch(t.model, t.bank, capture, inputs)
        scores = capture.scores()
        ids = batch['question_ids']
        require(len(ids) == len(rows) == scores.size(0) and t.bank.mode == 'off', 'Native batch mismatch')
        ranks = scores.argsort(dim=1, descending=True, stable=True)[:, :2]
        require(ranks.tolist() == [[r[0], r[4]] for r in rows] and
                scores.gather(1, ranks).tolist() == [[r[2], r[5]] for r in rows], 'Full scores differ from native rank 1/2')
        p, entropy = distribution(scores)
        blind = dict(inputs, cate_labels=UnusedNativeField(), ques_labels=UnusedNativeField())
        generate = lambda: t.model.test_step(blind)
        base = generate()
        if include_oracle:
            t.bank.set_active(TASKS.index(task))
            try:
                oracle = generate()['pred_ans']
            finally:
                t.bank.set_active(None)
        with self.mixer.applied(p):
            mix = generate()
        if check_endpoints:
            for retain, native in ((torch.zeros_like(entropy), base), (torch.ones_like(entropy), mix)):
                with self.mixer.applied(p, retain):
                    require(torch.equal(generate()['token_ids'], native['token_ids']), 'Soft endpoint token mismatch')
        soft = {}
        for gamma in gammas:
            require(math.isfinite(gamma) and gamma > 0, 'Invalid entropy exponent')
            with self.mixer.applied(p, 1 - entropy.pow(gamma)):
                soft[str(float(gamma))] = generate()['pred_ans']
        output = []
        for i, (qid, raw, s, dist, h) in enumerate(zip(ids, rows, scores.tolist(), p.tolist(), entropy.tolist())):
            expert, answer, _ = self.engine.decide(self.engine.checked([qid, *raw]), *self.rule)
            rec = dict(question_id=qid, router_scores=s, p=dist, entropy=h, top1=raw[1], top1_expert=raw[0],
                       calibrated=answer, calibrated_expert=expert, base=base['pred_ans'][i], prob_mix=mix['pred_ans'][i],
                       soft={k: v[i] for k, v in soft.items()})
            if include_oracle:
                rec['oracle'] = oracle[i]
            output.append(rec)
        return output
