"""Chronological, validation-only NExT-QA Stage 0-A. No native test loaders or replay."""
from collections import Counter
import copy
import hashlib
import json
import math
import random
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, DistributedSampler, Subset

from ours_core.router import RidgeRouter
from scripts.stage0_come import scoring
from scripts.stage0_come.router_gate import id_digest, require
from . import adaptive_come, come_vlt5
from .expand_router import ExpandRouter


def _qid(row):
    return f"{row['video']}_{row['qid']}"


def _jsonl(f, record):
    f.write(json.dumps(record, allow_nan=False, separators=(',', ':')) + '\n')


def _sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _coverage(ids, proof):
    require(len(ids) == proof['count'] and id_digest(ids) == proof['ids_sha256'], 'Native population/order differs')


def _memory_indices(rows, ids):
    # Train partitions can repeat a question ID. Gate 0-0 uses its first original row.
    first = {}
    for i, row in enumerate(rows):
        first.setdefault(_qid(row), i)
    require(len(set(ids)) == 62 and len(ids) == 62 and first.keys() >= set(ids), 'Missing/duplicate sealed train memory ID')
    return [first[q] for q in ids]


class NativeStream:
    """Keep one native HDF5 feature binding per split, not five copies per visual group.

    Sharing the read-only feature tables does not change native example generation or
    collation. Train questions/answers are opened per current task and are not replayed.
    """
    def __init__(self, data, args, ready, memory_ids):
        self.data, self.args = data, args
        self.tasks = tuple(ready['tasks'])
        self.groups = ready['groups']
        require(tuple(data.All_Q) == self.tasks == scoring.TASKS and self.groups == data.Category_splits,
                'NExT-QA task/group definitions differ')
        self.categories = {c: g for g, cats in self.groups.items() for c in cats}
        self.selection = {s: ready['selection'][s] for s in ('train', 'val')}
        self.memory_ids = memory_ids
        self.templates, self.validation = {}, {}
        val = data.load_file(data.NEXTQA_ROOT / 'val.csv')
        labels = {_qid(row): row for _, row in val.iterrows()}
        self.evaluator = data.VQAEvaluator(SimpleNamespace(id2datum=labels))

    def dataset(self, task, split):
        require(split in ('train', 'val') and task in self.tasks, 'Only released train/val partitions permitted')
        if split == 'val' and task in self.validation:
            return self.validation[task]
        if split not in self.templates:
            ds = self.data.VQAFineTuneDataset(split, [], args=self.args, task=task, mode=split,
                                              cates=self.categories, topk=-1, verbose=False)
            template = self.templates[split] = copy.copy(ds)
            template.data, template.cate_set = [], set()
        else:
            ds = copy.copy(self.templates[split])
            csv = self.data.load_file(self.data.NEXTQA_ROOT / 'Partition_Q' / f'{split}_{task}.csv')
            ds.data = [row for _, row in csv.iterrows() if int(row['bigCate']) in self.categories]
            ds.cate_set = {r['bigCate'] for r in ds.data}
        _coverage([_qid(r) for r in ds.data], self.selection[split][task]['all'])
        if split == 'val':
            self.validation[task] = ds
        return ds

    def groups_for(self, ds, task, split):
        groups = {g: [] for g in self.groups}
        for i, row in enumerate(ds.data):
            groups[self.categories[int(row['bigCate'])]].append(i)
        for g, indices in groups.items():
            _coverage([_qid(ds.data[i]) for i in indices], self.selection[split][task]['groups'][g])
        return groups

    def loader(self, ds, indices=None, *, training=False):
        view = ds if indices is None else Subset(ds, indices)
        # The original one-rank DistributedSampler uses its default seed 0, then set_epoch(e).
        sampler = DistributedSampler(view, num_replicas=1, rank=0, shuffle=True) if training else None
        return DataLoader(view, batch_size=80 if training else 100, sampler=sampler, shuffle=False,
                          collate_fn=ds.collate_fn, num_workers=self.args.num_workers, pin_memory=True,
                          generator=torch.Generator().manual_seed(self.args.seed))

    def val_loader(self, task, half=None):
        ds = self.dataset(task, 'val')
        indices = None if half is None else [i for i, r in enumerate(ds.data) if scoring.half(_qid(r)) == half]
        return self.loader(ds, indices)


def _optimizer(model, n, epochs, utility=None):
    """Native Transformers AdamW/linear schedule, including the published floor horizon.

    The native optimizer uses n//80, not len(loader), to set its decay horizon;
    all batches including the partial last batch still receive an optimizer step.
    """
    from transformers.optimization import AdamW, get_linear_schedule_with_warmup
    groups = [[], []]
    for module in (model,) if utility is None else (model, utility):
        for name, p in module.named_parameters():
            if p.requires_grad:
                groups[int('bias' in name or 'LayerNorm.weight' in name)].append(p)
    optim = AdamW([dict(params=groups[0], weight_decay=.01), dict(params=groups[1], weight_decay=0.)],
                  lr=.001, eps=1e-6)
    steps = n // 80 * epochs
    return optim, get_linear_schedule_with_warmup(optim, int(steps * .1), steps)


class GroupMean:
    """Online FP32 mean of group endpoints, not an ensemble of answers."""

    def __init__(self):
        self.count = 0
        self.mass = 0.
        self.values = {}
        self.warm = []

    @torch.no_grad()
    def include(self, model, mass=1.):
        if not 0. < mass < math.inf:
            raise ValueError('Group weight must be positive and finite')
        self.count += 1
        self.mass += mass
        for name, p in model.named_parameters():
            if p.requires_grad:
                if self.count == 1:
                    self.values[name] = p.detach().clone()
                else:
                    self.values[name].lerp_(p, mass / self.mass)

    @torch.no_grad()
    def install(self, model, *, keep_endpoint=False):
        current = {k: p for k, p in model.named_parameters() if p.requires_grad}
        require(self.count == 5 and current.keys() == self.values.keys(), 'Incomplete or wrong task mean')
        for name, p in current.items():
            if keep_endpoint:
                # No live optimizer across task boundaries. Retain storage, not another copy.
                self.warm.append((p, p.detach(), self.values[name]))
                p.set_(self.values[name])
            else:
                p.copy_(self.values[name])

    @torch.no_grad()
    def expand(self, bank, rank):
        """Only warm initialization sees the previous endpoint; teachers see the mean."""
        for p, endpoint, _ in self.warm:
            p.set_(endpoint)
        try:
            bank.add_expert(rank=rank)
        finally:
            for p, _, deployed in self.warm:
                p.set_(deployed)
            self.warm.clear()


def _answer_entropy(rows):
    counts = Counter(' '.join(str(r['answer']).casefold().split()) for r in rows)
    n = len(rows)
    if n < 2:
        return 0.
    return math.fsum(c / n * math.log(n / c) for c in counts.values()) / math.log(n)


class ComeTrainer:
    def __init__(self, arm, model, bank, stream, output, base_sha, gate_sha):
        self.arm, self.model, self.bank = arm, model, bank
        self.stream, self.output = stream, output
        self.device = next(model.parameters()).device
        self.base_sha, self.gate_sha = base_sha, gate_sha
        self.router = RidgeRouter(2816, 62, seed=10)
        blocks = model.config.num_layers + model.config.num_decoder_layers if arm in ('S0-14', 'S0-22') else 0
        routed = (*adaptive_come.ARMS, 'S0-8', *scoring.REFITS, *scoring.ANSWER_ARMS, *scoring.ANSWER_STUDIES)
        self.utility = adaptive_come.UtilityRouter(blocks).to(self.device) if arm in routed else None
        self.shared = bank.attach_shared_ffn() if arm == 'S0-13' else None
        self.diversity = .1 if arm == 'S0-15' else 0.
        self.previous_routes = None

    @torch.no_grad()
    def observe(self, train_ds, index):
        task = self.stream.tasks[index]
        selected = self.stream.memory_ids[task]
        loader = self.stream.loader(train_ds, _memory_indices(train_ds.data, selected))
        chunks, ids = [], []
        for batch in loader:
            ids.extend(batch['question_ids'])
            chunks.append(come_vlt5.embedding_router_features(self.model, batch))
        require(ids == selected, 'Native collator diverged from sealed training IDs')
        self.router.observe(torch.cat(chunks), index, seed=10 + index)
        self.router.fit(index + 1, self.device)

    @torch.no_grad()
    def _group_validation(self, loader):
        # Native runner logs the newest expert's validation per epoch; never selects or updates on it.
        total, n = 0., 0
        for batch in loader:
            answers = self.model.test_step(batch)['pred_ans']
            ids = batch['question_ids']
            require(len(answers) == len(ids), 'Group validation output count mismatch')
            total += sum(scoring.native_val_wups(self.stream.evaluator, q, a) for q, a in zip(ids, answers))
            n += len(ids)
        require(n == len(loader.dataset) and n > 0, 'Incomplete group validation predictions')
        return 100 * total / n

    def _train_groups(self, index, groups, train_ds, grouped, val_ds, val_grouped, *, refit=False, group_mean=None):
        epochs = 1 if refit else 3
        records = []
        distill = self.arm == 'S0-21' and index > 0
        if distill:
            from .answer_distill import distilled_loss
        self.model.eval()  # Same frozen-backbone dropout convention as the anchor. Keep autograd on.
        self.bank.set_active(index)
        for group in groups:
            indices = grouped[group]
            loader = self.stream.loader(train_ds, indices, training=True)
            val = None if refit else self.stream.loader(val_ds, val_grouped[group])
            utility = self.utility if refit else None
            optim, sched = _optimizer(self.model, len(indices), epochs, utility)
            parameters = list(self.bank.trainable_parameters())
            ids = [_qid(train_ds.data[i]) for i in indices]
            expected = Counter(ids)
            for epoch in range(epochs):
                loader.sampler.set_epoch(epoch)
                actual, updates, loss_total = [], 0, 0.
                if distill:
                    totals = torch.zeros(3, device=self.device)
                for batch in loader:
                    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                        if distill:
                            loss, stats = distilled_loss(self.model, self.bank, batch)
                            totals.add_(stats)
                        elif utility is None:
                            loss = self.model.train_step(batch, index, .3, .5)['loss']
                        elif isinstance(utility, ExpandRouter):
                            loss = utility.loss(self.model, self.bank, self.router, batch)
                        else:
                            loss = adaptive_come.refit_loss(
                                self.model, self.bank, self.router, utility, batch,
                                joint=self.arm != 'S0-5', previous=self.previous_routes, diversity=self.diversity)
                    value = loss.item()
                    if not math.isfinite(value):
                        raise FloatingPointError(f'Nonfinite loss in {group} epoch {epoch}')
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(optim)
                    if parameters:
                        torch.nn.utils.clip_grad_norm_(parameters, 5.)
                    if utility is not None:
                        torch.nn.utils.clip_grad_norm_(utility.parameters(), 5.)
                    before = self.scaler.get_scale()
                    self.scaler.step(optim)
                    self.scaler.update()
                    if self.scaler.get_scale() >= before:
                        sched.step()
                        updates += 1
                    optim.zero_grad(set_to_none=True)
                    actual.extend(batch['question_ids'])
                    loss_total += value * len(batch['question_ids'])
                require(updates > 0 and Counter(actual) == expected, 'Skipped epoch or changed group membership')
                row = dict(group=group, epoch=epoch, questions=len(actual), batches=len(loader), updates=updates,
                           ids_sha256=id_digest(actual), group_ids_sha256=id_digest(ids), loss=loss_total/len(actual))
                if distill:
                    used, ce, kl = totals.tolist()
                    row.update(teacher_selected=int(used), ce=ce / len(actual), gated_kl=kl / len(actual))
                if val is not None:
                    row['active_expert_val_wups'] = self._group_validation(val)
                records.append(row)
                print('COME_EPOCH', self.arm, self.stream.tasks[index], 'refit' if refit else 'train', row, flush=True)
            if group_mean is not None:
                if self.arm == 'S0-19':
                    row['mean_mass'] = math.sqrt(len(indices)) * math.exp(-row['loss'])
                    group_mean.include(self.model, row['mean_mass'])
                else:
                    group_mean.include(self.model)
        return records

    @torch.no_grad()
    def _rows(self, index, task, *, phase='post', half=None, tau=None, policy=None):
        loader = self.stream.val_loader(task, half)
        dataset = self.stream.validation[task]
        ids = [_qid(r) for r in dataset.data if half is None or scoring.half(_qid(r)) == half]
        offset = 0
        for batch in loader:
            actual = batch['question_ids']
            require(actual == ids[offset:offset+len(actual)], 'Validation IDs changed in collator')
            offset += len(actual)
            if phase == 'individual':
                require(task == self.stream.tasks[index] and self.bank.mode == 'single' and self.bank.active == index,
                        'Individual diagnostic must run only the current expert')
                result = self.model.test_step(batch)
                routes = [index] * len(actual)
            elif self.utility is None:
                result = come_vlt5.come_routed_test_step(self.model, self.bank, self.router, batch,
                                                         top_k=2 if tau is not None else 1, tau=tau or 1.)
            else:
                result = adaptive_come.routed_answers(self.model, self.bank, self.router, self.utility, batch,
                                                      policy=policy)
                weights, gates = result['expert_weights'].tolist(), result['ridge_weight'].tolist()
            if self.arm == 'S0-30':
                temporal_mass = self.bank.temporal_mass.tolist()
            answers = result['pred_ans']
            if phase != 'individual':
                routes = result['expert_ids'].tolist()
            require(len(actual) == len(answers) == len(routes), 'Mismatch in routed prediction counts')
            for j, (q, a, route) in enumerate(zip(actual, answers, routes)):
                row = dict(stage=self.stream.tasks[index], task=task, split='val', phase=phase, tau=tau,
                           question_id=q, answer=a, expert_ids=route,
                           wups=scoring.native_val_wups(self.stream.evaluator, q, a))
                if self.arm == 'S0-30':
                    row['temporal_mass'] = temporal_mass[j]
                if phase == 'individual':
                    reference = str(self.stream.evaluator.dataset.id2datum[q]['answer'])
                    row['exact'] = a.casefold().split() == reference.casefold().split()
                elif self.utility is not None:
                    k = sum(w > 0 for w in weights[j]) if policy else len(route)
                    row.update(expert_ids=route[:k], expert_weights=weights[j][:k], ridge_weight=gates[j])
                    if 'block_ids' in result:
                        row.update(block_ids=result['block_ids'][j], block_weights=result['block_weights'][j])
                yield row
        require(offset == len(ids), 'Incomplete validation cell')

    def _meta(self, index, arm):
        tasks = self.stream.tasks[:index+1]
        return dict(format='come-stage0-0A/1', arm=arm, stage=self.stream.tasks[index], tasks=list(tasks),
                    seed=10, base_state_sha256=self.base_sha, gate_receipt_sha256=self.gate_sha,
                    router='embedding', memory_ids={t:self.stream.memory_ids[t] for t in tasks})

    def _save(self, index):
        name = f'stage-{index:02d}.pt'
        path = self.output / name
        state = dict(meta=self._meta(index, self.arm), bank=self.bank.bank_state_dict(),
                     router=self.router.state_dict())
        if self.utility is not None:
            state['utility'] = self.utility.state_dict()
        if self.shared is not None:
            state['shared_ffn'] = self.shared.state_dict()
        with path.open('xb') as f:
            torch.save(state, f)
        return dict(file=name, sha256=_sha(path), bytes=path.stat().st_size)

    def _load(self, source, index, checkpoint, *, append=False, router_only=False):
        path = source / f'stage-{index:02d}.pt'
        require(path.name == checkpoint['file'] and path.stat().st_size == checkpoint['bytes'] and
                _sha(path) == checkpoint['sha256'], 'CoME checkpoint identity mismatch')
        state = torch.load(path, map_location='cpu', weights_only=True)
        source_arm = 'S0-3' if self.arm == 'S0-4' else self.arm
        if router_only:
            source_arm = 'S0-14' if self.arm == 'S0-22' else 'S0-8'
        expected = {'meta', 'bank', 'router'}
        if self.utility is not None:
            expected.add('utility')
        if self.shared is not None:
            expected.add('shared_ffn')
        require(set(state) == expected and state['meta'] == self._meta(index, source_arm),
                f'Checkpoint is not the requested {source_arm} stage/base/embedding router')
        if self.shared is not None:
            self.shared.load_state_dict(state['shared_ffn'], strict=True)
        if not router_only:
            self.bank.load_bank_state_dict(state['bank'], append=append)
        require(self.bank.num_experts == index + 1, 'Wrong stage residual count')
        r = state['router']
        require(r['feature_dim'] == 2816 and r['memory_per_task'] == 62 and r['ridge'] == 1. and
                r['seed'] == 10 and r['modality'] == 'joint' and r['num_experts'] == index+1 and
                r['per_task_limit'] is None and [label for _, label in r['memory']] == list(range(index+1)) and
                all(x.shape == (62, 2816) for x, _ in r['memory']), 'Incomplete or altered router')
        self.router = RidgeRouter.from_state_dict(r, device=self.device)
        if isinstance(self.utility, ExpandRouter):
            self.utility = ExpandRouter(self.utility.mode)
            for _ in range(index + 1):
                self.utility.expand(self.router)
        if self.utility is not None:
            self.utility.load_state_dict(state['utility'], strict=True)
            if self.arm in ('S0-28', 'S0-29'):
                self.utility.calibrate(self.router, 'ridge' if self.arm == 'S0-28' else 'standardize')
        self.model.eval()

    def train(self, native_parameters, native_buffer_bytes):
        require(self.arm in ('S0-0', 'S0-1', 'S0-2', 'S0-3', *adaptive_come.ARMS), 'Arm requires saved checkpoints')
        consolidate = self.arm == 'S0-3' or self.utility is not None
        self.scaler = torch.cuda.amp.GradScaler()  # one scaler across all fresh group optimizers
        matrices = {}
        # Isolate the native random_dic shuffle stream from refit/evaluator calls.
        # Seed-10 shuffles match the ordered groups of all 40 segments in #2985408.
        group_rng = random.Random(10)
        with (self.output / 'predictions.jsonl').open('x') as trace, (self.output / 'stages.jsonl').open('x') as stages:
            for i, task in enumerate(self.stream.tasks):
                # Only the current task's train dataset is passed to either optimizer or router.
                train_ds = self.stream.dataset(task, 'train')
                val_ds = self.stream.dataset(task, 'val')
                grouped = self.stream.groups_for(train_ds, task, 'train')
                val_grouped = self.stream.groups_for(val_ds, task, 'val')
                groups = list(self.stream.groups)
                group_rng.shuffle(groups)
                self.bank.add_expert()
                trainable = sum(p.numel() for p in self.bank.trainable_parameters())
                target = 2613504 if self.arm == 'S0-0' else 2506752 if self.arm == 'S0-2' and i else 4088064
                require(trainable == target, f'Wrong {self.arm}/{task} trainable count: {trainable}')
                main = self._train_groups(i, groups, train_ds, grouped, val_ds, val_grouped)
                merge = self.bank.consolidate() if consolidate else {}
                if self.arm == 'S0-7' and i:
                    self.previous_routes = adaptive_come.snapshot_routes(self.utility, self.router)
                self.observe(train_ds, i)
                refit = []
                if consolidate and i:
                    require(sum(p.numel() for p in self.bank.trainable_parameters()) == 442368,
                            'Only the newest cross-attention residual may be refit')
                    for row in self._rows(i, task, phase='pre_refit'):
                        _jsonl(trace, row)
                    refit = self._train_groups(i, groups, train_ds, grouped, val_ds, val_grouped, refit=True)
                    self.previous_routes = None
                del train_ds, grouped
                matrices[task] = {}
                for seen in self.stream.tasks[:i+1]:
                    total, n = 0., 0
                    for row in self._rows(i, seen):
                        _jsonl(trace, row)
                        n += 1
                        total += row['wups']
                    matrices[task][seen] = 100 * total / n
                trace.flush()
                receipt = dict(stage=task, train_updates=sum(r['updates'] for r in main), trainable_parameters=trainable,
                               refit_updates=sum(r['updates'] for r in refit), deployed_parameters=self.bank.deployment_parameter_count(),
                               merge=merge, training=main, refit=refit, memory_ids=self.stream.memory_ids[task],
                               router_memory_bytes=self.router.memory_bytes(), checkpoint=self._save(i))
                if self.utility is not None:
                    receipt.update(adaptive_parameters=sum(p.numel() for p in self.utility.parameters()),
                                   utility_updates=receipt['refit_updates'], stability_weight=float(self.arm == 'S0-7'))
                if consolidate and i == len(self.stream.tasks) - 1:
                    # Preserve the strict unmerged checkpoint above for S0-4, then measure
                    # the live model after folding. The accounting convention charges the
                    # native visual projection (not the tied token embedding) as adaptation.
                    visual = sum(p.numel() for p in self.bank.visual.parameters())
                    names = tuple(self.bank.trunk)
                    self.bank.merge_for_deployment()
                    total = sum(p.numel() for p in self.model.parameters())
                    buffer_bytes = sum(b.numel() * b.element_size() for b in self.model.buffers())
                    overhead = total - (native_parameters - visual)
                    require(overhead == receipt['deployed_parameters'] and buffer_bytes == native_buffer_bytes and
                            all(type(self.model.get_submodule(n)) is torch.nn.Linear for n in names),
                            'Deployment did not release dense trunk storage or parameter count differs')
                    receipt['deployment'] = dict(native_parameters=native_parameters, visual_parameters=visual,
                                                 total_parameters=total, extra_parameters=overhead,
                                                 buffer_bytes=buffer_bytes, folded_linears=len(names))
                _jsonl(stages, receipt)
                stages.flush()
        with (self.output / 'val_matrix.json').open('x') as f:
            json.dump(matrices, f, indent=2, allow_nan=False)

    def _answer_stage(self, i, training, router_checkpoint, mean_count, *, utility_updates=0, **details):
        task = self.stream.tasks[i]
        with (self.output / 'individual.jsonl').open('a') as single:
            for row in self._rows(i, task, phase='individual'):
                _jsonl(single, row)
        with (self.output / 'predictions.jsonl').open('a') as trace:
            for seen in self.stream.tasks[:i+1]:
                for row in self._rows(i, seen):
                    _jsonl(trace, row)
        ckpt = self._save(i)
        receipt = dict(stage=task, training=training, checkpoint=ckpt, router_checkpoint=router_checkpoint,
                       mean_groups=mean_count, train_updates=sum(r['updates'] for r in training),
                       trainable_parameters=sum(p.numel() for p in self.bank.trainable_parameters()),
                       deployed_parameters=self.bank.deployment_parameter_count(), utility_updates=utility_updates,
                       adaptive_parameters=sum(p.numel() for p in self.utility.parameters()),
                       router_memory_bytes=self.router.memory_bytes(), **details)
        with (self.output / 'stages.jsonl').open('a') as stages:
            _jsonl(stages, receipt)
        print('ANSWER_STAGE', self.arm, task, receipt['train_updates'], flush=True)
        return ckpt

    def train_answer_pair(self, source, mean_output):
        """Train one stream. Replay its checkpoints for the mean without changing any warm start."""
        require(_sha(source / 'stages.jsonl') == scoring.STABLE_STAGES_SHA, 'Wrong frozen S0-8 trajectory')
        self.utility.eval().requires_grad_(False)
        self.scaler = torch.cuda.amp.GradScaler()
        rng = random.Random(10)
        trajectory = []
        for i, parent in enumerate(scoring._jsonl(source / 'stages.jsonl')):
            task = self.stream.tasks[i]
            train, val = self.stream.dataset(task, 'train'), self.stream.dataset(task, 'val')
            grouped = self.stream.groups_for(train, task, 'train')
            val_grouped = self.stream.groups_for(val, task, 'val')
            groups = list(self.stream.groups)
            rng.shuffle(groups)
            self.bank.add_expert()
            mean = GroupMean()
            training = self._train_groups(i, groups, train, grouped, val, val_grouped, group_mean=mean)
            # The reference expert tensors never enter this bank, only the
            # stage-matched Ridge and utility MLP trained on training data.
            self._load(source, i, parent['checkpoint'], router_only=True)
            ckpt = self._answer_stage(i, training, parent['checkpoint'], 0)
            trajectory.append((mean, ckpt, training, parent['checkpoint']))

        averaged = copy.copy(self)
        averaged.arm, averaged.output = scoring.ANSWER_PAIRS[self.arm], mean_output
        for i, (mean, ckpt, training, router_checkpoint) in enumerate(trajectory):
            # First reset to CW. Then import only the next expert; never replace
            # an already averaged ancestor with its last-group counterpart.
            self._load(self.output, i, ckpt, append=i > 0)
            mean.install(self.model)
            averaged.router = self.router
            averaged._answer_stage(i, training, router_checkpoint, mean.count)

    def study_answers(self, source, baseline):
        """S0-19..21 change only the bank; S0-22 changes only the frozen router."""
        from scripts.stage0_come.answer_study import task_rank
        layered = self.arm == 'S0-22'
        require(_sha(baseline / 'stages.jsonl') == scoring.MEAN_STAGES_SHA, 'Wrong S0-18 trajectory')
        expected = scoring.LAYER_STAGES_SHA if layered else scoring.STABLE_STAGES_SHA
        require(_sha(source / 'stages.jsonl') == expected, 'Wrong router trajectory')
        self.utility.eval().requires_grad_(False)
        if layered:
            original = ComeTrainer('S0-18', self.model, self.bank, self.stream, baseline, self.base_sha, self.gate_sha)
        else:
            self.scaler = torch.cuda.amp.GradScaler()
            mean = GroupMean()
        references = scoring._jsonl(baseline / 'stages.jsonl')
        routers = scoring._jsonl(source / 'stages.jsonl')
        for i, (ref, parent) in enumerate(zip(references, routers, strict=True)):
            task = self.stream.tasks[i]
            require(task == ref['stage'] == parent['stage'], 'Wrong stage order')
            if layered:
                original._load(baseline, i, ref['checkpoint'])
                self.model.requires_grad_(False)
                details = dict(bank_checkpoint=ref['checkpoint'], rank=8)
                training = []
            else:
                train = self.stream.dataset(task, 'train')
                grouped = self.stream.groups_for(train, task, 'train')
                groups = [r['group'] for r in ref['training'] if r['epoch'] == 0]
                require(Counter(groups) == Counter(grouped.keys()), 'Wrong S0-18 training groups')
                details = dict(rank=8)
                if self.arm == 'S0-20':
                    entropy = _answer_entropy(train.data)
                    details.update(answer_entropy=entropy, rank=task_rank(entropy))
                mean.expand(self.bank, details['rank'] if self.arm == 'S0-20' else None)
                mean = GroupMean()
                val = self.stream.dataset(task, 'val')
                training = self._train_groups(i, groups, train, grouped, val,
                                              self.stream.groups_for(val, task, 'val'), group_mean=mean)
                del train, grouped
                mean.install(self.model, keep_endpoint=i + 1 < len(self.stream.tasks))
            self._load(source, i, parent['checkpoint'], router_only=True)
            self._answer_stage(i, training, parent['checkpoint'], 5, **details)

    def fit_stable_router(self, source):
        """Use the original stage initialization for each new task, retaining prior refits."""
        require(self.arm in ('S0-8', *scoring.REFITS) and self.bank.arm == 'S0-1', 'Expected independent S0-1 bank')
        joint = self.arm in scoring.JOINT
        shared_count = sum(p.numel() for p in self.shared.parameters()) if self.shared is not None else 0
        require(_sha(source / 'stages.jsonl') == scoring.FFN_STAGES_SHA, 'S0-1 stage receipt changed')
        original = ComeTrainer('S0-1', self.model, self.bank, self.stream, source, self.base_sha, self.gate_sha)
        self.scaler = torch.cuda.amp.GradScaler()
        with (self.output / 'predictions.jsonl').open('x') as trace, (self.output / 'stages.jsonl').open('x') as stages:
            for i, parent in enumerate(scoring._jsonl(source / 'stages.jsonl')):
                task = self.stream.tasks[i]
                require(parent['stage'] == task, 'Wrong S0-1 stage order')
                if i:
                    self.previous_routes = adaptive_come.snapshot_routes(self.utility, self.router)
                original._load(source, i, parent['checkpoint'], append=joint)
                self.router = original.router
                if not joint:
                    self.model.requires_grad_(False)
                trainable = sum(p.numel() for p in self.bank.trainable_parameters())
                require(trainable == (parent['trainable_parameters'] + shared_count if joint else 0),
                        'Unexpected trainable private or shared adapter count')
                updates = []
                if i:
                    ds = self.stream.dataset(task, 'train')
                    groups = [r['group'] for r in parent['training'] if r['epoch'] == 0]
                    grouped = self.stream.groups_for(ds, task, 'train')
                    require(Counter(groups) == Counter(grouped.keys()), 'Wrong S0-1 group order')
                    updates = self._train_groups(i, groups, ds, grouped, None, None, refit=True)
                    self.previous_routes = None
                    del ds, grouped
                for seen in self.stream.tasks[:i + 1]:
                    for row in self._rows(i, seen):
                        _jsonl(trace, row)
                trace.flush()
                steps = sum(r['updates'] for r in updates)
                receipt = dict(stage=task, source_checkpoint=parent['checkpoint'], checkpoint=self._save(i),
                               adapter_updates=steps if joint else 0, utility_updates=steps,
                               refit=updates, deployed_parameters=self.bank.deployment_parameter_count() + shared_count,
                               adaptive_parameters=sum(p.numel() for p in self.utility.parameters()),
                               router_memory_bytes=self.router.memory_bytes(), stability_weight=1.)
                if self.arm in scoring.REFITS:
                    receipt.update(shared_parameters=shared_count, diversity_weight=self.diversity,
                                   refit_adapter_parameters=trainable if i else 0)
                    if joint and i:
                        with torch.no_grad():
                            receipt['overlap'] = adaptive_come._expert_diversity(self.bank).item()
                _jsonl(stages, receipt)
                stages.flush()
                print('REFIT_STAGE', self.arm, task, steps, flush=True)

    def evaluate_policy(self, source, policy):
        require(self.arm == 'S0-8' and self.bank.arm == 'S0-1', 'Policies require a frozen S0-8')
        require(_sha(source / 'stages.jsonl') == scoring.STABLE_STAGES_SHA, 'Wrong S0-8 trajectory')
        with (self.output / 'predictions.jsonl').open('x') as trace:
            for i, parent in enumerate(scoring._jsonl(source / 'stages.jsonl')):
                self._load(source, i, parent['checkpoint'])
                self.model.requires_grad_(False)
                self.utility.eval().requires_grad_(False)
                for task in self.stream.tasks[:i+1]:
                    for row in self._rows(i, task, policy=policy):
                        _jsonl(trace, row)
                trace.flush()
                print('POLICY_STAGE', policy, parent['stage'], flush=True)

    def evaluate_soft(self, source):
        require(self.arm == 'S0-4', 'Soft evaluation is only the S0-3 checkpoint-sharing arm')
        with (source / 'stages.jsonl').open() as f:
            stages = [json.loads(line) for line in f]
        require([s['stage'] for s in stages] == list(self.stream.tasks), 'S0-3 must finish before S0-4')
        ckpts = [s['checkpoint'] for s in stages]
        last = len(ckpts)-1
        self._load(source, last, ckpts[last])
        trace_path = self.output / 'predictions.jsonl'
        with trace_path.open('x') as trace:
            for tau in scoring.TAUS:
                for task in self.stream.tasks:
                    for row in self._rows(last, task, half='A', tau=tau):
                        _jsonl(trace, row)
            trace.flush()
            with trace_path.open() as f:
                chosen = scoring.select_tau(json.loads(line) for line in f)
            # Seal both the A-only file prefix and the actual per-stage checkpoint identities
            # before producing the first held-out-half prediction. No gradients/optimization.
            with (self.output / 'selection.json').open('x') as f:
                json.dump(dict(tau=chosen, split='A', K=2, source_sha256=[c['sha256'] for c in ckpts],
                               candidate_bytes=trace.tell(), candidate_sha256=_sha(trace_path)), f, indent=2)
            for i, ck in enumerate(ckpts):
                self._load(source, i, ck)
                for task in self.stream.tasks[:i+1]:
                    for row in self._rows(i, task, half='B', tau=chosen):
                        _jsonl(trace, row)
