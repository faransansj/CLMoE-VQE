"""Protocol-A task/group training and native-scored bank evaluation.

The three entry modules supply the unchanged native model, data factories and
optimizer factory. This loop retains their task -> shuffled visual group ->
epoch schedule, including per-group optimizers and persistent AMP scaling;
there is no replay, task arithmetic, or full-model checkpoint serialization.
"""
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
import collections
import json
import os
import random
import sys
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import ConcatDataset, DataLoader, Subset
from tqdm import tqdm

from ours_core.router import RidgeRouter
from ours_vlt5 import attach_ours, parse_ours_args, router_features, routed_test_step


class OursTrainerMixin:
    is_nextqa = False
    is_composition = False

    def __init__(self, args, native_task_list, train_loader=None, val_loader=None,
                 test_loader=None, train=True, *, ours_args=None):
        if ours_args is None:
            raise ValueError("ours_args is required")
        if args.memory:
            raise RuntimeError("Ours forbids native replay (--memory)")
        if getattr(args, 'from_scratch', False):
            raise RuntimeError("Ours requires the pretrained frozen backbone")
        if int(os.environ.get('WORLD_SIZE', getattr(args, 'world_size', 1))) != 1:
            raise RuntimeError("Protocol A uses exactly one GPU per run")
        self.ours_args = ours_args
        self.native.args = args
        # Initialize the same pretrained state for training and independent
        # reloads, including args.load when supplied. No training occurs here.
        super().__init__(args, native_task_list, train_loader=train_loader,
                         val_loader=val_loader, test_loader=test_loader, train=True)
        self.iftrain = train
        if hasattr(self.model, 'module'):
            self.model = self.model.module
        for name in ('initial_state_dict', 'task_vectors', 'curr_tv', 'm_prev',
                     'adaptive_alpha', 'Examplar_set'):
            if hasattr(self, name):
                delattr(self, name)
        self.decoder_cross_o = getattr(ours_args, 'ours_decoder_cross_o', False)
        self.bank = attach_ours(self.model, ours_args.ours_rank, ours_args.ours_alpha,
                                decoder_cross_o=self.decoder_cross_o)
        self.model.eval()
        self.router = RidgeRouter(
            2816, ours_args.ours_router_memory, seed=args.seed,
            modality_slices={'image': (0, 2048), 'question': (2048, 2816)})
        self.valid_batch_size = args.valid_batch_size or args.batch_size
        self.task_total_num = torch.zeros(len(self.task_list))
        self.result_matrix = {task: {} for task in self.task_list}
        self.result_matrix_comp = {task: {} for task in self.task_list}
        self.result_matrix_noncomp = {task: {} for task in self.task_list}
        self.val_result_matrix = {task: {} for task in self.task_list}
        self.val_result_matrix_comp = {task: {} for task in self.task_list}
        self.val_result_matrix_noncomp = {task: {} for task in self.task_list}
        self._eval_loaders = {}
        self._eval_group_loaders = {}
        self._stage_index = -1
        self._validation_active = False
        self.router_question_ids = {}
        self.train_step_seconds = []
        if args.fp16 and not hasattr(self, 'scaler'):
            self.scaler = torch.cuda.amp.GradScaler()
        self.is_composition = self.is_composition or (
            self.is_nextqa and args.comp_cate in self.native.Category_splits)
        Path(args.output).mkdir(parents=True, exist_ok=True)

    @property
    def device(self):
        return next(self.model.parameters()).device

    def _barrier(self):
        if self.args.distributed:
            dist.barrier()

    def _loader(self, task, split, *, grouped):
        args = self.args
        if self.is_nextqa:
            dataset = getattr(self, 'dataset_dset_' + split)
            prefix = (args, [], dataset)
        else:
            dataset = getattr(self, split + '_dset')
            prefix = (args, self.coco_Ours, [], dataset)
        mode = 'train' if split == 'train' else (
            'test' if self.is_nextqa and split == 'test' else 'val')
        factory = self.native.get_loader if grouped else self.native.get_loader_test
        result = factory(
            *prefix, split=getattr(args, {'train': 'train', 'val': 'valid', 'test': 'test'}[split]),
            mode=mode, batch_size=args.batch_size if split == 'train' else self.valid_batch_size,
            distributed=args.distributed, gpu=args.gpu, workers=args.num_workers,
            topk=args.train_topk if split == 'train' else args.valid_topk, task=task)
        if grouped and not self.is_nextqa:
            loaders, total = result
            if split == 'train':
                self.task_total_num[self.task_list.index(task)] = total
            result = loaders
        # Native DistributedSampler defaults to shuffled evaluation even at
        # world_size=1. Ordered coverage must follow the released partition.
        if split != 'train':
            for loader in result.values() if grouped else (result,):
                if isinstance(loader.sampler, torch.utils.data.DistributedSampler):
                    loader.sampler.shuffle = False
        return result

    def train(self, load=False):
        if load:
            raise RuntimeError("Resume uses a stage bank, not native _LAST checkpoints; start a fresh run")
        args = self.args
        loss_meter = self.native.LossMeter()
        for task_idx, task in enumerate(self.task_list):
            torch.cuda.empty_cache()
            print(f'OURS_TASK_BEGIN task_idx={task_idx} task={task}', flush=True)
            self.task_iftrain[task] = 1
            if self.ours_args.ours_mode == 'expand' or task_idx == 0:
                self.bank.add_expert()
                if self.decoder_cross_o:
                    from warm_decoder_cross_o import initialize_warm
                    initialize_warm(self.bank, task_idx, args.output)
            self.bank.freeze_all_but_newest()
            self.bank.set_active(self.bank.num_experts - 1)
            self.model.eval()
            train_loader = self._loader(task, 'train', grouped=True)
            val_loader = self._loader(task, 'val', grouped=True)
            self._barrier()
            selected_groups = []
            # Native random_dic uses the seeded Python RNG, not sorted groups.
            category_order = self.native.random_dic(self.native.Category_splits)
            for cate_group in category_order:
                torch.cuda.empty_cache()
                self.train_loader_cate = train_loader[cate_group]
                self.val_loader_cate = val_loader[cate_group]
                if (self.is_composition and task_idx > 0
                        and cate_group == self.composition_test_cate):
                    print(f'OURS_GROUP_SKIP task_idx={task_idx} task={task} group={cate_group} reason=composition_holdout', flush=True)
                    continue
                selected_groups.append(cate_group)
                print(f'OURS_GROUP_BEGIN task_idx={task_idx} task={task} group={cate_group} '
                      f'epochs={args.epochs} train_questions={len(self.train_loader_cate.dataset)} '
                      f'replay_questions=0 train_batches={len(self.train_loader_cate)}', flush=True)
                if self.iftrain:
                    if args.distributed and not self.is_nextqa:
                        total_train_num = len(self.train_loader_cate) * args.batch_size
                    else:
                        total_train_num = len(self.train_loader_cate.dataset)
                    self.optim, self.lr_scheduler = self.create_optimizer_and_scheduler(total_train_num)
                for epoch in range(args.epochs):
                    torch.cuda.empty_cache()
                    if self.start_epoch is not None:
                        epoch += self.start_epoch
                    # Frozen backbone dropout stays disabled; autograd remains on.
                    self.model.eval()
                    self.bank.set_active(self.bank.num_experts - 1)
                    if args.distributed:
                        self.train_loader_cate.sampler.set_epoch(epoch)
                    pbar = tqdm(total=len(self.train_loader_cate), ncols=120, disable=not self.verbose)
                    epoch_results = {'loss': 0.}
                    for batch in self.train_loader_cate:
                        results, lr = self.train_step(batch, epoch_results, task_idx, 0)
                        if self.verbose:
                            loss_meter.update(results['loss'].item())
                            pbar.set_description(f'Epoch {epoch} | LR {lr:.6f} | Loss {loss_meter.val:4f}')
                            pbar.update(1)
                        self._barrier()
                    pbar.close()
                    self._validation_active = True
                    try:
                        score_dict = self.evaluate(self.val_loader_cate)
                    finally:
                        self._validation_active = False
                    if self.verbose:
                        print(f"Group {cate_group} Epoch {epoch}: Valid Raw {score_dict['overall']:.2f}")
                    self._barrier()
                print(f'OURS_GROUP_END task_idx={task_idx} task={task} group={cate_group} epochs={args.epochs}', flush=True)
            self._observe_task(task_idx, train_loader, selected_groups)
            self._stage_index = task_idx
            self.test(task, task_idx)
            self.save_stage(task_idx)
            self._barrier()
        if self.verbose:
            torch.save(self._checkpoint(self._stage_index), Path(args.output) / 'ours_final.pth')
        self._barrier()

    def train_step(self, batch, epoch_results, task_idx, each_memory=0):
        # Native train_step loss and update schedule, with 0003 overflow gating.
        # NExT-QA updates every batch; VQAv2 retains native accumulation.
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        step_start = perf_counter()
        args = self.args
        context = self.native.autocast() if args.fp16 else nullcontext()
        with context:
            if self.is_nextqa:
                results = self.model.train_step(batch, task_idx, args.proto_alpha, args.proto_beta)
            else:
                results = self.model.train_step(batch, task_idx, args.proto_alpha,
                                               args.proto_beta, 0, self.task_total_num)
        loss = results['loss']
        if not self.is_nextqa:
            if 'loss_memory' in results:
                q_loss, v_loss = results['loss_memory']
                lambda_q = args.lambda_Q if self.is_composition or task_idx else 0.
                loss = loss + lambda_q * q_loss + args.lambda_V * v_loss
            if 'loss_memory_new' in results:
                q_loss, v_loss = results['loss_memory_new']
                loss = loss + args.lambda_Q_new * q_loss + args.lambda_V_new * v_loss
        accumulation = 1 if self.is_nextqa else args.gradient_accumulation_steps
        loss = loss / accumulation
        if args.fp16:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()
        args.step_counter = getattr(args, 'step_counter', 0) + 1
        if args.step_counter % accumulation == 0:
            if args.clip_grad_norm > 0:
                if args.fp16:
                    self.scaler.unscale_(self.optim)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), args.clip_grad_norm)
            if args.fp16:
                scale_before = self.scaler.get_scale()
                self.scaler.step(self.optim)
                self.scaler.update()
                scale_after = self.scaler.get_scale()
                if not 0.0 < scale_after < float('inf'):
                    raise FloatingPointError('GradScaler loss scale became non-positive or nonfinite')
                optimizer_updated = scale_before > 0 and scale_after >= scale_before
            else:
                self.optim.step()
                optimizer_updated = True
            if self.lr_scheduler and optimizer_updated:
                self.lr_scheduler.step()
            self.optim.zero_grad(set_to_none=True)
        for key, value in results.items():
            if key in epoch_results:
                epoch_results[key] += value.item()
        if self.lr_scheduler:
            lr = self.lr_scheduler.get_last_lr()[0]
        else:
            try:
                lr = self.optim.get_lr()[0]
            except AttributeError:
                lr = args.lr
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        self.train_step_seconds.append(perf_counter() - step_start)
        return results, lr

    def _observe_task(self, task_idx, loaders, selected_groups):
        # Sample indices before feature extraction, from precisely the group
        # datasets used above (including native smoke caps). Never read heldout.
        groups = [group for group in self.native.Category_splits if group in selected_groups]
        datasets = [loaders[group].dataset for group in groups]
        dataset = ConcatDataset(datasets)
        seed = self.args.seed + task_idx
        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(len(dataset), generator=generator)[:self.ours_args.ours_router_memory].tolist()
        if not indices:
            raise RuntimeError('No trained examples available for router memory')
        loader = DataLoader(Subset(dataset, indices), batch_size=self.valid_batch_size,
                            shuffle=False, num_workers=self.args.num_workers,
                            collate_fn=datasets[0].collate_fn)
        features, question_ids = [], []
        for batch in loader:
            features.append(router_features(self.model, self.bank, batch).cpu())
            question_ids.extend(str(qid) for qid in batch['question_ids'])
        expert = task_idx if self.ours_args.ours_mode == 'expand' else 0
        self.router.observe(torch.cat(features), expert, seed=seed)
        self.router.fit(self.bank.num_experts, self.device)
        self.router_question_ids[self.task_list[task_idx]] = question_ids

    def _predict(self, loader, *, variant='native', oracle_task=None, router=None):
        self.model.eval()
        answers, routes, ordered_ids = {}, collections.Counter(), []
        router = self.router if router is None else router
        with torch.no_grad():
            for batch_idx, batch in enumerate(loader):
                if self._validation_active or self.ours_args.ours_mode == 'no_expansion':
                    expert = self.bank.num_experts - 1 if self._validation_active else 0
                    self.bank.set_active(expert)
                    result = self.model.test_step(batch)
                    expert_ids = [expert] * len(batch['question_ids'])
                else:
                    result = routed_test_step(
                        self.model, self.bank, router, batch, oracle_task=oracle_task,
                        variant=variant, seed=self.args.seed + batch_idx)
                    expert_ids = result['expert_ids'].tolist()
                for qid, answer, expert in zip(batch['question_ids'], result['pred_ans'], expert_ids):
                    if qid in answers:
                        raise RuntimeError(f'Duplicate evaluation question: {qid}')
                    answers[qid] = answer
                    ordered_ids.append(str(qid))
                    routes[str(expert)] += 1
        self._barrier()
        return answers, dict(routes), ordered_ids

    def predict(self, loader, dump_path=None):
        answers, _, _ = self._predict(loader)
        if dump_path is not None and self.verbose:
            loader.evaluator.dump_result(answers, dump_path)
        return answers

    def evaluate(self, loader, dump_path=None):
        answers = self.predict(loader, dump_path)
        scores = loader.evaluator.evaluate_raw(answers)
        if not self.is_nextqa:
            scores['topk_score'] = loader.evaluator.evaluate(answers)
        return scores

    def evaluate_stage(self, stage_index, *, split='test', variant='native',
                       all_tasks=False, per_task_limit=None):
        if split not in ('test', 'val'):
            raise ValueError('split must be test or val')
        if not 0 <= stage_index < len(self.task_list):
            raise ValueError('stage_index is outside the task list')
        expected_experts = stage_index + 1 if self.ours_args.ours_mode == 'expand' else 1
        if self.bank.num_experts != expected_experts:
            raise ValueError('Load the requested stage bank before evaluation')
        router = self.router
        if per_task_limit is not None:
            router = RidgeRouter.from_state_dict(self.router.state_dict(), device=self.device)
            router.fit(self.bank.num_experts, self.device, per_task_limit=per_task_limit)
        result = {'stage_index': stage_index, 'split': split, 'variant': variant,
                  'scores': {}, 'scores_comp': {}, 'scores_noncomp': {},
                  'predictions': {}, 'routing': {}, 'question_ids': {}}
        tasks = self.task_list if all_tasks else self.task_list[:stage_index + 1]
        for task in tasks:
            key = (split, task)
            if key not in self._eval_loaders:
                self._eval_loaders[key] = self._loader(task, split, grouped=False)
            loader = self._eval_loaders[key]
            oracle = self.task_list.index(task)
            if variant == 'oracle' and oracle >= self.bank.num_experts and self.ours_args.ours_mode != 'no_expansion':
                raise ValueError('Oracle expert does not exist for an unseen task')
            answers, routes, ids = self._predict(loader, variant=variant, oracle_task=oracle, router=router)
            result['scores'][task] = float(loader.evaluator.evaluate_raw(answers)['overall'])
            result['predictions'].update({str(qid): answer for qid, answer in answers.items()})
            result['routing'][task] = routes
            result['question_ids'][task] = ids
            if self.is_composition and task != self.task_list[0]:
                # Native novel and seen scorers operate on each visual group;
                # seen is the native dataset-size-weighted, two-decimal score.
                if key not in self._eval_group_loaders:
                    self._eval_group_loaders[key] = self._loader(task, split, grouped=True)
                group_loaders = self._eval_group_loaders[key]
                correct, count = 0., 0
                for group, group_loader in group_loaders.items():
                    group_answers, _, _ = self._predict(group_loader, variant=variant,
                                                        oracle_task=oracle, router=router)
                    score = float(group_loader.evaluator.evaluate_raw(group_answers)['overall'])
                    if group == self.composition_test_cate:
                        result['scores_comp'][task] = score
                    else:
                        size = len(group_loader.dataset)
                        correct += score * size
                        count += size
                if not count:
                    raise RuntimeError(f'Empty seen composition set for {task}')
                result['scores_noncomp'][task] = round(correct / count, 2)
        return result

    def test(self, task, task_idx=None, comp=False):
        if comp:
            raise ValueError('Composition subsets are scored together once per stage')
        task_idx = self.task_list.index(task) if task_idx is None else task_idx
        splits = ('test', 'val') if self.ours_args.ours_eval_split == 'both' else (self.ours_args.ours_eval_split,)
        for split in splits:
            result = self.evaluate_stage(task_idx, split=split)
            prefix = '' if split == 'test' else 'val_'
            getattr(self, prefix + 'result_matrix')[task] = result['scores']
            getattr(self, prefix + 'result_matrix_comp')[task] = result['scores_comp']
            getattr(self, prefix + 'result_matrix_noncomp')[task] = result['scores_noncomp']
            if self.verbose:
                self._dump(f'{prefix}predictions_stage_{task_idx:02d}.json', result['predictions'])
                self._dump(f'{prefix}routing_stage_{task_idx:02d}.json', result['routing'])
                self._dump(f'{prefix}question_ids_stage_{task_idx:02d}.json', result['question_ids'])
                if self.ours_args.ours_eval_split == 'val':
                    self._dump(f'predictions_stage_{task_idx:02d}.json', result['predictions'])
                    self._dump(f'routing_stage_{task_idx:02d}.json', result['routing'])
            self.save_results_matrices(split=split)
        return result

    def _dump(self, filename, value):
        with (Path(self.args.output) / filename).open('w') as handle:
            json.dump(value, handle, indent=2, allow_nan=False)

    def save_results_matrices(self, *, split='test'):
        if not self.verbose:
            return
        prefix = '' if split == 'test' else 'val_'
        for suffix in ('', '_comp', '_noncomp'):
            if suffix and not self.is_composition:
                continue
            self._dump(prefix + 'results_matrix' + suffix + '.json',
                       getattr(self, prefix + 'result_matrix' + suffix))

    def save_matrices(self):
        self.save_results_matrices()

    def _checkpoint(self, stage_index):
        return {'bank': self.bank.bank_state_dict(), 'router': self.router.state_dict(),
                'meta': {'task_list': list(self.task_list), 'idx': stage_index,
                         **({'target_profile': 'qv-decoder-cross-o-v1'} if self.decoder_cross_o else {}),
                         'mode': self.ours_args.ours_mode, 'rank': self.ours_args.ours_rank,
                         'alpha': self.ours_args.ours_alpha, 'feature_dim': 2816,
                         'router_memory': self.ours_args.ours_router_memory,
                         'seed': self.args.seed, 'router_question_ids': self.router_question_ids}}

    def save_stage(self, stage_index):
        if self.verbose:
            task = self.task_list[stage_index]
            torch.save(self._checkpoint(stage_index),
                       Path(self.args.output) / f'ours_stage_{stage_index:02d}_{task}.pth')

    def load_stage(self, path):
        state = torch.load(path, map_location='cpu')
        meta = state['meta']
        if meta.get('target_profile', 'qv') != ('qv-decoder-cross-o-v1' if self.decoder_cross_o else 'qv'):
            raise ValueError('Checkpoint target profile does not match run configuration')
        expected = {'task_list': list(self.task_list), 'mode': self.ours_args.ours_mode,
                    'rank': self.ours_args.ours_rank, 'alpha': self.ours_args.ours_alpha,
                    'feature_dim': 2816, 'router_memory': self.ours_args.ours_router_memory,
                    'seed': self.args.seed}
        for key, value in expected.items():
            if meta[key] != value:
                raise ValueError(f'Checkpoint {key} does not match run configuration')
        self.bank.load_bank_state_dict(state['bank'], strict=True)
        self.router = RidgeRouter.from_state_dict(state['router'], device=self.device)
        self._stage_index = meta['idx']
        self.router_question_ids = meta.get('router_question_ids', {})
        for idx, task in enumerate(self.task_list):
            self.task_iftrain[task] = int(idx <= self._stage_index)
        self.model.eval()
        return meta

    def Test(self, load=True):
        self.load_stage(Path(self.args.output) / 'ours_final.pth')
        return self.test(self.task_list[self._stage_index], self._stage_index)


def build_trainer(trainer_class, native, args, ours_args, *, train=False):
    native.args = args
    tasks = native.All_Q if trainer_class.is_nextqa else native.All_task
    if ours_args.ours_task_order == "reverse":
        tasks = list(reversed(tasks))
    return trainer_class(args, tasks, train=train, ours_args=ours_args)


def main_worker(trainer_class, native, gpu, args, ours_args, builder):
    args.gpu = gpu
    args.rank = int(os.environ.get('RANK', gpu))
    if args.distributed:
        torch.cuda.set_device(gpu)
        dist.init_process_group(backend='nccl')
    training = args.now_train and not getattr(args, 'test_only', False)
    trainer = builder(args, ours_args, train=training)
    if training:
        trainer.train(load=args.checkpoint != 'None')
    else:
        trainer.Test()
    return trainer


def entrypoint(trainer_class, native, builder):
    ours_args, remaining = parse_ours_args(sys.argv[1:])
    sys.argv = [sys.argv[0], *remaining]
    args = native.parse_args()
    args.world_size = int(os.environ.get('WORLD_SIZE', 1))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    args.run_name = datetime.now().strftime('%b%d_%H-%M') + f'_GPU{args.world_size}_ours'
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    return main_worker(trainer_class, native, local_rank, args, ours_args, builder)
