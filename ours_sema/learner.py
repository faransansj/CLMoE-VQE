"""Protocol D: frozen ViT q/v LoRA experts, task-local heads, ridge routing.

Native JSON budgets/transforms/class order are retained. Checkpoints contain
only the bank, router memory and protocol/base identity, never base weights.
Router indices follow stored feature order; strict reload rejects dtype casts.
Use ``Learner.from_checkpoint(args, path, data_manager)`` for fresh evaluation.
"""
import hashlib
import logging
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from models.base import BaseLearner
from ours_core.lora import ExpertBank
from ours_core.router import RidgeRouter
from ours_sema.runtime import BatchTimer, start_stage
from ours_sema.vit_ours import create_backbone


PROTOCOL_KEYS = ("dataset", "shuffle", "seed", "init_cls", "increment", "backbone_type",
                 "batch_size", "func_epoch", "optimizer", "init_lr", "weight_decay", "min_lr")
CHECKPOINT_KEYS = {"format_version", "bank", "router", "boundaries", "class_order", "task",
                   "base_identity", "protocol", "router_indices"}
ROUTER_KEYS = {"feature_dim", "memory_per_task", "ridge", "modality", "modality_slices",
               "seed", "memory", "num_experts", "per_task_limit"}


class Learner(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self._device = torch.device(self._device)
        if len(self._multiple_gpus) != 1:
            raise ValueError("Protocol D uses exactly one device per run")
        if args["optimizer"] != "sgd" or args["init_lr"] != 0.005 or args["weight_decay"] != 0.0005 or args["min_lr"] != 0:
            raise ValueError("Protocol D requires native SGD .005/momentum .9/wd .0005/cosine eta_min 0")
        if args["memory_size"] != 0:
            raise ValueError("Ours D does not use replay")
        self.batch_size = args["batch_size"]
        self.num_workers = args.get("num_workers", 8)
        self.boundaries = [0]
        self.class_order = None
        self.router_indices = []
        self._network, self.base_identity = create_backbone(args["backbone_type"])
        self.bank = ExpertBank()
        targets = {f"blocks.{i}.attn.{projection}" for i in range(12) for projection in ("q_proj", "v_proj")}
        attached = self.bank.attach(self._network, lambda name, module: name in targets, rank=8, alpha=16)
        if set(attached) != targets:
            raise RuntimeError("Expected all 24 ViT-B/16 attention q/v projections")
        self.bank.register_module_bank("heads", self._head_factory)
        self.router = RidgeRouter(768, 128, ridge=1.0, seed=int(args["seed"]))
        self._network.to(self._device)
        self._network.eval()
        self.variant = "native"
        start_stage(self)

    def _head_factory(self, index):
        base = self._network.cls_token
        return nn.Linear(768, self.boundaries[index + 1] - self.boundaries[index],
                         device=base.device, dtype=base.dtype)

    def _loader(self, dataset, shuffle=False):
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle, num_workers=self.num_workers)

    def _check_data_manager(self, data_manager):
        order = [int(value) for value in data_manager._class_order]
        if self.class_order is not None and order != self.class_order:
            raise ValueError("Checkpoint class order differs from the dataset")
        expected = [0]
        for task in range(self._cur_task + 1):
            expected.append(expected[-1] + data_manager.get_task_size(task))
        if expected != self.boundaries:
            raise ValueError("Checkpoint class boundaries differ from native task sizes")
        self.class_order = order
        self.data_manager = data_manager

    def incremental_train(self, data_manager):
        start_stage(self)
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        self.boundaries.append(self._total_classes)
        self._check_data_manager(data_manager)
        self.bank.add_expert()
        self._network.to(self._device)
        # eval mode does not disable autograd: every frozen block still passes
        # gradients to the new q/v expert; dropout stays off throughout training.
        self._network.eval()
        train_data = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes), source="train", mode="train")
        self.train_loader = self._loader(train_data, shuffle=True)
        self.set_test_data(data_manager)
        optimizer = torch.optim.SGD(self.bank.trainable_parameters(), lr=self.args["init_lr"], momentum=0.9, weight_decay=self.args["weight_decay"])
        self._training_parameter_counts["func"] = [sum(p.numel() for group in optimizer.param_groups for p in group["params"])]
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.args["func_epoch"], eta_min=0)
        timer = self._train_timers["func"] = BatchTimer(self._device)
        self.bank.set_active(self._cur_task)
        head = self.bank.modules["heads"][self._cur_task]
        for epoch in range(self.args["func_epoch"]):
            losses, correct, count = 0.0, 0, 0
            for _, images, targets in self.train_loader:
                started = timer.start()
                images = images.to(self._device)
                targets = targets.to(self._device) - self._known_classes
                optimizer.zero_grad(set_to_none=True)
                logits = head(self._network(images))
                loss = F.cross_entropy(logits, targets)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite D training loss")
                loss.backward()
                optimizer.step()
                timer.stop(started, len(images))
                losses += loss.item()
                correct += (logits.argmax(1) == targets).sum().item()
                count += len(images)
            scheduler.step()
            logging.info("ours task %d epoch %d/%d loss %.6f train accuracy %.2f", self._cur_task, epoch + 1, self.args["func_epoch"], losses / len(self.train_loader), 100 * correct / count)
        self._observe_task(data_manager)
        # The framework logs trainable size before after_task; the newest bank
        # is frozen only at the stage boundary, matching its actual training use.
        self.save_checkpoint(Path(self.args["run_dir"]) / f"ours_task_{self._cur_task}.pth")

    @torch.no_grad()
    def router_features(self, images):
        mode, active = self.bank.mode, self.bank.active
        self.bank.set_active(None)
        self._network.eval()
        try:
            return self._network(images).float()
        finally:
            if mode == "uniform":
                self.bank.set_uniform()
            else:
                self.bank.set_active(active)

    @torch.no_grad()
    def _observe_task(self, data_manager):
        dataset = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes), source="train", mode="test")
        seed = int(self.args["seed"]) + self._cur_task
        indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:128].tolist()
        if not indices:
            raise ValueError("Current task has no training images")
        features = [self.router_features(images.to(self._device)).cpu() for _, images, _ in self._loader(Subset(dataset, indices))]
        self.router.observe(torch.cat(features), self._cur_task, seed=seed)
        self.router.fit(self.bank.num_experts, self._device)
        # observe permutes even a full memory-sized sample. Keep provenance in
        # that same order rather than attributing a feature to the wrong image.
        order = torch.randperm(len(indices), generator=torch.Generator().manual_seed(seed)).tolist()
        self.router_indices.append([indices[index] for index in order])

    def set_test_data(self, data_manager):
        self._check_data_manager(data_manager)
        dataset = data_manager.get_dataset(np.arange(self._total_classes), source="test", mode="test")
        self.test_loader = self._loader(dataset)

    @torch.no_grad()
    def predict_scores(self, images, *, variant="native", targets=None, generator=None):
        """Global scores and expert ids; task labels are used only by oracle.

        Uniform uses the bank's uniform LoRA update and every task-local head
        on that common representation. Their disjoint global class blocks are
        weighted equally (1 / experts); no -inf vectors are averaged.
        """
        self._network.eval()
        scores = images.new_full((len(images), self._total_classes), -float("inf"))
        if variant == "uniform":
            self.bank.set_uniform()
            features = self._network(images)
            for expert, head in enumerate(self.bank.modules["heads"]):
                low, high = self.boundaries[expert:expert + 2]
                scores[:, low:high] = head(features) / self.bank.num_experts
            return scores, torch.full((len(images),), -1, dtype=torch.long, device=images.device)
        if variant == "native":
            selected = self.router.predict(self.router_features(images))
        elif variant == "oracle":
            if targets is None:
                raise ValueError("Oracle routing needs evaluation targets")
            selected = torch.bucketize(targets.to(images.device), torch.tensor(self.boundaries[1:], device=images.device), right=True)
        elif variant == "random":
            if generator is None:
                raise ValueError("Random routing needs an explicit generator")
            selected = torch.randint(self.bank.num_experts, (len(images),), generator=generator).to(images.device)
        else:
            raise ValueError("Unknown D routing variant: " + variant)
        for expert in selected.unique().tolist():
            indices = (selected == expert).nonzero(as_tuple=True)[0]
            self.bank.set_active(expert)
            local = self.bank.modules["heads"][expert](self._network(images.index_select(0, indices)))
            low, high = self.boundaries[expert:expert + 2]
            scores[indices, low:high] = local
        return scores, selected

    def _eval_cnn(self, loader):
        self._inference_timer = BatchTimer(self._device)
        timer = self._inference_timer
        generator = torch.Generator().manual_seed(int(self.args["seed"]) + self._cur_task)
        predictions, truths, ids, routing = [], [], [], []
        for indices, images, targets in loader:
            started = timer.start()
            scores, experts = self.predict_scores(images.to(self._device), variant=self.variant, targets=targets, generator=generator)
            values, predicted = scores.topk(min(self.topk, self._total_classes), dim=1)
            predicted = predicted.masked_fill(~torch.isfinite(values), -1)
            if predicted.shape[1] < self.topk:
                predicted = F.pad(predicted, (0, self.topk - predicted.shape[1]), value=-1)
            timer.stop(started, len(images))
            predictions.append(predicted.cpu().numpy())
            truths.append(targets.numpy())
            ids.append(indices.numpy())
            routing.append(experts.cpu().numpy())
        predicted, true = np.concatenate(predictions), np.concatenate(truths)
        self.last_evaluation = {"indices": np.concatenate(ids), "predictions": predicted,
                                "targets": true, "experts": np.concatenate(routing)}
        digest = hashlib.sha256()
        for name, value in sorted(self.last_evaluation.items()):
            digest.update(name.encode() + b'\0')
            digest.update(np.asarray(value, dtype="<i8").tobytes())
        self.last_prediction_sha256 = digest.hexdigest()
        self.last_evaluation_count = len(true)
        return predicted, true

    def after_task(self):
        self._known_classes = self._total_classes
        self._network.requires_grad_(False)

    def save_checkpoint(self, filename):
        state = {"format_version": 1, "bank": self.bank.bank_state_dict(),
                 "router": self.router.state_dict(), "boundaries": list(self.boundaries),
                 "class_order": self.class_order, "task": self._cur_task,
                 "base_identity": self.base_identity,
                 "protocol": {key: self.args[key] for key in PROTOCOL_KEYS},
                 "router_indices": self.router_indices}
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, path)

    def load_checkpoint(self, filename):
        if self.bank.num_experts:
            raise RuntimeError("Strict reload requires a fresh empty learner")
        state = torch.load(filename, map_location="cpu")
        if set(state) != CHECKPOINT_KEYS or state["format_version"] != 1:
            raise RuntimeError("Invalid D checkpoint schema")
        if state["base_identity"] != self.base_identity:
            raise RuntimeError("Frozen pretrained base identity differs")
        if state["protocol"] != {key: self.args[key] for key in PROTOCOL_KEYS}:
            raise RuntimeError("Checkpoint protocol differs")
        task = state["task"]
        bounds = state["boundaries"]
        if type(task) is not int or task < 0 or len(bounds) != task + 2 or bounds[0] != 0 or any(type(n) is not int for n in bounds) or any(a >= b for a, b in zip(bounds, bounds[1:])):
            raise RuntimeError("Invalid D class boundaries")
        order = state["class_order"]
        if not isinstance(order, list) or sorted(order) != list(range(len(order))) or bounds[-1] > len(order):
            raise RuntimeError("Invalid checkpoint class order")
        if state["bank"]["num_experts"] != task + 1:
            raise RuntimeError("Bank count does not match class boundaries")
        saved_router = state["router"]
        if set(saved_router) != ROUTER_KEYS or any(saved_router[key] != value for key, value in {"feature_dim": 768, "memory_per_task": 128, "ridge": 1.0, "modality": "joint", "modality_slices": None, "seed": int(self.args["seed"]), "num_experts": task + 1, "per_task_limit": None}.items()):
            raise RuntimeError("Invalid D router contract")
        if [label for _, label in saved_router["memory"]] != list(range(task + 1)):
            raise RuntimeError("Router must contain one sample per task")
        if len(state["router_indices"]) != task + 1 or any(len(indices) != len(features) or len(set(indices)) != len(indices) or any(type(i) is not int or i < 0 for i in indices) for indices, (features, _) in zip(state["router_indices"], saved_router["memory"])):
            raise RuntimeError("Invalid router sample indices")
        self.boundaries = bounds
        # PyTorch's strict load checks names/shapes but silently casts dtypes.
        # A strict bank round trip must not accept that lossy conversion.
        tensors = list(state["bank"]["modules"].values())
        for projection in state["bank"]["projections"].values():
            tensors.extend(projection["state"].values())
        dtype = self._network.cls_token.dtype
        if any(not isinstance(value, torch.Tensor) or value.dtype != dtype or not torch.isfinite(value).all() for value in tensors):
            raise RuntimeError("Bank tensors must be finite and match the backbone dtype")
        if any(features.dtype != torch.float32 for features, _ in saved_router["memory"]):
            raise RuntimeError("Router memory must preserve float32 CLS features")
        self.bank.load_bank_state_dict(state["bank"], strict=True)
        self._network.to(self._device)
        self.router = RidgeRouter.from_state_dict(saved_router, device=self._device)
        self.class_order = order
        self.router_indices = state["router_indices"]
        self._cur_task = task
        # eval_task runs before after_task in the native trainer; preserve old/new.
        self._known_classes, self._total_classes = bounds[-2:]
        self._network.requires_grad_(False)
        self._network.eval()

    @classmethod
    def from_checkpoint(cls, args, filename, data_manager):
        learner = cls(args)
        learner.load_checkpoint(filename)
        learner.set_test_data(data_manager)
        return learner
