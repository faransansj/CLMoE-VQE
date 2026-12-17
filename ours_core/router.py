"""Task-balanced ridge routing over a bounded memory of frozen features.

Task labels are used only when observing training data. Inference consumes
features alone. Memory stores full feature vectors so the same exemplars can
be refitted with joint, image-only, or question-only routing.
"""

import math
from collections.abc import Mapping
from numbers import Integral, Real

import torch


class RidgeRouter:
    """Centered ridge classifier with deterministic, per-task exemplar memory.

    ``modality_slices`` maps modality names to half-open ``(start, stop)``
    column ranges. Image/question routing requires its corresponding range;
    joint routing uses all ``feature_dim`` columns. Each ``observe`` call
    appends one task sample. Call ``fit`` after observation before predicting.
    """

    def __init__(
        self,
        feature_dim,
        memory_per_task,
        ridge=1.0,
        modality="joint",
        modality_slices=None,
        seed=17,
    ):
        self._positive_integer(feature_dim, "feature_dim")
        self._positive_integer(memory_per_task, "memory_per_task")
        if not isinstance(ridge, Real) or not math.isfinite(ridge) or ridge <= 0:
            raise ValueError("ridge must be finite and positive")
        if modality not in ("joint", "image", "question"):
            raise ValueError("modality must be joint, image, or question")
        self._integer(seed, "seed")
        if modality_slices is not None and not isinstance(modality_slices, Mapping):
            raise ValueError("modality_slices must be a mapping or None")
        slices = None if modality_slices is None else {}
        for name, bounds in (modality_slices or {}).items():
            if name not in ("image", "question"):
                raise ValueError("modality_slices keys must be image or question")
            if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
                raise ValueError("modality slices must be (start, stop) pairs")
            start, stop = bounds
            self._integer(start, "slice start")
            self._integer(stop, "slice stop")
            if not 0 <= start < stop <= feature_dim:
                raise ValueError("modality slice lies outside feature_dim")
            slices[name] = (int(start), int(stop))
        if modality != "joint" and (slices is None or modality not in slices):
            raise ValueError("selected modality requires an explicit modality slice")
        self.feature_dim = int(feature_dim)
        self.memory_per_task = int(memory_per_task)
        self.ridge = float(ridge)
        self.modality = modality
        self.modality_slices = slices
        self.seed = int(seed)
        self.memory = []
        self.weight = None
        self.center = None
        self.prior = None
        self.num_experts = 0
        self.per_task_limit = None

    @staticmethod
    def _integer(value, name):
        if not isinstance(value, Integral) or isinstance(value, bool):
            raise ValueError(f"{name} must be an integer")

    @classmethod
    def _positive_integer(cls, value, name):
        cls._integer(value, name)
        if value < 1:
            raise ValueError(f"{name} must be positive")

    def _features(self, features):
        if (
            not isinstance(features, torch.Tensor)
            or features.ndim != 2
            or features.shape[1] != self.feature_dim
            or features.is_complex()
            or not torch.isfinite(features).all()
        ):
            raise ValueError(f"Expected finite real features [N,{self.feature_dim}]")
        if self.modality != "joint":
            start, stop = self.modality_slices[self.modality]
            features = features[:, start:stop]
        features = features.float()
        if not torch.isfinite(features).all():
            raise ValueError("Features must remain finite in float32")
        return features

    @torch.no_grad()
    def observe(self, features, task, *, seed=None):
        """Append a detached CPU sample and invalidate any previous fit.

        The entire sample is permuted, even when it fits within the memory
        budget, so each prefix is a random subset for memory sweeps. An
        explicit seed isolates sampling from observation order; otherwise the
        reference router's ``self.seed + 1009 * observation_index`` is used.
        ``task`` is the zero-based expert label for this training task.
        """
        self._integer(task, "task")
        if task < 0:
            raise ValueError("task must be nonnegative")
        self._features(features)
        if len(features) == 0:
            raise ValueError("Cannot observe an empty feature set")
        sampling_seed = self.seed + 1009 * len(self.memory) if seed is None else seed
        self._integer(sampling_seed, "seed")
        generator = torch.Generator(device="cpu").manual_seed(int(sampling_seed))
        indices = torch.randperm(len(features), generator=generator)[:self.memory_per_task]
        sample = features.detach().index_select(0, indices.to(features.device)).cpu()
        self.memory.append((sample, int(task)))
        self.weight = self.center = self.prior = None
        self.num_experts = 0
        self.per_task_limit = None

    @torch.no_grad()
    def fit(self, num_experts, device, per_task_limit=None):
        """Fit task-balanced, centered ridge on stored random prefixes.

        Every observed task receives equal total weight; weights are scaled
        to sum to the number of retained examples, as in the reference
        implementation. A limit larger than a task's sample uses it in full.
        The smaller primal/dual system is solved without an explicit inverse.
        """
        self._positive_integer(num_experts, "num_experts")
        if per_task_limit is not None:
            self._positive_integer(per_task_limit, "per_task_limit")
        if not self.memory:
            raise ValueError("Router needs observed training features")
        samples = []
        labels = []
        weights = []
        for features, task in self.memory:
            self._integer(task, "task")
            if not 0 <= task < num_experts:
                raise ValueError("Observed task lies outside num_experts")
            features = self._features(features)
            if per_task_limit is not None:
                features = features[:per_task_limit]
            count = len(features)
            if count == 0:
                raise ValueError("Observed task has no training features")
            samples.append(features.to(device=device))
            labels.append(torch.full((count,), task, dtype=torch.long, device=device))
            weights.append(torch.full((count,), 1.0 / count, device=device, dtype=torch.float32))
        x = torch.cat(samples)
        y = torch.nn.functional.one_hot(torch.cat(labels), num_classes=num_experts).float()
        sample_weights = torch.cat(weights)
        sample_weights *= len(sample_weights) / sample_weights.sum()
        center = (x * sample_weights[:, None]).sum(0) / sample_weights.sum()
        prior = (y * sample_weights[:, None]).sum(0) / sample_weights.sum()
        sqrt_weights = sample_weights.sqrt()[:, None]
        x = (x - center) * sqrt_weights
        y = (y - prior) * sqrt_weights
        if x.shape[0] < x.shape[1]:
            gram = x @ x.T
            gram.diagonal().add_(self.ridge)
            weight = x.T @ torch.linalg.solve(gram, y)
        else:
            gram = x.T @ x
            gram.diagonal().add_(self.ridge)
            weight = torch.linalg.solve(gram, x.T @ y)
        self.center = center
        self.prior = prior
        self.weight = weight
        self.num_experts = int(num_experts)
        self.per_task_limit = None if per_task_limit is None else int(per_task_limit)

    @torch.no_grad()
    def predict(self, features):
        """Return hard top-1 expert indices (int64) on the input device."""
        x = self._features(features)
        if self.weight is None:
            raise ValueError("Router has not been fitted")
        scores = (x - self.center.to(x.device)) @ self.weight.to(x.device)
        scores += self.prior.to(x.device)
        return scores.argmax(dim=-1)

    def state_dict(self):
        """Snapshot configuration and CPU memory; coefficients are refitted."""
        return {
            "feature_dim": self.feature_dim,
            "memory_per_task": self.memory_per_task,
            "ridge": self.ridge,
            "modality": self.modality,
            "modality_slices": None if self.modality_slices is None else dict(self.modality_slices),
            "seed": self.seed,
            "memory": [(features.detach().cpu().clone(), task) for features, task in self.memory],
            "num_experts": self.num_experts,
            "per_task_limit": self.per_task_limit,
        }

    @classmethod
    def from_state_dict(cls, state, device="cpu"):
        """Restore independent CPU memory and refit a previously fitted state.

        Unfitted states remain unfitted. The last prefix limit is retained so
        a memory-sweep checkpoint restores the same fitted classifier.
        """
        router = cls(**{
            key: state[key]
            for key in (
                "feature_dim", "memory_per_task", "ridge", "modality",
                "modality_slices", "seed",
            )
        })
        num_experts = state["num_experts"]
        router._integer(num_experts, "num_experts")
        if num_experts < 0:
            raise ValueError("num_experts must be nonnegative")
        for features, task in state["memory"]:
            router._features(features)
            router._integer(task, "task")
            if task < 0 or not 0 < len(features) <= router.memory_per_task:
                raise ValueError("Invalid stored task sample")
            router.memory.append((features.detach().cpu().clone(), int(task)))
        if num_experts:
            router.fit(num_experts, device, per_task_limit=state.get("per_task_limit"))
        return router

    def memory_bytes(self):
        """Count feature storage plus one int64 task label per observation."""
        return sum(features.numel() * features.element_size() + 8 for features, _ in self.memory)
