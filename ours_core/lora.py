"""Expandable frozen-base LoRA and checkpoint-only expert state.

Attach before constructing an optimizer. Rebuild the optimizer after expansion or
loading. Callers keep the frozen backbone in eval mode (autograd stays enabled).
Registered module factories own initialization/copy policy and active dispatch.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRABankLinear(nn.Module):
    def __init__(self, base: nn.Linear, rank=8, alpha=16):
        super().__init__()
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ValueError("rank must be a positive integer")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        self.base = base.requires_grad_(False)
        self.rank = rank
        self.alpha = float(alpha)
        self.A = nn.ParameterList()
        self.B = nn.ParameterList()
        self.mode = "off"
        self.active = None
        self.init_stream = None

    def add_expert(self):
        return self._append_expert(self.rank)

    def _append_expert(self, rank, warm_rows=0):
        for parameter in (*self.A, *self.B):
            parameter.requires_grad_(False)
            parameter.grad = None
        a = nn.Parameter(self.base.weight.new_empty(rank, self.base.in_features))
        if warm_rows < rank:
            generator = None
            if self.init_stream is not None:
                generator = torch.Generator(device=a.device)
                generator.manual_seed((torch.initial_seed() + self.init_stream * 0x9E3779B1 + len(self.A)) % 2**64)
            nn.init.kaiming_uniform_(a[warm_rows:], a=math.sqrt(5), generator=generator)
        self.A.append(a)
        self.B.append(nn.Parameter(self.base.weight.new_zeros(self.base.out_features, rank)))
        return len(self.A) - 1

    def forward(self, x):
        result = self.base(x)
        if self.mode == "off":
            return result
        if self.mode == "single":
            if self.active is None or not 0 <= self.active < len(self.A):
                raise ValueError("invalid active expert")
            return result + (self.alpha / self.rank) * F.linear(F.linear(x, self.A[self.active]), self.B[self.active])
        if self.mode == "uniform" and len(self.A):
            delta = F.linear(F.linear(x, self.A[0]), self.B[0])
            for index in range(1, len(self.A)):
                delta = delta + F.linear(F.linear(x, self.A[index]), self.B[index])
            return result + (self.alpha / (self.rank * len(self.A))) * delta
        raise ValueError("invalid or empty LoRA mode")


class ExpertBank:
    """Non-owning coordinator; parameters are registered once on the model.

    ``modules[name][expert]`` exposes per-expert modules to backbone-specific
    dispatchers. Uniform dispatch of such modules is backbone-specific, not an
    average of module weights. Checkpoints never include the frozen backbone.
    """

    def __init__(self):
        self.model = None
        self.projections = {}
        self.modules = nn.ModuleDict()
        self.factories = {}
        self.active = None
        self.mode = "off"

    def attach(self, model, predicate, rank=8, alpha=16):
        if self.model is not None:
            raise ValueError("bank already attached")
        targets = [(name, module) for name, module in model.named_modules()
                   if name and isinstance(module, nn.Linear) and predicate(name, module)]
        if not targets:
            raise ValueError("no LoRA targets")
        if any(isinstance(module, LoRABankLinear) for module in model.modules()):
            raise ValueError("model already has an expert bank")
        model.requires_grad_(False)
        self.model = model
        for name, base in targets:
            parent_name, _, leaf = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            projection = LoRABankLinear(base, rank, alpha)
            setattr(parent, leaf, projection)
            self.projections[name] = projection
        next(iter(self.projections.values())).add_module("_ours_module_banks", self.modules)
        return list(self.projections)

    @property
    def num_experts(self):
        return len(next(iter(self.projections.values())).A) if self.projections else 0

    def register_module_bank(self, name, factory):
        if self.model is None or self.num_experts:
            raise ValueError("register module banks after attach and before expansion")
        if not name or "." in name or name in self.modules:
            raise ValueError("invalid or duplicate module bank name")
        self.modules[name] = nn.ModuleList()
        self.factories[name] = factory

    def _check_expert(self, expert):
        if isinstance(expert, bool) or not isinstance(expert, int) or not 0 <= expert < self.num_experts:
            raise ValueError("invalid expert index")

    def add_expert(self):
        if self.model is None:
            raise ValueError("attach the bank first")
        index = self.num_experts
        for name, factory in self.factories.items():
            self.modules[name].append(factory(index))
        for projection in self.projections.values():
            projection.add_expert()
        self.freeze_all_but_newest()
        self.set_active(index)
        return index

    def set_active(self, expert):
        if expert is not None:
            self._check_expert(expert)
        self.active = expert
        self.mode = "off" if expert is None else "single"
        for projection in self.projections.values():
            projection.active = expert
            projection.mode = self.mode

    def set_uniform(self):
        if not self.num_experts:
            raise ValueError("no experts")
        self.active = None
        self.mode = "uniform"
        for projection in self.projections.values():
            projection.active = None
            projection.mode = "uniform"

    def _expert_parameters(self, expert):
        self._check_expert(expert)
        for projection in self.projections.values():
            yield projection.A[expert]
            yield projection.B[expert]
        for modules in self.modules.values():
            yield from modules[expert].parameters()

    def freeze_all_but_newest(self):
        if self.model is None:
            raise ValueError("attach the bank first")
        self.model.requires_grad_(False)
        for parameter in self.model.parameters():
            parameter.grad = None
        if self.num_experts:
            for parameter in self._expert_parameters(self.num_experts - 1):
                parameter.requires_grad_(True)

    def trainable_parameters(self):
        if self.model is None:
            return iter(())
        return (parameter for parameter in self.model.parameters() if parameter.requires_grad)

    def expert_parameter_count(self, expert):
        return sum(parameter.numel() for parameter in self._expert_parameters(expert))

    def bank_state_dict(self):
        return {"num_experts": self.num_experts,
                "projections": {name: {"rank": projection.rank, "alpha": projection.alpha,
                                       "state": {**{"A." + key: value.detach().clone() for key, value in projection.A.state_dict().items()},
                                                 **{"B." + key: value.detach().clone() for key, value in projection.B.state_dict().items()}}}
                                for name, projection in self.projections.items()},
                "modules": {key: value.detach().clone() for key, value in self.modules.state_dict().items()}}

    def load_bank_state_dict(self, state, strict=True):
        if strict and set(state) != {"num_experts", "projections", "modules"}:
            raise RuntimeError("invalid expert bank checkpoint keys")
        count = state["num_experts"]
        if isinstance(count, bool) or not isinstance(count, int) or count < self.num_experts:
            raise RuntimeError("invalid expert count or shrinking bank")
        if strict and set(state["projections"]) != set(self.projections):
            raise RuntimeError("expert bank projection keys differ")
        for name, projection in self.projections.items():
            if name not in state["projections"]:
                continue
            saved = state["projections"][name]
            if saved["rank"] != projection.rank or saved["alpha"] != projection.alpha:
                raise RuntimeError("LoRA configuration differs: " + name)
        while self.num_experts < count:
            self.add_expert()
        for name, projection in self.projections.items():
            if name not in state["projections"]:
                continue
            saved = state["projections"][name]["state"]
            expected = {f"{kind}.{index}" for kind in ("A", "B") for index in range(count)}
            if strict and set(saved) != expected:
                raise RuntimeError("LoRA tensor keys differ: " + name)
            if any(key.startswith("base.") for key in saved):
                raise RuntimeError("checkpoint contains frozen backbone weights")
            for kind in ("A", "B"):
                tensors = {key[2:]: value for key, value in saved.items() if key.startswith(kind + ".")}
                getattr(projection, kind).load_state_dict(tensors, strict=strict)
        self.modules.load_state_dict(state["modules"], strict=strict)
        self.freeze_all_but_newest()
        self.set_active(count - 1 if count else None)
