"""The C1 delta to the sealed expert bank. Import only after native path setup."""
import torch
from torch import nn

from ours_core.lora import ExpertBank


LAYOUT = 'one-fold-local-cw-visual-v1'


class CWSlots(nn.ModuleList):
    """Dispatch logical expert indices to the one physically registered CW slot.

    Native visual dispatch and the sealed warm initializer both index by *task*.
    Iteration, parameters and state_dict still enumerate exactly one module.
    """
    def __init__(self, bank):
        super().__init__()
        self.bank = bank  # the native coordinator is not an nn.Module

    def __getitem__(self, expert):
        self.bank._check_expert(expert)
        return super().__getitem__(0)


class SharedVisualBank(ExpertBank):
    def register_module_bank(self, name, factory):
        super().register_module_bank(name, factory)
        self.modules[name] = CWSlots(self)

    def add_expert(self):
        # CW uses the exact native per-module factories, ordering, initialization
        # and trainability. Later native expansions allocate only LoRA factors.
        index = super().add_expert()
        if index == 0:
            self.factories.clear()
        return index

    def _expert_parameters(self, expert):
        if expert == 0:
            yield from super()._expert_parameters(expert)
            return
        self._check_expert(expert)
        for proj in self.projections.values():
            yield proj.A[expert]
            yield proj.B[expert]

    def bank_state_dict(self):
        return dict(super().bank_state_dict(), visual_layout=LAYOUT)

    def load_bank_state_dict(self, state, strict=True):
        if not strict or state.get('visual_layout') != LAYOUT:
            raise ValueError('Strict reload requires a compact C1 bank, not a historical multi-visual checkpoint')
        super().load_bank_state_dict({k:v for k,v in state.items() if k != 'visual_layout'}, strict=True)
        # The native loader accepts dtype conversion. Require bitwise round-trip,
        # including every A/B and the sole physical visual entry, not just shape.
        if not same_state(self.modules.state_dict(), state['modules']):
            raise ValueError('Shared visual failed exact reload')
        for name, proj in self.projections.items():
            tensors = state['projections'][name]['state']
            for factor in 'AB':
                for i, param in enumerate(getattr(proj, factor)):
                    if not same_state(param, tensors[f'{factor}.{i}']):
                        raise ValueError(f'LoRA failed exact reload: {name}/{factor}/{i}')


def same_state(left, right):
    """Exact structural/tensor comparison independent of torch.save container bytes."""
    if torch.is_tensor(left):
        return (torch.is_tensor(right) and left.dtype == right.dtype and left.shape == right.shape and
                torch.equal(left.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
                            right.detach().cpu().contiguous().reshape(-1).view(torch.uint8)))
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(same_state(v,right[k]) for k,v in left.items())
    if isinstance(left, (tuple, list)):
        return type(left) is type(right) and len(left) == len(right) and all(same_state(v,w) for v,w in zip(left,right))
    return type(left) is type(right) and left == right
