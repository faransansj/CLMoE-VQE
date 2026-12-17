"""Ours under native NExT-QA standard/composition protocols and WUPS."""
from pathlib import Path
import sys

# Keep nextqa ahead of src: param, trainer_base and modeling_t5 differ.
_shared_source = str(Path(__file__).resolve().parents[1] / 'src')
if _shared_source not in sys.path:
    sys.path.insert(1, _shared_source)

import nextqa_tv as native
from ours_trainer import OursTrainerMixin, build_trainer as _build_trainer, entrypoint


class OursTrainer(OursTrainerMixin, native.Trainer):
    native = native
    is_nextqa = True


def build_trainer(args, ours_args, train=False):
    return _build_trainer(OursTrainer, native, args, ours_args, train=train)


def main():
    return entrypoint(OursTrainer, native, build_trainer)


if __name__ == '__main__':
    main()
