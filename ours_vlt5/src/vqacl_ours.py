"""Ours under the native VQACL standard VQAv2 protocol."""
import vqacl_tv as native
from ours_trainer import OursTrainerMixin, build_trainer as _build_trainer, entrypoint


class OursTrainer(OursTrainerMixin, native.Trainer):
    native = native


def build_trainer(args, ours_args, train=False):
    return _build_trainer(OursTrainer, native, args, ours_args, train=train)


def main():
    return entrypoint(OursTrainer, native, build_trainer)


if __name__ == '__main__':
    main()
