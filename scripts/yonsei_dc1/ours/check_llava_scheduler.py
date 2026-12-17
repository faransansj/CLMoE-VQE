#!/usr/bin/env python3
"""CPU diagnostic: actual HF Trainer steps versus native DeepSpeed WarmupLR."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--clmoe-config', type=Path)
    parser.add_argument('--smolora-config', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo))
    import torch
    import transformers
    import deepspeed
    from deepspeed.runtime.lr_schedules import WarmupLR
    from transformers import BertConfig, BertForSequenceClassification, Trainer, TrainerCallback, TrainingArguments
    from transformers.deepspeed import HfTrainerDeepSpeedConfig, unset_hf_deepspeed_config
    from ours_llava.train_ours import _NativeWarmupSchedulerMixin
    torch.set_num_threads(1)

    class SchedulerTrainer(_NativeWarmupSchedulerMixin, Trainer):
        pass

    class Trace(TrainerCallback):
        def __init__(self):
            self.used = []
            self.saved = None

        def on_step_begin(self, args, state, control, optimizer=None, **kwargs):
            self.used.append([group['lr'] for group in optimizer.param_groups])

        def on_step_end(self, args, state, control, optimizer=None, lr_scheduler=None, **kwargs):
            if state.global_step == 3:
                self.saved = (copy.deepcopy(optimizer.state_dict()), copy.deepcopy(lr_scheduler.state_dict()))

    cases = []
    with tempfile.TemporaryDirectory(prefix='ours-native-scheduler-') as temporary:
        for protocol, tree, lr in (('B', 'CL-MoE', 2e-4), ('C', 'SMoLoRA', 1e-4)):
            supplied = args.clmoe_config if protocol == 'B' else args.smolora_config
            config_path = supplied or repo / 'third_party' / tree / 'scripts/zero3_offload.json'
            for steps in (20, 200):
                config = BertConfig(vocab_size=16, hidden_size=8, num_hidden_layers=1,
                                    num_attention_heads=2, intermediate_size=16, num_labels=2,
                                    hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)
                transformers.set_seed(42)
                model = BertForSequenceClassification(config)
                training = TrainingArguments(output_dir=str(Path(temporary) / f'{protocol}-{steps}'),
                    no_cuda=True, per_device_train_batch_size=2, max_steps=steps,
                    learning_rate=lr, warmup_ratio=0.03, lr_scheduler_type='cosine',
                    optim='adamw_torch', report_to=[], save_strategy='no', logging_strategy='no',
                    disable_tqdm=True, seed=42)
                native = HfTrainerDeepSpeedConfig(str(config_path))
                native.trainer_config_process(training)
                native.trainer_config_finalize(training, model, steps)
                native_config = native.config['scheduler']
                # The reference enables a process-global ZeRO flag; ours is plain DDP.
                unset_hf_deepspeed_config()
                if native_config['type'] != 'WarmupLR':
                    raise ValueError('Native scheduler changed')
                reference_optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=lr)
                reference = WarmupLR(reference_optimizer, **native_config['params'])
                expected = []
                for step in range(steps + 3):
                    expected.append(reference_optimizer.param_groups[0]['lr'])
                    reference_optimizer.step()
                    reference.step()
                dataset = [{'input_ids': torch.tensor([1, 2, 3, 4]), 'labels': torch.tensor(i % 2)}
                           for i in range(40)]
                trace = Trace()
                trainer = SchedulerTrainer(model=model, args=training, train_dataset=dataset, callbacks=[trace])
                result = trainer.train()
                assert trainer.state.global_step == steps and math.isfinite(result.training_loss)
                assert len(trace.used) == steps
                assert all(all(value == expected[step] for value in groups)
                           for step, groups in enumerate(trace.used)), 'Trainer/native actual used LR differs'
                assert isinstance(trainer.lr_scheduler, WarmupLR)
                assert trainer.lr_scheduler.last_batch_iteration == steps - 1
                assert trainer.lr_scheduler.warmup_type == 'log'
                assert trainer.lr_scheduler.warmup_num_steps == max(2, math.ceil(steps * 0.03))
                saved_optimizer, saved_scheduler = trace.saved
                resumed_optimizer = torch.optim.AdamW(
                    [{'params': [torch.nn.Parameter(torch.ones(1)) for _ in group['params']]}
                     for group in saved_optimizer['param_groups']], lr=lr)
                resumed = WarmupLR(resumed_optimizer, **native_config['params'])
                resumed_optimizer.load_state_dict(saved_optimizer)
                resumed.load_state_dict(saved_scheduler)
                for step in range(3, steps + 3):
                    assert all(group['lr'] == expected[step] for group in resumed_optimizer.param_groups)
                    resumed_optimizer.step()
                    resumed.step()
                cases.append({'protocol': protocol, 'steps': steps, 'native_config_sha256': sha256(config_path),
                              'resolved_native_scheduler': native_config, 'scheduler_class': type(trainer.lr_scheduler).__name__,
                              'used_lr_by_step': trace.used, 'native_used_lr_by_step': expected[:steps],
                              'first_update_lr': trace.used[0], 'second_update_lr': trace.used[1],
                              'last_update_lr': trace.used[-1], 'scheduler_step_count': steps,
                              'checkpoint_at_update': 3, 'future_lr_after_state_reload_exact': True,
                              'finite_loss': result.training_loss})
    report = {'ok': True, 'diagnostic_only': True, 'torch': torch.__version__,
              'transformers': transformers.__version__, 'deepspeed': deepspeed.__version__,
              'ours_source_sha256': sha256(repo / 'ours_llava/train_ours.py'),
              'cases': cases, 'gpu_ddp_verified': False,
              'condition': 'Real CPU HF Trainer optimizer updates on tiny Bert; not LLaVA quality or GPU smoke. Native first update uses configured max LR; scheduler step0 then sets min LR. This native behavior is retained.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print('NATIVE_WARMUP_TRAINER_PASS: B/C,20/200steps,exact used LR and state reload', flush=True)


if __name__ == '__main__':
    main()
