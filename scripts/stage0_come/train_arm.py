"""Run one preregistered NExT-QA standard arm. Never instantiate a native test dataset."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
ART = REPO / 'artifacts/yonsei-dc1'
READINESS = ART / 'scot-remaining/nextqa-readiness-2692481.json'
GATE = ART / 'come-router-gate-3075311'
# Complete seed-10 native state, including random visual projections, resized rows and tied weights;
# from matched-baseline-lr1e3-20261127/scot/run-2929614/initialization-proof.json.
INITIAL_STATE = '8c1d35affbcd4968ea14de34026094f8e1d8eabd73f195a5072f00c072fed5f5'
sys.path.insert(0, str(REPO))

from scripts.stage0_come import native_gate_inputs
from scripts.stage0_come.router_gate import STANDARDS, require


def load_gate():
    verdict_path = GATE / 'verdict.json'
    native_gate_inputs._verify(verdict_path, '1d496b11e22e8c4ad90a0b9a535ceaba2107e989c4803f90b17c7342ce862d38')
    verdict = json.loads(verdict_path.read_bytes())
    require(verdict['passed'] and verdict['router_for_all_s0_arms'] == 'embedding', 'Expected sealed embedding-router decision')
    receipt = GATE / 'nextqa.json'
    sha = verdict['datasets']['nextqa']['receipt_sha256']
    native_gate_inputs._verify(receipt, sha)
    # Only memory IDs flow into the router; validation labels/predictions from the gate never do.
    parts = json.loads(receipt.read_bytes())['parts']
    return {task: parts[task]['memory_ids'] for task in STANDARDS['nextqa'][-1]}, sha


def state_sha(model):
    """DC1 state_digest encoding (nonduplicated host reads for shared embeddings)."""
    digest = hashlib.sha256()
    seen = {}
    for name, value in sorted(model.state_dict().items()):
        key = (value.data_ptr(), value.dtype, tuple(value.shape), value.stride())
        if key not in seen:
            seen[key] = hashlib.sha256(memoryview(value.detach().cpu().contiguous().numpy()).cast('B')).hexdigest()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape), seen[key]], separators=(',', ':')).encode())
    return digest.hexdigest()


def authenticate(assets, *, dc=False):
    _, ready = native_gate_inputs._readiness(READINESS, 'nextqa')
    root = assets / ('sources/public' if dc else 'sources/nextqa')
    if dc:
        require(root == Path(ready['sources']['public']['code']), 'Expected pinned DC native checkout')
    else:
        require((root / 'datasets').resolve(strict=True) == assets / 'datasets' and
                (root / 'models/t5-base').resolve(strict=True) == assets / 'model', 'Native asset bindings differ')
    nltk_root = assets / ('nltk_data' if dc else 'resources/nltk')
    code, inputs = native_gate_inputs._authenticate(root, ready, 'VL-T5/nextqa', 'nextqa_data', 'vqa_model_nextqa', 'Question_type_nextqa')
    # Bind the scoring annotations and native NLTK dictionaries as well. Never open test data.
    for path, spec in ready['inputs'].items():
        if '/nltk_data/' in path:
            name = path.split('/nltk_data/', 1)[1]
            target = nltk_root / name
        elif path.endswith('/datasets/nextqa/val.csv'):
            name = 'nextqa/val.csv'
            target = assets / 'datasets' / name
        else:
            continue
        native_gate_inputs._verify(target, spec['sha256'])
        inputs[name] = spec['sha256']
    for name, sha in ready['sources']['public']['files_sha256'].items():
        if name.startswith('VL-T5/nextqa/nltk_data/') and name.endswith('.zip'):
            native_gate_inputs._verify(root / name, sha)
            code[name] = sha
    return root, ready, dict(native_files_sha256=code, input_files_sha256=inputs, model_files_sha256=ready['model_files_sha256'])


def native_runtime(root, assets, output):
    import nltk
    # Import the checkout's ours_core before adding the native checkout's homonymous package.
    from ours_core.router import RidgeRouter  # noqa: F401
    sys.path[:0] = [str(root / 'VL-T5/nextqa'), str(root)]
    import nextqa_data as data
    from param import parse_args
    from trainer_base import TrainerBase
    from vqa_model_nextqa import VLT5VQA
    nltk.data.path[:] = [os.environ['NLTK_DATA'], str(data.NLTK_ROOT)]
    argv = sys.argv
    try:
        sys.argv = [argv[0]]
        args = parse_args(backbone=str(root / 'models/t5-base'), seed=10, gpu=0, optim='adamw',
                          output=str(output), lr=.001, warmup_ratio=.1, clip_grad_norm=5., epochs=3,
                          batch_size=80, valid_batch_size=100, num_workers=4, fp16=True, valid='val',
                          comp_cate='G5', ifseed=True, proto_beta=.5, proto_alpha=.3, m_size=0)
    finally:
        sys.argv = argv
    # Do not call native.Trainer.__init__: it unconditionally opens VQADataset('test').
    factory = TrainerBase(args, train=False)
    config = factory.create_config()
    tokenizer = factory.create_tokenizer()
    model = factory.create_model(VLT5VQA, config)
    model.resize_token_embeddings(tokenizer.vocab_size)
    model.tokenizer = tokenizer
    require(state_sha(model) == INITIAL_STATE, 'Initial whole-model state differs from certified seed-10 NExT-QA')
    gen = model.generation_config
    require(not config.classifier and not gen.do_sample and gen.num_beams == 1 and gen.max_length == 20 and gen.eos_token_id == 1,
            'Native greedy generation contract changed')
    return model, args, data


def native_session(assets, output, *, dc):
    """Bind training and checkpoint diagnostics to the same verified native runtime."""
    sys.dont_write_bytecode = True
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                      HF_DATASETS_OFFLINE='1', WANDB_MODE='disabled',
                      NLTK_DATA=str(assets / ('nltk_data' if dc else 'resources/nltk')))
    import torch
    import transformers
    require(torch.__version__ == '2.2.2+cu121' and transformers.__version__ == '4.30.2', 'Native pinned runtime required')
    if dc:
        require(os.environ.get('SLURM_JOB_ID') and os.environ.get('SLURM_JOB_PARTITION') == 'base_suma_rtx3090',
                'Expected a Yonsei base_suma_rtx3090 allocation')
    gpu = 'NVIDIA GeForce RTX 3090' if dc else 'NVIDIA L40S'
    require(os.environ.get('WORLD_SIZE', '1') == '1' and torch.cuda.device_count() == 1 and
            torch.cuda.get_device_name(0) == gpu and torch.cuda.is_bf16_supported(), f'One assigned BF16 {gpu} required')
    # Do not let the legacy loose module mask the checkout's ours_vlt5 package.
    sys.path[:] = [p for p in sys.path if Path(p).resolve() != REPO / 'ours_vlt5/src']
    from ours_vlt5.src.come_trainer import NativeStream
    memory_ids, gate_sha = load_gate()
    root, ready, provenance = authenticate(assets, dc=dc)
    torch.backends.cudnn.benchmark = True
    torch.cuda.set_device(0)
    model, args, data = native_runtime(root, assets, output)
    model.to('cuda:0').eval()
    stream = NativeStream(data, args, ready, memory_ids)
    provenance.update(memory_receipt_sha256=gate_sha, base_state_sha256=INITIAL_STATE, gpu_model=gpu,
                      gpu_uuid=None if dc else os.environ.get('CUDA_VISIBLE_DEVICES'), slurm_job=os.getenv('SLURM_JOB_ID'),
                      generation=model.generation_config.to_dict(), tasks=list(stream.tasks), torch=torch.__version__,
                      transformers=transformers.__version__, dataset='nextqa-standard', eval_split='val', seed=10,
                      rank=8, alpha=16, eval_batch_size=100)
    return model, stream, provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    from scripts.stage0_come.scoring import (ANSWER_PAIRS, ANSWER_STUDIES, JOINT, LAYER_STAGES_SHA,
                                             MEAN_STAGES_SHA, POLICIES, REFITS, STABLE_STAGES_SHA)
    from scripts.stage0_come.expansion_study import ARMS, components, settings
    parser.add_argument('--arm', choices=[*(f'S0-{i}' for i in range(9)), *POLICIES, *REFITS, *ANSWER_PAIRS, *ANSWER_STUDIES, *ARMS],
                        required=True)
    parser.add_argument('--assets', type=Path, required=True, help='Pinned NExT-QA inputs (read only)')
    parser.add_argument('--dc', action='store_true', help='Separate matched RTX 3090 run under Yonsei SLURM')
    parser.add_argument('--output', type=Path, required=True, help='Fresh arm directory')
    parser.add_argument('--source', type=Path, help='S0-3 for S0-4, S0-1 for refits, S0-14 for S0-22, S0-23 for S0-28/29, else S0-8')
    parser.add_argument('--answer-base', type=Path, help='Sealed S0-18 baseline for S0-19 through S0-30')
    parser.add_argument('--mean-output', type=Path, help='Second output from the same training run (S0-17/18)')
    opts = parser.parse_args(argv)
    policy = POLICIES.get(opts.arm)
    refit = opts.arm in ('S0-8', *REFITS)
    mean_arm = ANSWER_PAIRS.get(opts.arm)
    study = opts.arm in ANSWER_STUDIES
    expansion = opts.arm in ARMS
    if (study or expansion) != bool(opts.answer_base):
        parser.error('--answer-base is required only for S0-19 through S0-30')
    if (opts.arm == 'S0-4' or refit or bool(policy) or bool(mean_arm) or study or expansion) != bool(opts.source):
        parser.error('--source is required only for checkpoint-based arms')
    if bool(mean_arm) != bool(opts.mean_output):
        parser.error('--mean-output is required only for S0-8R and S0-16')
    assets = opts.assets.resolve(strict=True)
    output = opts.output.resolve()
    require(not output.is_relative_to(assets), 'Refusing output inside sealed payload')
    if mean_arm:
        mean_output = opts.mean_output.resolve()
        require(output.name == opts.arm and mean_output == output.with_name(mean_arm),
                'Use the registered adjacent arm directories for both outputs')
        require(not mean_output.exists(), 'Mean output already exists')
    output.mkdir(parents=True, exist_ok=False)
    if mean_arm:
        mean_output.mkdir()
    model, stream, provenance = native_session(assets, output, dc=opts.dc)
    from ours_vlt5.src import adaptive_come
    from ours_vlt5.src.come_trainer import ComeTrainer
    from ours_vlt5.src.come_vlt5 import attach_come
    gate_sha = provenance['memory_receipt_sha256']
    native_parameters = sum(p.numel() for p in model.parameters())
    native_buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    adaptive = opts.arm in adaptive_come.ARMS
    parts = components(opts.arm, output.parent, opts.answer_base) if expansion else ()
    bank_arm = 'S0-1' if refit or policy or mean_arm or study or expansion else 'S0-3' if adaptive else opts.arm
    bank = attach_come(model, bank_arm, answer_head=opts.arm == 'S0-16' or study or expansion,
                       temporal='S0-25' in parts or 'S0-30' in parts, selective='S0-30' in parts)
    provenance.update(arm=opts.arm, router='embedding', batch_size=80, train_epochs=3, refit_epochs=1,
                      warmup_ratio=.1, lr=.001, clip_grad_norm=5., replay_examples=0)
    if adaptive or refit:
        provenance.update(router='embedding+utility', joint=opts.arm in ('S0-6', 'S0-7', *JOINT),
                          stability=opts.arm == 'S0-7' or refit, ridge_temperature=.1, teacher_temperature=.5,
                          top_k=2, utility_hidden=128)
    if refit:
        provenance.update(source_arm='S0-1', train_epochs=0, frozen_bank=opts.arm not in JOINT,
                          routed_answer_loss=True)
    if opts.arm in REFITS:
        provenance.update(treatment=REFITS[opts.arm])
    if policy:
        provenance.update(source_arm='S0-8', source_stages_sha256=STABLE_STAGES_SHA, router='embedding+utility',
                          policy=policy, train_epochs=0, refit_epochs=0, frozen_bank=True, frozen_router=True,
                          ridge_temperature=.1, utility_hidden=128)
    if mean_arm:
        provenance.update(source_arm='S0-8', source_stages_sha256=STABLE_STAGES_SHA, router='embedding+utility',
                          frozen_router=True, refit_epochs=0, top_k=2, utility_hidden=128, ridge_temperature=.1,
                          trajectory=opts.arm, mean_groups=0, answer_head=opts.arm == 'S0-16',
                          vocabulary=model.shared.num_embeddings)
        with (mean_output / 'setup.json').open('x') as f:
            json.dump(dict(provenance, arm=mean_arm, mean_groups=5), f, indent=2, allow_nan=False)
    if expansion:
        provenance.update(settings(parts), vocabulary=model.shared.num_embeddings)
    if study:
        layered = opts.arm == 'S0-22'
        provenance.update(source_arm='S0-14' if layered else 'S0-8', answer_base_sha256=MEAN_STAGES_SHA,
                          source_stages_sha256=LAYER_STAGES_SHA if layered else STABLE_STAGES_SHA,
                          frozen_router=True, frozen_bank=layered, router='embedding+utility', top_k=2,
                          utility_hidden=128, ridge_temperature=.1, train_epochs=0 if layered else 3,
                          refit_epochs=0, mean_groups=5, answer_head=True, vocabulary=model.shared.num_embeddings,
                          treatment=ANSWER_STUDIES[opts.arm])
        if opts.arm == 'S0-20':
            provenance.update(rank=[4, 8, 12], alpha=[8, 16, 24])
        if opts.arm == 'S0-21':
            provenance.update(distillation_temperature=2., distillation_weight=.25)
    with (output / 'setup.json').open('x') as f:
        json.dump(provenance, f, indent=2, allow_nan=False)
    trainer = ComeTrainer('S0-8' if policy else opts.arm, model, bank, stream, output, INITIAL_STATE, gate_sha)
    if expansion:
        from ours_vlt5.src.expansion_study import run_expansion
        run_expansion(trainer, opts.source.resolve(strict=True), opts.answer_base.resolve(strict=True), parts)
    elif study:
        trainer.study_answers(opts.source.resolve(strict=True), opts.answer_base.resolve(strict=True))
    elif mean_arm:
        trainer.train_answer_pair(opts.source.resolve(strict=True), mean_output)
    elif policy:
        trainer.evaluate_policy(opts.source.resolve(strict=True), policy)
    elif refit:
        trainer.fit_stable_router(opts.source.resolve(strict=True))
    elif opts.source:
        trainer.evaluate_soft(opts.source.resolve(strict=True))
    else:
        trainer.train(native_parameters, native_buffer_bytes)


if __name__ == '__main__':
    main()
