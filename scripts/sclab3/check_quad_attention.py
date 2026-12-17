"""CPU behavioral checks for the paper-based QUAD patch.
Usage: python check_quad_attention.py /path/to/QUAD-with-0001-0002-0003
Uses tiny real VLT5 models, a local tokenizer, and synthetic JSON/HDF5 inputs.
Requires torch, Transformers 4.2.1, scipy, numpy, yaml, and h5py.
No downloads, external dataset, CUDA, or global Transformers modifications.
"""
import copy
import io
from pathlib import Path
import sys

repo = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo / 'VL-T5' / 'src'))
sys.argv = [sys.argv[0], '--model_name', 'distill_t5', '--type_dist', 'paper_acd',
            '--proto_type', 'both', '--memory', '--share_img_input',
            '--same_mem_category', 'random', '--lwf_lambda', '0.1']
import torch
from transformers import T5Config
from vqa_model import VLT5VQA, args

torch.set_num_threads(1)
torch.manual_seed(7)
acd = VLT5VQA._paper_acd_loss
qr = VLT5VQA._paper_qr_loss

# Synthetic probabilities: padded keys and queries cannot contribute to loss.
mask = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool)
teacher_scores = torch.randn(2, 2, 3, 3, requires_grad=True)
student_scores = torch.randn(2, 2, 3, 3, requires_grad=True)
t = teacher_scores.softmax(-1)
s = student_scores.softmax(-1)
loss = acd((t,), (s,), mask)
manual = []
for b in range(2):
    n = int(mask[b].sum())
    tp = t[b, :, :n, :n].detach()
    sp = s[b, :, :n, :n]
    tp = tp / tp.sum(-1, keepdim=True)
    sp = sp / sp.sum(-1, keepdim=True)
    manual.append(-(tp * sp.log()).sum(-1).mean())
assert torch.allclose(loss, torch.stack(manual).mean(), atol=1e-6)
t_changed = t.detach().clone()
s_changed = s.detach().clone()
t_changed[0, :, 2, :] = 100
t_changed[0, :, :, 2] = 100
s_changed[0, :, 2, :] = 10
s_changed[0, :, :, 2] = 10
assert torch.allclose(loss, acd((t_changed,), (s_changed,), mask), atol=1e-6)
loss.backward()
assert teacher_scores.grad is None
assert student_scores.grad is not None and torch.isfinite(student_scores.grad).all()
assert student_scores.grad.abs().sum() > 0
assert student_scores.grad[0, :, 2, :].abs().max() == 0
assert student_scores.grad[0, :, :, 2].abs().max() < 1e-7
# CE(identity) is target entropy, NOT zero (unlike KL).
u = torch.full((1, 1, 2, 2), 0.5)
assert torch.allclose(acd((u,), (u,), torch.ones(1, 2)), torch.tensor(2.).log())
for call in (
    lambda: acd((), (s,), mask),
    lambda: acd((t, t), (s,), mask),
    lambda: acd((t,), (s[:, :, :2],), mask),
    lambda: acd((t,), (s,), torch.zeros_like(mask)),
):
    try:
        call()
    except ValueError:
        pass
    else:
        raise AssertionError('Invalid attention input was not rejected')

teacher_logits = torch.randn(2, 3, 7, requires_grad=True)
student_logits = torch.randn(2, 3, 7, requires_grad=True)
labels = torch.tensor([[2, 1, -100], [4, 5, 1]])
soft_ce = qr(teacher_logits, student_logits, labels)
manual_tokens = -(teacher_logits.detach().softmax(-1) * student_logits.log_softmax(-1)).sum(-1)
assert torch.allclose(soft_ce, (manual_tokens[0, :2].mean() + manual_tokens[1].mean()) / 2)
soft_ce.backward()
assert teacher_logits.grad is None
assert student_logits.grad[0, 2].abs().max() == 0
assert student_logits.grad.abs().sum() > 0

# Real repository VLT5 + VLT5VQA. No mocked model outputs or external weights.
config = T5Config(vocab_size=31, d_model=16, d_kv=8, d_ff=32, num_layers=2,
                  num_decoder_layers=2, num_heads=2, dropout_rate=0.2,
                  pad_token_id=0, eos_token_id=1, decoder_start_token_id=0,
                  tie_word_embeddings=True)
config.feat_dim = 8
config.pos_dim = 4
config.n_images = 1
config.individual_vis_layer_norm = False
config.use_vis_layer_norm = False
config.use_vis_order_embedding = False
config.mm_projector_type = 'mlp2x_gelu'
config.classifier = False
student = VLT5VQA(config)
teacher = copy.deepcopy(student)
with torch.no_grad():
    student.encoder.block[0].layer[0].SelfAttention.q.weight.add_(0.03 * torch.randn_like(
        student.encoder.block[0].layer[0].SelfAttention.q.weight))
student.train()
teacher.train()  # Helper must force eval and restore this state.
student.encoder.dropout.eval()  # Preserve mixed module modes, not only root mode.

questions = torch.tensor([[4, 5, 0], [6, 7, 8]])
features = torch.randn(2, 2, 8)
boxes = torch.tensor([[[0., 1., 0., 1.], [0., .5, 0., .5]]] * 2)
targets = torch.tensor([[9, 1, -100], [10, 11, 1]])
visual_mask = torch.tensor([[1, 0], [1, 1]])
old_modes = [m.training for model in (student, teacher) for m in model.modules()]
t_out, s_out = student._paper_replay_outputs(teacher, questions, (features, boxes), targets, visual_mask)
assert old_modes == [m.training for model in (student, teacher) for m in model.modules()]
assert len(s_out.encoder_attentions) == config.num_layers
assert s_out.encoder_attentions[0].shape == (2, 2, 5, 5)
expected_mask = torch.cat((questions.ne(0), visual_mask.bool()), dim=1)
assert torch.equal(s_out.encoder_attention_mask.bool(), expected_mask)
for ta, sa in zip(t_out.encoder_attentions, s_out.encoder_attentions):
    assert not ta.requires_grad and sa.requires_grad
    assert torch.allclose(sa.sum(-1), torch.ones_like(sa.sum(-1)), atol=1e-6)
    assert sa.masked_select(~expected_mask[:, None, None, :]).abs().max() == 0
real_acd = acd(t_out.encoder_attentions, s_out.encoder_attentions, expected_mask)
real_acd.backward()
qgrad = student.encoder.block[0].layer[0].SelfAttention.q.weight.grad
assert qgrad is not None and torch.isfinite(qgrad).all() and qgrad.abs().sum() > 0
assert all(p.grad is None for p in teacher.parameters())
student.zero_grad()

# Trace the actual train_step calls without replacing any model computation.
student_calls, teacher_calls = [], []
student_forward, teacher_forward = student.forward, teacher.forward

def trace_forward(original, model, calls):
    def forward(*pos, **kw):
        calls.append((kw['input_ids'].detach().clone(), kw['vis_inputs'][0].detach().clone(),
                      kw.get('labels').detach().clone(), torch.is_grad_enabled(), model.training))
        return original(*pos, **kw)
    return forward

student.forward = trace_forward(student_forward, student, student_calls)
teacher.forward = trace_forward(teacher_forward, teacher, teacher_calls)
batch = dict(input_ids=questions, vis_feats=features, boxes=boxes, target_ids=targets,
             cate_labels=torch.tensor([[1., 0.], [0., 1.]]),
             ques_labels=torch.tensor([[1., 0.], [1., 0.]]), scores=torch.ones(2))
# Replay batch is deliberately smaller and carries no image tensors.
replay = dict(input_ids=torch.tensor([[12, 13, 0, 0]]),
              target_ids=torch.tensor([[14, 1]]), cate_labels=torch.tensor([[1., 0.]]),
              ques_labels=torch.tensor([[0., 1.]]), scores=torch.ones(1))
for selection in ('random', 'obj_match'):
    args.same_mem_category = selection
    student_calls.clear()
    teacher_calls.clear()
    student.zero_grad()
    result = student.train_step(batch, 1, 0.5, 0.5, prev_model=teacher, prev_memory=replay)
    assert len(student_calls) == 2 and len(teacher_calls) == 1
    supervised, replay_student = student_calls
    replay_teacher = teacher_calls[0]
    assert torch.equal(supervised[0], questions) and torch.equal(supervised[1], features)
    assert supervised[3:] == (True, True)
    assert replay_student[3:] == (True, False)
    assert replay_teacher[3:] == (False, False)
    for actual_student, actual_teacher in zip(replay_student[:3], replay_teacher[:3]):
        assert torch.equal(actual_student, actual_teacher)
    expected_batch = 1 if selection == 'random' else 2
    assert replay_student[0].shape[0] == expected_batch
    assert torch.equal(replay_student[0], replay['input_ids'].expand(expected_batch, -1))
    assert torch.equal(replay_student[1], features[:expected_batch])
    assert torch.equal(replay_student[2], replay['target_ids'].expand(expected_batch, -1))
    assert torch.isfinite(result['loss'])
    assert result['loss_acd'] > 0 and result['loss_qr'] > 0
    assert abs(result['loss_dist'] - result['loss_acd'] - result['loss_qr']) < 1e-5
    before = student.encoder.block[0].layer[0].SelfAttention.q.weight.detach().clone()
    result['loss'].backward()
    assert all(p.grad is None for p in teacher.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in student.parameters())
    assert all(torch.isfinite(p.grad).all() for p in student.parameters() if p.grad is not None)
    torch.optim.SGD(student.parameters(), lr=0.01).step()
    assert not torch.equal(before, student.encoder.block[0].layer[0].SelfAttention.q.weight)

# Category matching must use object labels, never stored-answer token tuples.
args.same_mem_category = 'obj_match'
matched_replay = dict(input_ids=torch.tensor([[12, 1, 0], [13, 1, 0]]),
                      target_ids=torch.tensor([[14, 1], [15, 1]]),
                      cate_labels=torch.tensor([[0., 1.], [1., 0.]]),
                      ques_labels=torch.tensor([[0., 1.], [0., 1.]]))
student_calls.clear()
teacher_calls.clear()
matched = student.train_step(batch, 1, .5, .5, prev_model=teacher, prev_memory=matched_replay)
assert torch.equal(teacher_calls[0][0], matched_replay['input_ids'][[1, 0]])
assert torch.equal(student_calls[1][0], matched_replay['input_ids'][[1, 0]])
assert torch.equal(teacher_calls[0][1], features)
assert torch.isfinite(matched['loss'])

student.forward = student_forward
teacher.forward = teacher_forward
# First task: plain supervised path, no teacher dependency and no recorder calls.
first = student.train_step(batch, 0, 0.5, 0.5)
assert torch.isfinite(first['loss']) and first['loss_dist'] == -1

# State-dict round trip plus real generation; no new checkpoint parameters.
student.eval()
archive = io.BytesIO()
torch.save(student.state_dict(), archive)
archive.seek(0)
reloaded = VLT5VQA(config)
reloaded.load_state_dict(torch.load(archive, map_location='cpu'), strict=True)
reloaded.eval()
with torch.no_grad():
    expected = student(input_ids=questions, vis_inputs=(features, boxes), labels=targets).logits
    actual = reloaded(input_ids=questions, vis_inputs=(features, boxes), labels=targets).logits
    assert torch.equal(expected, actual)
    expected_tokens = student.generate(input_ids=questions, vis_inputs=(features, boxes), max_length=4)
    actual_tokens = reloaded.generate(input_ids=questions, vis_inputs=(features, boxes), max_length=4)
    assert torch.equal(expected_tokens, actual_tokens)
# Execute the actual replay Dataset class with a local tokenizer/map fixture.
# AST extraction avoids unrelated import-time dataset files; no method is rewritten.
import ast
import random
import re
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import h5py
import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast
from torch.utils.data import Dataset

source_path = repo / 'VL-T5' / 'src' / 'vqa_data_memory.py'
tree = ast.parse(source_path.read_text())
classes = [node for node in tree.body if isinstance(node, ast.ClassDef)
           and node.name in ('VQAFineTuneDataset_memory', 'VQAEvaluator')]
assert len(classes) == 2
backend = Tokenizer(WordLevel({'[PAD]': 0, '[EOS]': 1, '[UNK]': 2, 'vqa': 3, ':': 4,
                              'what': 5, 'red': 6}, unk_token='[UNK]'))
backend.pre_tokenizer = Whitespace()
with tempfile.TemporaryDirectory(prefix='quad-tokenizer-') as tokenizer_dir:
    tokenizer_path = str(Path(tokenizer_dir) / 'tokenizer.json')
    backend.save(tokenizer_path)
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=tokenizer_path, pad_token='[PAD]', unk_token='[UNK]')
provider = SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer)
img_id = 'COCO_train2014_fixture'
with tempfile.TemporaryDirectory(prefix='quad-memory-check-') as temp:
    namespace = dict(Dataset=Dataset, VQADataset=object, torch=torch, np=np, h5py=h5py,
                     Path=Path, random=random, re=re, VLT5TokenizerFast=provider,
                     T5TokenizerFast=provider, ImgId_cate_map={img_id: 1},
                     QuesId_task_map={'42': 0}, All_task_list=list(range(10)),
                     coco_feature_dir=Path(temp), dataset_dir=Path(temp))
    exec(compile(ast.Module(body=classes, type_ignores=[]), str(source_path), 'exec'), namespace)
    MemoryDataset = namespace['VQAFineTuneDataset_memory']
    data_args = copy.copy(args)
    data_args.backbone = 't5-base'
    data_args.use_vision = True
    data_args.classifier = False
    data_args.raw_label = False
    data_args.n_boxes = 2
    data_args.type_dist = 'paper_acd'
    data_args.share_img_input = True
    records = [dict(img_id=img_id, question_id=42, sent='what', label={'red': 1.})]
    memory = MemoryDataset(None, records, args=data_args, verbose=False)
    assert not memory.replay_vision
    with patch.object(h5py, 'File', side_effect=AssertionError('Old image read in paper_acd')):
        entry = memory[0]
        memory_batch = memory.collate_fn([entry])
    assert 'vis_feats' not in entry and 'boxes' not in entry
    assert 'vis_feats' not in memory_batch and 'boxes' not in memory_batch
    assert memory_batch['cate_labels'].shape == (1, 80)
    assert memory_batch['ques_labels'].shape == (1, 10)
    assert memory_batch['target_ids'].tolist() == [[6]]
    args.same_mem_category = 'random'
    student.train()
    result = student.train_step(batch, 1, .5, .5, prev_model=teacher, prev_memory=memory_batch)
    assert torch.isfinite(result['loss'])
    result['loss'].backward()
    assert all(p.grad is None for p in teacher.parameters())

    # Legacy replay still loads/collates real HDF5 features (not fabricated zeros).
    legacy_feats = np.arange(2 * 2048, dtype=np.float32).reshape(2, 2048)
    with h5py.File(Path(temp) / 'train2014_obj36.h5', 'w') as h5:
        group = h5.create_group(img_id)
        group.create_dataset('features', data=legacy_feats)
        group.create_dataset('boxes', data=np.array([[0., 0., 1., 1.], [0., 0., 2., 2.]], dtype=np.float32))
        group.create_dataset('img_h', data=2)
        group.create_dataset('img_w', data=2)
    for variant, shared in (('feature', False), ('ce_l1_reg_attention', True), ('paper_acd', False)):
        legacy_args = copy.copy(data_args)
        legacy_args.type_dist, legacy_args.share_img_input = variant, shared
        legacy = MemoryDataset(None, records, args=legacy_args, verbose=False)
        assert legacy.replay_vision
        legacy_entry = legacy[0]
        legacy_batch = legacy.collate_fn([legacy_entry])
        assert torch.equal(legacy_batch['vis_feats'][0], torch.from_numpy(legacy_feats))
        assert legacy_batch['boxes'].shape == (1, 2, 4)
        for handle in legacy.source_to_h5.values():
            if isinstance(handle, h5py.File):
                handle.close()
print('PASS synthetic masks/soft CE, real VLT5 attention/backprop, replay pairing, teacher no-grad, modes, reload/generate, feature-free paper replay, legacy HDF5 replay')
