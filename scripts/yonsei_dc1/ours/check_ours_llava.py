#!/usr/bin/env python3
"""Diagnostic narrow native 32-layer LLaVA train and fresh-process bank reload."""
import argparse
import json
from pathlib import Path

import torch
from llava.model import LlavaConfig, LlavaLlamaForCausalLM

from ours_llava.model import attach_ours_llava, enable_frozen_gradient_checkpointing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('train', 'reload'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    tokens = torch.tensor([[1, 7, 11, 9, 6, 2], [1, 12, 10, 8, 5, 2]])
    if args.phase == 'train':
        args.output.mkdir(parents=True, exist_ok=False)
        config = LlavaConfig(vocab_size=32, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=32, num_attention_heads=4,
                             max_position_embeddings=64, use_cache=False,
                             bos_token_id=1, eos_token_id=2, pad_token_id=0)
        model = LlavaLlamaForCausalLM(config)
        model.save_pretrained(args.output / 'base')
        bank = attach_ours_llava(model)
        assert len(bank.projections) == 64
        bank.add_expert()
        enable_frozen_gradient_checkpointing(model)
        model.train()
        assert all(not module.training for module in model.modules())
        calls = [0]
        first = next(iter(bank.projections.values()))
        hook = first.register_forward_pre_hook(lambda module, inputs: calls.__setitem__(0, calls[0] + 1))
        losses = []
        for expert in (0, 1):
            if expert:
                old = bank.bank_state_dict()
                bank.add_expert()
            optimizer = torch.optim.AdamW(bank.trainable_parameters(), lr=0.01)
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                loss = model(input_ids=tokens, labels=tokens, use_cache=False).loss
                assert torch.isfinite(loss)
                loss.backward()
                optimizer.step()
                losses.append(float(loss))
            for projection in bank.projections.values():
                assert torch.isfinite(projection.A[expert]).all() and torch.isfinite(projection.B[expert]).all()
                assert torch.count_nonzero(projection.B[expert]) > 0
                if expert:
                    assert projection.A[0].grad is None and projection.B[0].grad is None
            if expert:
                current = bank.bank_state_dict()
                for name, item in old['projections'].items():
                    for key, value in item['state'].items():
                        assert torch.equal(value, current['projections'][name]['state'][key])
        hook.remove()
        assert calls[0] >= 8, 'decoder checkpoint recomputation did not execute'
        trainable = {id(parameter) for parameter in bank.trainable_parameters()}
        assert all(parameter.grad is None for parameter in model.parameters() if id(parameter) not in trainable)
        model.eval()
        with torch.no_grad():
            logits = model(input_ids=tokens, use_cache=False).logits
            answer = model.generate(tokens[:1], do_sample=False, max_new_tokens=3, use_cache=True)
        torch.save({'bank': bank.bank_state_dict(), 'logits': logits, 'answer': answer}, args.output / 'diagnostic.pth')
        result = {'ok': True, 'diagnostic_only': True, 'phase': 'train', 'native_class': type(model).__name__,
                  'layers': 32, 'hidden_size': 32, 'targets': 64, 'experts': 2,
                  'losses': losses, 'first_projection_calls': calls[0],
                  'checkpoint_recomputation': True, 'frozen_experts_unchanged': True,
                  'production_router_verified': False}
    else:
        saved = torch.load(args.output / 'diagnostic.pth', map_location='cpu')
        model = LlavaLlamaForCausalLM.from_pretrained(args.output / 'base')
        bank = attach_ours_llava(model)
        bank.load_bank_state_dict(saved['bank'], strict=True)
        assert bank.num_experts == 2
        model.eval()
        with torch.no_grad():
            logits = model(input_ids=tokens, use_cache=False).logits
            answer = model.generate(tokens[:1], do_sample=False, max_new_tokens=3, use_cache=True)
        assert torch.equal(logits, saved['logits']), 'fresh-process logits differ'
        assert torch.equal(answer, saved['answer']), 'fresh-process generation differs'
        result = {'ok': True, 'diagnostic_only': True, 'phase': 'reload',
                  'exact_logits': True, 'exact_generation': True, 'experts': 2,
                  'production_router_verified': False}
    target = args.output / (args.phase + '.json')
    with target.open('x') as output:
        json.dump(result, output, indent=2)
        output.write('\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
