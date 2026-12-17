"""Shared frozen-backbone LLaVA expert training and routing.

The native ``llava`` package is selected by PYTHONPATH, not installed here.
Imports remain lazy so the training entrypoint can install native FlashAttention
before importing Transformers.
"""
