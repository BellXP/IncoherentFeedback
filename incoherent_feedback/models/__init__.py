"""Standalone pure-PyTorch checkpoint loaders for the 9B and 3B-A0.5B MoE suites.

Both modules require only ``torch`` (``safetensors``, ``huggingface_hub``, and
``transformers`` are lazy-imported only when loading pretrained checkpoints).
"""

from .modeling_3b_moe import (
    StandardMoE3BConfig,
    StandardMoE3BForCausalLM,
    build_hadamard_1024,
    fold_router_ema_bias,
)
from .modeling_mhc_moe import (
    MHCMoEConfig,
    MHCMoEForCausalLM,
    build_hadamard_1280,
)

__all__ = [
    "MHCMoEConfig",
    "MHCMoEForCausalLM",
    "StandardMoE3BConfig",
    "StandardMoE3BForCausalLM",
    "build_hadamard_1024",
    "build_hadamard_1280",
    "fold_router_ema_bias",
]
