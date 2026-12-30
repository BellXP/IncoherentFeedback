"""Incoherent Feedback: Eliminating Massive Activations at Softmax Boundaries.

Standalone, zero-dependency PyTorch package providing:
  - LM-head & tied-embedding boundary decoupling (``lm_head``):
      ``HadaSmoothLinear``, ``DualHadamardEmbedding``, ``HadamardRotation``,
      ``fwht``, ``fold_hadamard_weights``, ``apply_hadasmooth``,
      ``build_hadamard_matrix``, ``hadamard_order_supported``,
      ``hadamard_transform_plan``, ``RowAdam``.
  - Softmax MoE router boundary decoupling (``router_ema``):
      ``RouterEMACentering``.
  - Standalone pretrained checkpoint loaders (``models``):
      ``MHCMoEConfig``, ``MHCMoEForCausalLM``, ``StandardMoE3BConfig``,
      ``StandardMoE3BForCausalLM`` (lazy-imports ``safetensors`` only when
      loading weights).
"""

from .lm_head import (
    DualHadamardEmbedding,
    HadaSmoothLinear,
    HadamardRotation,
    RowAdam,
    apply_hadasmooth,
    build_hadamard_matrix,
    fold_hadamard_weights,
    fwht,
    hadamard_order_supported,
    hadamard_transform_plan,
)
from .router_ema import RouterEMACentering

__version__ = "1.0.0"

__all__ = [
    "DualHadamardEmbedding",
    "HadaSmoothLinear",
    "HadamardRotation",
    "RouterEMACentering",
    "RowAdam",
    "__version__",
    "apply_hadasmooth",
    "build_hadamard_matrix",
    "fold_hadamard_weights",
    "fwht",
    "hadamard_order_supported",
    "hadamard_transform_plan",
]
