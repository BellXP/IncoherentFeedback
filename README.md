# Incoherent Feedback: Eliminating Massive Activations at Softmax Boundaries

[![arXiv](https://img.shields.io/badge/arXiv-2612.31016-b31b1b.svg)](https://arxiv.org/abs/2612.31016)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-20%20Checkpoints-FFD21E.svg?logo=huggingface&logoColor=000)](https://huggingface.co/BellXP/IncoherentFeedback)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg?logo=python&logoColor=fff)](pyproject.toml)

Official PyTorch library, standalone model loaders, and reproducibility suite for **Incoherent Feedback: Eliminating Massive Activations at Softmax Boundaries** by Peng Xu and Jiacheng Sun ([arXiv:2612.31016](https://arxiv.org/abs/2612.31016)).

![Unified Common-Mode Gradient Mechanism](assets/fig_mechanism_schematic.png)

Deep Transformer layers still develop **massive activations** even when the trunk uses Muon. We trace these spikes to linear projections on AdamW that read nonzero-mean hidden states `μ = E_t[h_t] ≠ 0` before a softmax boundary, receiving a rank-1 **common-mode gradient** `G_cm = δ̄ μᵀ` alongside covariance residual `G_cov = G − G_cm` (with `common-mode gradient share = ‖G_cm‖_F² / ‖G‖_F²`). **`incoherent-feedback`** eliminates massive activations at zero inference cost via **HadaSmooth** and **Dual-Hadamard**, then extrapolates via pointwise shift invariance to foldable **RouterEMACentering** for Softmax MoE routers—all **exact offline-foldable** with **zero extra parameters** and **+0.0% inference latency**:

- **HadaSmooth & Dual-Hadamard (`HadaSmoothLinear`, `DualHadamardEmbedding`)**: inserts a fixed orthonormal Paley-I × Sylvester Hadamard rotation `H ∈ O(d)` before the LM head (and `Hᵀ` after tied input embeddings), folding offline into `W_deploy ← W H`.
- **Router EMA Centering (`RouterEMACentering`)**: extrapolates shift invariance to **Softmax MoE routers** by subtracting an FP64 dynamic-warmup EMA activation mean strictly before gating, folding offline into a static bias `b_fold ← b_orig − W_r μ_corr`.

---

## Key Findings

- **9B MoE (134.2B tokens, mHC + MLA):** HadaSmooth cuts late-layer top-1 channel energy share by **54×** (`0.2837 → 0.00526`; **207×** with frozen final γ) and peak residual magnitude by **8.5×** (`84.8 → 9.97`). On 8-task zero-shot PTQ, it gains **+5.34 pp** on static W8A8 (`49.70% → 55.04%`), **+8.50 pp** on W8A4 (`47.04% → 55.54%`), and reaches **60.45%–60.56%** with folded SmoothQuant at **0 online `H` rotations** (`0.0%` latency overhead).
- **3B-A0.5B Standard MoE (15 arms, 10.0B tokens/arm):** On No-Aux Softmax routers, `RouterEMACentering` cuts common-mode gradient share by **836×** (`27.97% → 0.03%`) and eliminates dead experts (`4.79% → 0.00%`), compounding with HadaSmooth on Switch Softmax+Aux (`2.2757 → 2.2699` Val CE). On non-shift-invariant **Sigmoid+ALF** routers, centering causes **59.7%** rank-1 row collapse (`+0.0164` nat), whereas **HadaSmooth alone** wins (`2.2595` Val CE, `47.92%` BF16 8-task).
- **Attention Boundary Self-Decoupling (FP64 probes):** Unrotated causal keys (`W_K^NoPE`, `W_UK`) self-cancel `G_cm` down to `5.28×10⁻¹³` and `4.19×10⁻⁷` without intervention. Rotary `Q/K` projections break cancellation even on Muon trunks and cannot fold static mean subtraction because `q_tᵀ R_s W_K μ` couples query and key positions, while value projections (`W_V`, `W_UV`) sit post-softmax.

![3B-A0.5B MoE Router Dichotomy](assets/fig_3b_moe_dichotomy.png)

---

## 30-Second Quickstart

### 1. Install the Core Package

```bash
pip install git+https://github.com/BellXP/IncoherentFeedback.git
# With Hugging Face Hub checkpoint-loading extras:
pip install "incoherent-feedback[hub] @ git+https://github.com/BellXP/IncoherentFeedback.git"
# Or from a local clone:
git clone https://github.com/BellXP/IncoherentFeedback.git
cd IncoherentFeedback
pip install --no-deps -e .
```

The core package requires only Python ≥ 3.9 and `torch >= 2.0` (`[hub]`, `[figures]`, and `[test]` extras are optional; `safetensors` is lazy-imported only when loading weights).

### 2. Drop-In Boundary Decoupling in PyTorch

```python
from incoherent_feedback import (
    DualHadamardEmbedding,
    HadaSmoothLinear,
    RouterEMACentering,
    apply_hadasmooth,
    fold_hadamard_weights,
)

# (a) LM head & tied input embeddings (HadaSmooth)
model = apply_hadasmooth(model)          # auto-detects tied vs. untied embeddings
# ... pretrain or fine-tune ...
model = fold_hadamard_weights(model)     # offline W_deploy <- W @ H; zero runtime ops

# (b) Shift-invariant Softmax MoE router ONLY (do NOT apply to Sigmoid+ALF)
centering = RouterEMACentering(hidden_size=1024, beta_max=0.99, warmup_offset=5.0)
logits = router_linear(centering(hidden_states))
centering.step()                                        # once per optimizer step
folded_router = centering.fold_to_linear(router_linear) # b_fold = b_orig - W_r @ mu_corr
```

### 3. Download & Run Pretrained Checkpoints

All **20 checkpoints** (5 × 9B and 15 × 3B-A0.5B, 157.4 GiB / 169.0 GB total) live at **[BellXP/IncoherentFeedback](https://huggingface.co/BellXP/IncoherentFeedback)**. Always use `allow_patterns` to download a single arm:

```python
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from incoherent_feedback.models import MHCMoEForCausalLM

path = snapshot_download(
    repo_id="BellXP/IncoherentFeedback",
    allow_patterns=["9B-hadasmooth/*"],
)
tok = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-V3", trust_remote_code=True)
model = MHCMoEForCausalLM.from_pretrained(
    path, subfolder="9B-hadasmooth", device="cuda", dtype=torch.bfloat16, fold_hadamard=True
)
ids = torch.tensor([tok.encode("Incoherent feedback at softmax boundaries")], device="cuda")
print(tok.decode(model.generate(ids, max_new_tokens=48)[0].tolist()))
```

For any 3B-A0.5B arm, import `StandardMoE3BForCausalLM` from `incoherent_feedback.models` with `subfolder="3B-moe/<arm>"` and `fold_router_ema=True` (see [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for CLI commands).

---

## Model Zoo (`BellXP/IncoherentFeedback`)

### 9B mHC + MLA MoE Suite (5 Arms, 134.2B tokens, 8.02B total / 1.24B active)

Matched 64-sequence offline probe and 8-task zero-shot means across `lambada_openai`, `arc_challenge`, `arc_easy`, `hellaswag`, `winogrande`, `piqa`, `boolq`, and `openbookqa`:

| Subfolder | Description | Val Loss | L24 Top-1 Share | Peak abs(x) | BF16 8-Task | Dynamic W8A8 8-Task |
|---|---|---:|---:|---:|---:|---:|
| `9B-baseline` | Muon-trunk + AdamW-head baseline | 2.0682 | 0.2876 | 74.3 | 61.58% ± 0.43% | 53.85% ± 0.43% |
| `9B-frozen-gamma` | Frozen final RMSNorm γ (attribution) | 2.0698 | 0.1126 | 40.0 | 62.18% ± 0.43% | 54.22% ± 0.43% |
| `9B-stop-grad-mean` | LM-head stop-grad mean (attribution) | 2.0731 | 0.0053 | 7.3 | 61.87% ± 0.43% | 51.73% ± 0.43% |
| `9B-hadasmooth` | HadaSmooth (raw W; call `fold_hadamard()`) | 2.0700 | 0.0056 | 10.2 | 61.28% ± 0.43% | 56.01% ± 0.44% |
| `9B-hadasmooth-frozen-gamma` | HadaSmooth + frozen final γ (raw W; call `fold_hadamard()`) | 2.0703 | 0.0017 | 7.2 | 61.89% ± 0.43% | 55.64% ± 0.43% |

Zero-overhead deployment PTQ (`0` online `H` rotations after offline folding):

| Subfolder | Residual INT8 | Static W8A8 | Static W8A8 + SQ (0 H) | W8A4 | W8A4 + SQ (0 H) |
|---|---:|---:|---:|---:|---:|
| `9B-baseline` | 51.28% ± 0.43% | 49.70% ± 0.43% | 59.83% ± 0.43% | 47.04% ± 0.43% | 53.68% ± 0.44% |
| `9B-hadasmooth` | 59.78% ± 0.43% | 55.04% ± 0.44% | 60.45% ± 0.43% | 55.54% ± 0.44% | 56.99% ± 0.44% |
| `9B-hadasmooth-frozen-gamma` | 60.73% ± 0.43% | 55.07% ± 0.44% | 60.56% ± 0.43% | 56.25% ± 0.44% | 57.11% ± 0.44% |

Full 41-row evaluation matrix, matched 47-rotation MLP-Down online-`H` table, and single-GPU CUTLASS INT8 latency numbers are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

### 3B-A0.5B Standard MoE Suite (15 Arms, 10.0B FineWeb-Edu tokens/arm)

| Subfolder (`3B-moe/<arm>`) | Routing Regime | Method | Val CE | Dead % |
|---|---|---|---:|---:|
| `noaux-baseline` | No-Aux Softmax | Baseline | 2.2670 | 4.79% |
| `noaux-learnable-bias` | No-Aux Softmax | Learnable bias | 2.2676 | 5.18% |
| `noaux-router-hadamard` | No-Aux Softmax | Router Hadamard | 2.2672 | 3.91% |
| `noaux-batchmean-oracle` | No-Aux Softmax | Batch-mean oracle | 2.2696 | 0.10% |
| `noaux-router-ema` | No-Aux Softmax | Router EMA | 2.2691 | 0.00% |
| `shared-noaux-baseline` | 1-Shared + Top-7 | Baseline | 2.2618 | 2.34% |
| `shared-noaux-router-ema` | 1-Shared + Top-7 | Router EMA | 2.2628 | 0.10% |
| `switch-baseline` | Switch Softmax+Aux | Baseline | 2.2757 | 0.00% |
| `switch-router-ema` | Switch Softmax+Aux | Router EMA | 2.2754 | 0.00% |
| `switch-hadasmooth` | Switch Softmax+Aux | HadaSmooth (pre-folded) | 2.2712 | 0.00% |
| `switch-hadasmooth-router-ema` | Switch Softmax+Aux | HadaSmooth + Router EMA | 2.2699 | 0.00% |
| `sigmoid-alf-baseline` | Sigmoid+ALF | Baseline | 2.2606 | 0.00% |
| `sigmoid-alf-hadasmooth` | Sigmoid+ALF | HadaSmooth (pre-folded) | 2.2595 | 0.00% |
| `sigmoid-alf-router-ema-pinned` | Sigmoid+ALF | Diagnostic only (collapse) | 2.2770 | 0.00% |
| `sigmoid-alf-hadasmooth-router-ema-pinned` | Sigmoid+ALF | Diagnostic only (collapse) | 2.2753 | 0.00% |

> **Diagnostic warning:** The two `*-pinned` subfolders are Proposition 2(iii) boundary-test checkpoints demonstrating that zero-mean EMA centering collapses non-shift-invariant Sigmoid+ALF routers (`59.7%`–`60.8%` rank-1 row share). Do **not** deploy them.

---

## Repository Structure

```text
IncoherentFeedback/
├── incoherent_feedback/          # Zero-dependency pure-PyTorch core package
│   ├── __init__.py               # Public exports (v1.0.0)
│   ├── lm_head.py                # HadaSmoothLinear, DualHadamardEmbedding, fwht, folding, RowAdam
│   ├── router_ema.py             # RouterEMACentering (FP64 dynamic-warmup EMA + folding)
│   └── models/                   # Packaged standalone checkpoint loaders (lazy safetensors)
│       ├── __init__.py
│       ├── modeling_mhc_moe.py   # 9B mHC + MLA MoE loader & channel-stats / PTQ-CE CLI
│       └── modeling_3b_moe.py    # 3B-A0.5B Standard MoE loader & fold-check CLI
├── models/                       # Top-level byte-identical standalone loader copies
│   ├── modeling_mhc_moe.py
│   └── modeling_3b_moe.py
├── examples/
│   ├── lm_head/                  # Causal-control repro, eval_lm_harness, 9B & attention probes
│   │   └── megatron_patch/       # Reference Megatron-LM kernels & monitors (BSD-3 notice)
│   ├── moe_router/               # 15-arm 3B-A0.5B training, probing, and evaluation suite
│   └── paper_figures/            # All 7 paper figure scripts + bundled data/ & InterPlot TTFs
├── tests/
│   └── test_incoherent_feedback.py  # CPU-only unit tests for both modules
├── assets/                       # Hero figures rendered in README
├── docs/
│   └── EXPERIMENTS.md            # Full metric tables, latency benchmarks & reproduction guide
└── pyproject.toml                # Pure-Python wheel metadata (incoherent-feedback 1.0.0)
```

---

## Release History

- **`v1.0`** *(current `main`)*: Standalone `incoherent-feedback 1.0.0` pure-PyTorch package with packaged `incoherent_feedback.models` loaders (lazy `safetensors` import), **HadaSmooth** / **Dual-Hadamard** and foldable **RouterEMACentering**, 15-arm 3B-A0.5B MoE suite, 9B 8-task PTQ benchmarks, and all 7 publication figures ([arXiv:2612.31016](https://arxiv.org/abs/2612.31016)).

See **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)** for full benchmark tables, single-GPU CUTLASS INT8 latency numbers, unit-test commands, and paper-figure regeneration.

---

## Citation

```bibtex
@article{xu2026incoherent,
  title={Incoherent Feedback: Eliminating Massive Activations at Softmax Boundaries},
  author={Xu, Peng and Sun, Jiacheng},
  journal={arXiv preprint arXiv:2612.31016},
  year={2026},
  url={https://arxiv.org/abs/2612.31016}
}
```
