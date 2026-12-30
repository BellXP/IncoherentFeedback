# Experiments, Latency Benchmarks & Reproduction Guide

Detailed verified tables and reproduction commands for **Incoherent Feedback: Eliminating Massive Activations at Softmax Boundaries** ([arXiv:2612.31016](https://arxiv.org/abs/2612.31016)).

Common-mode gradient share is defined throughout as `‖G_cm‖_F² / ‖G‖_F²`, where `G_cm = δ̄ μᵀ` and `G_cov = G − G_cm`.

---

## 1. Unit Tests & Standalone Self-Tests (CPU-Only)

```bash
PYTHONPATH=. pytest tests/test_incoherent_feedback.py

# Additional standalone CPU self-tests
python3 examples/lm_head/eval_lm_harness.py --self-test
python3 examples/lm_head/run_9b_lmeval.py --self-test
python3 examples/moe_router/probe_3b_moe_bus_and_ptq.py --self-test
python3 examples/lm_head/run_attn_termA_probe.py --self-test
python3 examples/lm_head/minimal_three_link_repro.py --steps 400 --d 128 --vocab 1024
```

The core suite covers FWHT orthogonality and exact backward Jacobians, Paley-I × Sylvester Kronecker factorization (`d = 20, 64, 1280`), `HadaSmoothLinear` and `DualHadamardEmbedding` offline folding parity (`< 1e-5` FP32), `RowAdam` `O(d)`-equivariance in FP64 (`< 1e-10`), and `RouterEMACentering` dynamic-warmup EMA weights, activation-checkpointing safety, and offline bias folding.

---

## 2. Reproducing All 7 Paper Figures

All figures render directly on CPU from bundled JSON/JSONL metrics and `InterPlot` fonts under `examples/paper_figures/`:

```bash
cd examples/paper_figures
python3 plot_paper_schematic.py
python3 plot_paper_curves.py
```

Outputs are written to `examples/paper_figures/figs/` (override via `INCOHERE_FIG_DIR`).

| Paper Figure | Output File | Script |
|---|---|---|
| Fig. 1 (Unified Boundary Schematic) | `fig_mechanism_schematic.pdf` | `plot_paper_schematic.py` |
| Fig. 2 (9B 16k Overview & Basis Split) | `fig_9b_overview.pdf` | `plot_paper_curves.py` |
| Fig. 3 (9B PTQ & Quantized Accuracy) | `fig_9b_ptq.pdf` | `plot_paper_curves.py` |
| Fig. 4 (3B MoE Router Dichotomy) | `fig_3b_moe_dichotomy.pdf` | `plot_paper_curves.py` |
| Fig. 5 / B.1 (Mean Return Gradient Along u) | `fig_9b_monitor.pdf` | `plot_paper_curves.py` |
| Fig. 6 / B.2 (Layer Depth Profile) | `fig_9b_depth.pdf` | `plot_paper_curves.py` |
| Fig. 7 / B.3 (9B 2×2 Frozen-γ Factorial) | `fig_appendix_freeze_gamma.pdf` | `plot_paper_curves.py` |

---

## 3. 9B mHC + MLA MoE Results (134.2B Tokens, 8-Task `lm-evaluation-harness`)

All 8-task averages span `lambada_openai`, `arc_challenge`, `arc_easy`, `hellaswag`, `winogrande`, `piqa`, `boolq`, and `openbookqa` (`limit=None`, tokenizer `deepseek-ai/DeepSeek-V3`).

> **Online step-16k vs. offline 64-sequence probe note:** The 5-arm pretraining table reports matched offline 64-sequence validation probe L24 statistics across all 5 checkpoints (`9B-baseline` `0.2876` / `74.3`, `9B-frozen-gamma` `0.1126` / `40.0`, `9B-stop-grad-mean` `0.0053` / `7.3`, `9B-hadasmooth` `0.0056` / `10.2`, `9B-hadasmooth-frozen-gamma` `0.0017` / `7.2`). For reference, online training-monitor L24 statistics at step 16,000 are: `9B-baseline` `0.28369` / `84.8`, `9B-hadasmooth` `0.00526` / `9.97`, and `9B-hadasmooth-frozen-gamma` `0.00137` / `8.94`.

### 3.1 5-Arm Pretraining, 64-Seq Probe & Zero-Online-`H` Deployment PTQ

| Arm | Val Loss | L24 Top-1 Share | Peak abs(x) | BF16 8-Task | Dynamic W8A8 8-Task |
|---|---:|---:|---:|---:|---:|
| 9B-baseline | 2.0682 | 0.2876 | 74.3 | 61.58% ± 0.43% | 53.85% ± 0.43% |
| 9B-frozen-gamma | 2.0698 | 0.1126 | 40.0 | 62.18% ± 0.43% | 54.22% ± 0.43% |
| 9B-stop-grad-mean | 2.0731 | 0.0053 | 7.3 | 61.87% ± 0.43% | 51.73% ± 0.43% |
| 9B-hadasmooth | 2.0700 | 0.0056 | 10.2 | 61.28% ± 0.43% | 56.01% ± 0.44% |
| 9B-hadasmooth-frozen-gamma | 2.0703 | 0.0017 | 7.2 | 61.89% ± 0.43% | 55.64% ± 0.43% |

**Zero online `H` rotations (3 deployment arms, standalone & folded SmoothQuant):**

| Arm | Residual INT8 | Static W8A8 | Static W8A8 + SQ (0 H) | W8A4 | W8A4 + SQ (0 H) |
|---|---:|---:|---:|---:|---:|
| 9B-baseline | 51.28% ± 0.43% | 49.70% ± 0.43% | 59.83% ± 0.43% | 47.04% ± 0.43% | 53.68% ± 0.44% |
| 9B-hadasmooth | 59.78% ± 0.43% | 55.04% ± 0.44% | 60.45% ± 0.43% | 55.54% ± 0.44% | 56.99% ± 0.44% |
| 9B-hadasmooth-frozen-gamma | 60.73% ± 0.43% | 55.07% ± 0.44% | 60.56% ± 0.43% | 56.25% ± 0.44% | 57.11% ± 0.44% |

### 3.2 Matched 47 Online `H` Rotations (MLP-Down Online `H` Only)

| Quantization Mode (47 online H rotations) | 9B-baseline | 9B-hadasmooth (folded) | Δ vs. Baseline |
|---|---:|---:|---:|
| MLP-Down Online H (static W8A8) | 59.96% ± 0.43% | 61.18% ± 0.43% | +1.22 pp |
| MLP-Down Online H (W8A4 per-token) | 47.93% ± 0.43% | 58.12% ± 0.44% | +10.19 pp |
| SmoothQuant + MLP-Down Online H (static W8A8) | 61.48% ± 0.43% | 61.28% ± 0.43% | -0.20 pp |
| SmoothQuant + MLP-Down Online H (W8A4 per-token) | 55.20% ± 0.43% | 59.02% ± 0.44% | +3.82 pp |

For reference, 215-rotation `9B-baseline` Full Online H reaches `59.73% ± 0.43%` static W8A8 and `59.48% ± 0.43%` W8A4.

### 3.3 Single-GPU CUTLASS INT8 End-to-End Latency (ms)

25 warmup and 100 CUDA-event iterations on an idle single GPU without native FP4 support with 24 layers, top-8 MoE, MLA SDPA, 2,048-token cache, and 129,280-way LM head.

| Tokens N | Folded (0 H rotations) | MLP-Down Online H (47 rotations) | Full Online H (215 rotations) |
|---|---:|---:|---:|
| 1 (Decode) | 66.12 (0.0%) | 72.59 (+9.8%) | 101.13 (+53.0%) |
| 16 (Decode) | 172.78 (0.0%) | 180.61 (+4.5%) | 205.16 (+18.7%) |
| 64 (Decode) | 241.45 (0.0%) | 249.37 (+3.3%) | 275.59 (+14.1%) |
| 512 (Prefill) | 331.63 (0.0%) | 341.16 (+2.9%) | 359.20 (+8.3%) |
| 2,048 (Prefill) | 381.60 (0.0%) | 397.89 (+4.3%) | 431.38 (+13.0%) |
| 4,096 (Prefill) | 450.08 (0.0%) | 457.66 (+1.7%) | 483.51 (+7.4%) |

At `d = 1,280`, `N = 32,768`, the fused Triton `H_20 ⊗ H_64` kernel runs in `133.3 µs` forward (`1.22×` faster than `162.8 µs` dense `Q`) and `256.5 µs` forward+backward (`1.77×` faster than `454.8 µs` dense `Q`).

---

## 4. 3B-A0.5B Standard MoE Suite (15 Arms, 10.0B FineWeb-Edu Tokens/Arm)

16-layer Pre-RMSNorm Transformer with 16-head MHA (`kv_channels = 64`), QK-RMSNorm, RoPE, and 64-expert SwiGLU MoE (`ffn_hidden_size = 896`). Trained for 9,536 steps with `global_batch_size = 256`, `seq_length = 4,096`, `seed = 42`, Muon on trunk 2D matrices, and AdamW on embeddings, norms, LM head, and all 16 routers.

### 4.1 Group A: Softmax No-Aux & 1-Shared + Top-7

| HF Subfolder (`3B-moe/<arm>`) | Method | Top-K / Shared | Val CE | Test CE | Max/Mean Load | Dead % | Common-Mode Grad (%) | Top-1 σ Share |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `noaux-baseline` | Baseline | 8 / none | 2.2670 | 2.2713 | 5.18× | 4.79% | 27.97% | 0.2970 |
| `noaux-learnable-bias` | Learnable bias | 8 / none | 2.2676 | 2.2717 | 5.07× | 5.18% | 28.19% | 0.2980 |
| `noaux-router-hadamard` | Router Hadamard | 8 / none | 2.2672 | 2.2713 | 4.54× | 3.91% | 29.29% | 0.2945 |
| `noaux-batchmean-oracle` | Batch-mean oracle | 8 / none | 2.2696 | 2.2736 | 2.37× | 0.10% | 0.00% | 0.0984 |
| `noaux-router-ema` | Router EMA | 8 / none | 2.2691 | 2.2734 | 2.71× | 0.00% | 0.03% | 0.0858 |
| `shared-noaux-baseline` | Baseline | 7 / 896 | 2.2618 | 2.2660 | 3.93× | 2.34% | 29.60% | 0.2886 |
| `shared-noaux-router-ema` | Router EMA | 7 / 896 | 2.2628 | 2.2671 | 2.60× | 0.10% | 0.03% | 0.0806 |

### 4.2 Group B: Switch Softmax+Aux & DeepSeek Sigmoid+ALF

| HF Subfolder (`3B-moe/<arm>`) | Regime / Role | Pre-Folded `H_1024` | Val CE | Test CE | Common-Mode Grad (%) | 8-Task BF16 | 8-Task W8A8 Static |
|---|---|---:|---:|---:|---:|---:|---:|
| `switch-baseline` | Switch Softmax+Aux | false | 2.2757 | 2.2799 | 30.03% | 47.21% ± 0.43% | 46.35% ± 0.43% |
| `switch-router-ema` | Switch + Router EMA | false | 2.2754 | 2.2796 | 0.04% | 47.12% ± 0.43% | 45.68% ± 0.43% |
| `switch-hadasmooth` | Switch + HadaSmooth | true | 2.2712 | 2.2753 | 27.09% | 47.16% ± 0.43% | 45.79% ± 0.43% |
| `switch-hadasmooth-router-ema` | Switch + HadaSmooth + Router EMA | true | 2.2699 | 2.2740 | 0.04% | 47.22% ± 0.43% | 45.42% ± 0.43% |
| `sigmoid-alf-baseline` | Sigmoid+ALF | false | 2.2606 | 2.2647 | 31.64% | 47.73% ± 0.43% | 46.38% ± 0.43% |
| `sigmoid-alf-hadasmooth` | Sigmoid+ALF + HadaSmooth | true | 2.2595 | 2.2638 | 28.37% | 47.92% ± 0.43% | 45.88% ± 0.43% |
| `sigmoid-alf-router-ema-pinned` | Diagnostic only (collapse) | false | 2.2770 | 2.2811 | 0.05% | 47.19% ± 0.43% | 45.25% ± 0.43% |
| `sigmoid-alf-hadasmooth-router-ema-pinned` | Diagnostic only (collapse) | true | 2.2753 | 2.2794 | 0.05% | 47.46% ± 0.43% | 45.67% ± 0.43% |

### 4.3 Why Sigmoid+ALF Collapses Under EMA Centering

- **Shift-invariant Softmax routers (`1ᵀ δ_t ≡ 0`)**: need no global intercept (`E‖w̄‖² / ‖W_r‖_F² = 1.85%`–`3.31%` across all 11 Softmax arms; `1.98%`–`2.95%` on Switch Softmax+Aux). EMA centering suppresses common-mode gradient share `750×`–`930×` while preserving uniform expert competition.
- **Non-shift-invariant Sigmoid+ALF (`1ᵀ δ_t > 0`)**: relies on a learned negative mean logit (`wᵀ μ ≈ −3.10`, `SNR = 4.55`) to keep most experts in the sparse low-logit tail. Subtracting `μ_corr` removes this offset, collapsing all 64 rows onto `−μ` (`E‖w̄‖² / ‖W_r‖_F²` surges from `13.88%` to `59.74%`, and `14.52%` to `60.82%` with HadaSmooth; `SNR` drops `4.55 → 0.20`).

---

## 5. Standalone Model Loader CLIs

```bash
# 9B loader CLI (generate / channel-stats / ptq-ce / fold-check)
python3 models/modeling_mhc_moe.py --repo BellXP/IncoherentFeedback --subfolder 9B-hadasmooth --mode fold-check

# 3B-A0.5B loader CLI (generate / fold-check / parity)
python3 models/modeling_3b_moe.py --repo BellXP/IncoherentFeedback --subfolder 3B-moe/switch-hadasmooth-router-ema --mode fold-check
python3 models/modeling_3b_moe.py --repo BellXP/IncoherentFeedback --subfolder 3B-moe/noaux-router-hadamard --mode fold-check
```

---

## 6. Megatron-LM Integration

Reference kernel and online-monitor modules live under [examples/lm_head/megatron_patch/](../examples/lm_head/megatron_patch/README.md). A dry-run launch template is at `examples/lm_head/train_gpt_hadasmooth.sh`:

```bash
DRY_RUN=1 DATA_PATH=/path/to/data TOKENIZER_MODEL=gpt2 ARM=hadasmooth \
  bash examples/lm_head/train_gpt_hadasmooth.sh
```

Set `MEGATRON_ARCHIVE_PATH` to a Megatron-LM `v0.17.2` checkout for full training runs.
