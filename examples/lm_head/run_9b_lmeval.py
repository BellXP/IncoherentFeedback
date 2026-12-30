#!/usr/bin/env python3
"""Standalone pure-PyTorch 9B MoE lm-evaluation-harness & PTQ/SmoothQuant/MLP-Down Hadamard evaluator.

Loads public 9B checkpoints via ``MHCMoEForCausalLM`` (safetensors, local directory or
Hugging Face Hub repo ID) with zero dependency on Megatron-LM or legacy private scripts.
Supports:
  - Zero online rotation modes: ``bf16``, ``res_int8_pertensor_dyn``,
    ``lin_w8a8_pertensor_dyn``, ``lin_w8a8_pertensor_static``, ``lin_w8a4_pertoken``
  - Folded SmoothQuant (``SQ_folded``), matched online MLP-Down Hadamard (``fc2_online_H``),
    combined ``SQ_fc2_online_H``, and full online Hadamard (``full_online_H``)
  - CPU-only ``--self-test`` verifying SmoothQuant folding, online Hadamard invariance,
    quantization hooks, and exact weight restoration.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
for _p in (_THIS_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_lm_harness import fake_quant_int_sym, get_kronecker_hadamard  # noqa: E402

try:
    from incoherent_feedback.models import MHCMoEConfig, MHCMoEForCausalLM  # noqa: E402
except Exception:
    try:
        from models.modeling_mhc_moe import MHCMoEConfig, MHCMoEForCausalLM  # noqa: E402
    except Exception:
        from modeling_mhc_moe import MHCMoEConfig, MHCMoEForCausalLM  # noqa: E402

ALL_8 = [
    "lambada_openai",
    "arc_challenge",
    "hellaswag",
    "arc_easy",
    "winogrande",
    "piqa",
    "boolq",
    "openbookqa",
]
DEFAULT_ARMS = ["9B-baseline", "9B-hadasmooth", "9B-hadasmooth-frozen-gamma"]
DEFAULT_VARIANTS = ["plain", "SQ_folded", "fc2_online_H", "SQ_fc2_online_H", "full_online_H"]
MODE_SPECS: Dict[str, Tuple[Optional[str], Optional[str], Optional[str]]] = {
    "bf16": (None, None, None),
    "res_int8_pertensor_dyn": ("residual", "int8_pertensor_dyn", None),
    "lin_w8a8_pertensor_dyn": ("linear", "int8_pertensor_dyn", "w8_perchan"),
    "lin_w8a8_pertensor_static": ("linear", "int8_pertensor_static", "w8_perchan"),
    "lin_w8a4_pertoken": ("linear", "int4_pertoken", "w8_perchan"),
}


def log(*args) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def _extract_metric_and_se(td: dict) -> Tuple[float, float]:
    if "acc_norm,none" in td and td["acc_norm,none"] is not None:
        return float(td["acc_norm,none"]), float(td.get("acc_norm_stderr,none") or 0.0)
    return float(td["acc,none"]), float(td.get("acc_stderr,none") or 0.0)


class _UnfusedRMSNorm(nn.Module):
    """Inline RMSNorm matching modeling_mhc_moe._rmsnorm bit-for-bit."""

    def __init__(self, weight: torch.Tensor, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(weight.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def _make_unfused_ln_linear(fused: nn.Module) -> nn.Sequential:
    """Replace a fused LayerNormLinear with nn.Sequential(norm, linear) preserving device/dtype."""
    norm = _UnfusedRMSNorm(fused.layer_norm_weight, eps=getattr(fused, "eps", 1e-6))
    out_f, in_f = fused.weight.shape
    linear = nn.Linear(in_f, out_f, bias=False, device=fused.weight.device, dtype=fused.weight.dtype)
    linear.weight.data.copy_(fused.weight.data)
    seq = nn.Sequential()
    seq.add_module("norm", norm)
    seq.add_module("linear", linear)
    return seq


def _is_fused_ln_linear(mod: nn.Module) -> bool:
    return hasattr(mod, "layer_norm_weight") and hasattr(mod, "weight") and not isinstance(mod, nn.Sequential)


def unfuse_layernorm_linears(model: MHCMoEForCausalLM) -> int:
    """Idempotently unfuse all LayerNormLinear modules into nn.Sequential(norm, linear)."""
    unfused = 0
    for li, layer in enumerate(model.decoder.layers):
        sa = layer.self_attention
        for attr in ("linear_q_up_proj", "linear_kv_up_proj"):
            mod = getattr(sa, attr)
            if _is_fused_ln_linear(mod):
                setattr(sa, attr, _make_unfused_ln_linear(mod))
                unfused += 1
        if not getattr(layer, "is_moe", li > 0):
            fc1 = layer.mlp.linear_fc1
            if _is_fused_ln_linear(fc1):
                layer.mlp.linear_fc1 = _make_unfused_ln_linear(fc1)
                unfused += 1
    return unfused


def _unwrap_linear(mod: nn.Module) -> nn.Module:
    return mod.linear if isinstance(mod, nn.Sequential) and hasattr(mod, "linear") else mod


def collect_linear_modules(model: MHCMoEForCausalLM) -> List[Tuple[str, nn.Module, int, bool]]:
    """Return ``(name, module, in_features, is_fc2)`` for all quantized projections."""
    out: List[Tuple[str, nn.Module, int, bool]] = []
    for li, layer in enumerate(model.decoder.layers):
        sa = layer.self_attention
        for tag, mod in (
            (f"L{li}.q_down", sa.linear_q_down_proj),
            (f"L{li}.q_up", _unwrap_linear(sa.linear_q_up_proj)),
            (f"L{li}.kv_down", sa.linear_kv_down_proj),
            (f"L{li}.kv_up", _unwrap_linear(sa.linear_kv_up_proj)),
            (f"L{li}.o_proj", sa.linear_proj),
        ):
            out.append((tag, mod, int(mod.weight.shape[-1]), False))
        if not getattr(layer, "is_moe", li > 0):
            fc1 = _unwrap_linear(layer.mlp.linear_fc1)
            fc2 = layer.mlp.linear_fc2
            out.append((f"L{li}.dense_fc1", fc1, int(fc1.weight.shape[-1]), False))
            out.append((f"L{li}.dense_fc2", fc2, int(fc2.weight.shape[-1]), True))
        else:
            e_fc1 = layer.mlp.experts.experts.linear_fc1
            e_fc2 = layer.mlp.experts.experts.linear_fc2
            s_fc1 = layer.mlp.shared_experts.linear_fc1
            s_fc2 = layer.mlp.shared_experts.linear_fc2
            out.append((f"L{li}.exp_fc1", e_fc1, int(e_fc1.weight.shape[-1]), False))
            out.append((f"L{li}.exp_fc2", e_fc2, int(e_fc2.weight.shape[-1]), True))
            out.append((f"L{li}.sh_fc1", s_fc1, int(s_fc1.weight.shape[-1]), False))
            out.append((f"L{li}.sh_fc2", s_fc2, int(s_fc2.weight.shape[-1]), True))
    out.append(("output_layer", model.output_layer, int(model.output_layer.weight.shape[-1]), False))
    return out


def _get_h_matrix(dim: int, device: torch.device, cache: Dict[Tuple[int, torch.device], torch.Tensor]) -> torch.Tensor:
    key = (dim, device)
    if key not in cache:
        cache[key] = get_kronecker_hadamard(dim, dtype=torch.float32, device=device)
    return cache[key]


def _should_rotate(is_fc2: bool, h_scope: Optional[str]) -> bool:
    if h_scope == "fc2_online_H":
        return is_fc2
    if h_scope == "full_online_H":
        return True
    return False


@torch.no_grad()
def apply_smoothquant_folded(
    model: MHCMoEForCausalLM,
    calib_batches: List[torch.Tensor],
    alpha: float = 0.5,
) -> int:
    """Fold SmoothQuant diagonal scales into all RMSNorm weights and adjacent projections."""
    unfuse_layernorm_linears(model)
    norm_targets: List[Tuple[str, nn.Module, List[nn.Module]]] = [
        ("final_ln", model.decoder.final_layernorm, [model.output_layer])
    ]
    for li, layer in enumerate(model.decoder.layers):
        sa = layer.self_attention
        norm_targets.append((
            f"L{li}.input_ln",
            layer.input_layernorm,
            [sa.linear_q_down_proj, sa.linear_kv_down_proj],
        ))
        norm_targets.append((f"L{li}.q_up_ln", sa.linear_q_up_proj.norm, [sa.linear_q_up_proj.linear]))
        norm_targets.append((f"L{li}.kv_up_ln", sa.linear_kv_up_proj.norm, [sa.linear_kv_up_proj.linear]))
        if not getattr(layer, "is_moe", li > 0):
            norm_targets.append((
                f"L{li}.dense_fc1_ln",
                layer.mlp.linear_fc1.norm,
                [layer.mlp.linear_fc1.linear],
            ))
        else:
            norm_targets.append((
                f"L{li}.pre_mlp_ln",
                layer.pre_mlp_layernorm,
                [
                    layer.mlp.experts.experts.linear_fc1,
                    layer.mlp.shared_experts.linear_fc1,
                    layer.mlp.router,
                ],
            ))

    act_amax: Dict[str, torch.Tensor] = {}
    hooks = []

    def _track_out(key: str):
        def _post(_m, _inp, out):
            x = out.detach().float().reshape(-1, out.shape[-1])
            cur = x.abs().amax(dim=0)
            prev = act_amax.get(key)
            act_amax[key] = torch.maximum(prev, cur) if prev is not None else cur
        return _post

    for key, ln_mod, _projs in norm_targets:
        hooks.append(ln_mod.register_forward_hook(_track_out(key)))

    try:
        for bt in calib_batches:
            model(bt)
    finally:
        for hk in hooks:
            hk.remove()

    folded = 0
    for key, ln_mod, projs in norm_targets:
        if key not in act_amax:
            continue
        a_max = act_amax[key].clamp_min(1e-5)
        w_max = torch.zeros_like(a_max)
        for pmod in projs:
            wf = pmod.weight.detach().float()
            cur_w = wf.abs().amax(dim=(0, 1)) if wf.ndim == 3 else wf.abs().amax(dim=0)
            w_max = torch.maximum(w_max, cur_w)
        scales = (a_max.pow(alpha) / w_max.clamp_min(1e-5).pow(1.0 - alpha)).clamp_min(1e-5)
        ln_mod.weight.data.copy_((ln_mod.weight.data.float() / scales.to(ln_mod.weight.device)).to(ln_mod.weight.dtype))
        for pmod in projs:
            s_dev = scales.to(pmod.weight.device)
            if pmod.weight.ndim == 3:
                pmod.weight.data.copy_((pmod.weight.data.float() * s_dev.view(1, 1, -1)).to(pmod.weight.dtype))
            else:
                pmod.weight.data.copy_((pmod.weight.data.float() * s_dev.view(1, -1)).to(pmod.weight.dtype))
        folded += 1
    return folded


@torch.no_grad()
def apply_online_h_weights(
    model: MHCMoEForCausalLM,
    linear_mods: List[Tuple[str, nn.Module, int, bool]],
    h_scope: str,
    h_cache: Dict[Tuple[int, torch.device], torch.Tensor],
) -> int:
    """Right-multiply selected projection weights by H.T so online activation rotation x @ H.T cancels."""
    count = 0
    for _name, mod, in_dim, is_fc2 in linear_mods:
        if not _should_rotate(is_fc2, h_scope):
            continue
        H = _get_h_matrix(in_dim, mod.weight.device, h_cache)
        wf = mod.weight.data.float()
        mod.weight.data.copy_(torch.matmul(wf, H.T).to(mod.weight.dtype))
        count += 1
    return count


@torch.no_grad()
def calibrate_static_amax(
    model: MHCMoEForCausalLM,
    linear_mods: List[Tuple[str, nn.Module, int, bool]],
    calib_batches: List[torch.Tensor],
    h_scope: Optional[str],
    h_cache: Dict[Tuple[int, torch.device], torch.Tensor],
) -> Dict[str, float]:
    amax: Dict[str, float] = {}
    hooks = []
    for name, mod, in_dim, is_fc2 in linear_mods:
        H_T = _get_h_matrix(in_dim, mod.weight.device, h_cache).T if _should_rotate(is_fc2, h_scope) else None

        def _mk(key: str, rot_t: Optional[torch.Tensor]):
            def _pre(_m, inp):
                xf = inp[0].detach().float()
                if rot_t is not None:
                    xf = xf @ rot_t
                v = float(xf.abs().amax().item())
                amax[key] = max(amax.get(key, 0.0), v)
            return _pre

        hooks.append(mod.register_forward_pre_hook(_mk(name, H_T)))
    try:
        for bt in calib_batches:
            model(bt)
    finally:
        for hk in hooks:
            hk.remove()
    return amax


@torch.no_grad()
def quantize_linear_weights_backup(
    linear_mods: List[Tuple[str, nn.Module, int, bool]],
    w_fmt: Optional[str],
) -> List[Tuple[nn.Module, torch.Tensor]]:
    backups: List[Tuple[nn.Module, torch.Tensor]] = []
    if w_fmt is None:
        return backups
    for _name, mod, _in_dim, _is_fc2 in linear_mods:
        backups.append((mod, mod.weight.data.clone()))
        if w_fmt == "w8_perchan":
            mod.weight.data.copy_(fake_quant_int_sym(mod.weight.data, 8, "pertoken"))
        else:
            raise ValueError(f"Unsupported weight format: {w_fmt}")
    return backups


@torch.no_grad()
def restore_weights(backups: List[Tuple[nn.Module, torch.Tensor]]) -> None:
    for mod, orig in backups:
        mod.weight.data.copy_(orig)


def attach_ptq_hooks(
    model: MHCMoEForCausalLM,
    linear_mods: List[Tuple[str, nn.Module, int, bool]],
    scope: Optional[str],
    a_fmt: Optional[str],
    *,
    static_amax: Optional[Dict[str, float]] = None,
    h_scope: Optional[str] = None,
    h_cache: Optional[Dict[Tuple[int, torch.device], torch.Tensor]] = None,
) -> List[torch.utils.hooks.RemovableHandle]:
    hooks: List[torch.utils.hooks.RemovableHandle] = []
    if h_cache is None:
        h_cache = {}

    def _quant(x: torch.Tensor, key: str, fmt: Optional[str], rot_t: Optional[torch.Tensor]) -> torch.Tensor:
        orig_dtype = x.dtype
        cur = (x.float() @ rot_t) if rot_t is not None else x
        if fmt is None:
            return cur.to(orig_dtype) if rot_t is not None else x
        sa = static_amax.get(key) if static_amax else None
        if fmt == "int8_pertensor_dyn":
            return fake_quant_int_sym(cur, 8, "pertensor").to(orig_dtype)
        if fmt == "int8_pertensor_static":
            return fake_quant_int_sym(cur, 8, "pertensor", static_amax_val=sa).to(orig_dtype)
        if fmt == "int4_pertoken":
            return fake_quant_int_sym(cur, 4, "pertoken").to(orig_dtype)
        raise ValueError(f"Unsupported activation format: {fmt}")

    if scope == "residual" and a_fmt is not None:
        for li, layer in enumerate(model.decoder.layers):
            def _mk_out(key: str):
                def _out(_m, _inp, out):
                    return _quant(out, key, a_fmt, None)
                return _out
            hooks.append(layer.register_forward_hook(_mk_out(f"res.{li}")))
        hooks.append(
            model.decoder.final_layernorm.register_forward_pre_hook(
                lambda _m, inp: (_quant(inp[0], "res.final", a_fmt, None),) + inp[1:]
            )
        )

    for name, mod, in_dim, is_fc2 in linear_mods:
        rot_t = _get_h_matrix(in_dim, mod.weight.device, h_cache).T if _should_rotate(is_fc2, h_scope) else None
        lin_fmt = a_fmt if scope == "linear" else None
        if rot_t is None and lin_fmt is None:
            continue

        def _mk_pre(key: str, fmt: Optional[str], rt: Optional[torch.Tensor]):
            def _pre(_m, inp):
                return (_quant(inp[0], key, fmt, rt),) + inp[1:]
            return _pre

        hooks.append(mod.register_forward_pre_hook(_mk_pre(name, lin_fmt, rot_t)))
    return hooks


def _atomic_save(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def _load_tokenizer(tokenizer_name: str):
    if os.path.isdir(tokenizer_name) and os.path.isfile(os.path.join(tokenizer_name, "tokenizer.json")):
        from transformers import PreTrainedTokenizerFast
        return PreTrainedTokenizerFast(tokenizer_file=os.path.join(tokenizer_name, "tokenizer.json"))
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)


def run_self_test() -> None:
    """CPU-only verification of unfusing, SmoothQuant folding, Paley-I online Hadamard invariance, and PTQ hooks."""
    torch.manual_seed(0)
    cfg = MHCMoEConfig(
        vocab_size=128,
        hidden_size=20,
        num_layers=2,
        num_attention_heads=2,
        q_lora_rank=20,
        kv_lora_rank=20,
        qk_head_dim=16,
        qk_pos_emb_head_dim=16,
        v_head_dim=16,
        ffn_hidden_size=20,
        moe_layer_freq=[0, 1],
        num_experts=4,
        moe_ffn_hidden_size=20,
        moe_router_topk=2,
        moe_shared_expert_intermediate_size=20,
        lm_head_hadamard=True,
        hadamard_order=20,
    )
    model = MHCMoEForCausalLM(cfg).eval()
    for name, p in model.named_parameters():
        if "norm" in name or "gamma" in name:
            nn.init.uniform_(p, 0.5, 1.5)
        elif p.ndim >= 2:
            nn.init.normal_(p, std=0.02)
    model.fold_hadamard()
    ids = torch.randint(0, cfg.vocab_size, (2, 16))
    with torch.no_grad():
        ref_logits = model(ids).clone()

    unfused_n = unfuse_layernorm_linears(model)
    assert unfused_n == 5, f"Expected 5 unfused LayerNormLinear modules, got {unfused_n}"
    with torch.no_grad():
        unfused_logits = model(ids)
    assert torch.equal(ref_logits, unfused_logits), (
        f"Unfuse mismatch: max_diff={float((ref_logits - unfused_logits).abs().max().item()):.3e}"
    )

    linear_mods = collect_linear_modules(model)
    assert len(linear_mods) == 17, f"Expected 17 linear modules in 2-layer test model, got {len(linear_mods)}"
    fc2_count = sum(1 for _, _, _, is_fc2 in linear_mods if is_fc2)
    assert fc2_count == 3, f"Expected 3 fc2 modules in 2-layer test model, got {fc2_count}"

    base_state = {k: v.clone() for k, v in model.state_dict().items()}
    h_cache: Dict[Tuple[int, torch.device], torch.Tensor] = {}

    # Check A: SmoothQuant (9 norms incl. router) + fc2_online_H (3 modules) preserves logits
    sq_n = apply_smoothquant_folded(model, [ids])
    assert sq_n == 9, f"Expected 9 SmoothQuant norms in 2-layer test model, got {sq_n}"
    rot_fc2_n = apply_online_h_weights(model, linear_mods, "fc2_online_H", h_cache)
    assert rot_fc2_n == 3, f"Expected 3 rotated fc2 modules, got {rot_fc2_n}"
    hooks = attach_ptq_hooks(model, linear_mods, None, None, h_scope="fc2_online_H", h_cache=h_cache)
    try:
        with torch.no_grad():
            rot_logits = model(ids)
    finally:
        for hk in hooks:
            hk.remove()
    max_diff_sq_fc2 = float((ref_logits - rot_logits).abs().max().item())
    assert max_diff_sq_fc2 < 1e-4, f"SmoothQuant + fc2_online_H invariance drift too large: {max_diff_sq_fc2}"

    # Verify all 5 PTQ modes run cleanly and restore weights exactly
    static_amax = calibrate_static_amax(model, linear_mods, [ids], "fc2_online_H", h_cache)
    w_snap = [mod.weight.data.clone() for _, mod, _, _ in linear_mods]
    for qm, (scope, a_fmt, w_fmt) in MODE_SPECS.items():
        backups = quantize_linear_weights_backup(linear_mods, w_fmt)
        hooks = attach_ptq_hooks(
            model, linear_mods, scope, a_fmt, static_amax=static_amax, h_scope="fc2_online_H", h_cache=h_cache
        )
        try:
            with torch.no_grad():
                out = model(ids)
            assert torch.isfinite(out).all(), f"Non-finite output in mode {qm}"
        finally:
            for hk in hooks:
                hk.remove()
            restore_weights(backups)
    for (_, mod, _, _), orig in zip(linear_mods, w_snap):
        assert torch.equal(mod.weight.data, orig), "Weight restoration failed"

    # Check B: full_online_H (17 modules, Paley-I d=20 skew-Hadamard) preserves logits
    model.load_state_dict(base_state)
    rot_full_n = apply_online_h_weights(model, linear_mods, "full_online_H", h_cache)
    assert rot_full_n == 17, f"Expected 17 rotated modules for full_online_H, got {rot_full_n}"
    hooks = attach_ptq_hooks(model, linear_mods, None, None, h_scope="full_online_H", h_cache=h_cache)
    try:
        with torch.no_grad():
            full_logits = model(ids)
    finally:
        for hk in hooks:
            hk.remove()
    max_diff_full = float((ref_logits - full_logits).abs().max().item())
    assert max_diff_full < 1e-4, f"full_online_H invariance drift too large: {max_diff_full}"
    print(
        f"SELF-TEST PASS: run_9b_lmeval.py (unfuse={unfused_n}, linears={len(linear_mods)}, fc2={fc2_count}, "
        f"SQ_norms={sq_n}, SQ_fc2_online_H max_diff={max_diff_sq_fc2:.3e}, "
        f"full_online_H max_diff={max_diff_full:.3e}, {len(MODE_SPECS)} PTQ modes verified)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone 9B MoE lm-evaluation-harness & PTQ evaluator.")
    parser.add_argument("--self-test", action="store_true", help="Run CPU-only unit self-test and exit.")
    parser.add_argument("--checkpoint", "--repo", dest="checkpoint", default="BellXP/IncoherentFeedback")
    parser.add_argument("--arms", nargs="+", default=DEFAULT_ARMS)
    parser.add_argument("--tokenizer", default="deepseek-ai/DeepSeek-V3")
    parser.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS, choices=DEFAULT_VARIANTS)
    parser.add_argument("--quant-modes", nargs="+", default=list(MODE_SPECS.keys()), choices=list(MODE_SPECS.keys()))
    parser.add_argument("--tasks", nargs="+", default=ALL_8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--calib-text-file", default=None, help="Optional text file for SmoothQuant/static calibration.")
    parser.add_argument("--calib-seqs", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default=os.path.join(_THIS_DIR, "lmeval_9b_16k.json"))
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    from lm_eval import evaluator
    from lm_eval.api.model import TemplateLM

    tokenizer = _load_tokenizer(args.tokenizer)

    class _CausalWrapper(TemplateLM):
        def __init__(self, m: MHCMoEForCausalLM):
            super().__init__()
            self._model = m
            self._max_len = args.max_length
            self._bs = args.batch_size

        @property
        def eot_token_id(self) -> int:
            return int(tokenizer.eos_token_id)

        @property
        def prefix_token_id(self) -> int:
            return int(tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id)

        @property
        def max_length(self) -> int:
            return self._max_len

        @property
        def max_gen_toks(self) -> int:
            return 256

        @property
        def batch_size(self) -> int:
            return self._bs

        @property
        def device(self):
            return next(self._model.parameters()).device

        def tok_encode(self, string: str, **kwargs) -> List[int]:
            return tokenizer.encode(string, add_special_tokens=False)

        def tok_decode(self, tokens, **kwargs) -> str:
            return tokenizer.decode(tokens)

        def _loglikelihood_tokens(self, requests, disable_tqdm=False):
            res = [None] * len(requests)
            indexed = sorted(enumerate(requests), key=lambda x: -(len(x[1][1]) + len(x[1][2])))
            for start in range(0, len(indexed), self._bs):
                chunk = indexed[start : start + self._bs]
                inps, spans, max_t = [], [], 0
                for _, (_, ctx_enc, cont_enc) in chunk:
                    seq = (ctx_enc + cont_enc)[-(self._max_len + 1) :][:-1]
                    c_len = min(len(cont_enc), len(seq))
                    inps.append(seq)
                    spans.append((len(seq) - c_len, cont_enc[-c_len:]))
                    max_t = max(max_t, len(seq))
                batch = torch.full((len(chunk), max_t), self.eot_token_id, dtype=torch.long, device=self.device)
                for bi, seq in enumerate(inps):
                    batch[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self.device)
                with torch.no_grad():
                    lp = F.log_softmax(self._model(batch).float(), dim=-1)
                for bi, (orig_idx, _) in enumerate(chunk):
                    c_start, cont_enc = spans[bi]
                    sl = lp[bi, c_start : c_start + len(cont_enc)]
                    tgt = torch.tensor(cont_enc, dtype=torch.long, device=self.device)
                    res[orig_idx] = (
                        float(sl.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum().item()),
                        bool((sl.argmax(dim=-1) == tgt).all().item()),
                    )
            return res

        def loglikelihood_rolling(self, requests):
            raise NotImplementedError

        def generate_until(self, requests):
            raise NotImplementedError

    # Build calibration batches
    if args.calib_text_file and os.path.isfile(args.calib_text_file):
        with open(args.calib_text_file, "r", encoding="utf-8") as cf:
            ids = tokenizer.encode(cf.read(), add_special_tokens=False)
        seg = min(512, args.max_length)
        calib_batches = [
            torch.tensor([ids[i * seg : (i + 1) * seg]], dtype=torch.long, device=args.device)
            for i in range(min(args.calib_seqs, max(1, len(ids) // seg)))
            if (i + 1) * seg <= len(ids)
        ]
    else:
        calib_batches = [
            torch.randint(0, tokenizer.vocab_size, (1, min(256, args.max_length)), device=args.device)
            for _ in range(max(1, args.calib_seqs))
        ]

    payload: dict = {"meta": {"checkpoint": args.checkpoint, "tasks": args.tasks, "limit": args.limit}, "results": {}}
    t0 = time.time()
    for arm in args.arms:
        for variant in args.variants:
            vkey = f"{arm}__{variant}"
            log(f"=== Loading {arm} for variant={variant} ===")
            model = MHCMoEForCausalLM.from_pretrained(
                args.checkpoint,
                subfolder=arm,
                device=args.device,
                dtype=torch.bfloat16,
                fold_hadamard=True,
            )
            unfuse_layernorm_linears(model)
            linear_mods = collect_linear_modules(model)
            h_cache: Dict[Tuple[int, torch.device], torch.Tensor] = {}
            h_scope: Optional[str] = None
            if variant in ("SQ_folded", "SQ_fc2_online_H"):
                apply_smoothquant_folded(model, calib_batches)
            if variant in ("fc2_online_H", "SQ_fc2_online_H"):
                h_scope = "fc2_online_H"
                apply_online_h_weights(model, linear_mods, h_scope, h_cache)
            elif variant == "full_online_H":
                h_scope = "full_online_H"
                apply_online_h_weights(model, linear_mods, h_scope, h_cache)

            static_amax = (
                calibrate_static_amax(model, linear_mods, calib_batches, h_scope, h_cache)
                if any("static" in qm for qm in args.quant_modes)
                else None
            )
            wrapper = _CausalWrapper(model)
            payload["results"][vkey] = {}
            for qm in args.quant_modes:
                scope, a_fmt, w_fmt = MODE_SPECS[qm]
                backups = quantize_linear_weights_backup(linear_mods, w_fmt)
                hooks = attach_ptq_hooks(
                    model, linear_mods, scope, a_fmt, static_amax=static_amax, h_scope=h_scope, h_cache=h_cache
                )
                try:
                    ev = evaluator.simple_evaluate(
                        model=wrapper,
                        tasks=args.tasks,
                        num_fewshot=0,
                        limit=args.limit,
                        bootstrap_iters=1000,
                        log_samples=False,
                    )
                finally:
                    for hk in hooks:
                        hk.remove()
                    restore_weights(backups)
                scores = {tn: _extract_metric_and_se(td)[0] for tn, td in ev["results"].items()}
                mean_score = sum(scores.values()) / max(len(scores), 1)
                payload["results"][vkey][qm] = {"mean": mean_score, "tasks": scores}
                log(f"  [{vkey} | {qm}] mean={mean_score*100:.2f}%")
                payload["meta"]["elapsed_s"] = round(time.time() - t0, 1)
                _atomic_save(args.out, payload)

            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    log(f"COMPLETE -> {args.out}")


if __name__ == "__main__":
    main()
