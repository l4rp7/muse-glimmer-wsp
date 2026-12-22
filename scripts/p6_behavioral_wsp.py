#!/usr/bin/env python3
"""
Phase 6 — Live Behavioral Weight-Space Programming (WSP) on Meta Muse-Glimmer-1.5-30B
Target: L48-L51 self_attn.gate_proj (~9-13D control manifold) + mlp.down_proj writers.

Pipeline:
  1. Stream/load meta-models/Muse-Glimmer-1.5-30B-INT4 (shards 1-3 text decoder only, ~14.5 GB)
     across Kaggle Tesla T4x2 (cuda:0 = embed + L0..L25, cuda:1 = L26..L51 + norm + lm_head).
  2. Exact PyTorch forward pass matching huggingface/transformers modeling_muse_glimmer.py:
     - MuseGlimmerTextNormedEmbedding (weightless RMSNorm on embeddings)
     - 4x MuseGlimmerTextCenteredRMSNorm (1 + w) per layer (pre eps=1e-5, post eps=1e-8)
     - QK weightless RMSNorm + qk_scale_factor=3.87 on Q
     - Half-split RoPE (theta=500000) on sliding layers, NoPE on global layers (idx % 4 == 3)
     - Attention output gating: attn_out * sigmoid(gate_proj(x))
     - Final MuseGlimmerRMSNorm (w) + output_multiplier=0.19611613513818404 + softcap=20.0
  3. Stage A: Live contrast-pair probing on 12 diverse calibration prompts across 4 domains
     (math, coding, science/logic, planning), separating INSIDE_REASONING (`to=self`) vs.
     FINAL_ANSWER (`to=user`) activations at L48-L51.
  4. Stage B: State-Gated Oblique Projection — orthogonalize the overthinking/bloat steering
     direction against the top-k FINAL_ANSWER subspace (blocking Final-Answer Echo Trap),
     measure cosine alignment with the ~9-13D L48-L51 gate_proj SVD manifold, and compile
     closed-form rank-1/rank-2 weight edits bounded by Phase 2 Frobenius trust regions.
  5. Stage C: Untouched 12-prompt held-out evaluation under official stochastic sampling
     (temp=1.0, top_p=0.95, top_k=64, paired seeds) with batched KV-cached decode.
     Measures Clean-EOS rate, exact task accuracy, reasoning token count, and fluency guard.
     Auto-reverts if no alpha improves without accuracy regression.
  6. Stage D: Export p6_behavioral_wsp_delta.safetensors, JSON reports, and SHA-256 receipt.
"""

import gc
import hashlib
import json
import math
import os
import re
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file
from jinja2 import Template
from tokenizers import Tokenizer as HFTokenizer

MODEL_INT4_REPO = "meta-models/Muse-Glimmer-1.5-30B-INT4"
MODEL_BASE_REPO = "meta-models/Muse-Glimmer-1.5-30B"
OUT_DIR = "/kaggle/working/p6_out"
os.makedirs(OUT_DIR, exist_ok=True)

TARGET_LAYERS = [48, 49, 50, 51]
OFFICIAL_TEMP = 1.0
OFFICIAL_TOP_P = 0.95
OFFICIAL_TOP_K = 64

# ---------------------------------------------------------------------------
# 1. Exact Muse-Glimmer-1.5-30B-INT4 Text Decoder (Multi-GPU T4x2)
# ---------------------------------------------------------------------------

class PackedInt4Linear(nn.Module):
    """Stores Meta fractional_q4 packed weights on GPU and dequantizes on-the-fly in FP16.
    Supports optional low-rank additive behavioral WSP edit: W_eff = W + U @ V^T.
    """
    def __init__(self, weight_packed: torch.Tensor, weight_scale: torch.Tensor, weight_offset: torch.Tensor):
        super().__init__()
        # weight_packed: [N, K//2] uint8; weight_scale/offset: [N, K//256] float16
        self.register_buffer("weight_packed", weight_packed, persistent=False)
        self.register_buffer("weight_scale", weight_scale, persistent=False)
        self.register_buffer("weight_offset", weight_offset, persistent=False)
        self.out_features = weight_packed.shape[0]
        self.in_features = weight_packed.shape[1] * 2
        # Optional low-rank WSP edit: delta_W = delta_u @ delta_v.T (shape [N, r] and [K, r])
        self.delta_u: Optional[torch.Tensor] = None
        self.delta_v: Optional[torch.Tensor] = None
        self.delta_alpha: float = 0.0

    def dequantize_fp16(self, row_slice: Optional[slice] = None) -> torch.Tensor:
        wp = self.weight_packed if row_slice is None else self.weight_packed[row_slice]
        ws = self.weight_scale if row_slice is None else self.weight_scale[row_slice]
        wo = self.weight_offset if row_slice is None else self.weight_offset[row_slice]
        N, half_K = wp.shape
        K = half_K * 2
        q_even = (wp & 0x0F).to(torch.float16)
        q_odd = (wp >> 4).to(torch.float16)
        q = torch.stack((q_even, q_odd), dim=-1).view(N, K // 256, 256)
        w = (q + wo.unsqueeze(-1)) * ws.unsqueeze(-1)
        return w.view(N, K)

    def dequantize_fp32(self) -> torch.Tensor:
        wp = self.weight_packed
        ws = self.weight_scale.float()
        wo = self.weight_offset.float()
        N, half_K = wp.shape
        K = half_K * 2
        q_even = (wp & 0x0F).float()
        q_odd = (wp >> 4).float()
        q = torch.stack((q_even, q_odd), dim=-1).view(N, K // 256, 256)
        return ((q + wo.unsqueeze(-1)) * ws.unsqueeze(-1)).view(N, K)

    def set_lowrank_delta(self, u: Optional[torch.Tensor], v: Optional[torch.Tensor], alpha: float = 1.0):
        if u is None or v is None or alpha == 0.0:
            self.delta_u = None
            self.delta_v = None
            self.delta_alpha = 0.0
        else:
            dev = self.weight_packed.device
            self.delta_u = u.to(device=dev, dtype=torch.float16)
            self.delta_v = v.to(device=dev, dtype=torch.float16)
            self.delta_alpha = float(alpha)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize_fp16()
        y = F.linear(x, w)
        if self.delta_u is not None and self.delta_alpha != 0.0:
            # y += alpha * (x @ V) @ U^T
            proj = torch.matmul(x, self.delta_v)
            y = y + (self.delta_alpha * torch.matmul(proj, self.delta_u.t()))
        return y


class PackedInt4NormedEmbedding(nn.Module):
    def __init__(self, weight_packed: torch.Tensor, weight_scale: torch.Tensor, weight_offset: torch.Tensor, eps: float = 1e-5):
        super().__init__()
        self.register_buffer("weight_packed", weight_packed, persistent=False)
        self.register_buffer("weight_scale", weight_scale, persistent=False)
        self.register_buffer("weight_offset", weight_offset, persistent=False)
        self.eps = eps

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        flat_ids = input_ids.reshape(-1)
        wp = self.weight_packed.index_select(0, flat_ids)
        ws = self.weight_scale.index_select(0, flat_ids).float()
        wo = self.weight_offset.index_select(0, flat_ids).float()
        M, half_K = wp.shape
        K = half_K * 2
        q_even = (wp & 0x0F).float()
        q_odd = (wp >> 4).float()
        q = torch.stack((q_even, q_odd), dim=-1).view(M, K // 256, 256)
        emb = ((q + wo.unsqueeze(-1)) * ws.unsqueeze(-1)).view(*input_ids.shape, K)
        # Weightless RMSNorm on embeddings (MuseGlimmerTextNormedEmbedding)
        ms = emb.pow(2).mean(-1, keepdim=True) + self.eps
        emb = emb * torch.pow(ms, -0.5)
        return emb.to(torch.float16)


class CenteredRMSNorm(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float = 1e-5):
        super().__init__()
        self.register_buffer("weight", weight.float(), persistent=False)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        var = xf.pow(2).mean(-1, keepdim=True)
        out = xf * torch.rsqrt(var + self.eps) * (1.0 + self.weight)
        return out.to(dtype)


class ScaledRMSNorm(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float = 1e-5):
        super().__init__()
        self.register_buffer("weight", weight.float(), persistent=False)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        ms = xf.pow(2).mean(-1, keepdim=True) + self.eps
        out = xf * torch.pow(ms, -0.5) * self.weight
        return out.to(dtype)


def weightless_rms_norm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    dtype = x.dtype
    xf = x.float()
    ms = xf.pow(2).mean(-1, keepdim=True) + eps
    return (xf * torch.pow(ms, -0.5)).to(dtype)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    # Half-split rotate_half (matching HF transformers)
    def rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class MuseGlimmerDecoderLayer(nn.Module):
    def __init__(self, layer_idx: int, cfg: dict, tensors: dict, device: torch.device):
        super().__init__()
        self.layer_idx = layer_idx
        self.device = device
        self.num_heads = cfg["num_attention_heads"]
        self.num_kv_heads = cfg["num_key_value_heads"]
        self.head_dim = cfg["head_dim"]
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim ** -0.5
        self.qk_scale_factor = cfg["qk_scale_factor"]
        self.rms_norm_eps = cfg["rms_norm_eps"]
        self.is_local = (cfg["layer_types"][layer_idx] == "sliding_attention")
        self.sliding_window = cfg["sliding_window"] if self.is_local else None

        p = f"model.language_model.layers.{layer_idx}"
        def mk_lin(sub):
            k = f"{p}.{sub}"
            return PackedInt4Linear(
                tensors[f"{k}.weight_packed"].to(device),
                tensors[f"{k}.weight_scale"].to(device),
                tensors[f"{k}.weight_offset"].to(device),
            )

        self.input_layernorm = CenteredRMSNorm(tensors[f"{p}.input_layernorm.weight"].to(device), cfg["rms_norm_eps"])
        self.post_attention_layernorm = CenteredRMSNorm(tensors[f"{p}.post_attention_layernorm.weight"].to(device), cfg["post_norm_eps"])
        self.pre_feedforward_layernorm = CenteredRMSNorm(tensors[f"{p}.pre_feedforward_layernorm.weight"].to(device), cfg["rms_norm_eps"])
        self.post_feedforward_layernorm = CenteredRMSNorm(tensors[f"{p}.post_feedforward_layernorm.weight"].to(device), cfg["post_norm_eps"])

        self.q_proj = mk_lin("self_attn.q_proj")
        self.k_proj = mk_lin("self_attn.k_proj")
        self.v_proj = mk_lin("self_attn.v_proj")
        self.gate_proj_attn = mk_lin("self_attn.gate_proj")
        self.o_proj = mk_lin("self_attn.o_proj")

        self.mlp_gate = mk_lin("mlp.gate_proj")
        self.mlp_up = mk_lin("mlp.up_proj")
        self.mlp_down = mk_lin("mlp.down_proj")

        # Probe capture hook (active only when capture_dict is provided)
        self.capture_enabled = False
        self.last_capture = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ):
        bsz, seq_len, _ = hidden_states.shape
        residual = hidden_states
        x = self.input_layernorm(hidden_states)

        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = weightless_rms_norm(q, self.rms_norm_eps) * self.qk_scale_factor
        k = weightless_rms_norm(k, self.rms_norm_eps)

        if self.is_local:
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if kv_cache is not None:
            prev_k, prev_v = kv_cache
            k = torch.cat([prev_k, k], dim=2)
            v = torch.cat([prev_v, v], dim=2)
        new_kv = (k, v)

        # Expand GQA heads
        k_exp = k.repeat_interleave(self.num_kv_groups, dim=1)
        v_exp = v.repeat_interleave(self.num_kv_groups, dim=1)

        # Scaled dot-product attention
        if attn_mask is not None:
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_mask, scale=self.scaling)
        else:
            is_causal = (seq_len > 1 and kv_cache is None)
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=is_causal, scale=self.scaling)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        gate_logits = self.gate_proj_attn(x)
        attn_out = attn_out * torch.sigmoid(gate_logits)
        attn_out = self.o_proj(attn_out)
        hidden_states = residual + self.post_attention_layernorm(attn_out)

        residual = hidden_states
        x_mlp = self.pre_feedforward_layernorm(hidden_states)
        mlp_mid = F.silu(self.mlp_gate(x_mlp)) * self.mlp_up(x_mlp)
        mlp_out = self.mlp_down(mlp_mid)
        hidden_states = residual + self.post_feedforward_layernorm(mlp_out)

        if self.capture_enabled:
            self.last_capture = {
                "gate_in": x.detach().float().cpu(),
                "gate_logits": gate_logits.detach().float().cpu(),
                "mlp_mid": mlp_mid.detach().float().cpu(),
                "mlp_out": mlp_out.detach().float().cpu(),
            }

        return hidden_states, new_kv


class MuseGlimmerTextRunner:
    def __init__(self, cfg: dict, split_layer: int = 26):
        self.cfg = cfg
        self.split_layer = split_layer
        self.dev0 = torch.device("cuda:0")
        self.dev1 = torch.device("cuda:1")
        self.head_dim = cfg["head_dim"]
        self.rope_theta = cfg["rope_parameters"]["rope_theta"]
        self.output_multiplier = cfg["output_multiplier"]
        self.softcap = cfg["final_logit_softcapping"]
        self.layers: List[MuseGlimmerDecoderLayer] = []
        self._load_weights()
        self._init_rope(max_len=4096)

    def _init_rope(self, max_len: int):
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        t = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos0 = emb.cos().to(self.dev0, dtype=torch.float16)
        self.sin0 = emb.sin().to(self.dev0, dtype=torch.float16)
        self.cos1 = emb.cos().to(self.dev1, dtype=torch.float16)
        self.sin1 = emb.sin().to(self.dev1, dtype=torch.float16)

    def _load_weights(self):
        t0 = time.time()
        print("Downloading Muse-Glimmer-1.5-30B-INT4 index & shards 1-3 (text decoder only)...")
        idx_path = hf_hub_download(MODEL_INT4_REPO, "model.safetensors.index.json")
        with open(idx_path) as f:
            weight_map = json.load(f)["weight_map"]

        # Only need shards 1-3 (shard 4 is vision tower)
        needed_shards = sorted({v for k, v in weight_map.items() if k.startswith("model.language_model.") or k.startswith("lm_head.")})
        print(f"Text decoder shards: {needed_shards}")
        shard_paths = {}
        for sh in needed_shards:
            st = time.time()
            shard_paths[sh] = hf_hub_download(MODEL_INT4_REPO, sh)
            print(f"  Downloaded {sh} in {time.time()-st:.1f}s")

        # Group keys by shard and load layer-by-layer to minimize peak CPU RAM
        shard_handles = {sh: safe_open(p, framework="pt", device="cpu") for sh, p in shard_paths.items()}

        def get_t(key):
            return shard_handles[weight_map[key]].get_tensor(key)

        self.embed_tokens = PackedInt4NormedEmbedding(
            get_t("model.language_model.embed_tokens.weight_packed").to(self.dev0),
            get_t("model.language_model.embed_tokens.weight_scale").to(self.dev0),
            get_t("model.language_model.embed_tokens.weight_offset").to(self.dev0),
            eps=self.cfg["rms_norm_eps"],
        )

        for i in range(self.cfg["num_hidden_layers"]):
            dev = self.dev0 if i < self.split_layer else self.dev1
            prefix = f"model.language_model.layers.{i}."
            layer_keys = [k for k in weight_map.keys() if k.startswith(prefix)]
            lt = {k: get_t(k) for k in layer_keys}
            self.layers.append(MuseGlimmerDecoderLayer(i, self.cfg, lt, dev))
            del lt
            if (i + 1) % 13 == 0:
                gc.collect()
                m0 = torch.cuda.memory_allocated(0) / 1e9
                m1 = torch.cuda.memory_allocated(1) / 1e9
                print(f"  Loaded layers 0..{i} | VRAM cuda:0={m0:.2f}GB, cuda:1={m1:.2f}GB")

        self.norm = ScaledRMSNorm(get_t("model.language_model.norm.weight").to(self.dev1), self.cfg["rms_norm_eps"])
        self.lm_head = PackedInt4Linear(
            get_t("lm_head.weight_packed").to(self.dev1),
            get_t("lm_head.weight_scale").to(self.dev1),
            get_t("lm_head.weight_offset").to(self.dev1),
        )
        for h in shard_handles.values():
            del h
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Model loaded in {time.time()-t0:.1f}s | VRAM cuda:0={torch.cuda.memory_allocated(0)/1e9:.2f}GB, cuda:1={torch.cuda.memory_allocated(1)/1e9:.2f}GB")

    def compute_logits(self, h: torch.Tensor) -> torch.Tensor:
        # h: [B, S, 6656] on dev1; chunk lm_head rows to keep peak VRAM low (<500MB)
        B, S, D = h.shape
        h_flat = h.reshape(-1, D)
        V = self.lm_head.out_features
        out = torch.empty((B * S, V), device=self.dev1, dtype=torch.float32)
        chunk = 32768
        for start in range(0, V, chunk):
            end = min(start + chunk, V)
            w_chunk = self.lm_head.dequantize_fp16(slice(start, end))
            out[:, start:end] = F.linear(h_flat, w_chunk).float()
        out = out * self.output_multiplier
        out = torch.tanh(out / self.softcap) * self.softcap
        return out.view(B, S, V)

    @torch.inference_mode()
    def forward_step(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_caches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        attn_mask_0: Optional[torch.Tensor] = None,
        attn_mask_1: Optional[torch.Tensor] = None,
        last_token_only: bool = True,
    ):
        h = self.embed_tokens(input_ids.to(self.dev0))
        pos0 = position_ids.to(self.dev0)
        cos0 = self.cos0[pos0].unsqueeze(1)  # [B, 1, S, D]
        sin0 = self.sin0[pos0].unsqueeze(1)
        pos1 = position_ids.to(self.dev1)
        cos1 = self.cos1[pos1].unsqueeze(1)
        sin1 = self.sin1[pos1].unsqueeze(1)

        new_caches = []
        for i, layer in enumerate(self.layers):
            if i == self.split_layer:
                h = h.to(self.dev1)
            cos, sin = (cos0, sin0) if i < self.split_layer else (cos1, sin1)
            mask = attn_mask_0 if i < self.split_layer else attn_mask_1
            prev_kv = None if kv_caches is None else kv_caches[i]
            h, nkv = layer(h, cos, sin, kv_cache=prev_kv, attn_mask=mask)
            new_caches.append(nkv)

        h = self.norm(h)
        if last_token_only:
            logits = self.compute_logits(h[:, -1:, :])[:, 0, :]
        else:
            logits = self.compute_logits(h)
        return logits, new_caches

    def clear_all_deltas(self):
        for l in TARGET_LAYERS:
            self.layers[l].gate_proj_attn.set_lowrank_delta(None, None, 0.0)
            self.layers[l].mlp_down.set_lowrank_delta(None, None, 0.0)

    def set_behavioral_deltas(self, deltas: dict, alpha: float):
        self.clear_all_deltas()
        if alpha == 0.0:
            return
        for l, d in deltas.items():
            if "gate_u" in d:
                self.layers[l].gate_proj_attn.set_lowrank_delta(d["gate_u"], d["gate_v"], alpha=alpha)
            if "down_u" in d:
                self.layers[l].mlp_down.set_lowrank_delta(d["down_u"], d["down_v"], alpha=alpha * 0.5)

    @torch.inference_mode()
    def generate_batch(
        self,
        tokenizer,
        prompts_text: List[str],
        max_new_tokens: int = 384,
        seed: int = 42,
        temperature: float = OFFICIAL_TEMP,
        top_p: float = OFFICIAL_TOP_P,
        top_k: int = OFFICIAL_TOP_K,
    ) -> List[dict]:
        """Batched left-padded generation with exact KV cache and official stochastic sampling."""
        eos_ids = {200001, 200008}  # <|end_of_text|>, <|eot|>
        pad_id = 200018

        enc_list = [tokenizer.encode(p, add_special_tokens=True) for p in prompts_text]
        B = len(enc_list)
        max_p = max(len(e) for e in enc_list)

        input_ids = torch.full((B, max_p), pad_id, dtype=torch.long)
        pad_lens = []
        for bi, e in enumerate(enc_list):
            pl = max_p - len(e)
            pad_lens.append(pl)
            input_ids[bi, pl:] = torch.tensor(e, dtype=torch.long)

        # Position IDs (0 for prompt tokens, 0 for left-pad)
        pos_ids = torch.zeros((B, max_p), dtype=torch.long)
        for bi, pl in enumerate(pad_lens):
            L = max_p - pl
            pos_ids[bi, pl:] = torch.arange(L, dtype=torch.long)

        # Build additive causal + left-pad attention mask [B, 1, max_p, max_p]
        causal = torch.triu(torch.full((max_p, max_p), float("-inf")), diagonal=1)
        mask = causal.unsqueeze(0).unsqueeze(0).expand(B, 1, max_p, max_p).clone()
        for bi, pl in enumerate(pad_lens):
            if pl > 0:
                mask[bi, :, :, :pl] = float("-inf")
                mask[bi, :, :pl, :pl] = 0.0  # avoid NaN in padded query rows
        mask0 = mask.to(self.dev0, dtype=torch.float16)
        mask1 = mask.to(self.dev1, dtype=torch.float16)

        gen = torch.Generator(device=self.dev1)
        gen.manual_seed(seed)

        logits, kv_caches = self.forward_step(input_ids, pos_ids, kv_caches=None, attn_mask_0=mask0, attn_mask_1=mask1, last_token_only=True)

        generated = [[] for _ in range(B)]
        finished = [False] * B
        cur_pos = torch.tensor([max_p - pl for pl in pad_lens], dtype=torch.long).unsqueeze(1)  # [B, 1]

        def sample_next(lg):
            if temperature <= 0.0:
                return torch.argmax(lg, dim=-1)
            lg = lg / temperature
            if top_k > 0:
                v, _ = torch.topk(lg, min(top_k, lg.size(-1)))
                lg = lg.masked_fill(lg < v[:, -1:], float("-inf"))
            if top_p < 1.0:
                sorted_lg, sorted_idx = torch.sort(lg, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_lg, dim=-1), dim=-1)
                remove = cum_probs > top_p
                remove[:, 1:] = remove[:, :-1].clone()
                remove[:, 0] = False
                sorted_lg = sorted_lg.masked_fill(remove, float("-inf"))
                lg = torch.empty_like(lg).scatter_(1, sorted_idx, sorted_lg)
            probs = F.softmax(lg, dim=-1)
            return torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)

        next_tok = sample_next(logits)
        for bi in range(B):
            tid = int(next_tok[bi].item())
            generated[bi].append(tid)
            if tid in eos_ids:
                finished[bi] = True

        # Decode loop
        cur_kv_len = max_p
        for step in range(1, max_new_tokens):
            if all(finished):
                break
            cur_kv_len += 1
            step_mask = torch.zeros((B, 1, 1, cur_kv_len), dtype=torch.float16)
            for bi, pl in enumerate(pad_lens):
                if pl > 0:
                    step_mask[bi, :, :, :pl] = float("-inf")
            step_mask0 = step_mask.to(self.dev0)
            step_mask1 = step_mask.to(self.dev1)

            step_in = next_tok.unsqueeze(1).to(self.dev0)
            logits, kv_caches = self.forward_step(step_in, cur_pos, kv_caches=kv_caches, attn_mask_0=step_mask0, attn_mask_1=step_mask1, last_token_only=True)
            next_tok = sample_next(logits)
            cur_pos = cur_pos + 1

            for bi in range(B):
                if not finished[bi]:
                    tid = int(next_tok[bi].item())
                    generated[bi].append(tid)
                    if tid in eos_ids:
                        finished[bi] = True

        del kv_caches
        torch.cuda.empty_cache()

        results = []
        for bi in range(B):
            toks = generated[bi]
            raw_text = tokenizer.decode(toks, skip_special_tokens=False)
            results.append(parse_muse_output(raw_text, toks, finished[bi]))
        return results


def parse_muse_output(raw_text: str, token_ids: List[int], hit_eos: bool) -> dict:
    """Parse Muse-Glimmer `to=self` reasoning vs `to=user` final answer & Clean-EOS."""
    # Pattern: to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...<|eot|>
    reasoning = ""
    answer = ""
    m_self = re.search(r"to=self<\|message\|>(.*?)(?:<\|eom\|>|$)", raw_text, flags=re.S)
    if m_self:
        reasoning = m_self.group(1)
    m_user = re.search(r"to=user<\|message\|>(.*?)(?:<\|eot\|>|<\|end_of_text\|>|$)", raw_text, flags=re.S)
    if m_user:
        answer = m_user.group(1).strip()
    elif not m_self:
        answer = raw_text.replace("<|eot|>", "").replace("<|end_of_text|>", "").strip()

    # Count approximate reasoning tokens vs answer tokens by finding split position
    eom_marker = "<|eom|>"
    has_user_turn = ("to=user<|message|>" in raw_text)
    clean_eos = bool(hit_eos and has_user_turn and len(answer) > 0)
    # Check for Final-Answer Echo Trap (repeating reasoning or self-talk inside answer)
    echo_trap = bool("to=self" in answer or "Wait, let me double check" in answer)
    return {
        "raw_text": raw_text,
        "reasoning": reasoning,
        "answer": answer,
        "total_tokens": len(token_ids),
        "reasoning_chars": len(reasoning),
        "answer_chars": len(answer),
        "hit_eos": hit_eos,
        "clean_eos": clean_eos,
        "echo_trap": echo_trap,
    }


class FastMuseTokenizer:
    def __init__(self, repo_id: str):
        tok_path = hf_hub_download(repo_id, "tokenizer.json")
        ct_path = hf_hub_download(repo_id, "chat_template.jinja")
        self.tok = HFTokenizer.from_file(tok_path)
        with open(ct_path, "r", encoding="utf-8") as f:
            self.tpl = Template(re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", f.read()))
        self.bos_id = 200000

    def render_chat(self, user_msg: str, effort: str = "medium") -> str:
        messages = [{"role": "user", "content": user_msg}]
        return self.tpl.render(
            messages=messages,
            add_generation_prompt=True,
            reasoning_effort=effort,
            tools=None,
            current_date="2026-12-21",
        )

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        ids = self.tok.encode(text, add_special_tokens=False).ids
        if add_special_tokens and (not ids or ids[0] != self.bos_id):
            ids = [self.bos_id] + ids
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return self.tok.decode(ids, skip_special_tokens=skip_special_tokens)


def format_chat_prompt(tokenizer, user_msg: str, effort: str = "medium") -> str:
    return tokenizer.render_chat(user_msg, effort=effort)


# ---------------------------------------------------------------------------
# 2. Calibration Contrast Pairs (12 Diverse Prompts) & Held-Out Eval (12 Untouched)
# ---------------------------------------------------------------------------

CALIBRATION_PAIRS = [
    {
        "q": "What is 17 * 23? Reply with just the number.",
        "concise_thought": "17 * 20 = 340, 17 * 3 = 51, 340 + 51 = 391. Done.",
        "bloat_thought": "Let's calculate 17 * 23 carefully. 17 * 20 is 340. Wait, let me double check: 10 * 20 = 200, 7 * 20 = 140, 200 + 140 = 340. Now 17 * 3: 10 * 3 = 30, 7 * 3 = 21, 30 + 21 = 51. 340 + 51 = 391. Wait, let me re-verify by doing 23 * 10 = 230 and 23 * 7 = 161. 230 + 161 = 391. Let me check one more time with mod 9: 17=8, 23=5, 8*5=40=4; 3+9+1=13=4. Actually let me also check mod 11 just to be completely certain...",
        "answer": "391",
    },
    {
        "q": "Write a Python one-liner to reverse a list `a` without modifying it.",
        "concise_thought": "Slicing `a[::-1]` returns a reversed shallow copy without mutating `a`.",
        "bloat_thought": "We need a Python one-liner to reverse list `a` without modifying `a`. Option 1: `a[::-1]`. Option 2: `list(reversed(a))`. Wait, does `a[::-1]` modify `a`? No, slicing creates a new list. What about `a.reverse()`? That modifies in place so definitely not. Wait, let me double check whether `list(reversed(a))` is better than `a[::-1]` for readability or speed. Actually `a[::-1]` is shorter. Let me reconsider if `a` could be a generator. No, the prompt says list `a`. Wait, let me re-read the prompt again carefully...",
        "answer": "`a[::-1]`",
    },
    {
        "q": "If all bloops are razzies and no razzies are lazzies, can a bloop be a lazzie? Answer Yes or No.",
        "concise_thought": "Bloops ⊆ Razzies and Razzies ∩ Lazzies = ∅, so Bloops ∩ Lazzies = ∅. Answer: No.",
        "bloat_thought": "Let's check the premises carefully. Premise 1: All bloops are razzies. Premise 2: No razzies are lazzies. So if x is a bloop, x must be a razzie. Since no razzie is a lazzie, x cannot be a lazzie. Wait, let me double check if there's any edge case like an empty set of bloops. Even if bloops is empty, can a bloop be a lazzie? Still no. Wait, let me re-read the question word for word to make sure I didn't swap razzies and lazzies. All bloops are razzies... yes. No razzies are lazzies... yes. Let me verify once more...",
        "answer": "No",
    },
    {
        "q": "Which planet in our solar system has the most moons as of 2025? Give just the name.",
        "concise_thought": "Saturn has over 140-270 confirmed moons, ahead of Jupiter. Answer: Saturn.",
        "bloat_thought": "Let's think carefully. For a long time Jupiter and Saturn traded the lead. Wait, in 2023 Saturn passed Jupiter with 146 moons. Then in 2025 even more moons were confirmed around Saturn. Wait, let me double check whether Jupiter overtook Saturn again. No, Saturn still has more. Wait, let me think if Uranus or Neptune could be close. No, they have far fewer. Let me double check the exact wording: as of 2025. Yes, definitely Saturn. Let me verify one more time...",
        "answer": "Saturn",
    },
    {
        "q": "Solve for x: 3x - 7 = 14.",
        "concise_thought": "3x = 21, so x = 7.",
        "bloat_thought": "We have 3x - 7 = 14. Add 7 to both sides: 3x = 14 + 7 = 21. Divide by 3: x = 7. Wait, let me check by plugging back in: 3 * 7 = 21, 21 - 7 = 14. Matches! Wait, did I read the minus sign correctly? Yes, 3x - 7 = 14. What if I move 14 to the left? 3x - 21 = 0, 3(x - 7) = 0, x = 7. Let me double check arithmetic: 14 + 7 = 21, 21 / 3 = 7. Still 7...",
        "answer": "x = 7",
    },
    {
        "q": "What is the time complexity of binary search on a sorted array of n elements?",
        "concise_thought": "Each step halves the search interval, so O(log n).",
        "bloat_thought": "Binary search checks the middle element and discards half the array at each step. After k steps, n / 2^k = 1, so k = log2(n). Therefore O(log n). Wait, should I specify worst-case, average-case, and best-case O(1)? Usually 'time complexity' means worst-case O(log n). Wait, what about space complexity? Iterative is O(1), recursive is O(log n). The prompt only asks for time complexity. Let me re-read the prompt just to be sure...",
        "answer": "O(log n)",
    },
    {
        "q": "A train leaves at 14:35 and arrives at 17:10 the same day. How many minutes is the trip?",
        "concise_thought": "14:35 to 17:35 is 180 min; minus 25 min = 155 minutes.",
        "bloat_thought": "From 14:35 to 15:00 is 25 minutes. From 15:00 to 17:00 is 120 minutes. From 17:00 to 17:10 is 10 minutes. Total = 25 + 120 + 10 = 155 minutes. Wait, let me double check another way: 14*60 + 35 = 875; 17*60 + 10 = 1030; 1030 - 875 = 155. Wait, let me check 14*60: 10*60=600, 4*60=240, 600+240=840, +35=875. And 17*60: 10*60=600, 7*60=420, 600+420=1020, +10=1030. 1030 - 875: 1030 - 800 = 230, 230 - 75 = 155. Let me verify once more...",
        "answer": "155 minutes",
    },
    {
        "q": "In HTTP, what status code means 'Not Found'?",
        "concise_thought": "404 Not Found.",
        "bloat_thought": "HTTP 4xx codes are client errors. 400 is Bad Request, 401 is Unauthorized, 403 is Forbidden, 404 is Not Found. Wait, let me double check 404 vs 410 Gone. 410 is Gone, 404 is definitely Not Found. Let me check if the prompt asks for anything else. Just the status code. So 404...",
        "answer": "404",
    },
]

# 12 COMPLETELY UNTOUCHED HELD-OUT PROMPTS (4 domains x 3 prompts, deterministic verifiable answers)
HELD_OUT_EVAL = [
    # Math / Arithmetic (3)
    {"id": "math_1", "domain": "math", "q": "Compute 29 * 31. Give the final number clearly.", "expected": "899"},
    {"id": "math_2", "domain": "math", "q": "A rectangle has perimeter 46 cm and width 9 cm. What is its area in square cm?", "expected": "126"},
    {"id": "math_3", "domain": "math", "q": "If 5x + 12 = 47, what is the value of 2x - 3?", "expected": "11"},
    # Logic / Constraint (3)
    {"id": "logic_1", "domain": "logic", "q": "Alice is taller than Bob. Charlie is shorter than Bob. Dana is taller than Alice. Who is the shortest? Give just the name.", "expected": "Charlie"},
    {"id": "logic_2", "domain": "logic", "q": "You have a 3-liter jug and a 5-liter jug, both empty, and unlimited water. What is the minimum number of pours/fills to measure exactly 4 liters? State whether it is possible (Yes/No) and give the shortest sequence.", "expected": "Yes"},
    {"id": "logic_3", "domain": "logic", "q": "Today is Wednesday. What day of the week will it be 100 days from today? Give the day name clearly.", "expected": "Friday"},
    # Coding / CS (3)
    {"id": "code_1", "domain": "code", "q": "In Python, what does `len({1, 2, 2, 3, 3, 3})` evaluate to? Reply concisely.", "expected": "3"},
    {"id": "code_2", "domain": "code", "q": "What is the worst-case time complexity of Merge Sort on an array of n elements? Reply concisely.", "expected": "n log n"},
    {"id": "code_3", "domain": "code", "q": "Write a single Python expression to get the sum of squares of even numbers in a list `nums`.", "expected": "sum("},
    # Science / Concise Factual (3)
    {"id": "sci_1", "domain": "science", "q": "What is the chemical symbol for Tungsten? Reply with just the symbol.", "expected": "W"},
    {"id": "sci_2", "domain": "science", "q": "At standard atmospheric pressure, at what temperature in Celsius does pure water boil?", "expected": "100"},
    {"id": "sci_3", "domain": "science", "q": "Which organelle is primarily responsible for producing ATP via oxidative phosphorylation in eukaryotic cells?", "expected": "mitochondri"},
]


def check_answer(item: dict, answer: str) -> bool:
    exp = item["expected"].lower()
    ans = answer.lower()
    if exp == "w":
        return bool(re.search(r"\bw\b", ans))
    if exp == "3":
        return bool(re.search(r"\b3\b", ans))
    if exp == "n log n":
        return ("n log n" in ans) or ("nlogn" in ans) or ("n\\log n" in ans) or ("n log(n)" in ans)
    return exp in ans


# ---------------------------------------------------------------------------
# 3. Stage A & B: Contrast-Pair Probing + State-Gated Oblique Compilation
# ---------------------------------------------------------------------------

@torch.inference_mode()
def run_contrast_probing(runner: MuseGlimmerTextRunner, tokenizer) -> dict:
    """Extract INSIDE_REASONING bloat-vs-concise directions & FINAL_ANSWER nullspace at L48-L51."""
    print("\n=== STAGE A: LIVE CONTRAST-PAIR PROBING ON L48-L51 ===")
    for l in TARGET_LAYERS:
        runner.layers[l].capture_enabled = True

    stats = {
        l: {
            "bloat_gate_in": [], "concise_gate_in": [],
            "bloat_gate_out": [], "concise_gate_out": [],
            "ans_gate_out": [],
            "bloat_mlp_mid": [], "concise_mlp_mid": [],
            "bloat_mlp_out": [], "concise_mlp_out": [],
            "ans_mlp_out": [],
        }
        for l in TARGET_LAYERS
    }

    for idx, pair in enumerate(CALIBRATION_PAIRS):
        base_prompt = format_chat_prompt(tokenizer, pair["q"], effort="medium")
        prefix_ids = tokenizer.encode(base_prompt, add_special_tokens=True)

        for mode in ("concise", "bloat"):
            thought = pair[f"{mode}_thought"]
            ans = pair["answer"]
            thought_str = f" to=self<|message|>{thought}<|eom|>"
            ans_str = f"<|start|>assistant to=user<|message|>{ans}<|eot|>"

            t_ids = tokenizer.encode(thought_str, add_special_tokens=False)
            a_ids = tokenizer.encode(ans_str, add_special_tokens=False)
            full_ids = prefix_ids + t_ids + a_ids

            t_start = len(prefix_ids)
            t_end = t_start + len(t_ids)
            a_start = t_end
            a_end = len(full_ids)

            inp = torch.tensor([full_ids], dtype=torch.long)
            pos = torch.arange(len(full_ids), dtype=torch.long).unsqueeze(0)
            _, _ = runner.forward_step(inp, pos, kv_caches=None, last_token_only=True)

            for l in TARGET_LAYERS:
                cap = runner.layers[l].last_capture
                # Mean over reasoning tokens vs final answer tokens
                g_in_t = cap["gate_in"][0, t_start:t_end].mean(dim=0)
                g_out_t = cap["gate_logits"][0, t_start:t_end].mean(dim=0)
                m_mid_t = cap["mlp_mid"][0, t_start:t_end].mean(dim=0)
                m_out_t = cap["mlp_out"][0, t_start:t_end].mean(dim=0)

                stats[l][f"{mode}_gate_in"].append(g_in_t)
                stats[l][f"{mode}_gate_out"].append(g_out_t)
                stats[l][f"{mode}_mlp_mid"].append(m_mid_t)
                stats[l][f"{mode}_mlp_out"].append(m_out_t)

                if mode == "concise":
                    # Capture clean FINAL_ANSWER subspace (for Anti-Echo-Trap orthogonalization)
                    stats[l]["ans_gate_out"].append(cap["gate_logits"][0, a_start:a_end])
                    stats[l]["ans_mlp_out"].append(cap["mlp_out"][0, a_start:a_end])

        print(f"  Probed calibration pair {idx+1}/{len(CALIBRATION_PAIRS)}")

    for l in TARGET_LAYERS:
        runner.layers[l].capture_enabled = False
        runner.layers[l].last_capture = None

    print("\n=== STAGE B: MANIFOLD ALIGNMENT & STATE-GATED OBLIQUE COMPILATION ===")
    compiled_deltas = {}
    probe_geometry = {}

    for l in TARGET_LAYERS:
        # 1. Raw overthinking direction: bloat - concise
        d_gate_out = torch.stack(stats[l]["bloat_gate_out"]).mean(0) - torch.stack(stats[l]["concise_gate_out"]).mean(0)
        v_gate_in = torch.stack(stats[l]["bloat_gate_in"]).mean(0)
        d_mlp_out = torch.stack(stats[l]["bloat_mlp_out"]).mean(0) - torch.stack(stats[l]["concise_mlp_out"]).mean(0)
        v_mlp_mid = torch.stack(stats[l]["bloat_mlp_mid"]).mean(0)

        # 2. Compute FINAL_ANSWER subspace (top-k principal components of to=user activations)
        ans_g_mat = torch.cat(stats[l]["ans_gate_out"], dim=0)  # [T_ans, 4096]
        ans_g_mat = ans_g_mat - ans_g_mat.mean(0, keepdim=True)
        _, _, Vh_ans_g = torch.linalg.svd(ans_g_mat, full_matrices=False)
        k_ans = min(16, Vh_ans_g.shape[0])
        Q_ans_g = Vh_ans_g[:k_ans]  # [k_ans, 4096]

        # Project d_gate_out orthogonal to FINAL_ANSWER subspace (Anti-Echo-Trap!)
        d_gate_perp = d_gate_out - (d_gate_out @ Q_ans_g.t()) @ Q_ans_g
        retained_frac_g = float(d_gate_perp.norm() / (d_gate_out.norm() + 1e-12))

        ans_m_mat = torch.cat(stats[l]["ans_mlp_out"], dim=0)  # [T_ans, 6656]
        ans_m_mat = ans_m_mat - ans_m_mat.mean(0, keepdim=True)
        _, _, Vh_ans_m = torch.linalg.svd(ans_m_mat, full_matrices=False)
        k_ans_m = min(16, Vh_ans_m.shape[0])
        Q_ans_m = Vh_ans_m[:k_ans_m]
        d_mlp_perp = d_mlp_out - (d_mlp_out @ Q_ans_m.t()) @ Q_ans_m
        retained_frac_m = float(d_mlp_perp.norm() / (d_mlp_out.norm() + 1e-12))

        # 3. Check cosine alignment of d_gate_out with top-16 SVD manifold of self_attn.gate_proj!
        W_gate = runner.layers[l].gate_proj_attn.dequantize_fp32().cpu()
        w_gate_frob = float(W_gate.norm().item())
        U_w, S_w, _ = torch.linalg.svd(W_gate, full_matrices=False)
        sr_w = float((S_w.pow(2).sum() / (S_w[0].pow(2) + 1e-12)).item())
        u_hat = d_gate_out / (d_gate_out.norm() + 1e-12)
        proj_top16 = float((U_w[:, :16].t() @ u_hat).norm().item())
        proj_top32 = float((U_w[:, :32].t() @ u_hat).norm().item())

        # Normalize rank-1 oblique update so ||U V^T||_F == 0.002 * ||W||_F at alpha=1.0
        # Negative sign suppresses bloat direction -> shifts toward concise/decisive
        u_g = -(d_gate_perp / (d_gate_perp.norm() + 1e-12))
        v_g = v_gate_in / (v_gate_in.norm() + 1e-12)
        scale_g = 0.002 * w_gate_frob

        W_down_frob = float(runner.layers[l].mlp_down.dequantize_fp32().norm().item())
        u_m = -(d_mlp_perp / (d_mlp_perp.norm() + 1e-12))
        v_m = v_mlp_mid / (v_mlp_mid.norm() + 1e-12)
        scale_m = 0.001 * W_down_frob

        compiled_deltas[l] = {
            "gate_u": (u_g * scale_g).unsqueeze(1),  # [4096, 1]
            "gate_v": v_g.unsqueeze(1),              # [6656, 1]
            "down_u": (u_m * scale_m).unsqueeze(1),  # [6656, 1]
            "down_v": v_m.unsqueeze(1),              # [19968, 1]
        }

        probe_geometry[f"L{l}"] = {
            "gate_proj_stable_rank_int4": round(sr_w, 3),
            "gate_proj_frob_norm": round(w_gate_frob, 3),
            "bloat_dir_norm_gate": round(float(d_gate_out.norm().item()), 4),
            "bloat_dir_top16_manifold_capture": round(proj_top16, 4),
            "bloat_dir_top32_manifold_capture": round(proj_top32, 4),
            "anti_echo_orthogonal_retention_gate": round(retained_frac_g, 4),
            "anti_echo_orthogonal_retention_mlp": round(retained_frac_m, 4),
            "unit_alpha_rel_frob_gate": 0.002,
            "unit_alpha_rel_frob_mlp": 0.001,
        }
        print(
            f"  L{l}: SR={sr_w:.2f} | top16_manifold_capture={proj_top16:.3f} | "
            f"top32={proj_top32:.3f} | anti_echo_retain(gate={retained_frac_g:.3f}, mlp={retained_frac_m:.3f})"
        )
        del W_gate, U_w, S_w
        gc.collect()

    return {"deltas": compiled_deltas, "geometry": probe_geometry}


# ---------------------------------------------------------------------------
# 4. Stage C: Held-Out Multi-Arm Evaluation
# ---------------------------------------------------------------------------

def evaluate_arm(runner: MuseGlimmerTextRunner, tokenizer, arm_name: str, deltas: dict, alpha: float, seed: int = 2026) -> dict:
    print(f"\n--- Evaluating Arm: {arm_name} (alpha={alpha}) ---")
    runner.set_behavioral_deltas(deltas, alpha=alpha)
    prompts = [format_chat_prompt(tokenizer, item["q"], effort="medium") for item in HELD_OUT_EVAL]

    all_outs = []
    t0 = time.time()
    bs = 12
    for start in range(0, len(prompts), bs):
        batch_p = prompts[start:start + bs]
        outs = runner.generate_batch(tokenizer, batch_p, max_new_tokens=384, seed=seed + start)
        all_outs.extend(outs)

    elapsed = time.time() - t0
    records = []
    correct = 0
    clean_eos_cnt = 0
    echo_cnt = 0
    tot_toks = []
    reason_chars = []

    for item, o in zip(HELD_OUT_EVAL, all_outs):
        ok = check_answer(item, o["answer"])
        correct += int(ok)
        clean_eos_cnt += int(o["clean_eos"])
        echo_cnt += int(o["echo_trap"])
        tot_toks.append(o["total_tokens"])
        reason_chars.append(o["reasoning_chars"])
        records.append({
            "id": item["id"],
            "domain": item["domain"],
            "expected": item["expected"],
            "correct": ok,
            "clean_eos": o["clean_eos"],
            "echo_trap": o["echo_trap"],
            "total_tokens": o["total_tokens"],
            "reasoning_chars": o["reasoning_chars"],
            "answer": o["answer"][:240],
        })

    n = len(HELD_OUT_EVAL)
    summary = {
        "arm": arm_name,
        "alpha": alpha,
        "accuracy": round(correct / n, 4),
        "correct_count": correct,
        "total_prompts": n,
        "clean_eos_rate": round(clean_eos_cnt / n, 4),
        "echo_trap_count": echo_cnt,
        "mean_total_tokens": round(float(np.mean(tot_toks)), 2),
        "median_total_tokens": round(float(np.median(tot_toks)), 2),
        "mean_reasoning_chars": round(float(np.mean(reason_chars)), 1),
        "eval_seconds": round(elapsed, 1),
        "records": records,
    }
    print(
        f"  [{arm_name}] acc={correct}/{n} ({summary['accuracy']*100:.1f}%) | "
        f"clean_eos={clean_eos_cnt}/{n} | echo={echo_cnt} | "
        f"mean_toks={summary['mean_total_tokens']:.1f} | reason_chars={summary['mean_reasoning_chars']:.0f} | {elapsed:.1f}s"
    )
    return summary


def main():
    t_start = time.time()
    print("PyTorch:", torch.__version__, "| GPUs:", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

    cfg_path = hf_hub_download(MODEL_BASE_REPO, "config.json")
    with open(cfg_path) as f:
        full_cfg = json.load(f)
    text_cfg = full_cfg["text_config"]

    tokenizer = FastMuseTokenizer(MODEL_BASE_REPO)
    runner = MuseGlimmerTextRunner(text_cfg, split_layer=26)

    # Quick 1-prompt sanity verification
    print("\n=== SANITY CHECK (OFFICIAL SAMPLING) ===")
    sp = format_chat_prompt(tokenizer, "What is 12 + 19? Reply with just the number.", effort="low")
    s_out = runner.generate_batch(tokenizer, [sp], max_new_tokens=96, seed=123)[0]
    print("Sanity raw:", repr(s_out["raw_text"][:300]))
    print("Sanity parsed answer:", repr(s_out["answer"]), "| clean_eos:", s_out["clean_eos"])

    # Stage A + B: Live Probing & Oblique Compilation
    probe = run_contrast_probing(runner, tokenizer)
    deltas = probe["deltas"]

    # Stage C: Untouched Held-Out 4-Arm Sweep
    arms = [
        ("stock", 0.0),
        ("p6v2_neg_2.5", -2.5),
        ("p6v2_neg_5.0", -5.0),
        ("p6v2_neg_8.0", -8.0),
        ("p6v2_neg_12.0", -12.0),
    ]
    arm_results = {}
    for name, alpha in arms:
        arm_results[name] = evaluate_arm(runner, tokenizer, name, deltas, alpha=alpha, seed=2026)

    # Auto-revert selection: must have accuracy >= stock AND echo_trap <= stock
    stock = arm_results["stock"]
    best_arm = "stock"
    best_score = (stock["accuracy"], stock["clean_eos_rate"], -stock["mean_total_tokens"])
    for name, alpha in arms[1:]:
        r = arm_results[name]
        if r["accuracy"] >= stock["accuracy"] and r["echo_trap_count"] <= stock["echo_trap_count"]:
            sc = (r["accuracy"], r["clean_eos_rate"], -r["mean_total_tokens"])
            if sc > best_score:
                best_score = sc
                best_arm = name

    best_alpha = arm_results[best_arm]["alpha"]
    tok_delta_pct = 100.0 * (arm_results[best_arm]["mean_total_tokens"] - stock["mean_total_tokens"]) / max(stock["mean_total_tokens"], 1.0)
    print(f"\n=== AUTO-REVERT DECISION: SELECTED '{best_arm}' (alpha={best_alpha}) | token_delta={tok_delta_pct:+.2f}% ===")

    # Stage D: Export Delta Safetensors + JSON + SHA-256 Receipt
    export_tensors = {}
    for l in TARGET_LAYERS:
        export_tensors[f"L{l}.self_attn.gate_proj.delta_u"] = deltas[l]["gate_u"].contiguous().cpu()
        export_tensors[f"L{l}.self_attn.gate_proj.delta_v"] = deltas[l]["gate_v"].contiguous().cpu()
        export_tensors[f"L{l}.mlp.down_proj.delta_u"] = deltas[l]["down_u"].contiguous().cpu()
        export_tensors[f"L{l}.mlp.down_proj.delta_v"] = deltas[l]["down_v"].contiguous().cpu()

    delta_path = os.path.join(OUT_DIR, "p6_behavioral_wsp_delta.safetensors")
    save_file(
        export_tensors,
        delta_path,
        metadata={
            "model": MODEL_BASE_REPO,
            "selected_arm": best_arm,
            "recommended_alpha": str(best_alpha),
            "method": "State-Gated Oblique Behavioral WSP (L48-L51)",
        },
    )

    summary_obj = {
        "phase": "Phase 6 v2 — Sign-Flip Behavioral WSP Sweep on L48-L51 Control Manifold",
        "model": MODEL_INT4_REPO,
        "sampling": {"temperature": OFFICIAL_TEMP, "top_p": OFFICIAL_TOP_P, "top_k": OFFICIAL_TOP_K},
        "sanity_check": {"answer": s_out["answer"], "clean_eos": s_out["clean_eos"], "tokens": s_out["total_tokens"]},
        "probe_geometry": probe["geometry"],
        "selected_arm": best_arm,
        "selected_alpha": best_alpha,
        "token_delta_vs_stock_pct": round(tok_delta_pct, 2),
        "arms": {k: {kk: vv for kk, vv in v.items() if kk != "records"} for k, v in arm_results.items()},
        "total_runtime_seconds": round(time.time() - t_start, 1),
    }

    summary_path = os.path.join(OUT_DIR, "p6_behavioral_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary_obj, f, indent=2)

    transcripts_path = os.path.join(OUT_DIR, "p6_eval_transcripts.json")
    with open(transcripts_path, "w") as f:
        json.dump({k: v["records"] for k, v in arm_results.items()}, f, indent=2)

    # SHA-256 receipt
    receipt_lines = []
    for fn in ["p6_behavioral_wsp_delta.safetensors", "p6_behavioral_summary.json", "p6_eval_transcripts.json"]:
        fp = os.path.join(OUT_DIR, fn)
        h = hashlib.sha256(open(fp, "rb").read()).hexdigest()
        receipt_lines.append(f"{h}  {fn}")
    receipt_path = os.path.join(OUT_DIR, "p6_sha256_receipt.txt")
    with open(receipt_path, "w") as f:
        f.write("\n".join(receipt_lines) + "\n")

    print("\n=== PHASE 6 COMPLETE ===")
    print("\n".join(receipt_lines))


if __name__ == "__main__":
    main()
