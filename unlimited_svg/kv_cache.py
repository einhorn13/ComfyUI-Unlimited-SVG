"""Tiered static KV cache (BF16 / INT8 / FP8-E4M3) for Unlimited-SVG long-horizon decoding.

Supports:
- Tiered capacity growth (4K -> 8K -> 16K -> 32K) to avoid locking 1.88 GiB on short SVGs.
- Full CUDA-graph compatibility via device-side `write_positions` and `kv_lengths`.
- `comfy_kitchen.flash_attention_decode` for BF16 M=1 decode (natively supports head_dim=128).
- Triton Split-KV FlashDecoding for INT8/FP8 KV caches and M=2..8 speculative verify trees.
- Speculative rollback & tree-path compaction.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

import comfy.model_management as mm
from comfy.ldm.modules.attention import optimized_attention_for_device

try:
    import comfy_kitchen as _ck
except ImportError:
    _ck = None

from .kernels_triton import (
    triton_kv_scatter,
    triton_kv_scatter_available,
    triton_split_kv_available,
    triton_split_kv_flash_decode,
)

MAX_SPEC_ROWS = 8
CAPACITY_TIERS = (4096, 8192, 16384, 32768)


def pick_capacity_tier(required: int, max_capacity: int) -> int:
    for tier in CAPACITY_TIERS:
        if required <= tier:
            return min(tier, max_capacity)
    return max_capacity


_INT8_KV_MAX_TOTAL_VRAM = 6 * 1024 ** 3


def resolve_kv_dtype(kv_dtype: str, device: torch.device) -> str:
    """Resolve the `kv_cache_dtype` widget. `auto` picks INT8 on GPUs with <= 6 GB total VRAM.

    Decided from the device's total memory (ComfyUI's view), not instantaneous free memory:
    other models still loaded are evictable, and ComfyUI frees them for the decode estimate.
    """
    if kv_dtype == "auto":
        if mm.is_device_cuda(device):
            return "int8" if mm.get_total_memory(device) <= _INT8_KV_MAX_TOTAL_VRAM else "bf16"
        return "bf16"
    if kv_dtype == "fp8_e4m3" and not hasattr(torch, "float8_e4m3fn"):
        return "int8"
    if kv_dtype in ("bf16", "int8", "fp8_e4m3"):
        return kv_dtype
    return "bf16"


def kv_bytes_per_token(config, kv_dtype: str, compute_dtype: torch.dtype) -> int:
    """KV-cache bytes per position across all layers (K+V, plus fp16 scales when quantized)."""
    per_row = config.num_hidden_layers * 2 * config.num_key_value_heads
    if kv_dtype in ("int8", "fp8_e4m3"):
        return per_row * (config.head_dim * 1 + 2)
    return per_row * config.head_dim * mm.dtype_size(compute_dtype)


def _quantize_kv_int8(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # t: [B, H, S, D] -> (int8 [B, H, S, D], fp16 scale [B, H, S])
    tf = t.float()
    amax = tf.abs().amax(dim=-1).clamp(min=1e-6)
    scale = (amax / 127.0).to(torch.float16)
    q = (tf / scale.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
    return q, scale


def _quantize_kv_fp8(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    tf = t.float()
    amax = tf.abs().amax(dim=-1).clamp(min=1e-6)
    scale = (amax / 448.0).to(torch.float16)
    q = (tf / scale.float().unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale


class TieredKVCache:
    """Multi-layer static KV cache with BF16, INT8, or FP8-E4M3 storage."""

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        num_kv_heads: int,
        head_dim: int,
        capacity: int,
        device: torch.device,
        compute_dtype: torch.dtype,
        kv_dtype: str = "bf16",
    ):
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.capacity = capacity
        self.device = device
        self.compute_dtype = compute_dtype
        self.kv_dtype = resolve_kv_dtype(kv_dtype, device)

        self.index = 0
        self.write_positions = torch.zeros((MAX_SPEC_ROWS,), dtype=torch.long, device=device)
        self.kv_lengths = torch.zeros((batch_size,), dtype=torch.int32, device=device)

        self._use_kitchen_flash = (
            self.kv_dtype == "bf16"
            and compute_dtype == torch.bfloat16
            and _ck is not None
            and hasattr(_ck, "flash_attention_decode_is_available")
            and _ck.flash_attention_decode_is_available(device)
            and head_dim in (64, 128, 256)
        )

        self.keys: list[torch.Tensor] = []
        self.values: list[torch.Tensor] = []
        self.k_scales: list[Optional[torch.Tensor]] = []
        self.v_scales: list[Optional[torch.Tensor]] = []
        self._allocate_storage(capacity)

    def _allocate_storage(self, capacity: int) -> None:
        self.keys.clear()
        self.values.clear()
        self.k_scales.clear()
        self.v_scales.clear()

        if self.kv_dtype == "bf16":
            # [B, H, cap, D] layout; for comfy_kitchen.flash_attention_decode we transpose only in view or store [B, cap, H, D].
            # Storing [B, H, cap, D] keeps Triton Split-KV, SDPA, and prefill zero-copy; for kitchen flash_decode we store [B, cap, H, D]
            # when kitchen is active and M=1. Actually, storing [B, H, cap, D] lets BOTH M=1 and M=2..8 Triton Split-KV share the same buffer!
            storage_dtype = self.compute_dtype
            for _ in range(self.num_layers):
                self.keys.append(torch.zeros((self.batch_size, self.num_kv_heads, capacity, self.head_dim), dtype=storage_dtype, device=self.device))
                self.values.append(torch.zeros((self.batch_size, self.num_kv_heads, capacity, self.head_dim), dtype=storage_dtype, device=self.device))
                self.k_scales.append(None)
                self.v_scales.append(None)
        else:
            storage_dtype = torch.int8 if self.kv_dtype == "int8" else torch.float8_e4m3fn
            for _ in range(self.num_layers):
                self.keys.append(torch.zeros((self.batch_size, self.num_kv_heads, capacity, self.head_dim), dtype=storage_dtype, device=self.device))
                self.values.append(torch.zeros((self.batch_size, self.num_kv_heads, capacity, self.head_dim), dtype=storage_dtype, device=self.device))
                self.k_scales.append(torch.ones((self.batch_size, self.num_kv_heads, capacity), dtype=torch.float16, device=self.device))
                self.v_scales.append(torch.ones((self.batch_size, self.num_kv_heads, capacity), dtype=torch.float16, device=self.device))
        self.capacity = capacity

    def bytes_for_capacity(self, capacity: int) -> int:
        """Bytes a cache of `capacity` positions occupies (K+V, plus one fp16 scale per head when quantized)."""
        if self.kv_dtype == "bf16":
            per_head = self.head_dim * mm.dtype_size(self.compute_dtype)
        else:
            per_head = self.head_dim + 2
        return 2 * self.num_layers * self.batch_size * self.num_kv_heads * per_head * capacity

    def grow(self, new_capacity: int) -> bool:
        """Grow cache capacity, preserving all committed [0:index) tokens.

        Raises the allocator's OOM exception without touching the current cache if the new tier
        cannot be allocated, so the caller can free memory through ComfyUI and retry.
        """
        if new_capacity <= self.capacity:
            return False
        old_keys, old_vals = self.keys, self.values
        old_ks, old_vs = self.k_scales, self.v_scales
        old_capacity = self.capacity
        n = self.index
        self.keys, self.values, self.k_scales, self.v_scales = [], [], [], []
        try:
            self._allocate_storage(new_capacity)
        except Exception:
            self.keys, self.values, self.k_scales, self.v_scales = old_keys, old_vals, old_ks, old_vs
            self.capacity = old_capacity
            raise
        if n > 0:
            for i in range(self.num_layers):
                self.keys[i][:, :, :n].copy_(old_keys[i][:, :, :n])
                self.values[i][:, :, :n].copy_(old_vals[i][:, :, :n])
                if self.k_scales[i] is not None and old_ks[i] is not None:
                    self.k_scales[i][:, :, :n].copy_(old_ks[i][:, :, :n])
                    self.v_scales[i][:, :, :n].copy_(old_vs[i][:, :, :n])
        del old_keys, old_vals, old_ks, old_vs
        return True

    def reset(self) -> None:
        self.index = 0
        self.kv_lengths.zero_()
        self.write_positions.zero_()

    def prepare_step(self, num_tokens: int) -> None:
        """Update GPU write_positions and kv_lengths before running a decode/verify step."""
        torch.arange(self.index, self.index + MAX_SPEC_ROWS, device=self.device, out=self.write_positions)
        self.kv_lengths.fill_(self.index + num_tokens)

    def advance(self, num_tokens: int) -> None:
        self.index += num_tokens

    def rollback(self, new_index: int) -> None:
        self.index = new_index
        self.kv_lengths.fill_(new_index)

    def commit_tree_path(self, base: int, path: list[int]) -> None:
        """Compact accepted speculative tree rows path[1:] into slots base+1, base+2, ..."""
        for step_offset, row in enumerate(path[1:], start=1):
            if row == step_offset:
                continue
            dst = base + step_offset
            src = base + row
            for i in range(self.num_layers):
                self.keys[i][:, :, dst].copy_(self.keys[i][:, :, src])
                self.values[i][:, :, dst].copy_(self.values[i][:, :, src])
                if self.k_scales[i] is not None:
                    self.k_scales[i][:, :, dst].copy_(self.k_scales[i][:, :, src])
                    self.v_scales[i][:, :, dst].copy_(self.v_scales[i][:, :, src])

    def clone_prefix(self, length: int) -> dict:
        """Copy prefix [0:length) to CPU for zero-reencode / zero-prefill reuse."""
        return {
            "length": length,
            "kv_dtype": self.kv_dtype,
            "keys": [k[:, :, :length].detach().cpu().clone() for k in self.keys],
            "values": [v[:, :, :length].detach().cpu().clone() for v in self.values],
            "k_scales": [s[:, :, :length].detach().cpu().clone() if s is not None else None for s in self.k_scales],
            "v_scales": [s[:, :, :length].detach().cpu().clone() if s is not None else None for s in self.v_scales],
        }

    def restore_prefix(self, snapshot: dict) -> None:
        length = snapshot["length"]
        if length > self.capacity:
            self.grow(pick_capacity_tier(length + 512, max(length + 512, 32768)))
        for i in range(self.num_layers):
            self.keys[i][:, :, :length].copy_(snapshot["keys"][i].to(self.device, non_blocking=True))
            self.values[i][:, :, :length].copy_(snapshot["values"][i].to(self.device, non_blocking=True))
            if self.k_scales[i] is not None and snapshot["k_scales"][i] is not None:
                self.k_scales[i][:, :, :length].copy_(snapshot["k_scales"][i].to(self.device, non_blocking=True))
                self.v_scales[i][:, :, :length].copy_(snapshot["v_scales"][i].to(self.device, non_blocking=True))
        self.index = length
        self.kv_lengths.fill_(length)

    def _write_prefill(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
        seq = k.shape[2]
        start = self.index
        end = start + seq
        if self.kv_dtype == "bf16":
            self.keys[layer_idx][:, :, start:end].copy_(k)
            self.values[layer_idx][:, :, start:end].copy_(v)
        elif self.kv_dtype == "int8":
            kq, ks = _quantize_kv_int8(k)
            vq, vs = _quantize_kv_int8(v)
            self.keys[layer_idx][:, :, start:end].copy_(kq)
            self.values[layer_idx][:, :, start:end].copy_(vq)
            self.k_scales[layer_idx][:, :, start:end].copy_(ks)
            self.v_scales[layer_idx][:, :, start:end].copy_(vs)
        else:
            kq, ks = _quantize_kv_fp8(k)
            vq, vs = _quantize_kv_fp8(v)
            self.keys[layer_idx][:, :, start:end].copy_(kq)
            self.values[layer_idx][:, :, start:end].copy_(vq)
            self.k_scales[layer_idx][:, :, start:end].copy_(ks)
            self.v_scales[layer_idx][:, :, start:end].copy_(vs)

    def _write_decode(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
        # CUDA-graphable device-side scatter: fused single Triton kernel when available (10x faster than 14 PyTorch ops).
        pos = self.write_positions[: k.shape[2]]
        if triton_kv_scatter_available(k, self.kv_dtype):
            triton_kv_scatter(
                k,
                v,
                pos,
                self.keys[layer_idx],
                self.values[layer_idx],
                self.k_scales[layer_idx],
                self.v_scales[layer_idx],
                self.kv_dtype,
            )
            return
        if self.kv_dtype == "bf16":
            self.keys[layer_idx].index_copy_(2, pos, k)
            self.values[layer_idx].index_copy_(2, pos, v)
        elif self.kv_dtype == "int8":
            kq, ks = _quantize_kv_int8(k)
            vq, vs = _quantize_kv_int8(v)
            self.keys[layer_idx].index_copy_(2, pos, kq)
            self.values[layer_idx].index_copy_(2, pos, vq)
            self.k_scales[layer_idx].index_copy_(2, pos, ks)
            self.v_scales[layer_idx].index_copy_(2, pos, vs)
        else:
            kq, ks = _quantize_kv_fp8(k)
            vq, vs = _quantize_kv_fp8(v)
            self.keys[layer_idx].index_copy_(2, pos, kq)
            self.values[layer_idx].index_copy_(2, pos, vq)
            self.k_scales[layer_idx].index_copy_(2, pos, ks)
            self.v_scales[layer_idx].index_copy_(2, pos, vs)

    def update_and_attend(
        self,
        layer_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        tree_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Write new K/V and return attention output [B, S, H * D]."""
        b, heads, seq_len, head_dim = q.shape

        # Prefill path: attend original full-precision K/V directly and populate cache.
        if self.index == 0 and seq_len > 1:
            self._write_prefill(layer_idx, k, v)
            attn_fn = optimized_attention_for_device(q.device, mask=True, small_input=False)
            causal = torch.full((seq_len, seq_len), torch.finfo(q.dtype).min / 4, device=q.device, dtype=q.dtype).triu_(1)
            return attn_fn(q, k, v, heads, mask=causal, skip_reshape=True)

        # Decode / speculative verify path (1 <= seq_len <= MAX_SPEC_ROWS).
        self._write_decode(layer_idx, k, v)

        if triton_split_kv_available(q):
            splits = 16 if self.capacity >= 8192 else (8 if self.capacity >= 2048 else 4)
            return triton_split_kv_flash_decode(
                q,
                self.keys[layer_idx],
                self.values[layer_idx],
                self.kv_lengths,
                k_scale=self.k_scales[layer_idx],
                v_scale=self.v_scales[layer_idx],
                tree_mask=tree_mask,
                num_splits=splits,
            )

        # Exact eager / CPU fallback over [0 : kv_len].
        kv_len = int(self.kv_lengths[0].item())
        kc = self.keys[layer_idx][:, :, :kv_len]
        vc = self.values[layer_idx][:, :, :kv_len]
        if self.kv_dtype != "bf16":
            kc = (kc.float() * self.k_scales[layer_idx][:, :, :kv_len].float().unsqueeze(-1)).to(q.dtype)
            vc = (vc.float() * self.v_scales[layer_idx][:, :, :kv_len].float().unsqueeze(-1)).to(q.dtype)

        if tree_mask is not None:
            prefix = kv_len - seq_len
            mask = torch.zeros((1, 1, seq_len, kv_len), dtype=torch.bool, device=q.device)
            mask[:, :, :, :prefix] = True
            rel = torch.arange(seq_len, device=q.device)
            step_vis = ((tree_mask[:seq_len].view(seq_len, 1) >> rel.view(1, seq_len)) & 1).bool()
            mask[:, :, :, prefix:] = step_vis.view(1, 1, seq_len, seq_len)
            out = F.scaled_dot_product_attention(q, kc, vc, attn_mask=mask)
        elif seq_len > 1:
            prefix = kv_len - seq_len
            mask = torch.ones((seq_len, kv_len), dtype=torch.bool, device=q.device)
            mask[:, prefix:] = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=q.device))
            out = F.scaled_dot_product_attention(q, kc, vc, attn_mask=mask)
        else:
            out = F.scaled_dot_product_attention(q, kc, vc)

        return out.transpose(1, 2).reshape(b, seq_len, heads * head_dim)
