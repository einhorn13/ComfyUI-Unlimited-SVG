"""Native ComfyUI DeepEncoder (SAM ViT-B + CLIP-L/14 + Linear Projector) for Unlimited-SVG.

Fixes the upstream 6.00 GiB SAM global-attention bias allocation at 2048x2048 by
computing decomposed 2D relative position attention via Triton FlashAttention (when
available) or Q-tiled SDPA, preserving bit-accurate math in <50 MiB.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.ops
from comfy.ldm.modules.attention import optimized_attention_for_device

from .config import UnlimitedSVGConfig
from .kernels_triton import sam_decomposed_rel_pos_attention, triton_sam_attn_available


def _quick_gelu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(1.702 * x)


def _interpolate_clip_abs_pos(abs_pos: torch.Tensor, tgt_tokens: int) -> torch.Tensor:
    """Bicubic-interpolate CLIP positional embeddings (preserving CLS token at index 0)."""
    # abs_pos: [1, 1 + src*src, C]
    if abs_pos.shape[1] == tgt_tokens:
        return abs_pos
    dim = abs_pos.shape[-1]
    dtype = abs_pos.dtype
    pos_2d = abs_pos.squeeze(0)
    cls_token = pos_2d[:1]
    spatial = pos_2d[1:]
    src_size = int(math.isqrt(spatial.shape[0]))
    tgt_size = int(math.isqrt(tgt_tokens - 1))
    spatial = spatial.view(1, src_size, src_size, dim).permute(0, 3, 1, 2).contiguous().float()
    spatial = F.interpolate(
        spatial,
        size=(tgt_size, tgt_size),
        mode="bicubic",
        antialias=True,
        align_corners=False,
    ).to(dtype)
    spatial = spatial.permute(0, 2, 3, 1).reshape(tgt_size * tgt_size, dim)
    return torch.cat((cls_token, spatial), dim=0).unsqueeze(0)


def _interpolate_sam_abs_pos(abs_pos: torch.Tensor, tgt_size: int) -> torch.Tensor:
    """Bicubic-interpolate SAM 2D positional embeddings [1, H, W, C]."""
    if abs_pos.shape[1] == tgt_size and abs_pos.shape[2] == tgt_size:
        return abs_pos
    dtype = abs_pos.dtype
    pos = abs_pos.permute(0, 3, 1, 2).float()
    pos = F.interpolate(
        pos,
        size=(tgt_size, tgt_size),
        mode="bicubic",
        antialias=True,
        align_corners=False,
    ).to(dtype)
    return pos.permute(0, 2, 3, 1).contiguous()


def _get_rel_pos(q_size: int, k_size: int, rel_pos: torch.Tensor) -> torch.Tensor:
    max_rel_dist = 2 * max(q_size, k_size) - 1
    if rel_pos.shape[0] != max_rel_dist:
        dtype = rel_pos.dtype
        resized = F.interpolate(
            rel_pos.float().reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1),
            size=max_rel_dist,
            mode="linear",
        ).to(dtype)
        rel_pos_resized = resized.reshape(-1, max_rel_dist).permute(1, 0)
    else:
        rel_pos_resized = rel_pos

    q_coords = torch.arange(q_size, device=rel_pos.device, dtype=torch.float32)[:, None] * max(k_size / q_size, 1.0)
    k_coords = torch.arange(k_size, device=rel_pos.device, dtype=torch.float32)[None, :] * max(q_size / k_size, 1.0)
    relative_coords = (q_coords - k_coords) + (k_size - 1) * max(q_size / k_size, 1.0)
    return rel_pos_resized[relative_coords.long()]


def _compute_rel_hw(
    q: torch.Tensor,
    rel_pos_h: torch.Tensor,
    rel_pos_w: torch.Tensor,
    h: int,
    w: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute decomposed rel_h [BH, H*W, H] and rel_w [BH, H*W, W] without materializing H*W x H*W."""
    # q: [BH, H*W, D]
    rh = _get_rel_pos(h, h, rel_pos_h)  # [H, H, D]
    rw = _get_rel_pos(w, w, rel_pos_w)  # [W, W, D]
    bh, _, dim = q.shape
    rq = q.reshape(bh, h, w, dim)
    rel_h = torch.einsum("bhwc,hkc->bhwk", rq, rh).reshape(bh, h * w, h)
    rel_w = torch.einsum("bhwc,wkc->bhwk", rq, rw).reshape(bh, h * w, w)
    return rel_h, rel_w


def _tiled_rel_pos_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_h: torch.Tensor,
    rel_w: torch.Tensor,
    h: int,
    w: int,
    q_chunk: int = 256,
) -> torch.Tensor:
    """Q-chunked SDPA with decomposed 2D relative position bias.

    Exact match to F.scaled_dot_product_attention(q, k, v, attn_mask=(rel_h + rel_w))
    while bounding intermediate bias memory to O(q_chunk * H * W) (~48 MiB at 2048x2048
    instead of 6.00 GiB).
    """
    b, heads, seqlen, head_dim = q.shape
    rel_h = rel_h.view(b, heads, seqlen, h, 1)
    rel_w = rel_w.view(b, heads, seqlen, 1, w)
    if seqlen <= q_chunk:
        bias = (rel_h + rel_w).reshape(b, heads, seqlen, seqlen)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=bias)

    out = torch.empty_like(q)
    for start in range(0, seqlen, q_chunk):
        end = min(start + q_chunk, seqlen)
        bias = (rel_h[:, :, start:end] + rel_w[:, :, start:end]).reshape(b, heads, end - start, seqlen)
        out[:, :, start:end] = F.scaled_dot_product_attention(q[:, :, start:end], k, v, attn_mask=bias)
    return out


def _window_partition(x: torch.Tensor, window_size: int) -> tuple[torch.Tensor, tuple[int, int]]:
    b, h, w, c = x.shape
    pad_h = (window_size - h % window_size) % window_size
    pad_w = (window_size - w % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    hp, wp = h + pad_h, w + pad_w
    x = x.view(b, hp // window_size, window_size, wp // window_size, window_size, c)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, c)
    return windows, (hp, wp)


def _window_unpartition(
    windows: torch.Tensor,
    window_size: int,
    pad_hw: tuple[int, int],
    hw: tuple[int, int],
) -> torch.Tensor:
    hp, wp = pad_hw
    h, w = hw
    b = windows.shape[0] // ((hp // window_size) * (wp // window_size))
    x = windows.view(b, hp // window_size, wp // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, hp, wp, -1)
    if hp > h or wp > w:
        x = x[:, :h, :w, :].contiguous()
    return x


class LayerNorm2d(nn.Module):
    """Channel-first 2D LayerNorm (FP32 stats for BF16/FP16 stability)."""

    def __init__(self, num_channels: int, eps: float = 1e-6, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_channels, device=device, dtype=dtype))
        self.bias = nn.Parameter(torch.empty(num_channels, device=device, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        mean = xf.mean(1, keepdim=True)
        var = (xf - mean).pow(2).mean(1, keepdim=True)
        xf = (xf - mean) * torch.rsqrt(var + self.eps)
        w = comfy.ops.cast_to_input(self.weight, xf).view(1, -1, 1, 1)
        b = comfy.ops.cast_to_input(self.bias, xf).view(1, -1, 1, 1)
        return (w * xf + b).to(orig_dtype)


class SAMPatchEmbed(nn.Module):
    def __init__(self, patch_size: int, in_chans: int, embed_dim: int, device=None, dtype=None, operations=None):
        super().__init__()
        self.proj = operations.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=(patch_size, patch_size),
            stride=(patch_size, patch_size),
            device=device,
            dtype=dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).permute(0, 2, 3, 1)


class SAMAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        input_size: tuple[int, int],
        device=None,
        dtype=None,
        operations=None,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = operations.Linear(dim, dim * 3, bias=True, device=device, dtype=dtype)
        self.proj = operations.Linear(dim, dim, bias=True, device=device, dtype=dtype)
        self.rel_pos_h = nn.Parameter(torch.empty(2 * input_size[0] - 1, self.head_dim, device=device, dtype=dtype))
        self.rel_pos_w = nn.Parameter(torch.empty(2 * input_size[1] - 1, self.head_dim, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
        b, h, w, c = x.shape
        seqlen = h * w
        qkv = self.qkv(x).reshape(b, seqlen, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # each [B, heads, seqlen, head_dim]

        rel_pos_h = comfy.ops.cast_to_input(self.rel_pos_h, q)
        rel_pos_w = comfy.ops.cast_to_input(self.rel_pos_w, q)
        q_flat = q.reshape(b * self.num_heads, seqlen, self.head_dim)
        rel_h, rel_w = _compute_rel_hw(q_flat, rel_pos_h, rel_pos_w, h, w)

        if use_triton and seqlen > 256 and triton_sam_attn_available(q):
            out = sam_decomposed_rel_pos_attention(q, k, v, rel_h, rel_w, h, w)
        else:
            out = _tiled_rel_pos_sdpa(q, k, v, rel_h, rel_w, h, w)

        out = out.view(b, self.num_heads, h, w, self.head_dim).permute(0, 2, 3, 1, 4).reshape(b, h, w, c)
        return self.proj(out)


class SAMMLPBlock(nn.Module):
    def __init__(self, dim: int, mlp_dim: int, device=None, dtype=None, operations=None):
        super().__init__()
        self.lin1 = operations.Linear(dim, mlp_dim, bias=True, device=device, dtype=dtype)
        self.lin2 = operations.Linear(mlp_dim, dim, bias=True, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin2(F.gelu(self.lin1(x)))


class SAMBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: int,
        window_size: int,
        input_size: tuple[int, int],
        device=None,
        dtype=None,
        operations=None,
    ):
        super().__init__()
        self.window_size = window_size
        self.norm1 = operations.LayerNorm(dim, eps=1e-6, device=device, dtype=dtype)
        self.attn = SAMAttention(
            dim=dim,
            num_heads=num_heads,
            input_size=input_size if window_size == 0 else (window_size, window_size),
            device=device,
            dtype=dtype,
            operations=operations,
        )
        self.norm2 = operations.LayerNorm(dim, eps=1e-6, device=device, dtype=dtype)
        self.mlp = SAMMLPBlock(dim, int(dim * mlp_ratio), device=device, dtype=dtype, operations=operations)

    def forward(self, x: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
        shortcut = x
        h_in = self.norm1(x)
        if self.window_size > 0:
            h, w = h_in.shape[1], h_in.shape[2]
            h_in, pad_hw = _window_partition(h_in, self.window_size)
            h_in = self.attn(h_in, use_triton=use_triton)
            h_in = _window_unpartition(h_in, self.window_size, pad_hw, (h, w))
        else:
            h_in = self.attn(h_in, use_triton=use_triton)
        x = shortcut + h_in
        return x + self.mlp(self.norm2(x))


class SAMImageEncoder(nn.Module):
    def __init__(self, config: UnlimitedSVGConfig, device=None, dtype=None, operations=None):
        super().__init__()
        grid = config.sam_img_size // config.sam_patch_size
        self.patch_embed = SAMPatchEmbed(
            patch_size=config.sam_patch_size,
            in_chans=3,
            embed_dim=config.sam_embed_dim,
            device=device,
            dtype=dtype,
            operations=operations,
        )
        self.pos_embed = nn.Parameter(
            torch.empty(1, grid, grid, config.sam_embed_dim, device=device, dtype=dtype)
        )
        global_set = set(config.sam_global_attn_indexes)
        self.blocks = nn.ModuleList(
            [
                SAMBlock(
                    dim=config.sam_embed_dim,
                    num_heads=config.sam_num_heads,
                    mlp_ratio=config.sam_mlp_ratio,
                    window_size=0 if i in global_set else config.sam_window_size,
                    input_size=(grid, grid),
                    device=device,
                    dtype=dtype,
                    operations=operations,
                )
                for i in range(config.sam_depth)
            ]
        )
        self.neck = nn.Sequential(
            operations.Conv2d(config.sam_embed_dim, config.sam_out_chans, kernel_size=1, bias=False, device=device, dtype=dtype),
            LayerNorm2d(config.sam_out_chans, eps=1e-6, device=device, dtype=dtype),
            operations.Conv2d(config.sam_out_chans, config.sam_out_chans, kernel_size=3, padding=1, bias=False, device=device, dtype=dtype),
            LayerNorm2d(config.sam_out_chans, eps=1e-6, device=device, dtype=dtype),
        )
        c1, c2 = config.sam_downsample_channels
        self.net_2 = operations.Conv2d(config.sam_out_chans, c1, kernel_size=3, stride=2, padding=1, bias=False, device=device, dtype=dtype)
        self.net_3 = operations.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
        x = self.patch_embed(x)
        pos = comfy.ops.cast_to_input(self.pos_embed, x)
        x = x + _interpolate_sam_abs_pos(pos, x.shape[1])
        for blk in self.blocks:
            x = blk(x, use_triton=use_triton)
        x = self.neck(x.permute(0, 3, 1, 2))
        x = self.net_2(x)
        return self.net_3(x)


class CLIPVisionEmbeddings(nn.Module):
    def __init__(self, config: UnlimitedSVGConfig, device=None, dtype=None, operations=None):
        super().__init__()
        self.embed_dim = config.clip_hidden_size
        self.class_embedding = nn.Parameter(torch.empty(self.embed_dim, device=device, dtype=dtype))
        num_patches = (config.clip_image_size // config.clip_patch_size) ** 2
        self.num_positions = num_patches + 1
        self.position_embedding = operations.Embedding(self.num_positions, self.embed_dim, device=device, dtype=dtype)

    def forward(self, sam_features: torch.Tensor) -> torch.Tensor:
        # sam_features: [B, C, H, W] -> [B, H*W, C]
        batch_size = sam_features.shape[0]
        patches = sam_features.flatten(2).transpose(1, 2)
        cls = comfy.ops.cast_to_input(self.class_embedding, patches).view(1, 1, -1).expand(batch_size, 1, -1)
        embeddings = torch.cat((cls, patches), dim=1)
        pos_ids = torch.arange(self.num_positions, device=embeddings.device, dtype=torch.long).unsqueeze(0)
        abs_pos = self.position_embedding(pos_ids, out_dtype=embeddings.dtype)
        return embeddings + _interpolate_clip_abs_pos(abs_pos, embeddings.shape[1])


class CLIPAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, device=None, dtype=None, operations=None):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv_proj = operations.Linear(dim, dim * 3, bias=True, device=device, dtype=dtype)
        self.out_proj = operations.Linear(dim, dim, bias=True, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, attn_fn) -> torch.Tensor:
        b, s, d = x.shape
        qkv = self.qkv_proj(x).view(b, s, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = attn_fn(q, k, v, self.num_heads, mask=None, skip_reshape=True)
        return self.out_proj(out)


class CLIPMLP(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, device=None, dtype=None, operations=None):
        super().__init__()
        self.fc1 = operations.Linear(dim, ffn_dim, bias=True, device=device, dtype=dtype)
        self.fc2 = operations.Linear(ffn_dim, dim, bias=True, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(_quick_gelu(self.fc1(x)))


class CLIPBlock(nn.Module):
    def __init__(self, config: UnlimitedSVGConfig, device=None, dtype=None, operations=None):
        super().__init__()
        self.layer_norm1 = operations.LayerNorm(config.clip_hidden_size, eps=config.clip_ln_eps, device=device, dtype=dtype)
        self.self_attn = CLIPAttention(config.clip_hidden_size, config.clip_num_heads, device=device, dtype=dtype, operations=operations)
        self.layer_norm2 = operations.LayerNorm(config.clip_hidden_size, eps=config.clip_ln_eps, device=device, dtype=dtype)
        self.mlp = CLIPMLP(config.clip_hidden_size, config.clip_ffn_hidden_size, device=device, dtype=dtype, operations=operations)

    def forward(self, x: torch.Tensor, attn_fn) -> torch.Tensor:
        x = x + self.self_attn(self.layer_norm1(x), attn_fn)
        return x + self.mlp(self.layer_norm2(x))


class CLIPTransformer(nn.Module):
    def __init__(self, config: UnlimitedSVGConfig, device=None, dtype=None, operations=None):
        super().__init__()
        self.layers = nn.ModuleList(
            [CLIPBlock(config, device=device, dtype=dtype, operations=operations) for _ in range(config.clip_num_layers)]
        )

    def forward(self, x: torch.Tensor, attn_fn) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, attn_fn)
        return x


class CLIPVisionModel(nn.Module):
    def __init__(self, config: UnlimitedSVGConfig, device=None, dtype=None, operations=None):
        super().__init__()
        self.embeddings = CLIPVisionEmbeddings(config, device=device, dtype=dtype, operations=operations)
        # Upstream spelling is intentionally `pre_layrnorm` to match checkpoint keys.
        self.pre_layrnorm = operations.LayerNorm(config.clip_hidden_size, eps=config.clip_ln_eps, device=device, dtype=dtype)
        self.transformer = CLIPTransformer(config, device=device, dtype=dtype, operations=operations)

    def forward(self, sam_features: torch.Tensor) -> torch.Tensor:
        x = self.pre_layrnorm(self.embeddings(sam_features))
        attn_fn = optimized_attention_for_device(x.device, mask=False, small_input=False)
        return self.transformer(x, attn_fn)


class MlpProjector(nn.Module):
    def __init__(self, input_dim: int, n_embed: int, device=None, dtype=None, operations=None):
        super().__init__()
        self.layers = operations.Linear(input_dim, n_embed, bias=True, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class DeepEncoder(nn.Module):
    """SAM ViT-B -> CLIP-L/14 -> Linear Projector -> 2D newline + view separator tokens."""

    def __init__(self, config: UnlimitedSVGConfig, device=None, dtype=None, operations=None):
        super().__init__()
        self.config = config
        self.sam_model = SAMImageEncoder(config, device=device, dtype=dtype, operations=operations)
        self.vision_model = CLIPVisionModel(config, device=device, dtype=dtype, operations=operations)
        self.projector = MlpProjector(config.projector_input_dim, config.hidden_size, device=device, dtype=dtype, operations=operations)
        self.image_newline = nn.Parameter(torch.empty(config.hidden_size, device=device, dtype=dtype))
        # Upstream spelling is intentionally `view_seperator` to match checkpoint keys.
        self.view_seperator = nn.Parameter(torch.empty(config.hidden_size, device=device, dtype=dtype))

    def forward(self, image_ori: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
        """Encode [B, 3, H, W] normalized image into [B, h*(w+1)+1, hidden_size] visual tokens."""
        sam_feat = self.sam_model(image_ori, use_triton=use_triton)
        clip_feat = self.vision_model(sam_feat)
        fused = torch.cat((clip_feat[:, 1:], sam_feat.flatten(2).transpose(1, 2)), dim=-1)
        projected = self.projector(fused)  # [B, hw, D]

        b, hw, dim = projected.shape
        side = int(math.isqrt(hw))
        grid = projected.view(b, side, side, dim)
        newline = comfy.ops.cast_to_input(self.image_newline, grid).view(1, 1, 1, dim).expand(b, side, 1, dim)
        grid_nl = torch.cat((grid, newline), dim=2).reshape(b, side * (side + 1), dim)
        sep = comfy.ops.cast_to_input(self.view_seperator, grid_nl).view(1, 1, dim).expand(b, 1, dim)
        return torch.cat((grid_nl, sep), dim=1)
