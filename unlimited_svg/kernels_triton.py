"""Fused Triton kernels for Unlimited-SVG (with pure PyTorch/comfy_kitchen fallbacks).

Provides four targeted GPU kernels that eliminate decode & prefill bottlenecks:
1. `sam_decomposed_rel_pos_attention`: FlashAttention-2 with on-the-fly decomposed
   2D relative position bias (`rel_h + rel_w`), avoiding the 6.00 GiB dense bias matrix
   at 2048x2048.
2. `triton_moe_decode`: CUDA-graphable, zero-sync GPU-indexed MoE decode across
   comfy_kitchen W4A8, W6A8, INT8 (ConvRot or plain), and BF16 banks:
   - M=1: coalesced low-warp GEMV with pure-ALU FP8 scale decode and streaming evict_first.
   - M=2..4 (speculative verify): single-CTA GPU-only unique-expert grouping loads each
     active expert's weights ONCE across all matching tokens in the verify batch.
   - Fused SwiGLU + zero-padding (`896 -> 1024`) kernel.
3. `triton_kv_scatter`: Single-kernel fused KV quantization (INT8 / FP8 / BF16) +
   CUDA-graphable scatter into static tiered KV cache.
4. `triton_split_kv_flash_decode`: Split-KV FlashDecoding for head_dim=128 (and 32/64)
   supporting BF16, INT8, and FP8-E4M3 KV caches, with tensor-core multi-query KV reuse
   for M=2..16 speculative verification (reads K/V from DRAM once across all queries).
"""

from __future__ import annotations

import math
import os
from typing import Optional

import torch
import torch.nn.functional as F

from comfy.quant_ops import QuantizedTensor

try:
    import comfy_kitchen as _ck
    from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_activation
    from comfy_kitchen.tensor.w4a8_packed import default_w4a8_codebook
except ImportError:
    _ck = None
    _build_hadamard = None
    _rotate_activation = None
    default_w4a8_codebook = None

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    _TRITON_AVAILABLE = False


def _launch_triton(jit_fn, grid, *args, **kwargs):
    """Launch a Triton JIT kernel safely under both native and cudaMallocAsync CUDA graph capture.

    Under PyTorch's ``cudaMallocAsync`` allocator (ComfyUI's default ``--cuda-malloc``),
    tensors allocated inside ``torch.cuda.graph()`` hold virtual graph-memory addresses
    that fail Triton's C launcher ``cuPointerGetAttribute`` validation. Passing the raw
    ``uint64`` data pointers of already-verified CUDA tensors to the compiled kernel takes
    Triton's ``PyLong`` fast path and records cleanly into the CUDA graph.
    """
    if (
        torch.cuda.is_current_stream_capturing()
        and hasattr(torch.cuda, "get_allocator_backend")
        and torch.cuda.get_allocator_backend() == "cudaMallocAsync"
    ):
        dev = torch.cuda.current_device()
        kernel = jit_fn.run(*args, grid=grid, warmup=True, **kwargs)
        cache_entry = getattr(jit_fn, "device_caches", {}).get(dev)
        if kernel is not None and cache_entry is not None and len(cache_entry) >= 5:
            binder = cache_entry[4]
            bound_args, _, _ = binder(*args, **kwargs)
            g = grid(bound_args) if callable(grid) else grid
            g0 = g[0]
            g1 = g[1] if len(g) > 1 else 1
            g2 = g[2] if len(g) > 2 else 1
            if hasattr(kernel, "result"):
                kernel = kernel.result()
            vals = []
            for idx, v in enumerate(bound_args.values()):
                if isinstance(v, torch.Tensor):
                    if not v.is_cuda:
                        raise ValueError(f"Pointer argument (at {idx}) must be a CUDA tensor")
                    vals.append(int(v.data_ptr()))
                else:
                    vals.append(v)
            stream = torch.cuda.current_stream(dev).cuda_stream
            lm = kernel.launch_metadata(g, stream, *bound_args.values())
            kernel.run(
                g0, g1, g2, stream, kernel.function, kernel.packed_metadata, lm,
                triton.knobs.runtime.launch_enter_hook,
                triton.knobs.runtime.launch_exit_hook,
                *vals,
            )
            return kernel
    return jit_fn[grid](*args, **kwargs)


if _TRITON_AVAILABLE:

    @triton.jit
    def _decode_e4m3_pos_alu(u8_val):
        """Decode positive finite float8_e4m3fn scale -> fp32 in 5 register ALU ops (SM 8.0+ safe)."""
        u = u8_val.to(tl.int32) & 0x7F
        exp = (u >> 3) & 0xF
        mant = u & 7
        norm_f = (((exp + 120) << 23) | (mant << 20)).to(tl.float32, bitcast=True)
        sub_f = mant.to(tl.float32) * 0.001953125
        return tl.where(exp > 0, norm_f, sub_f)

    @triton.jit
    def _decode_e4m3_signed_alu(u8_val):
        """Decode signed finite float8_e4m3fn -> fp32 in register ALU ops (SM 8.0+ safe)."""
        raw = u8_val.to(tl.int32)
        sign_bit = raw & 0x80
        u = raw & 0x7F
        exp = (u >> 3) & 0xF
        mant = u & 7
        norm_f = ((sign_bit << 24) | ((exp + 120) << 23) | (mant << 20)).to(tl.float32, bitcast=True)
        sub_f = mant.to(tl.float32) * 0.001953125
        sub_signed = tl.where(sign_bit != 0, -sub_f, sub_f)
        return tl.where(exp > 0, norm_f, sub_signed)


# ==============================================================================
# 1. SAM Decomposed 2D Relative-Position FlashAttention
# ==============================================================================

def triton_sam_attn_available(q: torch.Tensor) -> bool:
    return (
        _TRITON_AVAILABLE
        and q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and q.shape[-1] in (32, 64, 128)
    )


if _TRITON_AVAILABLE:

    @triton.jit
    def _sam_rel_pos_flash_kernel(
        Q_ptr, K_ptr, V_ptr, RH_ptr, RW_ptr, Out_ptr,
        stride_q_bh, stride_q_l, stride_q_d,
        stride_k_bh, stride_k_l, stride_k_d,
        stride_v_bh, stride_v_l, stride_v_d,
        stride_rh_bh, stride_rh_l, stride_rh_h,
        stride_rw_bh, stride_rw_l, stride_rw_w,
        stride_o_bh, stride_o_l, stride_o_d,
        L, H, W, sm_scale,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_m = offs_m < L

        q_ptrs = Q_ptr + pid_bh * stride_q_bh + offs_m[:, None] * stride_q_l + offs_d[None, :] * stride_q_d
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        for start_n in range(0, L, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < L

            k_ptrs = K_ptr + pid_bh * stride_k_bh + offs_n[:, None] * stride_k_l + offs_d[None, :] * stride_k_d
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale

            kh = offs_n // W
            kw = offs_n % W
            rh = tl.load(
                RH_ptr + pid_bh * stride_rh_bh + offs_m[:, None] * stride_rh_l + kh[None, :] * stride_rh_h,
                mask=mask_m[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.float32)
            rw = tl.load(
                RW_ptr + pid_bh * stride_rw_bh + offs_m[:, None] * stride_rw_l + kw[None, :] * stride_rw_w,
                mask=mask_m[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.float32)

            qk = qk + rh + rw
            qk = tl.where(mask_n[None, :], qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            l_ij = tl.sum(p, axis=1)
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, None]

            v_ptrs = V_ptr + pid_bh * stride_v_bh + offs_n[:, None] * stride_v_l + offs_d[None, :] * stride_v_d
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)
            acc = acc + tl.dot(p.to(v.dtype), v).to(tl.float32)
            m_i = m_ij

        acc = acc / l_i[:, None]
        o_ptrs = Out_ptr + pid_bh * stride_o_bh + offs_m[:, None] * stride_o_l + offs_d[None, :] * stride_o_d
        tl.store(o_ptrs, acc.to(Out_ptr.dtype.element_ty), mask=mask_m[:, None])


def sam_decomposed_rel_pos_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_h: torch.Tensor,
    rel_w: torch.Tensor,
    h: int,
    w: int,
) -> torch.Tensor:
    """FlashAttention-2 with on-the-fly decomposed 2D relative position bias."""
    b, heads, seqlen, head_dim = q.shape
    bh = b * heads
    qf = q.reshape(bh, seqlen, head_dim).contiguous()
    kf = k.reshape(bh, seqlen, head_dim).contiguous()
    vf = v.reshape(bh, seqlen, head_dim).contiguous()
    rh = rel_h.reshape(bh, seqlen, h).contiguous()
    rw = rel_w.reshape(bh, seqlen, w).contiguous()
    out = torch.empty_like(qf)

    block_m = 64
    block_n = 64
    grid = (triton.cdiv(seqlen, block_m), bh)
    _launch_triton(
        _sam_rel_pos_flash_kernel, grid,
        qf, kf, vf, rh, rw, out,
        qf.stride(0), qf.stride(1), qf.stride(2),
        kf.stride(0), kf.stride(1), kf.stride(2),
        vf.stride(0), vf.stride(1), vf.stride(2),
        rh.stride(0), rh.stride(1), rh.stride(2),
        rw.stride(0), rw.stride(1), rw.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        seqlen, h, w, head_dim ** -0.5,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        num_warps=4,
        num_stages=2,
    )
    return out.view(b, heads, seqlen, head_dim)


# ==============================================================================
# 2. Zero-Sync GPU-Indexed Grouped MoE Decode (W4A8 / W6A8 / INT8 / BF16)
# ==============================================================================

def _bank_mode(bank, weight=None) -> Optional[str]:
    """Classify an UnlimitedMoEExperts bank for Triton GPU-indexed decode.

    `weight` is the bank weight yielded by ComfyUI's cast context (`bank._cast_bank`), which is
    already device-resident and has any weight functions applied. Without it the module's own
    `weight` is inspected and must be resident with no pending weight functions.
    """
    if weight is not None:
        w = weight
    else:
        w = getattr(bank, "weight", None)
        if w is None:
            return None
        if getattr(bank, "comfy_force_forward", False) or getattr(bank, "comfy_force_cast_weights", False):
            return None
        if len(getattr(bank, "weight_function", ())) > 0 or len(getattr(bank, "bias_function", ())) > 0:
            return None
        if getattr(bank, "bias", None) is not None:
            return None

    if isinstance(w, QuantizedTensor):
        if not w._qdata.is_cuda or getattr(w._params, "transposed", False) or getattr(w._params, "tiled", False):
            return None
        if w._layout_cls == "AsymW4A8Int8Layout":
            if getattr(w._params, "mma_packed", False) or w._qdata.ndim != 2:
                return None
            if w._params.correction is not None or w._params.group_size != 16:
                return None
            if w._params.scale.dtype != torch.float8_e4m3fn:
                return None
            k = bank.in_features
            cols = w._qdata.shape[1]
            bits = (cols * 8) // k if k > 0 else 0
            if bits == 4 and cols * 2 == k:
                return "w4a8"
            if bits == 6 and cols * 4 == k * 3:
                return "w6a8"
            return None
        if w._layout_cls == "TensorWiseINT8Layout" and w._qdata.ndim == 2:
            if w._params.scale.ndim not in (1, 2):
                return None
            return "int8_convrot" if getattr(w._params, "convrot", False) else "int8_plain"
        return None

    if torch.is_tensor(w) and w.is_cuda and w.dtype in (torch.bfloat16, torch.float16):
        return "fp"
    return None


def triton_moe_supported(gate_up_bank, down_bank, x: torch.Tensor, gate_up_weight=None, down_weight=None) -> bool:
    if not _TRITON_AVAILABLE or not x.is_cuda:
        return False
    m_gu = _bank_mode(gate_up_bank, gate_up_weight)
    m_dn = _bank_mode(down_bank, down_weight)
    if m_gu is None or m_dn is None:
        return False
    if gate_up_bank.in_features % 64 != 0 or down_bank.in_features % 64 != 0:
        return False
    return True


def _quantize_input_once(x: torch.Tensor, convrot: bool, convrot_groupsize: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate (optional) and dynamically row-quantize x [M, K] -> (xq int8 [M, K], xs fp32 [M])."""
    m, k = x.shape
    if _ck is not None and x.is_cuda:
        if convrot:
            if convrot_groupsize == 256 and k % 256 == 0 and hasattr(_ck.backends.cuda, "quantize_int8_rowwise_convrot"):
                xq, xs = _ck.backends.cuda.quantize_int8_rowwise_convrot(x.contiguous(), convrot_groupsize)
                return xq, xs.reshape(m)
            h = _build_hadamard(convrot_groupsize, device=x.device, dtype=torch.float32)
            x_rot = _rotate_activation(x.float(), h, convrot_groupsize)
        else:
            x_rot = x.float()
    else:
        x_rot = x.float()

    amax = x_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    xs = (amax / 127.0).squeeze(-1)
    xq = (x_rot / xs.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8).contiguous()
    return xq, xs.contiguous()


if _TRITON_AVAILABLE:

    @triton.jit
    def _swiglu_pad_kernel(
        GU_ptr, Out_ptr,
        stride_gu_row, stride_out_row,
        INTER_SIZE, OUT_COLS,
        BLOCK_C: tl.constexpr,
    ):
        """Fused SiLU(gate) * up with zero-padding from INTER_SIZE (896) -> OUT_COLS (1024)."""
        pid_r = tl.program_id(0)
        offs = tl.arange(0, BLOCK_C)
        in_mask = offs < INTER_SIZE
        out_mask = offs < OUT_COLS

        g = tl.load(GU_ptr + pid_r * stride_gu_row + offs, mask=in_mask, other=0.0).to(tl.float32)
        u = tl.load(GU_ptr + pid_r * stride_gu_row + INTER_SIZE + offs, mask=in_mask, other=0.0).to(tl.float32)
        act = tl.where(in_mask, g * tl.sigmoid(g) * u, 0.0)
        tl.store(Out_ptr + pid_r * stride_out_row + offs, act.to(Out_ptr.dtype.element_ty), mask=out_mask)

    @triton.jit
    def _group_experts_fast_kernel(
        IDX_ptr, G_EXP_ptr, G_CNT_ptr, G_SLOTS_ptr,
        T: tl.constexpr, MAX_M: tl.constexpr,
    ):
        """Single-CTA GPU-only expert grouper: packs T <= 64 expert IDs into unique groups."""
        offs_t = tl.arange(0, 64)
        mask_t = offs_t < T
        exps = tl.load(IDX_ptr + offs_t, mask=mask_t, other=-1).to(tl.int32)
        num_g = 0
        for i in range(T):
            e = tl.load(IDX_ptr + i).to(tl.int32)
            earlier = (offs_t < i) & (exps == e)
            if tl.sum(earlier.to(tl.int32), axis=0) == 0:
                matches = mask_t & (exps == e)
                cnt = tl.sum(matches.to(tl.int32), axis=0)
                pos_in_g = tl.cumsum(matches.to(tl.int32), axis=0) - 1
                tl.store(G_EXP_ptr + num_g, e)
                tl.store(G_CNT_ptr + num_g, cnt)
                tl.store(G_SLOTS_ptr + num_g * MAX_M + pos_in_g, offs_t, mask=matches & (pos_in_g < MAX_M))
                num_g += 1
        g_offs = tl.arange(0, 64)
        g_rem = (g_offs >= num_g) & (g_offs < T)
        tl.store(G_EXP_ptr + g_offs, -1, mask=g_rem)
        tl.store(G_CNT_ptr + g_offs, 0, mask=g_rem)

    @triton.jit
    def _moe_w4a8_gemv_kernel(
        X_ptr, XS_ptr, Q_ptr, SREL_ptr, SCH_ptr, CB_ptr, IDX_ptr, Out_ptr,
        stride_x_m, stride_q_row, stride_srel_row, stride_o_mk,
        TOP_K, N, K,
        PER_TOKEN_X: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Coalesced M=1 (or ungrouped fallback) W4A8 MoE GEMV with ALU FP8 scale decode."""
        pid_mk = tl.program_id(0)
        pid_n = tl.program_id(1)

        tok = pid_mk if PER_TOKEN_X else (pid_mk // TOP_K)
        exp_id = tl.load(IDX_ptr + pid_mk).to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        row_ids = exp_id * N + offs_n

        xs = tl.load(XS_ptr + tok).to(tl.float32)
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)

        HALF_BK: tl.constexpr = BLOCK_K // 2
        NG: tl.constexpr = BLOCK_K // 16
        offs_b = tl.arange(0, HALF_BK)
        offs_g = tl.arange(0, NG)
        x_row = X_ptr + tok * stride_x_m

        for k0 in range(0, K, BLOCK_K):
            x_even = tl.load(x_row + k0 + offs_b * 2).to(tl.float32)
            x_odd = tl.load(x_row + k0 + offs_b * 2 + 1).to(tl.float32)

            q_ptrs = Q_ptr + row_ids[:, None] * stride_q_row + (k0 // 2) + offs_b[None, :]
            packed = tl.load(q_ptrs, mask=mask_n[:, None], other=0, eviction_policy="evict_first").to(tl.uint8).to(tl.int32)
            lo_cb = tl.load(CB_ptr + (packed & 15))
            hi_cb = tl.load(CB_ptr + ((packed >> 4) & 15))

            s_u8 = tl.load(
                SREL_ptr + row_ids[:, None] * stride_srel_row + (k0 // 16) + offs_g[None, :],
                mask=mask_n[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            s_rel_g = _decode_e4m3_pos_alu(s_u8)
            s_rel = tl.reshape(tl.broadcast_to(s_rel_g[:, :, None], [BLOCK_N, NG, 8]), [BLOCK_N, HALF_BK])

            w_even = tl.clamp(tl.extra.cuda.libdevice.rint(lo_cb * s_rel), -127.0, 127.0)
            w_odd = tl.clamp(tl.extra.cuda.libdevice.rint(hi_cb * s_rel), -127.0, 127.0)

            acc += tl.sum(w_even * x_even[None, :] + w_odd * x_odd[None, :], axis=1)

        s_ch = tl.load(SCH_ptr + row_ids, mask=mask_n, other=0.0).to(tl.float32)
        out = acc * s_ch * xs
        tl.store(Out_ptr + pid_mk * stride_o_mk + offs_n, out.to(Out_ptr.dtype.element_ty), mask=mask_n)

    @triton.jit
    def _moe_w4a8_grouped_kernel(
        X_ptr, XS_ptr, Q_ptr, SREL_ptr, SCH_ptr, CB_ptr,
        G_EXP_ptr, G_CNT_ptr, G_SLOTS_ptr, Out_ptr,
        stride_x_m, stride_q_row, stride_srel_row, stride_o_mk,
        TOP_K, N, K,
        PER_TOKEN_X: tl.constexpr,
        MAX_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Grouped W4A8 MoE kernel (M=2..4): loads each unique expert weight ONCE for all tokens."""
        pid_g = tl.program_id(0)
        pid_n = tl.program_id(1)

        exp_id = tl.load(G_EXP_ptr + pid_g).to(tl.int64)
        if exp_id < 0:
            return
        cnt = tl.load(G_CNT_ptr + pid_g).to(tl.int32)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        row_ids = exp_id * N + offs_n

        HALF_BK: tl.constexpr = BLOCK_K // 2
        NG: tl.constexpr = BLOCK_K // 16
        offs_b = tl.arange(0, HALF_BK)
        offs_g = tl.arange(0, NG)

        slot0 = tl.load(G_SLOTS_ptr + pid_g * MAX_M + 0).to(tl.int64)
        tok0 = slot0 if PER_TOKEN_X else (slot0 // TOP_K)
        acc0 = tl.zeros([BLOCK_N], dtype=tl.float32)

        if MAX_M >= 2:
            has1 = cnt >= 2
            slot1 = tl.load(G_SLOTS_ptr + pid_g * MAX_M + 1, mask=has1, other=0).to(tl.int64)
            tok1 = slot1 if PER_TOKEN_X else (slot1 // TOP_K)
            acc1 = tl.zeros([BLOCK_N], dtype=tl.float32)
        if MAX_M >= 3:
            has2 = cnt >= 3
            slot2 = tl.load(G_SLOTS_ptr + pid_g * MAX_M + 2, mask=has2, other=0).to(tl.int64)
            tok2 = slot2 if PER_TOKEN_X else (slot2 // TOP_K)
            acc2 = tl.zeros([BLOCK_N], dtype=tl.float32)
        if MAX_M >= 4:
            has3 = cnt >= 4
            slot3 = tl.load(G_SLOTS_ptr + pid_g * MAX_M + 3, mask=has3, other=0).to(tl.int64)
            tok3 = slot3 if PER_TOKEN_X else (slot3 // TOP_K)
            acc3 = tl.zeros([BLOCK_N], dtype=tl.float32)

        for k0 in range(0, K, BLOCK_K):
            q_ptrs = Q_ptr + row_ids[:, None] * stride_q_row + (k0 // 2) + offs_b[None, :]
            packed = tl.load(q_ptrs, mask=mask_n[:, None], other=0, eviction_policy="evict_first").to(tl.uint8).to(tl.int32)
            lo_cb = tl.load(CB_ptr + (packed & 15))
            hi_cb = tl.load(CB_ptr + ((packed >> 4) & 15))

            s_u8 = tl.load(
                SREL_ptr + row_ids[:, None] * stride_srel_row + (k0 // 16) + offs_g[None, :],
                mask=mask_n[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            s_rel_g = _decode_e4m3_pos_alu(s_u8)
            s_rel = tl.reshape(tl.broadcast_to(s_rel_g[:, :, None], [BLOCK_N, NG, 8]), [BLOCK_N, HALF_BK])
            we = tl.clamp(tl.extra.cuda.libdevice.rint(lo_cb * s_rel), -127.0, 127.0)
            wo = tl.clamp(tl.extra.cuda.libdevice.rint(hi_cb * s_rel), -127.0, 127.0)

            x0 = X_ptr + tok0 * stride_x_m + k0
            xe0 = tl.load(x0 + offs_b * 2).to(tl.float32)
            xo0 = tl.load(x0 + offs_b * 2 + 1).to(tl.float32)
            acc0 += tl.sum(we * xe0[None, :] + wo * xo0[None, :], axis=1)

            if MAX_M >= 2:
                if has1:
                    x1 = X_ptr + tok1 * stride_x_m + k0
                    xe1 = tl.load(x1 + offs_b * 2).to(tl.float32)
                    xo1 = tl.load(x1 + offs_b * 2 + 1).to(tl.float32)
                    acc1 += tl.sum(we * xe1[None, :] + wo * xo1[None, :], axis=1)
            if MAX_M >= 3:
                if has2:
                    x2 = X_ptr + tok2 * stride_x_m + k0
                    xe2 = tl.load(x2 + offs_b * 2).to(tl.float32)
                    xo2 = tl.load(x2 + offs_b * 2 + 1).to(tl.float32)
                    acc2 += tl.sum(we * xe2[None, :] + wo * xo2[None, :], axis=1)
            if MAX_M >= 4:
                if has3:
                    x3 = X_ptr + tok3 * stride_x_m + k0
                    xe3 = tl.load(x3 + offs_b * 2).to(tl.float32)
                    xo3 = tl.load(x3 + offs_b * 2 + 1).to(tl.float32)
                    acc3 += tl.sum(we * xe3[None, :] + wo * xo3[None, :], axis=1)

        s_ch = tl.load(SCH_ptr + row_ids, mask=mask_n, other=0.0).to(tl.float32)
        xs0 = tl.load(XS_ptr + tok0).to(tl.float32)
        tl.store(Out_ptr + slot0 * stride_o_mk + offs_n, (acc0 * s_ch * xs0).to(Out_ptr.dtype.element_ty), mask=mask_n)
        if MAX_M >= 2:
            if has1:
                xs1 = tl.load(XS_ptr + tok1).to(tl.float32)
                tl.store(Out_ptr + slot1 * stride_o_mk + offs_n, (acc1 * s_ch * xs1).to(Out_ptr.dtype.element_ty), mask=mask_n)
        if MAX_M >= 3:
            if has2:
                xs2 = tl.load(XS_ptr + tok2).to(tl.float32)
                tl.store(Out_ptr + slot2 * stride_o_mk + offs_n, (acc2 * s_ch * xs2).to(Out_ptr.dtype.element_ty), mask=mask_n)
        if MAX_M >= 4:
            if has3:
                xs3 = tl.load(XS_ptr + tok3).to(tl.float32)
                tl.store(Out_ptr + slot3 * stride_o_mk + offs_n, (acc3 * s_ch * xs3).to(Out_ptr.dtype.element_ty), mask=mask_n)

    @triton.jit
    def _moe_w6a8_gemv_kernel(
        X_ptr, XS_ptr, Q_ptr, SREL_ptr, SCH_ptr, IDX_ptr, Out_ptr,
        stride_x_m, stride_q_row, stride_srel_row, stride_o_mk,
        TOP_K, N, K,
        PER_TOKEN_X: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_mk = tl.program_id(0)
        pid_n = tl.program_id(1)

        tok = pid_mk if PER_TOKEN_X else (pid_mk // TOP_K)
        exp_id = tl.load(IDX_ptr + pid_mk).to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        row_ids = exp_id * N + offs_n

        xs = tl.load(XS_ptr + tok).to(tl.float32)
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)

        HALF_BK: tl.constexpr = BLOCK_K // 2
        NG: tl.constexpr = BLOCK_K // 16
        offs_b = tl.arange(0, HALF_BK)
        offs_g = tl.arange(0, NG)
        hi_plane_base = K // 2
        x_row = X_ptr + tok * stride_x_m

        for k0 in range(0, K, BLOCK_K):
            x_even = tl.load(x_row + k0 + offs_b * 2).to(tl.float32)
            x_odd = tl.load(x_row + k0 + offs_b * 2 + 1).to(tl.float32)

            lo_ptrs = Q_ptr + row_ids[:, None] * stride_q_row + (k0 // 2) + offs_b[None, :]
            lo_byte = tl.load(lo_ptrs, mask=mask_n[:, None], other=0, eviction_policy="evict_first").to(tl.uint8).to(tl.int32)
            lo_even = lo_byte & 15
            lo_odd = (lo_byte >> 4) & 15

            col_even = k0 + offs_b * 2
            hi_ptrs = Q_ptr + row_ids[:, None] * stride_q_row + hi_plane_base + (col_even[None, :] // 4)
            hi_byte = tl.load(hi_ptrs, mask=mask_n[:, None], other=0, eviction_policy="evict_first").to(tl.uint8).to(tl.int32)
            shift_even = 2 * (col_even % 4)
            shift_odd = shift_even + 2
            hi_even = (hi_byte >> shift_even[None, :]) & 3
            hi_odd = (hi_byte >> shift_odd[None, :]) & 3

            code_even = (((hi_even << 4) | lo_even) - 32).to(tl.float32)
            code_odd = (((hi_odd << 4) | lo_odd) - 32).to(tl.float32)

            s_u8 = tl.load(
                SREL_ptr + row_ids[:, None] * stride_srel_row + (k0 // 16) + offs_g[None, :],
                mask=mask_n[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            s_rel_g = _decode_e4m3_pos_alu(s_u8)
            s_rel = tl.reshape(tl.broadcast_to(s_rel_g[:, :, None], [BLOCK_N, NG, 8]), [BLOCK_N, HALF_BK])

            w_even = tl.clamp(tl.extra.cuda.libdevice.rint(code_even * s_rel), -127.0, 127.0)
            w_odd = tl.clamp(tl.extra.cuda.libdevice.rint(code_odd * s_rel), -127.0, 127.0)

            acc += tl.sum(w_even * x_even[None, :] + w_odd * x_odd[None, :], axis=1)

        s_ch = tl.load(SCH_ptr + row_ids, mask=mask_n, other=0.0).to(tl.float32)
        out = acc * s_ch * xs
        tl.store(Out_ptr + pid_mk * stride_o_mk + offs_n, out.to(Out_ptr.dtype.element_ty), mask=mask_n)

    @triton.jit
    def _moe_w6a8_grouped_kernel(
        X_ptr, XS_ptr, Q_ptr, SREL_ptr, SCH_ptr,
        G_EXP_ptr, G_CNT_ptr, G_SLOTS_ptr, Out_ptr,
        stride_x_m, stride_q_row, stride_srel_row, stride_o_mk,
        TOP_K, N, K,
        PER_TOKEN_X: tl.constexpr,
        MAX_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Grouped W6A8 MoE kernel (M=2..4): loads each unique expert weight ONCE."""
        pid_g = tl.program_id(0)
        pid_n = tl.program_id(1)

        exp_id = tl.load(G_EXP_ptr + pid_g).to(tl.int64)
        if exp_id < 0:
            return
        cnt = tl.load(G_CNT_ptr + pid_g).to(tl.int32)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        row_ids = exp_id * N + offs_n

        HALF_BK: tl.constexpr = BLOCK_K // 2
        NG: tl.constexpr = BLOCK_K // 16
        offs_b = tl.arange(0, HALF_BK)
        offs_g = tl.arange(0, NG)
        hi_plane_base = K // 2

        slot0 = tl.load(G_SLOTS_ptr + pid_g * MAX_M + 0).to(tl.int64)
        tok0 = slot0 if PER_TOKEN_X else (slot0 // TOP_K)
        acc0 = tl.zeros([BLOCK_N], dtype=tl.float32)
        if MAX_M >= 2:
            has1 = cnt >= 2
            slot1 = tl.load(G_SLOTS_ptr + pid_g * MAX_M + 1, mask=has1, other=0).to(tl.int64)
            tok1 = slot1 if PER_TOKEN_X else (slot1 // TOP_K)
            acc1 = tl.zeros([BLOCK_N], dtype=tl.float32)
        if MAX_M >= 3:
            has2 = cnt >= 3
            slot2 = tl.load(G_SLOTS_ptr + pid_g * MAX_M + 2, mask=has2, other=0).to(tl.int64)
            tok2 = slot2 if PER_TOKEN_X else (slot2 // TOP_K)
            acc2 = tl.zeros([BLOCK_N], dtype=tl.float32)
        if MAX_M >= 4:
            has3 = cnt >= 4
            slot3 = tl.load(G_SLOTS_ptr + pid_g * MAX_M + 3, mask=has3, other=0).to(tl.int64)
            tok3 = slot3 if PER_TOKEN_X else (slot3 // TOP_K)
            acc3 = tl.zeros([BLOCK_N], dtype=tl.float32)

        for k0 in range(0, K, BLOCK_K):
            lo_ptrs = Q_ptr + row_ids[:, None] * stride_q_row + (k0 // 2) + offs_b[None, :]
            lo_byte = tl.load(lo_ptrs, mask=mask_n[:, None], other=0, eviction_policy="evict_first").to(tl.uint8).to(tl.int32)
            lo_even = lo_byte & 15
            lo_odd = (lo_byte >> 4) & 15

            col_even = k0 + offs_b * 2
            hi_ptrs = Q_ptr + row_ids[:, None] * stride_q_row + hi_plane_base + (col_even[None, :] // 4)
            hi_byte = tl.load(hi_ptrs, mask=mask_n[:, None], other=0, eviction_policy="evict_first").to(tl.uint8).to(tl.int32)
            shift_even = 2 * (col_even % 4)
            shift_odd = shift_even + 2
            code_even = (((((hi_byte >> shift_even[None, :]) & 3) << 4) | lo_even) - 32).to(tl.float32)
            code_odd = (((((hi_byte >> shift_odd[None, :]) & 3) << 4) | lo_odd) - 32).to(tl.float32)

            s_u8 = tl.load(
                SREL_ptr + row_ids[:, None] * stride_srel_row + (k0 // 16) + offs_g[None, :],
                mask=mask_n[:, None],
                other=0,
                eviction_policy="evict_first",
            )
            s_rel_g = _decode_e4m3_pos_alu(s_u8)
            s_rel = tl.reshape(tl.broadcast_to(s_rel_g[:, :, None], [BLOCK_N, NG, 8]), [BLOCK_N, HALF_BK])
            we = tl.clamp(tl.extra.cuda.libdevice.rint(code_even * s_rel), -127.0, 127.0)
            wo = tl.clamp(tl.extra.cuda.libdevice.rint(code_odd * s_rel), -127.0, 127.0)

            x0 = X_ptr + tok0 * stride_x_m + k0
            acc0 += tl.sum(we * tl.load(x0 + offs_b * 2).to(tl.float32)[None, :] + wo * tl.load(x0 + offs_b * 2 + 1).to(tl.float32)[None, :], axis=1)
            if MAX_M >= 2:
                if has1:
                    x1 = X_ptr + tok1 * stride_x_m + k0
                    acc1 += tl.sum(we * tl.load(x1 + offs_b * 2).to(tl.float32)[None, :] + wo * tl.load(x1 + offs_b * 2 + 1).to(tl.float32)[None, :], axis=1)
            if MAX_M >= 3:
                if has2:
                    x2 = X_ptr + tok2 * stride_x_m + k0
                    acc2 += tl.sum(we * tl.load(x2 + offs_b * 2).to(tl.float32)[None, :] + wo * tl.load(x2 + offs_b * 2 + 1).to(tl.float32)[None, :], axis=1)
            if MAX_M >= 4:
                if has3:
                    x3 = X_ptr + tok3 * stride_x_m + k0
                    acc3 += tl.sum(we * tl.load(x3 + offs_b * 2).to(tl.float32)[None, :] + wo * tl.load(x3 + offs_b * 2 + 1).to(tl.float32)[None, :], axis=1)

        s_ch = tl.load(SCH_ptr + row_ids, mask=mask_n, other=0.0).to(tl.float32)
        tl.store(Out_ptr + slot0 * stride_o_mk + offs_n, (acc0 * s_ch * tl.load(XS_ptr + tok0).to(tl.float32)).to(Out_ptr.dtype.element_ty), mask=mask_n)
        if MAX_M >= 2:
            if has1:
                tl.store(Out_ptr + slot1 * stride_o_mk + offs_n, (acc1 * s_ch * tl.load(XS_ptr + tok1).to(tl.float32)).to(Out_ptr.dtype.element_ty), mask=mask_n)
        if MAX_M >= 3:
            if has2:
                tl.store(Out_ptr + slot2 * stride_o_mk + offs_n, (acc2 * s_ch * tl.load(XS_ptr + tok2).to(tl.float32)).to(Out_ptr.dtype.element_ty), mask=mask_n)
        if MAX_M >= 4:
            if has3:
                tl.store(Out_ptr + slot3 * stride_o_mk + offs_n, (acc3 * s_ch * tl.load(XS_ptr + tok3).to(tl.float32)).to(Out_ptr.dtype.element_ty), mask=mask_n)

    @triton.jit
    def _moe_int8_dp4a_kernel(
        X, XS, W, SW, IDX, OUT, stride_x, stride_w, stride_out, top_k,
        N: tl.constexpr, K: tl.constexpr, PER_TOKEN_X: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        # Each int32 word contains four signed int8 lanes, in checkpoint order.
        slot = tl.program_id(0)
        token = slot if PER_TOKEN_X else slot // top_k
        expert = tl.load(IDX + slot).to(tl.int64)
        rows = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        words = tl.arange(0, BLOCK_K // 4)
        weights = tl.cast(W, tl.pointer_type(tl.int32)) + (expert * N + rows[:, None]) * (stride_w // 4)
        acts = tl.cast(X, tl.pointer_type(tl.int32)) + token * (stride_x // 4)
        sums = tl.full((BLOCK_N, BLOCK_K // 4), 0, tl.int32)
        for tile in range(K // BLOCK_K):
            offset = tile * (BLOCK_K // 4)
            x = tl.load(acts + offset + words)
            w = tl.load(weights + offset + words[None, :], mask=rows[:, None] < N,
                        other=0, eviction_policy="evict_first")
            sums = tl.inline_asm_elementwise(
                "dp4a.s32.s32 $0, $1, $2, $3;", constraints="=r,r,r,r",
                args=[w, x[None, :], sums], dtype=tl.int32, is_pure=True, pack=1,
            )
        dots = tl.sum(sums, axis=1).to(tl.float32)
        scales = tl.load(SW + expert * N + rows, mask=rows < N, other=0)
        values = dots * scales * tl.load(XS + token)
        tl.store(OUT + slot * stride_out + rows, values.to(OUT.dtype.element_ty), mask=rows < N)

    @triton.jit
    def _moe_int8_gemv_kernel(
        X_ptr, XS_ptr, W_ptr, SW_ptr, IDX_ptr, Out_ptr,
        stride_x_m, stride_w_row, stride_o_mk,
        TOP_K, N, K,
        PER_TOKEN_X: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_mk = tl.program_id(0)
        pid_n = tl.program_id(1)

        tok = pid_mk if PER_TOKEN_X else (pid_mk // TOP_K)
        exp_id = tl.load(IDX_ptr + pid_mk).to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        row_ids = exp_id * N + offs_n

        xs = tl.load(XS_ptr + tok).to(tl.float32)
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        offs_k = tl.arange(0, BLOCK_K)

        for k0 in range(0, K, BLOCK_K):
            xv = tl.load(X_ptr + tok * stride_x_m + k0 + offs_k).to(tl.float32)
            w_ptrs = W_ptr + row_ids[:, None] * stride_w_row + k0 + offs_k[None, :]
            wv = tl.load(w_ptrs, mask=mask_n[:, None], other=0, eviction_policy="evict_first").to(tl.float32)
            acc += tl.sum(wv * xv[None, :], axis=1)

        sw = tl.load(SW_ptr + row_ids, mask=mask_n, other=0.0).to(tl.float32)
        out = acc * sw * xs
        tl.store(Out_ptr + pid_mk * stride_o_mk + offs_n, out.to(Out_ptr.dtype.element_ty), mask=mask_n)

    @triton.jit
    def _moe_int8_grouped_kernel(
        X_ptr, XS_ptr, W_ptr, SW_ptr,
        G_EXP_ptr, G_CNT_ptr, G_SLOTS_ptr, Out_ptr,
        stride_x_m, stride_w_row, stride_o_mk,
        TOP_K, N, K,
        PER_TOKEN_X: tl.constexpr,
        MAX_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_g = tl.program_id(0)
        pid_n = tl.program_id(1)
        exp_id = tl.load(G_EXP_ptr + pid_g).to(tl.int64)
        if exp_id < 0:
            return
        cnt = tl.load(G_CNT_ptr + pid_g).to(tl.int32)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        row_ids = exp_id * N + offs_n
        offs_k = tl.arange(0, BLOCK_K)

        slot0 = tl.load(G_SLOTS_ptr + pid_g * MAX_M + 0).to(tl.int64)
        tok0 = slot0 if PER_TOKEN_X else (slot0 // TOP_K)
        acc0 = tl.zeros([BLOCK_N], dtype=tl.float32)
        if MAX_M >= 2:
            has1 = cnt >= 2
            slot1 = tl.load(G_SLOTS_ptr + pid_g * MAX_M + 1, mask=has1, other=0).to(tl.int64)
            tok1 = slot1 if PER_TOKEN_X else (slot1 // TOP_K)
            acc1 = tl.zeros([BLOCK_N], dtype=tl.float32)
        if MAX_M >= 3:
            has2 = cnt >= 3
            slot2 = tl.load(G_SLOTS_ptr + pid_g * MAX_M + 2, mask=has2, other=0).to(tl.int64)
            tok2 = slot2 if PER_TOKEN_X else (slot2 // TOP_K)
            acc2 = tl.zeros([BLOCK_N], dtype=tl.float32)
        if MAX_M >= 4:
            has3 = cnt >= 4
            slot3 = tl.load(G_SLOTS_ptr + pid_g * MAX_M + 3, mask=has3, other=0).to(tl.int64)
            tok3 = slot3 if PER_TOKEN_X else (slot3 // TOP_K)
            acc3 = tl.zeros([BLOCK_N], dtype=tl.float32)

        for k0 in range(0, K, BLOCK_K):
            w_ptrs = W_ptr + row_ids[:, None] * stride_w_row + k0 + offs_k[None, :]
            wv = tl.load(w_ptrs, mask=mask_n[:, None], other=0, eviction_policy="evict_first").to(tl.float32)
            acc0 += tl.sum(wv * tl.load(X_ptr + tok0 * stride_x_m + k0 + offs_k).to(tl.float32)[None, :], axis=1)
            if MAX_M >= 2:
                if has1:
                    acc1 += tl.sum(wv * tl.load(X_ptr + tok1 * stride_x_m + k0 + offs_k).to(tl.float32)[None, :], axis=1)
            if MAX_M >= 3:
                if has2:
                    acc2 += tl.sum(wv * tl.load(X_ptr + tok2 * stride_x_m + k0 + offs_k).to(tl.float32)[None, :], axis=1)
            if MAX_M >= 4:
                if has3:
                    acc3 += tl.sum(wv * tl.load(X_ptr + tok3 * stride_x_m + k0 + offs_k).to(tl.float32)[None, :], axis=1)

        sw = tl.load(SW_ptr + row_ids, mask=mask_n, other=0.0).to(tl.float32)
        tl.store(Out_ptr + slot0 * stride_o_mk + offs_n, (acc0 * sw * tl.load(XS_ptr + tok0).to(tl.float32)).to(Out_ptr.dtype.element_ty), mask=mask_n)
        if MAX_M >= 2:
            if has1:
                tl.store(Out_ptr + slot1 * stride_o_mk + offs_n, (acc1 * sw * tl.load(XS_ptr + tok1).to(tl.float32)).to(Out_ptr.dtype.element_ty), mask=mask_n)
        if MAX_M >= 3:
            if has2:
                tl.store(Out_ptr + slot2 * stride_o_mk + offs_n, (acc2 * sw * tl.load(XS_ptr + tok2).to(tl.float32)).to(Out_ptr.dtype.element_ty), mask=mask_n)
        if MAX_M >= 4:
            if has3:
                tl.store(Out_ptr + slot3 * stride_o_mk + offs_n, (acc3 * sw * tl.load(XS_ptr + tok3).to(tl.float32)).to(Out_ptr.dtype.element_ty), mask=mask_n)

    @triton.jit
    def _moe_fp_gemv_kernel(
        X_ptr, W_ptr, IDX_ptr, Out_ptr,
        stride_x_m, stride_w_row, stride_o_mk,
        TOP_K, N, K,
        PER_TOKEN_X: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_mk = tl.program_id(0)
        pid_n = tl.program_id(1)

        tok = pid_mk if PER_TOKEN_X else (pid_mk // TOP_K)
        exp_id = tl.load(IDX_ptr + pid_mk).to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        row_ids = exp_id * N + offs_n

        acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        offs_k = tl.arange(0, BLOCK_K)

        for k0 in range(0, K, BLOCK_K):
            xv = tl.load(X_ptr + tok * stride_x_m + k0 + offs_k).to(tl.float32)
            w_ptrs = W_ptr + row_ids[:, None] * stride_w_row + k0 + offs_k[None, :]
            wv = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
            acc += tl.sum(wv * xv[None, :], axis=1)

        tl.store(Out_ptr + pid_mk * stride_o_mk + offs_n, acc.to(Out_ptr.dtype.element_ty), mask=mask_n)

    @triton.jit
    def _moe_fp_grouped_kernel(
        X_ptr, W_ptr,
        G_EXP_ptr, G_CNT_ptr, G_SLOTS_ptr, Out_ptr,
        stride_x_m, stride_w_row, stride_o_mk,
        TOP_K, N, K,
        PER_TOKEN_X: tl.constexpr,
        MAX_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_g = tl.program_id(0)
        pid_n = tl.program_id(1)
        exp_id = tl.load(G_EXP_ptr + pid_g).to(tl.int64)
        if exp_id < 0:
            return
        cnt = tl.load(G_CNT_ptr + pid_g).to(tl.int32)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        row_ids = exp_id * N + offs_n
        offs_k = tl.arange(0, BLOCK_K)

        slot0 = tl.load(G_SLOTS_ptr + pid_g * MAX_M + 0).to(tl.int64)
        tok0 = slot0 if PER_TOKEN_X else (slot0 // TOP_K)
        acc0 = tl.zeros([BLOCK_N], dtype=tl.float32)
        if MAX_M >= 2:
            has1 = cnt >= 2
            slot1 = tl.load(G_SLOTS_ptr + pid_g * MAX_M + 1, mask=has1, other=0).to(tl.int64)
            tok1 = slot1 if PER_TOKEN_X else (slot1 // TOP_K)
            acc1 = tl.zeros([BLOCK_N], dtype=tl.float32)
        if MAX_M >= 3:
            has2 = cnt >= 3
            slot2 = tl.load(G_SLOTS_ptr + pid_g * MAX_M + 2, mask=has2, other=0).to(tl.int64)
            tok2 = slot2 if PER_TOKEN_X else (slot2 // TOP_K)
            acc2 = tl.zeros([BLOCK_N], dtype=tl.float32)
        if MAX_M >= 4:
            has3 = cnt >= 4
            slot3 = tl.load(G_SLOTS_ptr + pid_g * MAX_M + 3, mask=has3, other=0).to(tl.int64)
            tok3 = slot3 if PER_TOKEN_X else (slot3 // TOP_K)
            acc3 = tl.zeros([BLOCK_N], dtype=tl.float32)

        for k0 in range(0, K, BLOCK_K):
            w_ptrs = W_ptr + row_ids[:, None] * stride_w_row + k0 + offs_k[None, :]
            wv = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
            acc0 += tl.sum(wv * tl.load(X_ptr + tok0 * stride_x_m + k0 + offs_k).to(tl.float32)[None, :], axis=1)
            if MAX_M >= 2:
                if has1:
                    acc1 += tl.sum(wv * tl.load(X_ptr + tok1 * stride_x_m + k0 + offs_k).to(tl.float32)[None, :], axis=1)
            if MAX_M >= 3:
                if has2:
                    acc2 += tl.sum(wv * tl.load(X_ptr + tok2 * stride_x_m + k0 + offs_k).to(tl.float32)[None, :], axis=1)
            if MAX_M >= 4:
                if has3:
                    acc3 += tl.sum(wv * tl.load(X_ptr + tok3 * stride_x_m + k0 + offs_k).to(tl.float32)[None, :], axis=1)

        tl.store(Out_ptr + slot0 * stride_o_mk + offs_n, acc0.to(Out_ptr.dtype.element_ty), mask=mask_n)
        if MAX_M >= 2:
            if has1:
                tl.store(Out_ptr + slot1 * stride_o_mk + offs_n, acc1.to(Out_ptr.dtype.element_ty), mask=mask_n)
        if MAX_M >= 3:
            if has2:
                tl.store(Out_ptr + slot2 * stride_o_mk + offs_n, acc2.to(Out_ptr.dtype.element_ty), mask=mask_n)
        if MAX_M >= 4:
            if has3:
                tl.store(Out_ptr + slot3 * stride_o_mk + offs_n, acc3.to(Out_ptr.dtype.element_ty), mask=mask_n)


def _pick_moe_block_k(k: int, prefer: int) -> int:
    for bk in (prefer, 128, 64):
        if bk <= prefer and k >= bk and k % bk == 0:
            return bk
    return 64


def _launch_moe_bank_gemv(
    x_in: torch.Tensor,
    flat_idx: torch.Tensor,
    bank,
    top_k: int,
    per_token_x: bool,
    group_info: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = None,
    weight=None,
) -> torch.Tensor:
    mode = _bank_mode(bank, weight)
    w = weight if weight is not None else bank.weight
    n = bank.out_features
    k = bank.in_features
    num_rows = flat_idx.shape[0]
    out = torch.empty((num_rows, n), dtype=x_in.dtype, device=x_in.device)

    use_grouped = group_info is not None
    if use_grouped:
        g_exp, g_cnt, g_slots, max_m = group_info
        block_n = 16 if max_m >= 3 else 8
        block_k = _pick_moe_block_k(k, 128 if max_m >= 3 else 256)
        grid = (num_rows, triton.cdiv(n, block_n))
        nw = 1
    else:
        block_n = 8
        block_k = _pick_moe_block_k(k, 256)
        grid = (num_rows, triton.cdiv(n, block_n))
        nw = 1

    if mode in ("w4a8", "w6a8"):
        # Tiles tuned on the W4A8 expert banks (gate_up 1792x1280, down 1280x1024; 64 experts).
        # W6A8 shares the kernel structure (16-wide e4m3 group scales, rint/clamp dequant to
        # int8, even/odd split), so it takes the same tiles. Accumulation is exact (int8 x int8
        # products summed in fp32), so tiling never changes the result; these only trade
        # per-CTA dequant work against occupancy. INT8 (no dequant, bandwidth-bound) and
        # float banks (tiling would change fp32 summation order) keep the defaults above.
        if not use_grouped:
            block_n, block_k, nw = (16, _pick_moe_block_k(k, 128), 1) if not per_token_x else (32, _pick_moe_block_k(k, 64), 1)
        elif max_m == 2:
            block_n, block_k, nw = (16, _pick_moe_block_k(k, 128), 1) if not per_token_x else (32, _pick_moe_block_k(k, 256), 4)
        else:
            block_n, block_k, nw = 32, _pick_moe_block_k(k, 64), 1
        grid = (num_rows, triton.cdiv(n, block_n))

    if mode in ("w4a8", "w6a8"):
        params = w._params
        xq, xs = _quantize_input_once(x_in, convrot=True, convrot_groupsize=params.convrot_groupsize)
        qdata = w._qdata.contiguous()
        s_rel_u8 = params.scale.contiguous().view(torch.uint8)
        s_ch = params.s_channel.contiguous()
        if mode == "w4a8":
            cb = params.codebook if params.codebook is not None else default_w4a8_codebook(16, device=x_in.device)
            cb = cb.to(device=x_in.device, dtype=torch.float32).contiguous()
            if use_grouped:
                _launch_triton(
                    _moe_w4a8_grouped_kernel, grid,
                    xq, xs, qdata, s_rel_u8, s_ch, cb, g_exp, g_cnt, g_slots, out,
                    xq.stride(0), qdata.stride(0), s_rel_u8.stride(0), out.stride(0),
                    top_k, n, k,
                    PER_TOKEN_X=per_token_x, MAX_M=max_m, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=nw,
                )
            else:
                _launch_triton(
                    _moe_w4a8_gemv_kernel, grid,
                    xq, xs, qdata, s_rel_u8, s_ch, cb, flat_idx, out,
                    xq.stride(0), qdata.stride(0), s_rel_u8.stride(0), out.stride(0),
                    top_k, n, k,
                    PER_TOKEN_X=per_token_x, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=nw,
                )
        else:
            if use_grouped:
                _launch_triton(
                    _moe_w6a8_grouped_kernel, grid,
                    xq, xs, qdata, s_rel_u8, s_ch, g_exp, g_cnt, g_slots, out,
                    xq.stride(0), qdata.stride(0), s_rel_u8.stride(0), out.stride(0),
                    top_k, n, k,
                    PER_TOKEN_X=per_token_x, MAX_M=max_m, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=nw,
                )
            else:
                _launch_triton(
                    _moe_w6a8_gemv_kernel, grid,
                    xq, xs, qdata, s_rel_u8, s_ch, flat_idx, out,
                    xq.stride(0), qdata.stride(0), s_rel_u8.stride(0), out.stride(0),
                    top_k, n, k,
                    PER_TOKEN_X=per_token_x, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=nw,
                )
    elif mode in ("int8_convrot", "int8_plain"):
        params = w._params
        xq, xs = _quantize_input_once(
            x_in,
            convrot=(mode == "int8_convrot"),
            convrot_groupsize=int(getattr(params, "convrot_groupsize", 256)),
        )
        qdata = w._qdata.contiguous()
        sw = params.scale.reshape(-1).contiguous()
        if use_grouped:
            _launch_triton(
                _moe_int8_grouped_kernel, grid,
                xq, xs, qdata, sw, g_exp, g_cnt, g_slots, out,
                xq.stride(0), qdata.stride(0), out.stride(0),
                top_k, n, k,
                PER_TOKEN_X=per_token_x, MAX_M=max_m, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=nw,
            )
        else:
            kernel = _moe_int8_gemv_kernel
            if (mode == "int8_convrot" and num_rows == top_k and
                    (n, k) in ((1792, 1280), (1280, 1024)) and
                    os.environ.get("UNLIMITED_SVG_DISABLE_DP4A") != "1" and
                    torch.cuda.get_device_name(xq.device) == "NVIDIA GeForce RTX 4090" and
                    xq.is_contiguous() and xq.storage_offset() % 4 == 0 and qdata.storage_offset() % 4 == 0):
                kernel = _moe_int8_dp4a_kernel
                block_n, block_k, nw = 4, 256, 1
                grid = (num_rows, triton.cdiv(n, block_n))
            _launch_triton(
                kernel, grid,
                xq, xs, qdata, sw, flat_idx, out,
                xq.stride(0), qdata.stride(0), out.stride(0),
                top_k, n, k,
                PER_TOKEN_X=per_token_x, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=nw,
            )
    else:
        w2d = w.reshape(bank.num_experts * n, k).contiguous()
        xc = x_in.contiguous()
        if use_grouped:
            _launch_triton(
                _moe_fp_grouped_kernel, grid,
                xc, w2d, g_exp, g_cnt, g_slots, out,
                xc.stride(0), w2d.stride(0), out.stride(0),
                top_k, n, k,
                PER_TOKEN_X=per_token_x, MAX_M=max_m, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=nw,
            )
        else:
            _launch_triton(
                _moe_fp_gemv_kernel, grid,
                xc, w2d, flat_idx, out,
                xc.stride(0), w2d.stride(0), out.stride(0),
                top_k, n, k,
                PER_TOKEN_X=per_token_x, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=nw,
            )
    return out


def triton_moe_decode(
    x_2d: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weight: torch.Tensor,
    gate_up_bank,
    down_bank,
    moe_intermediate_size: int,
    gate_up_weight=None,
    down_weight=None,
) -> torch.Tensor:
    """Zero-sync, CUDA-graphable grouped MoE decode for M <= 8 tokens.

    Pass the cast-context bank weights (`gate_up_weight`, `down_weight`) from model code; the
    module weights are only read directly when they are omitted (standalone kernel tests).
    """
    num_tokens, hidden = x_2d.shape
    top_k = topk_idx.shape[1]
    flat_idx = topk_idx.reshape(-1).contiguous()
    num_rows = flat_idx.shape[0]

    # For M=2..4 (speculative verify), group identical experts on GPU so each unique
    # expert weight is loaded from DRAM only ONCE across all tokens in the verify batch!
    group_info = None
    if 2 <= num_tokens <= 4 and num_rows <= 64:
        g_exp = torch.empty((num_rows,), dtype=torch.int32, device=x_2d.device)
        g_cnt = torch.empty((num_rows,), dtype=torch.int32, device=x_2d.device)
        g_slots = torch.empty((num_rows, num_tokens), dtype=torch.int32, device=x_2d.device)
        _launch_triton(
            _group_experts_fast_kernel, (1,),
            flat_idx, g_exp, g_cnt, g_slots,
            T=num_rows, MAX_M=num_tokens, num_warps=2,
        )
        group_info = (g_exp, g_cnt, g_slots, num_tokens)

    # 1) gate_up_proj for all active experts in ONE launch.
    gu = _launch_moe_bank_gemv(x_2d, flat_idx, gate_up_bank, top_k=top_k, per_token_x=False, group_info=group_info, weight=gate_up_weight)

    # 2) Fused SiLU(gate) * up + zero-pad (896 -> 1024) in ONE launch.
    out_cols = down_bank.in_features
    block_c = int(2 ** math.ceil(math.log2(max(16, out_cols))))
    if block_c <= 2048:
        act = torch.empty((num_rows, out_cols), dtype=x_2d.dtype, device=x_2d.device)
        _launch_triton(
            _swiglu_pad_kernel, (num_rows,),
            gu, act, gu.stride(0), act.stride(0),
            moe_intermediate_size, out_cols,
            BLOCK_C=block_c, num_warps=4,
        )
    else:
        gate, up = gu.chunk(2, dim=-1)
        act = F.silu(gate) * up
        pad = out_cols - moe_intermediate_size
        if pad > 0:
            act = F.pad(act, (0, pad))

    # 3) down_proj for all active experts in ONE launch (reusing group_info!).
    down_out = _launch_moe_bank_gemv(act, flat_idx, down_bank, top_k=top_k, per_token_x=True, group_info=group_info, weight=down_weight)

    # 4) Weighted top-k reduction in FP32.
    weighted = down_out.view(num_tokens, top_k, hidden).float() * topk_weight.unsqueeze(-1)
    return weighted.sum(dim=1).to(x_2d.dtype)


# ==============================================================================
# 3. Fused Single-Kernel KV Quantize + Scatter (BF16 / INT8)
# ==============================================================================

def triton_kv_scatter_available(k: torch.Tensor, kv_dtype: str) -> bool:
    return (
        _TRITON_AVAILABLE
        and k.is_cuda
        and kv_dtype in ("bf16", "int8")
        and k.shape[-1] in (32, 64, 128, 256)
    )


if _TRITON_AVAILABLE:

    @triton.jit
    def _kv_scatter_kernel(
        K_ptr, V_ptr, POS_ptr,
        KC_ptr, VC_ptr, KS_ptr, VS_ptr,
        stride_k_b, stride_k_h, stride_k_s, stride_k_d,
        stride_v_b, stride_v_h, stride_v_s, stride_v_d,
        stride_kc_b, stride_kc_h, stride_kc_t, stride_kc_d,
        stride_ks_b, stride_ks_h, stride_ks_t,
        H,
        QUANT_INT8: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_s = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        t = tl.load(POS_ptr + pid_s).to(tl.int64)
        offs_d = tl.arange(0, HEAD_DIM)

        k_in = tl.load(K_ptr + b * stride_k_b + h * stride_k_h + pid_s * stride_k_s + offs_d * stride_k_d)
        v_in = tl.load(V_ptr + b * stride_v_b + h * stride_v_h + pid_s * stride_v_s + offs_d * stride_v_d)

        if QUANT_INT8:
            kf = k_in.to(tl.float32)
            vf = v_in.to(tl.float32)
            ks = tl.maximum(tl.max(tl.abs(kf), axis=0) / 127.0, 1e-6)
            vs = tl.maximum(tl.max(tl.abs(vf), axis=0) / 127.0, 1e-6)
            kq = tl.clamp(tl.extra.cuda.libdevice.rint(kf / ks), -127.0, 127.0).to(tl.int8)
            vq = tl.clamp(tl.extra.cuda.libdevice.rint(vf / vs), -127.0, 127.0).to(tl.int8)
            tl.store(KC_ptr + b * stride_kc_b + h * stride_kc_h + t * stride_kc_t + offs_d * stride_kc_d, kq)
            tl.store(VC_ptr + b * stride_kc_b + h * stride_kc_h + t * stride_kc_t + offs_d * stride_kc_d, vq)
            tl.store(KS_ptr + b * stride_ks_b + h * stride_ks_h + t * stride_ks_t, ks.to(KS_ptr.dtype.element_ty))
            tl.store(VS_ptr + b * stride_ks_b + h * stride_ks_h + t * stride_ks_t, vs.to(VS_ptr.dtype.element_ty))
        else:
            tl.store(KC_ptr + b * stride_kc_b + h * stride_kc_h + t * stride_kc_t + offs_d * stride_kc_d, k_in.to(KC_ptr.dtype.element_ty))
            tl.store(VC_ptr + b * stride_kc_b + h * stride_kc_h + t * stride_kc_t + offs_d * stride_kc_d, v_in.to(VC_ptr.dtype.element_ty))


def triton_kv_scatter(
    k: torch.Tensor,
    v: torch.Tensor,
    positions: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: Optional[torch.Tensor],
    v_scale: Optional[torch.Tensor],
    kv_dtype: str,
) -> None:
    b, h, s, d = k.shape
    is_int8 = kv_dtype == "int8"
    ks = k_scale if is_int8 else k
    vs = v_scale if is_int8 else v
    _launch_triton(
        _kv_scatter_kernel, (b * h, s),
        k, v, positions,
        k_cache, v_cache, ks, vs,
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        ks.stride(0) if is_int8 else 0,
        ks.stride(1) if is_int8 else 0,
        ks.stride(2) if is_int8 else 0,
        h,
        QUANT_INT8=is_int8,
        HEAD_DIM=d,
        num_warps=4,
    )


# ==============================================================================
# 4. Split-KV FlashDecoding (head_dim=128, BF16 / INT8 / FP8-E4M3, M=1 & Multi-Q)
# ==============================================================================

def triton_split_kv_available(q: torch.Tensor) -> bool:
    return _TRITON_AVAILABLE and q.is_cuda and q.shape[-1] in (32, 64, 128, 256)


if _TRITON_AVAILABLE:

    @triton.jit
    def _split_kv_decode_stage1_kernel(
        Q_ptr, K_ptr, V_ptr, KS_ptr, VS_ptr, KVLEN_ptr, MASK_ptr,
        POUT_ptr, PLSE_ptr,
        stride_q_b, stride_q_h, stride_q_s, stride_q_d,
        stride_k_b, stride_k_h, stride_k_t, stride_k_d,
        stride_v_b, stride_v_h, stride_v_t, stride_v_d,
        stride_ks_b, stride_ks_h, stride_ks_t,
        stride_po_b, stride_po_h, stride_po_s, stride_po_sp, stride_po_d,
        stride_pl_b, stride_pl_h, stride_pl_s, stride_pl_sp,
        H_KV, Q_LEN, NUM_SPLITS, sm_scale,
        HAS_SCALES: tl.constexpr,
        IS_FP8_E4M3: tl.constexpr,
        HAS_TREE_MASK: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_sp = tl.program_id(2)

        b = pid_bh // H_KV
        h = pid_bh % H_KV

        kv_len = tl.load(KVLEN_ptr + b).to(tl.int32)
        prefix_len = kv_len - Q_LEN
        total_blocks = (kv_len + BLOCK_N - 1) // BLOCK_N
        blocks_per_split = (total_blocks + NUM_SPLITS - 1) // NUM_SPLITS
        blk_start = pid_sp * blocks_per_split
        blk_end = tl.minimum(blk_start + blocks_per_split, total_blocks)

        offs_d = tl.arange(0, HEAD_DIM)
        q = tl.load(Q_ptr + b * stride_q_b + h * stride_q_h + pid_s * stride_q_s + offs_d * stride_q_d).to(tl.float32)

        tree_bits = tl.load(MASK_ptr + pid_s).to(tl.int32) if HAS_TREE_MASK else 0

        m_i = float("-inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        for blk in range(blk_start, blk_end):
            offs_n = blk * BLOCK_N + tl.arange(0, BLOCK_N)
            valid = offs_n < kv_len
            if HAS_TREE_MASK:
                rel = offs_n - prefix_len
                in_prefix = offs_n < prefix_len
                in_step = (rel >= 0) & (rel < Q_LEN)
                bit_ok = ((tree_bits >> tl.maximum(rel, 0)) & 1) != 0
                valid = valid & (in_prefix | (in_step & bit_ok))
            else:
                valid = valid & (offs_n <= (prefix_len + pid_s))

            k_ptrs = K_ptr + b * stride_k_b + h * stride_k_h + offs_n[:, None] * stride_k_t + offs_d[None, :] * stride_k_d
            if IS_FP8_E4M3:
                k = _decode_e4m3_signed_alu(tl.load(k_ptrs, mask=valid[:, None], other=0))
            else:
                k = tl.load(k_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
            if HAS_SCALES:
                ks = tl.load(KS_ptr + b * stride_ks_b + h * stride_ks_h + offs_n * stride_ks_t, mask=valid, other=0.0).to(tl.float32)
                k = k * ks[:, None]

            scores = tl.sum(k * q[None, :], axis=1) * sm_scale
            scores = tl.where(valid, scores, float("-inf"))

            blk_max = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, blk_max)
            safe_m = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.where(valid, tl.exp(scores - safe_m), 0.0)
            alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - safe_m))
            l_i = l_i * alpha + tl.sum(p, axis=0)

            v_ptrs = V_ptr + b * stride_v_b + h * stride_v_h + offs_n[:, None] * stride_v_t + offs_d[None, :] * stride_v_d
            if IS_FP8_E4M3:
                v = _decode_e4m3_signed_alu(tl.load(v_ptrs, mask=valid[:, None], other=0))
            else:
                v = tl.load(v_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
            if HAS_SCALES:
                vs = tl.load(VS_ptr + b * stride_ks_b + h * stride_ks_h + offs_n * stride_ks_t, mask=valid, other=0.0).to(tl.float32)
                v = v * vs[:, None]

            acc = acc * alpha + tl.sum(v * p[:, None], axis=0)
            m_i = m_new

        has_tokens = l_i > 0.0
        lse = tl.where(has_tokens, m_i + tl.log(tl.where(has_tokens, l_i, 1.0)), float("-inf"))
        out = tl.where(has_tokens, acc / tl.where(has_tokens, l_i, 1.0), 0.0)

        po_ptrs = (
            POUT_ptr
            + b * stride_po_b
            + h * stride_po_h
            + pid_s * stride_po_s
            + pid_sp * stride_po_sp
            + offs_d * stride_po_d
        )
        tl.store(po_ptrs, out)
        pl_ptr = PLSE_ptr + b * stride_pl_b + h * stride_pl_h + pid_s * stride_pl_s + pid_sp * stride_pl_sp
        tl.store(pl_ptr, lse)

    @triton.jit
    def _split_kv_multiq_stage1_kernel(
        Q_ptr, K_ptr, V_ptr, KS_ptr, VS_ptr, KVLEN_ptr,
        POUT_ptr, PLSE_ptr,
        stride_q_b, stride_q_h, stride_q_s, stride_q_d,
        stride_k_b, stride_k_h, stride_k_t, stride_k_d,
        stride_v_b, stride_v_h, stride_v_t, stride_v_d,
        stride_ks_b, stride_ks_h, stride_ks_t,
        stride_po_b, stride_po_h, stride_po_s, stride_po_sp, stride_po_d,
        stride_pl_b, stride_pl_h, stride_pl_s, stride_pl_sp,
        H_KV, NUM_SPLITS, sm_scale,
        HAS_SCALES: tl.constexpr,
        IS_FP8_E4M3: tl.constexpr,
        Q_LEN: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """Register-unrolled exact-FP32 multi-query Split-KV stage1 (Q_LEN in 2..4):
        reads K/V from DRAM ONCE across all Q_LEN queries with bit-exact M=1 parity!"""
        pid_bh = tl.program_id(0)
        pid_sp = tl.program_id(1)

        b = pid_bh // H_KV
        h = pid_bh % H_KV

        kv_len = tl.load(KVLEN_ptr + b).to(tl.int32)
        prefix_len = kv_len - Q_LEN
        total_blocks = (kv_len + BLOCK_N - 1) // BLOCK_N
        blocks_per_split = (total_blocks + NUM_SPLITS - 1) // NUM_SPLITS
        blk_start = pid_sp * blocks_per_split
        blk_end = tl.minimum(blk_start + blocks_per_split, total_blocks)

        offs_d = tl.arange(0, HEAD_DIM)
        q_base = Q_ptr + b * stride_q_b + h * stride_q_h + offs_d * stride_q_d

        q0 = tl.load(q_base + 0 * stride_q_s).to(tl.float32)
        m0 = float("-inf")
        l0 = 0.0
        a0 = tl.zeros([HEAD_DIM], dtype=tl.float32)

        q1 = tl.load(q_base + 1 * stride_q_s).to(tl.float32)
        m1 = float("-inf")
        l1 = 0.0
        a1 = tl.zeros([HEAD_DIM], dtype=tl.float32)

        if Q_LEN >= 3:
            q2 = tl.load(q_base + 2 * stride_q_s).to(tl.float32)
            m2 = float("-inf")
            l2 = 0.0
            a2 = tl.zeros([HEAD_DIM], dtype=tl.float32)
        if Q_LEN >= 4:
            q3 = tl.load(q_base + 3 * stride_q_s).to(tl.float32)
            m3 = float("-inf")
            l3 = 0.0
            a3 = tl.zeros([HEAD_DIM], dtype=tl.float32)

        for blk in range(blk_start, blk_end):
            offs_n = blk * BLOCK_N + tl.arange(0, BLOCK_N)
            in_kv = offs_n < kv_len

            k_ptrs = K_ptr + b * stride_k_b + h * stride_k_h + offs_n[:, None] * stride_k_t + offs_d[None, :] * stride_k_d
            if IS_FP8_E4M3:
                k = _decode_e4m3_signed_alu(tl.load(k_ptrs, mask=in_kv[:, None], other=0))
            else:
                k = tl.load(k_ptrs, mask=in_kv[:, None], other=0.0).to(tl.float32)
            if HAS_SCALES:
                ks = tl.load(KS_ptr + b * stride_ks_b + h * stride_ks_h + offs_n * stride_ks_t, mask=in_kv, other=0.0).to(tl.float32)
                k = k * ks[:, None]

            v_ptrs = V_ptr + b * stride_v_b + h * stride_v_h + offs_n[:, None] * stride_v_t + offs_d[None, :] * stride_v_d
            if IS_FP8_E4M3:
                v = _decode_e4m3_signed_alu(tl.load(v_ptrs, mask=in_kv[:, None], other=0))
            else:
                v = tl.load(v_ptrs, mask=in_kv[:, None], other=0.0).to(tl.float32)
            if HAS_SCALES:
                vs = tl.load(VS_ptr + b * stride_ks_b + h * stride_ks_h + offs_n * stride_ks_t, mask=in_kv, other=0.0).to(tl.float32)
                v = v * vs[:, None]

            # Query 0
            v0 = in_kv & (offs_n <= prefix_len)
            s0 = tl.where(v0, tl.sum(k * q0[None, :], axis=1) * sm_scale, float("-inf"))
            mn0 = tl.maximum(m0, tl.max(s0, axis=0))
            sm0 = tl.where(mn0 == float("-inf"), 0.0, mn0)
            p0 = tl.where(v0, tl.exp(s0 - sm0), 0.0)
            al0 = tl.where(m0 == float("-inf"), 0.0, tl.exp(m0 - sm0))
            l0 = l0 * al0 + tl.sum(p0, axis=0)
            a0 = a0 * al0 + tl.sum(v * p0[:, None], axis=0)
            m0 = mn0

            # Query 1
            v1 = in_kv & (offs_n <= (prefix_len + 1))
            s1 = tl.where(v1, tl.sum(k * q1[None, :], axis=1) * sm_scale, float("-inf"))
            mn1 = tl.maximum(m1, tl.max(s1, axis=0))
            sm1 = tl.where(mn1 == float("-inf"), 0.0, mn1)
            p1 = tl.where(v1, tl.exp(s1 - sm1), 0.0)
            al1 = tl.where(m1 == float("-inf"), 0.0, tl.exp(m1 - sm1))
            l1 = l1 * al1 + tl.sum(p1, axis=0)
            a1 = a1 * al1 + tl.sum(v * p1[:, None], axis=0)
            m1 = mn1

            if Q_LEN >= 3:
                v2 = in_kv & (offs_n <= (prefix_len + 2))
                s2 = tl.where(v2, tl.sum(k * q2[None, :], axis=1) * sm_scale, float("-inf"))
                mn2 = tl.maximum(m2, tl.max(s2, axis=0))
                sm2 = tl.where(mn2 == float("-inf"), 0.0, mn2)
                p2 = tl.where(v2, tl.exp(s2 - sm2), 0.0)
                al2 = tl.where(m2 == float("-inf"), 0.0, tl.exp(m2 - sm2))
                l2 = l2 * al2 + tl.sum(p2, axis=0)
                a2 = a2 * al2 + tl.sum(v * p2[:, None], axis=0)
                m2 = mn2

            if Q_LEN >= 4:
                v3 = in_kv & (offs_n <= (prefix_len + 3))
                s3 = tl.where(v3, tl.sum(k * q3[None, :], axis=1) * sm_scale, float("-inf"))
                mn3 = tl.maximum(m3, tl.max(s3, axis=0))
                sm3 = tl.where(mn3 == float("-inf"), 0.0, mn3)
                p3 = tl.where(v3, tl.exp(s3 - sm3), 0.0)
                al3 = tl.where(m3 == float("-inf"), 0.0, tl.exp(m3 - sm3))
                l3 = l3 * al3 + tl.sum(p3, axis=0)
                a3 = a3 * al3 + tl.sum(v * p3[:, None], axis=0)
                m3 = mn3

        po_base = POUT_ptr + b * stride_po_b + h * stride_po_h + pid_sp * stride_po_sp + offs_d * stride_po_d
        pl_base = PLSE_ptr + b * stride_pl_b + h * stride_pl_h + pid_sp * stride_pl_sp

        h0 = l0 > 0.0
        tl.store(po_base + 0 * stride_po_s, tl.where(h0, a0 / tl.where(h0, l0, 1.0), 0.0))
        tl.store(pl_base + 0 * stride_pl_s, tl.where(h0, m0 + tl.log(tl.where(h0, l0, 1.0)), float("-inf")))

        h1 = l1 > 0.0
        tl.store(po_base + 1 * stride_po_s, tl.where(h1, a1 / tl.where(h1, l1, 1.0), 0.0))
        tl.store(pl_base + 1 * stride_pl_s, tl.where(h1, m1 + tl.log(tl.where(h1, l1, 1.0)), float("-inf")))

        if Q_LEN >= 3:
            h2 = l2 > 0.0
            tl.store(po_base + 2 * stride_po_s, tl.where(h2, a2 / tl.where(h2, l2, 1.0), 0.0))
            tl.store(pl_base + 2 * stride_pl_s, tl.where(h2, m2 + tl.log(tl.where(h2, l2, 1.0)), float("-inf")))

        if Q_LEN >= 4:
            h3 = l3 > 0.0
            tl.store(po_base + 3 * stride_po_s, tl.where(h3, a3 / tl.where(h3, l3, 1.0), 0.0))
            tl.store(pl_base + 3 * stride_pl_s, tl.where(h3, m3 + tl.log(tl.where(h3, l3, 1.0)), float("-inf")))

    @triton.jit
    def _split_kv_decode_stage2_kernel(
        POUT_ptr, PLSE_ptr, Out_ptr,
        stride_po_b, stride_po_h, stride_po_s, stride_po_sp, stride_po_d,
        stride_pl_b, stride_pl_h, stride_pl_s, stride_pl_sp,
        stride_o_b, stride_o_s, stride_o_h, stride_o_d,
        H_KV,
        NUM_SPLITS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_s = tl.program_id(1)
        b = pid_bh // H_KV
        h = pid_bh % H_KV

        offs_sp = tl.arange(0, NUM_SPLITS)
        offs_d = tl.arange(0, HEAD_DIM)

        lse = tl.load(PLSE_ptr + b * stride_pl_b + h * stride_pl_h + pid_s * stride_pl_s + offs_sp * stride_pl_sp)
        m_max = tl.max(lse, axis=0)
        valid = lse > float("-inf")
        safe_m = tl.where(m_max == float("-inf"), 0.0, m_max)
        w = tl.where(valid, tl.exp(lse - safe_m), 0.0)
        w_sum = tl.sum(w, axis=0)
        w = w / tl.where(w_sum > 0.0, w_sum, 1.0)

        po = tl.load(
            POUT_ptr
            + b * stride_po_b
            + h * stride_po_h
            + pid_s * stride_po_s
            + offs_sp[:, None] * stride_po_sp
            + offs_d[None, :] * stride_po_d
        )
        out = tl.sum(po * w[:, None], axis=0)
        o_ptrs = Out_ptr + b * stride_o_b + pid_s * stride_o_s + h * stride_o_h + offs_d * stride_o_d
        tl.store(o_ptrs, out.to(Out_ptr.dtype.element_ty))


def triton_split_kv_flash_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_lengths: torch.Tensor,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    tree_mask: Optional[torch.Tensor] = None,
    num_splits: int = 8,
) -> torch.Tensor:
    """Split-KV FlashDecoding for q [B, H, S, D], k/v [B, H, cap, D] -> [B, S, H * D]."""
    b, h, q_len, head_dim = q.shape
    num_splits = int(2 ** math.ceil(math.log2(max(1, min(num_splits, 32)))))

    pout = torch.empty((b, h, q_len, num_splits, head_dim), dtype=torch.float32, device=q.device)
    plse = torch.empty((b, h, q_len, num_splits), dtype=torch.float32, device=q.device)
    out = torch.empty((b, q_len, h, head_dim), dtype=q.dtype, device=q.device)

    has_scales = k_scale is not None and v_scale is not None
    is_fp8 = hasattr(torch, "float8_e4m3fn") and k_cache.dtype == torch.float8_e4m3fn
    kc = k_cache.view(torch.uint8) if is_fp8 else k_cache
    vc = v_cache.view(torch.uint8) if is_fp8 else v_cache
    ks = k_scale if has_scales else q
    vs = v_scale if has_scales else q
    has_mask = tree_mask is not None

    # Use register-unrolled exact-FP32 multi-query stage1 when q_len in 2..4 (reads KV ONCE!).
    if 2 <= q_len <= 4 and not has_mask:
        _launch_triton(
            _split_kv_multiq_stage1_kernel, (b * h, num_splits),
            q, kc, vc, ks, vs, kv_lengths,
            pout, plse,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            kc.stride(0), kc.stride(1), kc.stride(2), kc.stride(3),
            vc.stride(0), vc.stride(1), vc.stride(2), vc.stride(3),
            ks.stride(0) if has_scales else 0,
            ks.stride(1) if has_scales else 0,
            ks.stride(2) if has_scales else 0,
            pout.stride(0), pout.stride(1), pout.stride(2), pout.stride(3), pout.stride(4),
            plse.stride(0), plse.stride(1), plse.stride(2), plse.stride(3),
            h, num_splits, head_dim ** -0.5,
            HAS_SCALES=has_scales,
            IS_FP8_E4M3=is_fp8,
            Q_LEN=q_len,
            BLOCK_N=64,
            HEAD_DIM=head_dim,
            num_warps=4,
        )
    else:
        tm = tree_mask if has_mask else kv_lengths
        _launch_triton(
            _split_kv_decode_stage1_kernel, (b * h, q_len, num_splits),
            q, kc, vc, ks, vs, kv_lengths, tm,
            pout, plse,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            kc.stride(0), kc.stride(1), kc.stride(2), kc.stride(3),
            vc.stride(0), vc.stride(1), vc.stride(2), vc.stride(3),
            ks.stride(0) if has_scales else 0,
            ks.stride(1) if has_scales else 0,
            ks.stride(2) if has_scales else 0,
            pout.stride(0), pout.stride(1), pout.stride(2), pout.stride(3), pout.stride(4),
            plse.stride(0), plse.stride(1), plse.stride(2), plse.stride(3),
            h, q_len, num_splits, head_dim ** -0.5,
            HAS_SCALES=has_scales,
            IS_FP8_E4M3=is_fp8,
            HAS_TREE_MASK=has_mask,
            BLOCK_N=64,
            HEAD_DIM=head_dim,
            num_warps=4,
        )

    _launch_triton(
        _split_kv_decode_stage2_kernel, (b * h, q_len),
        pout, plse, out,
        pout.stride(0), pout.stride(1), pout.stride(2), pout.stride(3), pout.stride(4),
        plse.stride(0), plse.stride(1), plse.stride(2), plse.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        h,
        NUM_SPLITS=num_splits,
        HEAD_DIM=head_dim,
        num_warps=4,
    )
    return out.reshape(b, q_len, h * head_dim)
