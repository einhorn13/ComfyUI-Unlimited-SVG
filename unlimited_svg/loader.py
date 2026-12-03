"""Header-first safetensors loader, raw-checkpoint adapter, tokenizer, and ComfyUI model-management glue.

Residency is owned by ComfyUI: the vision tower and the decoder each get a ModelPatcher
(`CoreModelPatcher`, i.e. ModelPatcherDynamic under --enable-dynamic-vram) and are loaded with
`comfy.model_management.load_models_gpu` plus an estimate of the transient memory each phase
needs. Nothing here moves weights by hand or offloads at the end of a node; ComfyUI evicts the
models when something else needs the room.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

import comfy.model_management as mm
import comfy.model_patcher
import comfy.utils
import folder_paths

from .config import UnlimitedSVGConfig, detect_checkpoint_format
from .decoder import UnlimitedSVGForCausalLM, UnlimitedSVGVision, build_unlimited_svg_ops
from .kv_cache import CAPACITY_TIERS, MAX_SPEC_ROWS, kv_bytes_per_token, pick_capacity_tier, resolve_kv_dtype


MODEL_FOLDER_KEY = "unlimited_svg"


def register_model_folders() -> None:
    """Register `models/unlimited_svg/` in ComfyUI's folder_paths registry."""
    svg_dir = os.path.join(folder_paths.models_dir, MODEL_FOLDER_KEY)
    os.makedirs(svg_dir, exist_ok=True)
    if MODEL_FOLDER_KEY not in folder_paths.folder_names_and_paths:
        folder_paths.add_model_folder_path(MODEL_FOLDER_KEY, svg_dir)
        # Ensure .safetensors is recognized even if extensions weren't set.
        paths, exts = folder_paths.folder_names_and_paths[MODEL_FOLDER_KEY]
        exts.update({".safetensors"})


def list_unlimited_svg_models() -> list[str]:
    register_model_folders()
    found = list(folder_paths.get_filename_list(MODEL_FOLDER_KEY))
    # Also surface checkpoints placed in models/text_encoders/ with "svg" in the filename.
    try:
        for name in folder_paths.get_filename_list("text_encoders"):
            if "svg" in name.lower() and name not in found:
                found.append(f"text_encoders/{name}")
    except Exception:
        pass
    return sorted(found)


def resolve_model_path(model_name: str) -> str:
    """Validate and resolve a combo-selected checkpoint name strictly via folder_paths."""
    register_model_folders()
    if model_name.startswith("text_encoders/"):
        rel = model_name[len("text_encoders/") :]
        return folder_paths.get_full_path_or_raise("text_encoders", rel)
    return folder_paths.get_full_path_or_raise(MODEL_FOLDER_KEY, model_name)


class UnlimitedSVGTokenizer:
    """Thin wrapper over Rust `tokenizers.Tokenizer` matching the minimal HF encode/decode API."""

    def __init__(self, tokenizer_json_str: str, bos_token_id: int = 0, eos_token_id: int = 1):
        self._tok = Tokenizer.from_str(tokenizer_json_str)
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self._close_angle_ids: Optional[frozenset[int]] = None

    @property
    def close_angle_ids(self) -> frozenset[int]:
        """Set of all token IDs whose vocabulary string contains `>` (for fast `</svg>` stop checks)."""
        if self._close_angle_ids is None:
            vocab = self._tok.get_vocab()
            self._close_angle_ids = frozenset(tid for piece, tid in vocab.items() if ">" in piece)
        return self._close_angle_ids

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self._tok.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)


def convert_raw_state_dict_to_native(
    state_dict: dict[str, torch.Tensor],
    config: UnlimitedSVGConfig,
) -> dict[str, torch.Tensor]:
    """Adapt an unconverted baidu/Unlimited-SVG BF16 state dict to native fused QKV / packed MoE banks."""
    out = dict(state_dict)

    # Drop dead CLIP patch_embedding (DeepEncoder always passes SAM's 32x32 feature map directly).
    out.pop("model.vision_model.embeddings.patch_embedding.weight", None)

    for layer_idx in range(config.num_hidden_layers):
        prefix = f"model.layers.{layer_idx}"

        # Fuse Q, K, V -> qkv_proj
        qk, kk, vk = (
            f"{prefix}.self_attn.q_proj.weight",
            f"{prefix}.self_attn.k_proj.weight",
            f"{prefix}.self_attn.v_proj.weight",
        )
        if qk in out and kk in out and vk in out:
            out[f"{prefix}.self_attn.qkv_proj.weight"] = torch.cat((out.pop(qk), out.pop(kk), out.pop(vk)), dim=0).contiguous()

        if not config.is_moe_layer(layer_idx):
            gk, uk = f"{prefix}.mlp.gate_proj.weight", f"{prefix}.mlp.up_proj.weight"
            if gk in out and uk in out:
                out[f"{prefix}.mlp.gate_up_proj.weight"] = torch.cat((out.pop(gk), out.pop(uk)), dim=0).contiguous()
        else:
            sgk = f"{prefix}.mlp.shared_experts.gate_proj.weight"
            suk = f"{prefix}.mlp.shared_experts.up_proj.weight"
            if sgk in out and suk in out:
                out[f"{prefix}.mlp.shared_experts.gate_up_proj.weight"] = torch.cat(
                    (out.pop(sgk), out.pop(suk)), dim=0
                ).contiguous()

            # Stack 64 routed experts into fused [E, 2*I, H] and [E, H, I] banks.
            e0_g = f"{prefix}.mlp.experts.0.gate_proj.weight"
            if e0_g in out:
                gu_list = []
                dn_list = []
                for e in range(config.n_routed_experts):
                    g = out.pop(f"{prefix}.mlp.experts.{e}.gate_proj.weight")
                    u = out.pop(f"{prefix}.mlp.experts.{e}.up_proj.weight")
                    d = out.pop(f"{prefix}.mlp.experts.{e}.down_proj.weight")
                    gu_list.append(torch.cat((g, u), dim=0))
                    dn_list.append(d)
                out[f"{prefix}.mlp.experts.gate_up_proj.weight"] = torch.stack(gu_list, dim=0).contiguous()
                out[f"{prefix}.mlp.experts.down_proj.weight"] = torch.stack(dn_list, dim=0).contiguous()

    return out


def _infer_moe_down_in_features(state_dict: dict[str, torch.Tensor], config: UnlimitedSVGConfig) -> int:
    """Detect whether routed MoE down_proj is padded (1024) or raw (896) even for 4/6-bit packed weights."""
    for layer_idx in range(config.num_hidden_layers):
        if not config.is_moe_layer(layer_idx):
            continue
        base = f"model.layers.{layer_idx}.mlp.experts.down_proj"
        cq = state_dict.get(f"{base}.comfy_quant")
        s_rel = state_dict.get(f"{base}.weight_s_rel")
        w = state_dict.get(f"{base}.weight")
        if cq is not None:
            meta = json.loads(cq.detach().cpu().numpy().tobytes())
            fmt = meta.get("format", "")
            gs = int(meta.get("group_size", 16))
            if s_rel is not None and fmt in {"asym_w4a8_int8", "w3a8_int8", "w5a8_int8", "w6a8_int8"}:
                return int(s_rel.shape[-1]) * gs
            if w is not None:
                return int(w.shape[-1])
        elif w is not None:
            return int(w.shape[-1])
    return config.moe_intermediate_size


def _load_tokenizer_json(state_dict: dict[str, torch.Tensor], checkpoint_path: str) -> str:
    tok_tensor = state_dict.pop("tokenizer_json", None)
    if tok_tensor is not None:
        return tok_tensor.detach().cpu().numpy().tobytes().decode("utf-8")

    # Fallback: look for sibling tokenizer.json alongside raw unconverted checkpoints.
    sibling = Path(checkpoint_path).parent / "tokenizer.json"
    if sibling.is_file():
        return sibling.read_text(encoding="utf-8")

    raise ValueError(
        "Checkpoint does not embed `tokenizer_json` and no sibling `tokenizer.json` was found next to "
        f"{Path(checkpoint_path).name}. Convert with scripts/quantize_unlimited_svg.py or place tokenizer.json beside the model."
    )


VISION_PREFIXES = (
    "model.sam_model.",
    "model.vision_model.",
    "model.projector.",
    "model.image_newline",
    "model.view_seperator",
)

# Transient-memory margins (bytes). Calibrated from peaks measured on the hybrid W4A8 checkpoint;
# the decode margin also covers prefill MoE/attention temporaries, logits and CUDA-graph pools.
_DECODE_FIXED_MARGIN = 384 * 1024 ** 2
_VISION_BYTES_PER_PATCH = 768 * 2 * 40  # SAM activations per 16x16 patch (bf16, ~40 live hidden-size copies)
_VISION_FIXED_MARGIN = 128 * 1024 ** 2
DEVICE_STRATEGIES = ("auto_vram", "lowvram_cpu_embed", "full_gpu", "keep_vision_loaded")


def estimate_vision_memory(resolution: int, dtype: torch.dtype = torch.bfloat16) -> int:
    """Transient VRAM for one DeepEncoder pass at `resolution` (weights excluded)."""
    patches = (resolution // 16) ** 2
    return int(patches * _VISION_BYTES_PER_PATCH * mm.dtype_size(dtype) / 2) + _VISION_FIXED_MARGIN


def estimate_decode_memory(
    config: UnlimitedSVGConfig,
    total_tokens: int,
    kv_dtype: str,
    compute_dtype: torch.dtype,
) -> int:
    """Transient VRAM for prefill + decode of `total_tokens` positions (weights excluded).

    Reserves the KV tier the run can reach x1.5, because growing a tier briefly holds the old
    and the new cache, plus the FP32 RoPE table and a fixed margin.
    """
    total = min(int(total_tokens) + MAX_SPEC_ROWS, config.max_position_embeddings)
    top_tier = pick_capacity_tier(total, max(total, CAPACITY_TIERS[0]))
    kv = kv_bytes_per_token(config, kv_dtype, compute_dtype) * top_tier
    rope = total * config.head_dim * 2 * 4
    return int(kv * 1.5) + rope + _DECODE_FIXED_MARGIN


class UnlimitedSVGHandle:
    """Model handle: two ComfyUI-managed roots (vision tower, decoder), tokenizer and run options."""

    def __init__(
        self,
        model: UnlimitedSVGForCausalLM,
        vision: UnlimitedSVGVision,
        tokenizer: UnlimitedSVGTokenizer,
        config: UnlimitedSVGConfig,
        decoder_patcher: comfy.model_patcher.ModelPatcher,
        vision_patcher: comfy.model_patcher.ModelPatcher,
        compute_dtype: torch.dtype,
        kv_dtype: str = "auto",
        moe_kernel: str = "auto_fused_triton",
        device_strategy: str = "auto_vram",
        checkpoint_name: str = "",
    ):
        self.model = model
        self.vision = vision
        self.tokenizer = tokenizer
        self.config = config
        self.decoder_patcher = decoder_patcher
        self.vision_patcher = vision_patcher
        self.compute_dtype = compute_dtype
        self.kv_dtype = kv_dtype
        self.moe_kernel = moe_kernel
        self.device_strategy = device_strategy if device_strategy in DEVICE_STRATEGIES else "auto_vram"
        self.checkpoint_name = checkpoint_name

    @property
    def load_device(self) -> torch.device:
        return self.decoder_patcher.load_device

    def _use_triton_moe(self) -> bool:
        return self.moe_kernel == "auto_fused_triton"

    def _force_full_load(self) -> bool:
        return self.device_strategy == "full_gpu"

    def resolved_kv_dtype(self) -> str:
        return resolve_kv_dtype(self.kv_dtype, self.load_device)

    def load_vision(self, resolution: int) -> torch.device:
        """Have ComfyUI make the DeepEncoder resident (freeing other models as needed)."""
        mm.load_models_gpu(
            [self.vision_patcher],
            memory_required=estimate_vision_memory(resolution, self.compute_dtype),
            force_full_load=self._force_full_load(),
        )
        return self.vision_patcher.load_device

    def load_decoder(self, total_tokens: int) -> torch.device:
        """Have ComfyUI make the decoder resident with room for the KV cache of `total_tokens`."""
        models = [self.decoder_patcher]
        keep_vision = self.device_strategy == "keep_vision_loaded"
        if keep_vision:
            models.append(self.vision_patcher)
        memory_required = estimate_decode_memory(self.config, total_tokens, self.resolved_kv_dtype(), self.compute_dtype)
        if self.decoder_patcher.is_dynamic() and not keep_vision:
            # Under dynamic VRAM ComfyUI never unloads one dynamic model to make room for another
            # (pages move on demand), so the idle vision tower would keep VRAM the decoder's
            # layers need. Free room for the whole decoder plus its budget the native way; this
            # only unloads models (vision first) when that room is actually missing.
            mm.free_memory(
                self.decoder_patcher.model_size() + memory_required,
                self.decoder_patcher.load_device,
                keep_loaded=[mm.LoadedModel(self.decoder_patcher)],
            )
        mm.load_models_gpu(models, memory_required=memory_required, force_full_load=self._force_full_load())
        return self.decoder_patcher.load_device

    def decoder_fits_vram(self, total_tokens: int) -> bool:
        """True when ComfyUI reports room for the not-yet-resident part of the decoder plus the
        decode budget and its own reserve. Under dynamic VRAM the engine then pins the whole
        decoder for the run (whole-model CUDA graphs); otherwise it streams layer by layer,
        without a pin attempt that would fault in more than fits and churn the pages."""
        p = self.decoder_patcher
        missing = max(0, p.model_size() - p.loaded_size())
        budget = estimate_decode_memory(self.config, total_tokens, self.resolved_kv_dtype(), self.compute_dtype)
        return missing + budget + mm.extra_reserved_memory() <= mm.get_free_memory(p.load_device)

    def decoder_weights_static(self) -> bool:
        """True when every decoder weight is resident and cannot move during this node's run.

        Required by the pack's whole-model CUDA graphs, which bake in weight addresses. Holds for
        a fully loaded legacy patcher; dynamic VRAM may page weights, and lowvram streams them.
        """
        p = self.decoder_patcher
        return (not p.is_dynamic()) and not getattr(p.model, "model_lowvram", True) and p.loaded_size() > 0

    def free_memory_for(self, memory_required: int, device: torch.device) -> None:
        """Ask ComfyUI to free `memory_required` on `device` without evicting this decoder."""
        mm.free_memory(memory_required, device, keep_loaded=[mm.LoadedModel(self.decoder_patcher)])


def load_unlimited_svg_model(
    checkpoint_path: str,
    compute_dtype: Optional[torch.dtype] = None,
    kv_dtype: str = "auto",
    moe_kernel: str = "auto_fused_triton",
    device_strategy: str = "auto_vram",
) -> UnlimitedSVGHandle:
    """Header-first validate and load a native quantized or raw BF16 Unlimited-SVG checkpoint."""
    # 1) Fast safetensors header-only inspection before reading tensor payloads.
    with safe_open(checkpoint_path, framework="pt", device="cpu") as sf:
        header_keys = set(sf.keys())
        shapes = {k: tuple(sf.get_slice(k).get_shape()) for k in header_keys if k in {
            "model.embed_tokens.weight",
            "model.layers.0.mlp.gate_up_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
        }}
    fmt_info = detect_checkpoint_format(header_keys, shapes=shapes)

    # 2) Load tensors onto CPU and normalize metadata.
    state_dict, metadata = comfy.utils.load_torch_file(checkpoint_path, safe_load=True, return_metadata=True)
    state_dict, _ = comfy.utils.convert_old_quants(state_dict, model_prefix="", metadata=metadata)

    # 3) Load config (embedded config_json > sibling HF config.json > defaults updated from header).
    cfg_tensor = state_dict.pop("config_json", None)
    if cfg_tensor is not None:
        config = UnlimitedSVGConfig.from_json_bytes(cfg_tensor.detach().cpu().numpy().tobytes())
    elif (Path(checkpoint_path).parent / "config.json").is_file():
        raw = json.loads((Path(checkpoint_path).parent / "config.json").read_text(encoding="utf-8"))
        lang = raw.get("language_config", raw)
        vis = raw.get("vision_config", {})
        sam_w = vis.get("width", {}).get("sam_vit_b", {})
        clip_w = vis.get("width", {}).get("clip-l-14-224", {})
        proj = raw.get("projector_config", {})
        sam_out_chans = int(state_dict["model.sam_model.neck.0.weight"].shape[0]) if "model.sam_model.neck.0.weight" in state_dict else 256
        global_idxs = tuple(int(x) for x in sam_w.get("global_attn_indexes", [2, 5, 8, 11]))
        sam_win = 14
        for bi in range(int(sam_w.get("layers", 12))):
            if bi not in global_idxs and f"model.sam_model.blocks.{bi}.attn.rel_pos_h" in state_dict:
                sam_win = (int(state_dict[f"model.sam_model.blocks.{bi}.attn.rel_pos_h"].shape[0]) + 1) // 2
                break
        config = UnlimitedSVGConfig(
            vocab_size=int(lang.get("vocab_size", 129280)),
            hidden_size=int(lang.get("hidden_size", 1280)),
            intermediate_size=int(lang.get("intermediate_size", 6848)),
            moe_intermediate_size=int(lang.get("moe_intermediate_size", 896)),
            moe_down_in_features=int(lang.get("moe_intermediate_size", 896)),
            num_hidden_layers=int(lang.get("num_hidden_layers", 12)),
            num_attention_heads=int(lang.get("num_attention_heads", 10)),
            num_key_value_heads=int(lang.get("num_key_value_heads", 10)),
            first_k_dense_replace=int(lang.get("first_k_dense_replace", 1)),
            moe_layer_freq=int(lang.get("moe_layer_freq", 1)),
            n_routed_experts=int(lang.get("n_routed_experts", 64)),
            n_shared_experts=int(lang.get("n_shared_experts", 2)),
            num_experts_per_tok=int(lang.get("num_experts_per_tok", 6)),
            routed_scaling_factor=float(lang.get("routed_scaling_factor", 1.0)),
            norm_topk_prob=bool(lang.get("norm_topk_prob", False)),
            scoring_func=str(lang.get("scoring_func", "softmax")),
            rms_norm_eps=float(lang.get("rms_norm_eps", 1e-6)),
            rope_theta=float(lang.get("rope_theta", 10000.0)),
            max_position_embeddings=int(lang.get("max_position_embeddings", 32768)),
            bos_token_id=int(lang.get("bos_token_id", 0)),
            eos_token_id=int(lang.get("eos_token_id", 1)),
            pad_token_id=int(lang.get("pad_token_id", 2)),
            sam_img_size=int(vis.get("image_size", 1024)),
            sam_embed_dim=int(sam_w.get("width", 768)),
            sam_depth=int(sam_w.get("layers", 12)),
            sam_num_heads=int(sam_w.get("heads", 12)),
            sam_out_chans=sam_out_chans,
            sam_window_size=sam_win,
            sam_global_attn_indexes=global_idxs,
            sam_downsample_channels=tuple(int(x) for x in sam_w.get("downsample_channels", [512, 1024])),
            clip_hidden_size=int(clip_w.get("width", 1024)),
            clip_num_layers=int(clip_w.get("layers", 24)),
            clip_num_heads=int(clip_w.get("heads", 16)),
            clip_ffn_hidden_size=int(clip_w.get("width", 1024)) * 4,
            clip_image_size=int(clip_w.get("image_size", 224)),
            clip_patch_size=int(clip_w.get("patch_size", 14)),
            projector_input_dim=int(proj.get("input_dim", 2048)),
        )
    else:
        config = UnlimitedSVGConfig()
        if "num_hidden_layers" in fmt_info:
            config.num_hidden_layers = int(fmt_info["num_hidden_layers"])
        if "vocab_size" in fmt_info:
            config.vocab_size = int(fmt_info["vocab_size"])
        if "hidden_size" in fmt_info:
            config.hidden_size = int(fmt_info["hidden_size"])
        if "intermediate_size" in fmt_info:
            config.intermediate_size = int(fmt_info["intermediate_size"])

    # 4) Load embedded or sibling tokenizer.json.
    tokenizer_str = _load_tokenizer_json(state_dict, checkpoint_path)
    tokenizer = UnlimitedSVGTokenizer(
        tokenizer_str,
        bos_token_id=config.bos_token_id,
        eos_token_id=config.eos_token_id,
    )

    # 5) Auto-adapt raw unconverted BF16 checkpoint into native fused-QKV + packed-MoE layout.
    if not fmt_info["is_native"]:
        state_dict = convert_raw_state_dict_to_native(state_dict, config)

    config.moe_down_in_features = _infer_moe_down_in_features(state_dict, config)

    # 6) Resolve compute dtype & ComfyUI mixed_precision_ops.
    load_device = mm.get_torch_device()
    if compute_dtype is None:
        compute_dtype = torch.bfloat16 if mm.should_use_bf16(load_device) else torch.float16

    quant_meta = comfy.utils.detect_layer_quantization(state_dict, "")
    compute_mode = "full_precision_mm" if moe_kernel == "eager_dequant" else "fast_quantized"
    ops = build_unlimited_svg_ops(
        quant_meta, compute_dtype, compute_mode=compute_mode, pack_moe_banks=moe_kernel != "auto_fused_triton"
    )

    # Two roots from one checkpoint: keys keep their original names in each root.
    offload_device = mm.unet_offload_device()
    vision_sd = {k: v for k, v in state_dict.items() if k.startswith(VISION_PREFIXES)}
    decoder_sd = {k: v for k, v in state_dict.items() if not k.startswith(VISION_PREFIXES)}
    del state_dict

    model = UnlimitedSVGForCausalLM(config, device=offload_device, dtype=compute_dtype, operations=ops)
    vision = UnlimitedSVGVision(config, device=offload_device, dtype=compute_dtype, operations=ops)
    real_missing = []
    for root, sd in ((model, decoder_sd), (vision, vision_sd)):
        missing, _unexpected = root.load_state_dict(sd, strict=False, assign=True)
        # Ignore benign non-parameter metadata keys if any remain.
        real_missing += [k for k in missing if not k.endswith(".comfy_quant")]
        root.eval()
    if real_missing:
        raise RuntimeError(
            f"Unlimited-SVG checkpoint is missing {len(real_missing)} required weights "
            f"(first 5: {real_missing[:5]})"
        )
    del decoder_sd, vision_sd

    decoder_patcher = comfy.model_patcher.CoreModelPatcher(model, load_device=load_device, offload_device=offload_device)
    vision_patcher = comfy.model_patcher.CoreModelPatcher(vision, load_device=load_device, offload_device=offload_device)
    return UnlimitedSVGHandle(
        model=model,
        vision=vision,
        tokenizer=tokenizer,
        config=config,
        decoder_patcher=decoder_patcher,
        vision_patcher=vision_patcher,
        compute_dtype=compute_dtype,
        kv_dtype=kv_dtype,
        moe_kernel=moe_kernel,
        device_strategy=device_strategy,
        checkpoint_name=Path(checkpoint_path).name,
    )
