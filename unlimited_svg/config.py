"""Configuration and checkpoint header detection for Unlimited-SVG."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from typing import Any


DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_PROMPT = "<image> SVG:"
DEFAULT_STOP_STR = "<｜end▁of▁sentence｜>"


@dataclass
class UnlimitedSVGConfig:
    """Architecture configuration matching baidu/Unlimited-SVG (DeepSeek-V2 non-MLA MoE + DeepEncoder)."""

    # Language model (DeepSeek-V2 non-MLA MHA + MoE)
    vocab_size: int = 129280
    hidden_size: int = 1280
    intermediate_size: int = 6848
    moe_intermediate_size: int = 896
    moe_down_in_features: int = 896  # 1024 when zero-padded for ConvRot-256 W4A8/W6A8/INT8
    num_hidden_layers: int = 12
    num_attention_heads: int = 10
    num_key_value_heads: int = 10
    first_k_dense_replace: int = 1
    moe_layer_freq: int = 1
    n_routed_experts: int = 64
    n_shared_experts: int = 2
    num_experts_per_tok: int = 6
    routed_scaling_factor: float = 1.0
    norm_topk_prob: bool = False
    scoring_func: str = "softmax"
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    max_position_embeddings: int = 32768
    bos_token_id: int = 0
    eos_token_id: int = 1
    pad_token_id: int = 2
    image_token_id: int = 128815

    # DeepEncoder: SAM ViT-B
    sam_img_size: int = 1024
    sam_patch_size: int = 16
    sam_embed_dim: int = 768
    sam_depth: int = 12
    sam_num_heads: int = 12
    sam_mlp_ratio: int = 4
    sam_out_chans: int = 256
    sam_window_size: int = 14
    sam_global_attn_indexes: tuple[int, ...] = (2, 5, 8, 11)
    sam_downsample_channels: tuple[int, int] = (512, 1024)

    # DeepEncoder: CLIP-L/14
    clip_hidden_size: int = 1024
    clip_num_layers: int = 24
    clip_num_heads: int = 16
    clip_ffn_hidden_size: int = 4096
    clip_image_size: int = 224
    clip_patch_size: int = 14
    clip_ln_eps: float = 1e-5

    # Projector
    projector_input_dim: int = 2048

    # Checkpoint metadata
    fused_qkv: bool = True
    fused_gate_up: bool = True
    packed_moe_banks: bool = True
    variant: str = "native"

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def shared_intermediate_size(self) -> int:
        return self.moe_intermediate_size * self.n_shared_experts

    def is_moe_layer(self, layer_idx: int) -> bool:
        return (
            self.n_routed_experts > 0
            and layer_idx >= self.first_k_dense_replace
            and (layer_idx % self.moe_layer_freq == 0)
        )

    def vision_grid_side(self, image_size: int) -> int:
        return math.ceil((image_size // self.sam_patch_size) / 4)

    def vision_token_count(self, image_size: int) -> int:
        side = self.vision_grid_side(image_size)
        return side * (side + 1) + 1

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["sam_global_attn_indexes"] = list(self.sam_global_attn_indexes)
        d["sam_downsample_channels"] = list(self.sam_downsample_channels)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UnlimitedSVGConfig":
        valid = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid}
        if "sam_global_attn_indexes" in filtered:
            filtered["sam_global_attn_indexes"] = tuple(int(x) for x in filtered["sam_global_attn_indexes"])
        if "sam_downsample_channels" in filtered:
            filtered["sam_downsample_channels"] = tuple(int(x) for x in filtered["sam_downsample_channels"])
        return cls(**filtered)

    @classmethod
    def from_json_bytes(cls, raw: bytes) -> "UnlimitedSVGConfig":
        return cls.from_dict(json.loads(raw.decode("utf-8")))


def detect_checkpoint_format(keys: set[str], shapes: dict[str, tuple[int, ...]] | None = None) -> dict[str, Any]:
    """Inspect safetensors key names/shapes to distinguish native vs raw upstream checkpoints."""
    has_sam = "model.sam_model.patch_embed.proj.weight" in keys
    has_clip = "model.vision_model.embeddings.class_embedding" in keys
    has_proj = "model.projector.layers.weight" in keys
    has_lm_head = "lm_head.weight" in keys
    has_embed = "model.embed_tokens.weight" in keys
    if not (has_sam and has_clip and has_proj and has_lm_head and has_embed):
        missing = [
            name
            for name, ok in (
                ("model.sam_model.patch_embed.proj.weight", has_sam),
                ("model.vision_model.embeddings.class_embedding", has_clip),
                ("model.projector.layers.weight", has_proj),
                ("lm_head.weight", has_lm_head),
                ("model.embed_tokens.weight", has_embed),
            )
            if not ok
        ]
        raise ValueError(f"Not an Unlimited-SVG checkpoint; missing required keys: {', '.join(missing)}")

    fused_qkv = "model.layers.0.self_attn.qkv_proj.weight" in keys
    raw_qkv = "model.layers.0.self_attn.q_proj.weight" in keys
    if not (fused_qkv or raw_qkv):
        raise ValueError("Not an Unlimited-SVG checkpoint: missing layer 0 attention projections.")

    fused_gate_up = "model.layers.0.mlp.gate_up_proj.weight" in keys
    packed_moe = any(k.endswith(".mlp.experts.gate_up_proj.weight") for k in keys)
    raw_moe = any(".mlp.experts.0.gate_proj.weight" in k for k in keys)

    # Infer layer count from state dict keys.
    layer_indices = set()
    for k in keys:
        if k.startswith("model.layers."):
            parts = k.split(".")
            if len(parts) > 2 and parts[2].isdigit():
                layer_indices.add(int(parts[2]))
    num_layers = (max(layer_indices) + 1) if layer_indices else 12

    info: dict[str, Any] = {
        "is_native": fused_qkv and fused_gate_up and (packed_moe or not raw_moe),
        "fused_qkv": fused_qkv,
        "fused_gate_up": fused_gate_up,
        "packed_moe_banks": packed_moe,
        "has_embedded_tokenizer": "tokenizer_json" in keys,
        "has_embedded_config": "config_json" in keys,
        "num_hidden_layers": num_layers,
    }

    # Infer shapes safely (remember: linear dim 1 may be packed for 4/6-bit formats, so read dim 0 or s_rel).
    if shapes:
        if "model.embed_tokens.weight" in shapes:
            info["vocab_size"] = int(shapes["model.embed_tokens.weight"][0])
            info["hidden_size"] = int(shapes["model.embed_tokens.weight"][1])
        if "model.layers.0.mlp.gate_up_proj.weight" in shapes:
            info["intermediate_size"] = int(shapes["model.layers.0.mlp.gate_up_proj.weight"][0]) // 2
        elif "model.layers.0.mlp.gate_proj.weight" in shapes:
            info["intermediate_size"] = int(shapes["model.layers.0.mlp.gate_proj.weight"][0])

    return info
