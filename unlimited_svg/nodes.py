"""ComfyUI V3 nodes for Unlimited-SVG."""

from __future__ import annotations

from io import BytesIO
import json
from typing import Optional

import torch

import comfy.model_management as mm
from comfy_api.latest import io

from .config import DEFAULT_PROMPT
from .engine import INITIAL_KV_NEW_TOKENS, build_prompt_tokens, run_unlimited_svg_candidates
from .live_preview import LiveSVGStream
from .loader import (
    UnlimitedSVGHandle,
    list_unlimited_svg_models,
    load_unlimited_svg_model,
    register_model_folders,
    resolve_model_path,
)
from .svg_utils import (
    PadBox,
    audit_svg_structure,
    collapse_repeated_elements,
    compare_raster_images,
    composite_region_svgs,
    count_svg_elements,
    extract_and_repair_svg,
    prepare_image_for_deepencoder,
    rasterize_svg,
    score_svg_against_image,
    svg_rasterizer_available,
    unpad_and_clean_svg,
)

register_model_folders()

UnlimitedSVGModelIO = io.Custom("UNLIMITED_SVG_MODEL")
SVGVisionEmbedsIO = io.Custom("SVG_VISION_EMBEDS")

_COMPUTE_DTYPES: dict[str, Optional[torch.dtype]] = {
    "auto": None,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}

_TASK_PRESETS: dict[str, tuple[float, float, int]] = {
    # (temperature, top_p, recommended_max_tokens_hint_unused)
    "custom": (-1.0, -1.0, 0),
    "technical_cad_chart (T=0.0)": (0.0, 1.0, 24576),
    "ui_icon_logo (T=0.1)": (0.1, 0.95, 16384),
    "illustration_anime (T=0.45)": (0.45, 0.95, 20480),
    "natural_photo_scene (T=0.65)": (0.65, 0.95, 24576),
}


def _svg_string_to_io(svg_text: str) -> io.SVG.Type:
    return io.SVG.Type([BytesIO(svg_text.encode("utf-8"))])


def _io_svg_to_string(svg_obj: io.SVG.Type) -> str:
    if not svg_obj.data:
        return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2048 2048"></svg>'
    buf = svg_obj.data[0]
    pos = buf.tell()
    buf.seek(0)
    raw = buf.read()
    buf.seek(pos)
    return raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)


def _encode_single_image(
    handle: UnlimitedSVGHandle,
    image: torch.Tensor,
    resolution: int = 2048,
    use_triton: bool = True,
) -> dict:
    img_t, pad_box = prepare_image_for_deepencoder(image, target_size=resolution)
    device = handle.load_vision(resolution)
    vision_embeds = handle.vision.encode_image(
        img_t.to(device=device, dtype=handle.compute_dtype),
        use_triton=use_triton,
    )
    embeds = vision_embeds.to(mm.intermediate_device())
    return {"embeds": embeds, "pad_box": pad_box, "resolution": resolution}


def _white_rgb_frames(image: torch.Tensor, mask: Optional[torch.Tensor]):
    """Split a Comfy IMAGE batch and flatten each frame using Load Image's inverse alpha."""
    images = image.unsqueeze(0) if image.ndim == 3 else image
    if images.ndim != 4 or images.shape[-1] not in (3, 4) or not len(images):
        raise ValueError("Expected one or more RGB or RGBA images.")
    if mask is not None:
        mask = mask.unsqueeze(0) if mask.ndim == 2 else mask
        if mask.ndim != 3 or len(mask) not in (1, len(images)):
            raise ValueError("Supply one transparency mask or one per image.")
        if mask.shape[1:] != images.shape[1:3]:
            # Load Image emits a zero 64x64 placeholder for files without alpha.
            if mask.shape[1:] != (64, 64) or torch.any(mask):
                raise ValueError("Transparency mask dimensions must match the image.")
            mask = None
    for index, frame in enumerate(images):
        rgb = frame[..., :3]
        if mask is not None:
            transparency = mask[index % len(mask)].to(rgb).clamp(0, 1).unsqueeze(-1)
            rgb = torch.lerp(rgb, torch.ones_like(rgb), transparency)
        elif frame.shape[-1] == 4:
            rgb = torch.lerp(torch.ones_like(rgb), rgb, frame[..., 3:].clamp(0, 1))
        yield rgb.unsqueeze(0)


def _decode_embeds(
    handle: UnlimitedSVGHandle,
    embeds: torch.Tensor,
    prompt: str,
    max_new_tokens: int,
    num_candidates: int = 1,
    **gen_kwargs,
):
    """Load the decoder through ComfyUI with room for this run's KV cache, then generate
    `num_candidates` rollouts from one prefill. Returns a list of `(raw_text, stats)`.

    The whole-decoder pin (dynamic VRAM) is sized for the starting KV tier; the engine unpins
    mid-run if a later KV growth needs the room.
    """
    num_vis = int(embeds.shape[1])
    prompt_len = len(build_prompt_tokens(handle.tokenizer, handle.config, num_vis, prompt=prompt)[0])
    total_tokens = prompt_len + max_new_tokens
    device = handle.load_decoder(total_tokens)
    return run_unlimited_svg_candidates(
        model=handle.model,
        tokenizer=handle.tokenizer,
        vision_embeds=embeds.to(device=device, dtype=handle.compute_dtype),
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        kv_dtype=handle.resolved_kv_dtype(),
        use_triton_moe=handle._use_triton_moe(),
        static_weights=handle.decoder_weights_static(),
        dynamic_vram=handle.decoder_patcher.is_dynamic(),
        pin_decoder=handle.decoder_fits_vram(prompt_len + min(max_new_tokens, INITIAL_KV_NEW_TOKENS)),
        free_memory=handle.free_memory_for,
        num_candidates=num_candidates,
        **gen_kwargs,
    )


class UnlimitedSVGLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UnlimitedSVGLoader",
            display_name="Load Unlimited-SVG Model",
            category="loaders/svg",
            description="Load a single-file native Unlimited-SVG checkpoint (Hybrid W4A8, Quality W6A8, INT8 ConvRot, or BF16) or raw baidu/Unlimited-SVG safetensors.",
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=list_unlimited_svg_models() or ["(place .safetensors in models/unlimited_svg/)"],
                    tooltip="Unlimited-SVG .safetensors checkpoint in models/unlimited_svg/ (or models/text_encoders/).",
                ),
                io.Combo.Input(
                    "compute_dtype",
                    options=["auto", "bfloat16", "float16"],
                    default="auto",
                ),
                io.Combo.Input(
                    "kv_cache_dtype",
                    options=["auto", "int8", "fp8_e4m3", "bf16"],
                    default="auto",
                    tooltip="'auto' picks INT8 KV cache on <=6 GB VRAM GPUs (halves 32K KV VRAM & bandwidth) and BF16 on larger GPUs.",
                ),
                io.Combo.Input(
                    "moe_kernel",
                    options=["auto_fused_triton", "comfy_kitchen", "eager_dequant"],
                    default="auto_fused_triton",
                    tooltip="GPU-indexed fused Triton 6-expert MoE kernel enables full-model CUDA graphs with zero CPU-GPU sync.",
                ),
                io.Combo.Input(
                    "device_strategy",
                    options=["auto_vram", "lowvram_cpu_embed", "full_gpu", "keep_vision_loaded"],
                    default="auto_vram",
                    tooltip="VRAM placement is handled by ComfyUI's model management. 'full_gpu' forces a full load "
                    "(no lowvram streaming); 'keep_vision_loaded' keeps the DeepEncoder resident while decoding; "
                    "'auto_vram' and 'lowvram_cpu_embed' let ComfyUI decide.",
                ),
            ],
            outputs=[UnlimitedSVGModelIO.Output(display_name="model")],
        )

    @classmethod
    def execute(
        cls,
        model_name: str,
        compute_dtype: str = "auto",
        kv_cache_dtype: str = "auto",
        moe_kernel: str = "auto_fused_triton",
        device_strategy: str = "auto_vram",
    ):
        if compute_dtype not in _COMPUTE_DTYPES:
            raise ValueError(f"Unsupported compute_dtype: {compute_dtype!r}")
        path = resolve_model_path(model_name)
        handle = load_unlimited_svg_model(
            path,
            compute_dtype=_COMPUTE_DTYPES[compute_dtype],
            kv_dtype=kv_cache_dtype,
            moe_kernel=moe_kernel,
            device_strategy=device_strategy,
        )
        return io.NodeOutput(handle)


class UnlimitedSVGEncodeImage(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UnlimitedSVGEncodeImage",
            display_name="Encode Image (Unlimited-SVG DeepEncoder)",
            category="svg/unlimited_svg",
            description="Run DeepEncoder once and cache the 1,057 visual embeddings + pad_box for rapid temperature/seed sweeps.",
            inputs=[
                UnlimitedSVGModelIO.Input("model"),
                io.Image.Input("image"),
                io.Combo.Input(
                    "resolution",
                    options=["2048", "1536", "1024"],
                    default="2048",
                    tooltip="2048 is the official full-detail global resolution (1,057 tokens); 1024 is a fast 4x-smaller icon mode.",
                ),
                io.Mask.Input("transparency_mask", optional=True, tooltip="Load Image MASK: white is transparent. Overrides embedded alpha."),
            ],
            outputs=[SVGVisionEmbedsIO.Output(display_name="vision_embeds")],
        )

    @classmethod
    def execute(cls, model: UnlimitedSVGHandle, image: torch.Tensor, resolution: str = "2048", transparency_mask=None):
        frames = []
        for frame in _white_rgb_frames(image, transparency_mask):
            mm.throw_exception_if_processing_interrupted()
            encoded = _encode_single_image(model, frame, resolution=int(resolution), use_triton=True)
            frames.append({**encoded, "reference_image": frame})
        return io.NodeOutput(frames[0] if len(frames) == 1 else {"frames": frames})


class UnlimitedSVGGenerate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UnlimitedSVGGenerate",
            display_name="Image to SVG (Unlimited-SVG)",
            category="svg/unlimited_svg",
            description="Convert a raster image (or cached DeepEncoder embeddings) into clean, editable SVG using high-speed CUDA-graphed MoE decoding and lossless SVG speculative decoding.",
            inputs=[
                UnlimitedSVGModelIO.Input("model"),
                io.Image.Input("image", optional=True),
                SVGVisionEmbedsIO.Input("vision_embeds", optional=True),
                io.Combo.Input(
                    "task_preset",
                    options=list(_TASK_PRESETS.keys()),
                    default="technical_cad_chart (T=0.0)",
                    tooltip="Task-tuned decoding preset. Pick 'custom' to use manual temperature/top_p values.",
                ),
                io.Int.Input("max_new_tokens", default=16384, min=64, max=30000, step=1),
                io.Float.Input("temperature", default=0.0, min=0.0, max=2.0, step=0.05),
                io.Float.Input("top_p", default=1.0, min=0.05, max=1.0, step=0.05),
                io.Int.Input("top_k", default=0, min=0, max=200, step=1),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF),
                io.Combo.Input(
                    "resolution",
                    options=["2048", "1536", "1024"],
                    default="2048",
                    tooltip="Used when `image` is connected directly (ignored when `vision_embeds` is provided).",
                ),
                io.Combo.Input(
                    "speculative_decoding",
                    options=["auto_svg_ngram_trie", "ngram_only", "off"],
                    default="auto_svg_ngram_trie",
                    tooltip="Lossless draft-model-free SVG speculative decoding (2-4x speedup with identical output).",
                ),
                io.Boolean.Input("use_cuda_graph", default=True),
                io.Boolean.Input("auto_crop_viewbox", default=True, tooltip="Remove gray square letterbox from viewBox."),
                io.Boolean.Input("repair_incomplete_svg", default=True, tooltip="Cleanly close open XML tags if max_new_tokens or anti-loop stops early."),
                io.Boolean.Input("anti_loop_guard", default=True, tooltip="Stop early if degenerate repeating path loops occur on photos."),
                io.String.Input("prompt", default=DEFAULT_PROMPT, multiline=False),
                io.Int.Input(
                    "candidates",
                    default=1,
                    min=1,
                    max=8,
                    tooltip=(
                        "Best-of-N: decode this many SVGs from one shared prefill and keep the one whose render "
                        "best matches the input image (SSIM, edges, colour, worst region). The first uses your "
                        "settings; the rest use new seeds (T=0.35+ when greedy). Each frame is scored separately."
                    ),
                ),
                io.Mask.Input("transparency_mask", optional=True, tooltip="Load Image MASK: white is transparent. Overrides embedded alpha."),
            ],
            outputs=[
                io.SVG.Output(display_name="svg", is_output_list=True),
                io.String.Output(display_name="svg_code", is_output_list=True),
                io.String.Output(display_name="stats_json", is_output_list=True),
                io.Image.Output(display_name="reference_image", is_output_list=True),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(
        cls,
        model: UnlimitedSVGHandle,
        image: Optional[torch.Tensor] = None,
        vision_embeds: Optional[dict] = None,
        task_preset: str = "technical_cad_chart (T=0.0)",
        max_new_tokens: int = 16384,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: int = 0,
        resolution: str = "2048",
        speculative_decoding: str = "auto_svg_ngram_trie",
        use_cuda_graph: bool = True,
        auto_crop_viewbox: bool = True,
        repair_incomplete_svg: bool = True,
        anti_loop_guard: bool = True,
        prompt: str = DEFAULT_PROMPT,
        candidates: int = 1,
        transparency_mask: Optional[torch.Tensor] = None,
    ):
        if vision_embeds is None and image is None:
            raise ValueError("Connect either `image` or `vision_embeds` to UnlimitedSVGGenerate.")
        if candidates > 1 and not svg_rasterizer_available():
            raise RuntimeError("`candidates` > 1 renders each SVG to score it: install `resvg-py` (or `cairosvg`).")

        preset_t, preset_p, _ = _TASK_PRESETS.get(task_preset, (-1.0, -1.0, 0))
        eff_temp = temperature if preset_t < 0 else preset_t
        eff_top_p = top_p if preset_p < 0 else preset_p

        if transparency_mask is not None and image is None:
            raise ValueError("Connect the transparency mask to the encoder when using cached embeddings alone.")
        references = list(_white_rgb_frames(image, transparency_mask)) if image is not None else []
        if vision_embeds is None:
            encoded_frames = []
            for reference in references:
                mm.throw_exception_if_processing_interrupted()
                encoded_frames.append(_encode_single_image(model, reference, resolution=int(resolution), use_triton=True))
        else:
            encoded_frames = vision_embeds.get("frames", [vision_embeds])
            if references and len(references) != len(encoded_frames):
                raise ValueError("The image and cached embedding batches must have the same length.")
            if not references:
                references = [entry.get("reference_image") for entry in encoded_frames]

        svg_files, codes, stats_list = [], [], []
        for encoded, reference in zip(encoded_frames, references):
            mm.throw_exception_if_processing_interrupted()
            if candidates > 1 and reference is None:
                raise ValueError("Connect an image to score candidates with these cached embeddings.")
            svg_text, stats_json = cls._generate_frame(
                model, encoded, reference, candidates, prompt, max_new_tokens, eff_temp, eff_top_p,
                top_k, seed, speculative_decoding, use_cuda_graph, anti_loop_guard, auto_crop_viewbox,
                repair_incomplete_svg,
            )
            svg_files.append(_svg_string_to_io(svg_text))
            codes.append(svg_text)
            stats_list.append(stats_json)
        return io.NodeOutput(svg_files, codes, stats_list, [ref for ref in references if ref is not None])

    @classmethod
    def _generate_frame(cls, model, encoded, image, candidates, prompt, max_new_tokens, eff_temp,
                        eff_top_p, top_k, seed, speculative_decoding, use_cuda_graph, anti_loop_guard,
                        auto_crop_viewbox, repair_incomplete_svg):
        pad_box: Optional[PadBox] = encoded.get("pad_box") if auto_crop_viewbox else None
        live = LiveSVGStream(model.tokenizer, cls.hidden.unique_id if cls.hidden is not None else None, pad_box=pad_box)
        live.start()
        try:
            rollouts = _decode_embeds(
                model,
                encoded["embeds"],
                num_candidates=candidates,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=eff_temp,
                top_p=eff_top_p,
                top_k=top_k,
                seed=seed,
                speculative_mode=speculative_decoding,
                use_cuda_graph=use_cuda_graph,
                anti_loop_guard=anti_loop_guard,
                stop_on_svg_close=True,
                token_callback=live if live.active else None,
            )

            finished = []
            for raw_text, stats in rollouts:
                svg_text, was_repaired = extract_and_repair_svg(raw_text, repair=repair_incomplete_svg)
                collapsed = 0
                if repair_incomplete_svg:
                    svg_text, collapsed = collapse_repeated_elements(svg_text)
                if pad_box is not None:
                    svg_text = unpad_and_clean_svg(svg_text, pad_box=pad_box, strip_gray_bg=True, round_decimals=-1)
                finished.append((svg_text, stats, was_repaired, collapsed))
            best = 0
            scores = []
            if len(finished) > 1:
                scores = [score_svg_against_image(svg, image) for svg, _, _, _ in finished]
                best = max(range(len(scores)), key=lambda i: scores[i]["score"])
            svg_text, stats, was_repaired, collapsed = finished[best]
        except BaseException:
            live.finish(None, 0, "error")
            raise
        live.finish(svg_text, stats.generated_tokens, stats.stopped_reason)

        info = stats.to_dict()
        info["was_repaired"] = was_repaired
        info["collapsed_repeats"] = collapsed
        info.update(count_svg_elements(svg_text))
        info["structure"] = audit_svg_structure(svg_text)
        if scores:
            info["best_candidate"] = best
            info["candidates"] = [
                {
                    "score": sc["score"],
                    "generated_tokens": st.generated_tokens,
                    "decode_seconds": round(st.decode_seconds, 3),
                    "stopped_reason": st.stopped_reason,
                    "ssim": sc.get("ssim"),
                    "worst_patch_delta_e": sc.get("worst_patch_delta_e"),
                }
                for sc, (_, st, _, _) in zip(scores, finished)
            ]
        return svg_text, json.dumps(info, indent=2)


class UnlimitedSVGPostProcess(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UnlimitedSVGPostProcess",
            display_name="Clean & Optimize SVG",
            category="svg/unlimited_svg",
            description="Repair XML, strip gray canvas backgrounds, round float coordinates, and filter paths or text layers.",
            inputs=[
                io.SVG.Input("svg", optional=True),
                io.String.Input("svg_code", default="", multiline=True, optional=True),
                io.Boolean.Input("strip_gray_bg", default=True),
                io.Int.Input("round_decimals", default=2, min=-1, max=6, step=1, tooltip="-1 disables rounding."),
                io.Combo.Input("element_filter", options=["all", "paths_only", "text_only"], default="all"),
            ],
            outputs=[
                io.SVG.Output(display_name="svg"),
                io.String.Output(display_name="svg_code"),
                io.String.Output(display_name="info_json"),
            ],
        )

    @classmethod
    def execute(
        cls,
        svg: Optional[io.SVG.Type] = None,
        svg_code: str = "",
        strip_gray_bg: bool = True,
        round_decimals: int = 2,
        element_filter: str = "all",
    ):
        src = _io_svg_to_string(svg) if svg is not None else svg_code
        if not src.strip():
            raise ValueError("Provide either `svg` or `svg_code` to UnlimitedSVGPostProcess.")
        repaired, was_repaired = extract_and_repair_svg(src, repair=True)
        cleaned = unpad_and_clean_svg(
            repaired,
            pad_box=None,
            strip_gray_bg=strip_gray_bg,
            round_decimals=round_decimals,
            element_filter=element_filter,
        )
        info = count_svg_elements(cleaned)
        info["was_repaired"] = was_repaired
        info["bytes_before"] = len(src.encode("utf-8"))
        info["bytes_after"] = len(cleaned.encode("utf-8"))
        return io.NodeOutput(_svg_string_to_io(cleaned), cleaned, json.dumps(info, indent=2))


class UnlimitedSVGRasterize(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UnlimitedSVGRasterize",
            display_name="Render & Compare SVG",
            category="svg/unlimited_svg",
            description="Rasterize SVG to crisp high-resolution IMAGE + MASK and optionally compute SSIM/PSNR + visual diff heatmap against a reference image.",
            inputs=[
                io.SVG.Input("svg", optional=True),
                io.String.Input("svg_code", default="", multiline=True, optional=True),
                io.Int.Input("width", default=1024, min=64, max=8192, step=64),
                io.Int.Input("height", default=0, min=0, max=8192, step=64, tooltip="0 preserves SVG aspect ratio."),
                io.Combo.Input("background", options=["white", "transparent", "black", "gray"], default="white"),
                io.Image.Input("reference_image", optional=True),
            ],
            outputs=[
                io.Image.Output(display_name="image"),
                io.Mask.Output(display_name="alpha_mask"),
                io.Image.Output(display_name="diff_heatmap"),
                io.String.Output(display_name="metrics_json"),
            ],
        )

    @classmethod
    def execute(
        cls,
        svg: Optional[io.SVG.Type] = None,
        svg_code: str = "",
        width: int = 1024,
        height: int = 0,
        background: str = "white",
        reference_image: Optional[torch.Tensor] = None,
    ):
        src = _io_svg_to_string(svg) if svg is not None else svg_code
        if not src.strip():
            raise ValueError("Provide either `svg` or `svg_code` to UnlimitedSVGRasterize.")
        img, mask = rasterize_svg(src, width=width, height=height, background=background)
        if reference_image is not None:
            heatmap, metrics = compare_raster_images(img, reference_image)
        else:
            heatmap = torch.zeros_like(img)
            metrics = {}
        return io.NodeOutput(img, mask, heatmap, json.dumps(metrics, indent=2))


class UnlimitedSVGRegionTrace(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UnlimitedSVGRegionTrace",
            display_name="Region Trace to Master SVG",
            category="svg/unlimited_svg",
            description="Trace masked regions (e.g. from SAM or Layout AI) at full DeepEncoder resolution and composite them into a grouped master SVG.",
            inputs=[
                UnlimitedSVGModelIO.Input("model"),
                io.Image.Input("image"),
                io.Mask.Input("region_masks", tooltip="Batch of binary region masks [N, H, W] (one per object/panel)."),
                io.Int.Input("crop_padding", default=16, min=0, max=256, step=4),
                io.Int.Input("max_tokens_per_region", default=8192, min=256, max=30000, step=256),
                io.Float.Input("temperature", default=0.0, min=0.0, max=2.0, step=0.05),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF),
                io.Combo.Input("speculative_decoding", options=["auto_svg_ngram_trie", "ngram_only", "off"], default="auto_svg_ngram_trie"),
            ],
            outputs=[
                io.SVG.Output(display_name="svg"),
                io.String.Output(display_name="svg_code"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model: UnlimitedSVGHandle,
        image: torch.Tensor,
        region_masks: torch.Tensor,
        crop_padding: int = 16,
        max_tokens_per_region: int = 8192,
        temperature: float = 0.0,
        seed: int = 0,
        speculative_decoding: str = "auto_svg_ngram_trie",
    ):
        img = image[0] if image.ndim == 4 else image
        h_img, w_img = int(img.shape[0]), int(img.shape[1])
        masks = region_masks.unsqueeze(0) if region_masks.ndim == 2 else region_masks

        # Encode every crop first, then decode them all, so ComfyUI swaps the vision tower and
        # the decoder once instead of once per region.
        crops: list[tuple[int, int, int, int, int, dict]] = []
        for idx in range(int(masks.shape[0])):
            m = masks[idx] > 0.5
            ys, xs = torch.where(m)
            if ys.numel() == 0:
                continue
            y0 = max(0, int(ys.min().item()) - crop_padding)
            y1 = min(h_img, int(ys.max().item()) + 1 + crop_padding)
            x0 = max(0, int(xs.min().item()) - crop_padding)
            x1 = min(w_img, int(xs.max().item()) + 1 + crop_padding)
            crop = img[y0:y1, x0:x1, :3].unsqueeze(0)
            mm.throw_exception_if_processing_interrupted()
            crops.append((idx, x0, y0, x1, y1, _encode_single_image(model, crop, resolution=2048, use_triton=True)))

        regions_out: list[tuple[int, int, int, int, str, str]] = []
        for idx, x0, y0, x1, y1, encoded in crops:
            (raw, _), = _decode_embeds(
                model,
                encoded["embeds"],
                prompt=DEFAULT_PROMPT,
                max_new_tokens=max_tokens_per_region,
                temperature=temperature,
                seed=seed + idx,
                speculative_mode=speculative_decoding,
                use_cuda_graph=True,
            )
            svg_piece, _ = extract_and_repair_svg(raw, repair=True)
            svg_piece = unpad_and_clean_svg(svg_piece, pad_box=encoded["pad_box"], strip_gray_bg=True)
            regions_out.append((x0, y0, x1 - x0, y1 - y0, svg_piece, f"region_{idx}"))

        if not regions_out:
            master = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w_img} {h_img}" width="{w_img}" height="{h_img}"></svg>'
        else:
            master = composite_region_svgs(w_img, h_img, regions_out)
        return io.NodeOutput(_svg_string_to_io(master), master)
