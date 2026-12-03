"""High-speed Unlimited-SVG decode engine with CUDA graphs, tiered KV cache, and SVG speculation."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from typing import Any, Callable, Optional

import torch

import comfy.model_management as mm
import comfy.model_prefetch
import comfy.utils

from .config import DEFAULT_IMAGE_TOKEN, DEFAULT_PROMPT, DEFAULT_STOP_STR, UnlimitedSVGConfig
from .decoder import UnlimitedSVGForCausalLM, build_rope_tables
from .kv_cache import MAX_SPEC_ROWS, TieredKVCache, pick_capacity_tier
from .speculative import (
    LoopWatchdog,
    SVGDrafter,
    _filter_probs,
    verify_draft_greedy,
    verify_draft_greedy_ids,
    verify_draft_sampled,
)

_LOGGER = logging.getLogger(__name__)
_PBAR_BATCH_TOKENS = 32
# The KV cache starts with room for this many new tokens and grows by tiers from there.
INITIAL_KV_NEW_TOKENS = 2048


@dataclass
class GenerationStats:
    prompt_tokens: int
    generated_tokens: int
    elapsed_seconds: float
    prefill_seconds: float
    decode_seconds: float
    tokens_per_second: float
    speculative_steps: int
    speculative_proposed: int
    speculative_accepted: int
    stopped_reason: str
    kv_dtype: str
    used_cuda_graph: bool

    def to_dict(self) -> dict[str, Any]:
        accept_rate = (
            self.speculative_accepted / self.speculative_proposed
            if self.speculative_proposed > 0
            else 0.0
        )
        return {
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "prefill_seconds": round(self.prefill_seconds, 3),
            "decode_seconds": round(self.decode_seconds, 3),
            "tokens_per_second": round(self.tokens_per_second, 2),
            "speculative_steps": self.speculative_steps,
            "speculative_proposed": self.speculative_proposed,
            "speculative_accepted": self.speculative_accepted,
            "speculative_accept_rate": round(accept_rate, 3),
            "stopped_reason": self.stopped_reason,
            "kv_dtype": self.kv_dtype,
            "used_cuda_graph": self.used_cuda_graph,
        }


def build_prompt_tokens(
    tokenizer,
    config: UnlimitedSVGConfig,
    num_vision_tokens: int,
    prompt: str = DEFAULT_PROMPT,
) -> tuple[list[int], list[bool]]:
    """Build `[BOS] + text/image_placeholder` token sequence matching official Unlimited-SVG."""
    if DEFAULT_IMAGE_TOKEN not in prompt:
        prompt = f"{DEFAULT_IMAGE_TOKEN} {prompt}"

    splits = prompt.split(DEFAULT_IMAGE_TOKEN)
    token_ids: list[int] = [config.bos_token_id]
    image_mask: list[bool] = [False]

    for idx, piece in enumerate(splits):
        if piece:
            ids = tokenizer.encode(piece, add_special_tokens=False)
            token_ids.extend(ids)
            image_mask.extend([False] * len(ids))
        if idx < len(splits) - 1:
            token_ids.extend([config.image_token_id] * num_vision_tokens)
            image_mask.extend([True] * num_vision_tokens)

    return token_ids, image_mask


class _GraphBucket:
    """Single captured CUDA graph for fixed decode/verify width `width` (`1, 2, 4`)."""

    def __init__(
        self,
        model: UnlimitedSVGForCausalLM,
        kv_cache: TieredKVCache,
        rope_table: torch.Tensor,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
        use_triton_moe: bool,
        cpu_embed: bool,
        greedy: bool = False,
    ):
        self.width = width
        self.device = device
        self.cpu_embed = cpu_embed
        self.greedy = greedy
        # Per-step inputs travel in ONE pinned host->device copy: [kv index, token ids...]. The
        # graph derives the KV write positions and lengths from the index on the GPU, so a step
        # costs one copy + one replay of host work while the GPU waits.
        self._step = torch.zeros((1 + width,), dtype=torch.long, device=device)
        self._host_step = torch.zeros((1 + width,), dtype=torch.long, pin_memory=True)
        self._host_step_np = self._host_step.numpy()
        self._row_offsets = torch.arange(MAX_SPEC_ROWS, dtype=torch.long, device=device)
        self.input_embeds = torch.zeros((1, width, model.config.hidden_size), dtype=dtype, device=device)
        self.logits = None if greedy else torch.zeros((1, width, model.config.vocab_size), dtype=dtype, device=device)
        self.argmax_ids = torch.zeros((1, width), dtype=torch.long, device=device) if greedy else None

        if cpu_embed:
            self._host_tok = torch.zeros((width,), dtype=torch.long)
            self._host_embeds = torch.empty((width, model.config.hidden_size), dtype=dtype, pin_memory=True)

        def step():
            index = self._step[:1]
            torch.add(self._row_offsets, index, out=kv_cache.write_positions)
            kv_cache.kv_lengths.copy_(index + width)
            if cpu_embed:
                x = self.input_embeds
            else:
                x = model.model.embed_ids(self._step[1:].view(1, width), out_dtype=dtype)
            freqs_cis = rope_table.index_select(0, kv_cache.write_positions[:width])
            h = model.model.forward_decoder(
                x,
                freqs_cis=freqs_cis,
                kv_cache=kv_cache,
                tree_mask=None,
                use_triton_moe=use_triton_moe,
            )
            proj = model.project_logits(h)
            if greedy:
                torch.argmax(proj, dim=-1, out=self.argmax_ids)
            else:
                self.logits.copy_(proj)

        # Preserve cache contents across warmup + capture.
        saved_idx = kv_cache.index
        saved_len = kv_cache.kv_lengths.clone()
        self._host_step_np[:] = 0
        self._host_step_np[0] = kv_cache.index
        self._step.copy_(self._host_step)

        stream = torch.cuda.Stream(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                step()
        torch.cuda.current_stream(device).wait_stream(stream)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            step()
        torch.cuda.current_stream(device).wait_stream(stream)

        kv_cache.index = saved_idx
        kv_cache.kv_lengths.copy_(saved_len)

    def _prepare_inputs(self, model: UnlimitedSVGForCausalLM, tokens: list[int], kv_cache: TieredKVCache, dtype: torch.dtype) -> None:
        # The previous step ended with a host sync, so the pinned buffer is free to rewrite.
        host = self._host_step_np
        host[0] = kv_cache.index
        host[1 : 1 + len(tokens)] = tokens
        if self.cpu_embed:
            self._host_tok.numpy()[: len(tokens)] = tokens
            rows = model.model.embed_tokens.host_rows(self._host_tok, out_dtype=dtype)
            self._host_embeds.copy_(rows)
            self.input_embeds[0].copy_(self._host_embeds, non_blocking=True)
        self._step.copy_(self._host_step, non_blocking=True)

    def replay_greedy(
        self,
        model: UnlimitedSVGForCausalLM,
        tokens: list[int],
        kv_cache: TieredKVCache,
        dtype: torch.dtype,
    ) -> list[int]:
        self._prepare_inputs(model, tokens, kv_cache, dtype)
        self.graph.replay()
        return self.argmax_ids[0].tolist()

    def replay_logits(
        self,
        model: UnlimitedSVGForCausalLM,
        tokens: list[int],
        kv_cache: TieredKVCache,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        self._prepare_inputs(model, tokens, kv_cache, dtype)
        self.graph.replay()
        return self.logits


def _sample_single(
    logits_1d: torch.Tensor,
    temperature: float,
    top_p: float,
    top_k: int,
    generator: Optional[torch.Generator],
) -> int:
    if temperature <= 0.0:
        return int(torch.argmax(logits_1d).item())
    probs = _filter_probs(logits_1d.float().unsqueeze(0) / max(temperature, 1e-5), top_p=top_p, top_k=top_k)
    return int(torch.multinomial(probs[0], num_samples=1, generator=generator).item())


def _grow_kv_cache(
    kv_cache: TieredKVCache,
    new_cap: int,
    device: torch.device,
    free_memory: Optional[Callable[[int, torch.device], None]],
) -> bool:
    try:
        kv_cache.grow(new_cap)
        return True
    except mm.OOM_EXCEPTION:
        if free_memory is None:
            return False
    free_memory(kv_cache.bytes_for_capacity(new_cap), device)
    try:
        kv_cache.grow(new_cap)
        return True
    except mm.OOM_EXCEPTION:
        _LOGGER.warning(
            "Unlimited-SVG: not enough VRAM to grow the KV cache to %d tokens; stopping early "
            "(lower max_new_tokens or use kv_cache_dtype=int8).",
            new_cap,
        )
        return False


def _triton_moe_ready(model: UnlimitedSVGForCausalLM, probe: torch.Tensor) -> bool:
    """True when every MoE layer can use the zero-sync Triton kernel with the weights ComfyUI
    hands out (cast context), so decode steps have no host syncs and can be graph-captured."""
    from .kernels_triton import triton_moe_supported

    for layer in model.model.layers:
        if not layer.is_moe:
            continue
        gu, dn = layer.mlp.experts.gate_up_proj, layer.mlp.experts.down_proj
        with gu._cast_bank(probe) as (gu_w, gu_b), dn._cast_bank(probe) as (dn_w, dn_b):
            if gu_b is not None or dn_b is not None:
                return False
            if not triton_moe_supported(gu, dn, probe, gate_up_weight=gu_w, down_weight=dn_w):
                return False
    return True


def _pin_resident_decoder(model: UnlimitedSVGForCausalLM, device: torch.device, dtype: torch.dtype) -> Optional[list]:
    """Fault and pin every decoder weight in VRAM through ComfyUI's dynamic-VRAM prefetch API.

    Pinned VBAR pages cannot be paged out, so weight addresses stay fixed until
    `comfy.model_prefetch.cleanup_prefetched_modules` releases them, which makes the whole-model
    CUDA graphs safe for this run. Returns the pinned modules, or None (nothing left pinned) when
    the decoder does not fit as a whole; the caller then decodes layer by layer instead.
    """
    modules = [m for m in model.modules() if hasattr(m, "_v")]
    if not modules:
        return None
    try:
        comfy.model_prefetch.pin_modules(modules, device, dtype)
        # pin_modules reports "fully faulted" only for weights that were already resident; a
        # first run pages them in during this call. Every module having a VBAR slot that is now
        # resolved means the whole decoder sits pinned in VRAM either way.
        resident = all(
            getattr(m, "_prefetch", None) is not None
            and m._prefetch["signature"] is not None
            and m._prefetch["resident"]
            for m in modules
        )
    except mm.OOM_EXCEPTION:
        resident = False
    except BaseException:
        comfy.model_prefetch.cleanup_prefetched_modules(model, modules)
        raise
    if not resident:
        torch.cuda.synchronize(device)
        comfy.model_prefetch.cleanup_prefetched_modules(model, modules)
        return None
    return modules


def run_unlimited_svg_generation(*args, **kwargs) -> tuple[str, GenerationStats]:
    """One SVG rollout; see `run_unlimited_svg_candidates` for the arguments and residency contract."""
    return run_unlimited_svg_candidates(*args, num_candidates=1, **kwargs)[0]


def run_unlimited_svg_candidates(
    model: UnlimitedSVGForCausalLM,
    tokenizer,
    vision_embeds: torch.Tensor,
    *args,
    static_weights: bool = True,
    dynamic_vram: bool = False,
    pin_decoder: bool = True,
    **kwargs,
) -> list[tuple[str, GenerationStats]]:
    """Execute prefill + high-speed autoregressive SVG decoding on `vision_embeds [1, N_vis, D]`.

    `num_candidates` rollouts share one prefill (Best-of-N); the first uses the given sampling
    settings and streams to `token_callback`, the others use new seeds. Returns `(raw_text, stats)`
    per candidate, in order.

    The caller makes the decoder resident through ComfyUI first. `cpu_embed=None` follows
    ComfyUI's placement of the embedding table (host-row gather when it is not resident).
    `static_weights` says whether decoder weights are guaranteed not to move during the run;
    whole-model CUDA graphs are only captured when it is True. `free_memory(bytes, device)` is
    called once to let ComfyUI free room when growing the KV cache runs out of memory.

    `dynamic_vram` says the decoder is managed by ComfyUI's dynamic-VRAM patcher. When the whole
    decoder fits (`pin_decoder`, decided by the caller from ComfyUI's free-memory accounting, and
    confirmed by the pin itself), its weights are pinned for this run only and decoding takes the same
    whole-model CUDA-graph path as a fully loaded classic patcher. Otherwise layers run through
    ComfyUI's prefetch queue and width-1 steps use its per-layer CUDA graphs, which re-capture a
    layer whenever its weights moved. The pin is sized for the starting KV tier; if a later KV
    growth cannot get memory while pinned, the decoder is unpinned and decoding continues on the
    per-layer path, so pinned weights can page out to make room.
    """
    device = vision_embeds.device
    pinned = None
    if dynamic_vram and pin_decoder and device.type == "cuda":
        pinned = _pin_resident_decoder(model, device, vision_embeds.dtype)

    def release_pin() -> None:
        nonlocal pinned
        modules, pinned = pinned, None
        if modules is not None:
            torch.cuda.synchronize(device)
            comfy.model_prefetch.cleanup_prefetched_modules(model, modules)

    try:
        return _generate(
            model,
            tokenizer,
            vision_embeds,
            *args,
            static_weights=static_weights or pinned is not None,
            dynamic_vram=dynamic_vram and pinned is None,
            release_pin=release_pin if pinned is not None else None,
            **kwargs,
        )
    finally:
        release_pin()


def _generate(
    model: UnlimitedSVGForCausalLM,
    tokenizer,
    vision_embeds: torch.Tensor,
    prompt: str = DEFAULT_PROMPT,
    max_new_tokens: int = 16384,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: int = 0,
    kv_dtype: str = "auto",
    speculative_mode: str = "auto_svg_ngram_trie",
    use_cuda_graph: bool = True,
    use_triton_moe: bool = True,
    anti_loop_guard: bool = True,
    stop_on_svg_close: bool = True,
    cpu_embed: Optional[bool] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    token_callback: Optional[Callable[[list[int]], None]] = None,
    static_weights: bool = True,
    free_memory: Optional[Callable[[int, torch.device], None]] = None,
    dynamic_vram: bool = False,
    release_pin: Optional[Callable[[], None]] = None,
    num_candidates: int = 1,
) -> list[tuple[str, GenerationStats]]:
    """Prefill + decode; see `run_unlimited_svg_candidates` for the residency contract."""
    t_start = time.perf_counter()
    config = model.config
    device = vision_embeds.device
    dtype = vision_embeds.dtype
    is_cuda = device.type == "cuda"
    is_greedy = temperature <= 0.0
    if cpu_embed is None:
        cpu_embed = model.model.embed_from_host(device)
    prefetch = dynamic_vram and is_cuda

    # Build prompt IDs and scatter visual embeddings into `<image>` placeholder slots.
    num_vis = int(vision_embeds.shape[1])
    prompt_ids, image_mask_list = build_prompt_tokens(tokenizer, config, num_vis, prompt=prompt)
    prompt_len = len(prompt_ids)
    max_total = min(config.max_position_embeddings, prompt_len + max_new_tokens + MAX_SPEC_ROWS)
    effective_max_new = max(1, min(max_new_tokens, config.max_position_embeddings - prompt_len - 1))

    prompt_ids_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    inputs_embeds = model.model.embed_ids(prompt_ids_t, out_dtype=dtype, from_host=cpu_embed).clone()
    img_mask_t = torch.tensor(image_mask_list, dtype=torch.bool, device=device)
    inputs_embeds[0, img_mask_t] = vision_embeds[0].to(device=device, dtype=dtype)

    # Allocate tiered KV cache (grows dynamically if an SVG crosses 4K/8K/16K).
    initial_cap = pick_capacity_tier(prompt_len + min(effective_max_new, INITIAL_KV_NEW_TOKENS) + MAX_SPEC_ROWS, max_total)
    kv_cache = TieredKVCache(
        num_layers=config.num_hidden_layers,
        batch_size=1,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        capacity=initial_cap,
        device=device,
        compute_dtype=dtype,
        kv_dtype=kv_dtype,
    )
    rope_table = build_rope_tables(max_total, config.head_dim, config.rope_theta, device)

    # --- Prefill ---
    t_pre0 = time.perf_counter()
    h_pre = model.model.forward_decoder(
        inputs_embeds,
        freqs_cis=rope_table[:prompt_len],
        kv_cache=kv_cache,
        tree_mask=None,
        use_triton_moe=False,
        prefetch=prefetch,
    )
    kv_cache.advance(prompt_len)
    first_logits = model.project_logits(h_pre[:, -1:])[0, 0]
    if is_cuda:
        torch.cuda.synchronize(device)
    t_prefill = time.perf_counter() - t_pre0

    # Only decode tail text to check `</svg>` when an emitted token actually contains `>`.
    close_angle_ids: Optional[frozenset[int]] = getattr(tokenizer, "close_angle_ids", None) if stop_on_svg_close else None

    # Only capture graphs when all decoder weights are CUDA-resident, GPU graphs are allowed,
    # and MoE layers use the zero-sync Triton kernel (not Python .tolist() expert loops).
    graph_ok = (
        use_cuda_graph
        and use_triton_moe
        and is_cuda
        and static_weights
        and not getattr(mm.args, "disable_cuda_graphs", False)
    )
    if graph_ok:
        graph_ok = _triton_moe_ready(model, torch.empty((1, config.hidden_size), dtype=dtype, device=device))

    # Dynamic VRAM: weights may page, so use ComfyUI's per-layer graphs instead (width-1 steps;
    # one graph per layer, so verify widths stay eager). Unsupported kernels fall back on error.
    layer_graph_ok = False
    layer_graph_io = None
    layer_graph_logits = None

    def setup_layer_graphs() -> None:
        nonlocal layer_graph_ok, layer_graph_io, layer_graph_logits
        layer_graph_ok = (
            prefetch
            and use_cuda_graph
            and use_triton_moe
            and not graph_ok
            and comfy.model_prefetch.malloc_graph_enabled(device)
            and not getattr(mm.args, "disable_cuda_graphs", False)
        )
        if layer_graph_ok:
            layer_graph_io = (
                torch.empty((1, 1, config.hidden_size), dtype=dtype, device=device),
                torch.empty_like(rope_table[:1]),
            )
            layer_graph_logits = torch.empty((1, 1, config.vocab_size), dtype=dtype, device=device)

    setup_layer_graphs()

    graphs: dict[int, _GraphBucket] = {}
    used_cuda_graph_any = False

    def clear_graphs() -> None:
        if graphs:
            if is_cuda:
                torch.cuda.synchronize(device)
            graphs.clear()
        if prefetch:
            # Drops per-layer graphs (they bake in KV-cache pointers) and unpins prefetched layers.
            torch.cuda.synchronize(device)
            comfy.model_prefetch.cleanup_prefetch_queues()

    def get_graph(width: int) -> Optional[_GraphBucket]:
        nonlocal graph_ok, used_cuda_graph_any
        if not graph_ok:
            return None
        g = graphs.get(width)
        if g is None:
            try:
                g = _GraphBucket(
                    model=model,
                    kv_cache=kv_cache,
                    rope_table=rope_table,
                    width=width,
                    device=device,
                    dtype=dtype,
                    use_triton_moe=use_triton_moe,
                    cpu_embed=cpu_embed,
                    greedy=is_greedy,
                )
            except Exception as exc:
                _LOGGER.warning(
                    "Unlimited-SVG CUDA graph capture failed for width=%d (%s: %s); falling back to eager decode.",
                    width,
                    type(exc).__name__,
                    exc,
                )
                graph_ok = False
                clear_graphs()
                return None
            graphs[width] = g
            used_cuda_graph_any = True
        return g

    def forward_step_eager(tokens: list[int]) -> torch.Tensor:
        w = len(tokens)
        kv_cache.prepare_step(w)
        pos = kv_cache.write_positions[:w]
        tok_t = torch.tensor([tokens], dtype=torch.long, device=device)
        x = model.model.embed_ids(tok_t, out_dtype=dtype, from_host=cpu_embed)
        h = model.model.forward_decoder(
            x,
            freqs_cis=rope_table.index_select(0, pos),
            kv_cache=kv_cache,
            tree_mask=None,
            use_triton_moe=use_triton_moe,
            prefetch=prefetch,
        )
        return model.project_logits(h)

    def forward_step_layer_graphs(token: int) -> torch.Tensor:
        # One allocation-graph scope per step, as ComfyUI's own AR decoders do; outputs are copied
        # into a buffer allocated outside the scope before it ends.
        kv_cache.prepare_step(1)
        pos = kv_cache.write_positions[:1]
        comfy.model_prefetch.malloc_graph_begin(device)
        try:
            tok_t = torch.tensor([[token]], dtype=torch.long, device=device)
            x = model.model.embed_ids(tok_t, out_dtype=dtype, from_host=cpu_embed)
            h = model.model.forward_decoder(
                x,
                freqs_cis=rope_table.index_select(0, pos),
                kv_cache=kv_cache,
                tree_mask=None,
                use_triton_moe=use_triton_moe,
                prefetch=True,
                graph_io=layer_graph_io,
            )
            layer_graph_logits.copy_(model.project_logits(h))
            del x, h
        except Exception:
            comfy.model_prefetch.cleanup_malloc_graph()
            raise
        comfy.model_prefetch.malloc_graph_end()
        return layer_graph_logits

    def forward_step(tokens: list[int]) -> torch.Tensor:
        nonlocal layer_graph_ok, used_cuda_graph_any
        if layer_graph_ok and len(tokens) == 1:
            try:
                logits = forward_step_layer_graphs(tokens[0])
                used_cuda_graph_any = True
                return logits
            except Exception as exc:
                if isinstance(exc, (mm.OOM_EXCEPTION, mm.InterruptProcessingException)):
                    raise
                _LOGGER.warning(
                    "Unlimited-SVG per-layer CUDA graphs failed (%s: %s); falling back to eager decode.",
                    type(exc).__name__,
                    exc,
                    exc_info=True,
                )
                layer_graph_ok = False
                clear_graphs()
        return forward_step_eager(tokens)

    # Candidates share this prefill: decode only writes KV rows at or after `prompt_len`, so rolling
    # the cache index back restores the prompt state. Candidate 0 uses the caller's settings; the rest
    # sample with a new seed (and a mild temperature when the caller asked for greedy).
    base_temperature = temperature
    results: list[tuple[str, GenerationStats]] = []
    try:
        for ci in range(max(1, int(num_candidates))):
            t_cand0 = t_start if ci == 0 else time.perf_counter()
            if ci > 0:
                kv_cache.rollback(prompt_len)
            temperature = base_temperature if ci == 0 or base_temperature > 0.0 else 0.35 + 0.1 * min(ci - 1, 3)
            seed_ci = int(seed) + ci * 1009
            if graphs and (temperature <= 0.0) != is_greedy:
                clear_graphs()  # graph buckets bake in greedy argmax vs. full logits
            is_greedy = temperature <= 0.0
            stream_callback = token_callback if ci == 0 else None
            generator = torch.Generator(device=device).manual_seed(seed_ci & 0xFFFFFFFFFFFFFFFF) if not is_greedy else None
            first_tok = _sample_single(first_logits, temperature, top_p, top_k, generator)

            generated: list[int] = [first_tok]
            eos_id = config.eos_token_id
            # Use bucketed widths {1, 2, 4} (max_draft=3): matches grouped MoE & limits graphs to 3 buckets!
            drafter = SVGDrafter(
                tokenizer=tokenizer,
                mode=speculative_mode,
                max_draft=3,
                max_ngram=4,
                min_ngram=2,
                bucket_widths=True,
            )
            drafter.observe([first_tok])
            watchdog = LoopWatchdog(enabled=anti_loop_guard)
            watchdog.update([first_tok])

            pbar = comfy.utils.ProgressBar(effective_max_new)
            pbar.update(1)
            pbar_pending = 0
            if progress_callback is not None:
                progress_callback(1, effective_max_new)

            spec_steps = 0
            spec_proposed = 0
            spec_accepted = 0
            stopped_reason = "max_tokens"

            t_dec0 = time.perf_counter()
            try:
                if first_tok == eos_id:
                    stopped_reason = "eos"
                else:
                    while len(generated) < effective_max_new:
                        mm.throw_exception_if_processing_interrupted()

                        remaining = effective_max_new - len(generated)
                        draft = drafter.propose(max_len=min(3, remaining - 1)) if remaining > 1 else []
                        step_width = 1 + len(draft)

                        # Grow KV cache tier if needed. Graphs bake in the cache pointers, so drop them (and
                        # their memory pools) first; on OOM let ComfyUI free room once, then stop cleanly.
                        if kv_cache.index + step_width > kv_cache.capacity:
                            new_cap = pick_capacity_tier(kv_cache.index + step_width + 1024, max_total)
                            if new_cap > kv_cache.capacity:
                                clear_graphs()
                                grown = _grow_kv_cache(kv_cache, new_cap, device, free_memory)
                                if not grown and release_pin is not None:
                                    # Pinned weights cannot page out: unpin and stream layers for the rest
                                    # of the run (whole-model graphs need weights that never move).
                                    _LOGGER.info("Unlimited-SVG: unpinning the decoder to grow the KV cache to %d tokens.", new_cap)
                                    release_pin()
                                    release_pin = None
                                    graph_ok = False
                                    prefetch = is_cuda
                                    setup_layer_graphs()
                                    grown = _grow_kv_cache(kv_cache, new_cap, device, free_memory)
                                if not grown:
                                    stopped_reason = "out_of_memory"
                                    break

                        step_tokens = [generated[-1]] + draft
                        g = get_graph(step_width)

                        if is_greedy and g is not None:
                            preds = g.replay_greedy(model, step_tokens, kv_cache, dtype)
                            if draft:
                                spec_steps += 1
                                spec_proposed += len(draft)
                                new_toks, matched = verify_draft_greedy_ids(preds, draft)
                                spec_accepted += matched
                                kv_cache.advance(1 + matched)
                            else:
                                new_toks = [preds[0]]
                                kv_cache.advance(1)
                        else:
                            step_logits = (
                                g.replay_logits(model, step_tokens, kv_cache, dtype)
                                if g is not None
                                else forward_step(step_tokens)
                            )
                            if draft:
                                spec_steps += 1
                                spec_proposed += len(draft)
                                if is_greedy:
                                    new_toks, matched = verify_draft_greedy(step_logits, draft)
                                else:
                                    new_toks, matched = verify_draft_sampled(
                                        step_logits,
                                        draft,
                                        temperature=temperature,
                                        top_p=top_p,
                                        top_k=top_k,
                                        generator=generator,
                                    )
                                spec_accepted += matched
                                kv_cache.advance(1 + matched)
                            else:
                                tok = _sample_single(step_logits[0, 0], temperature, top_p, top_k, generator)
                                new_toks = [tok]
                                kv_cache.advance(1)

                        # Truncate at EOS or budget limit.
                        hit_eos = False
                        accepted_emit: list[int] = []
                        for t in new_toks:
                            if len(generated) + len(accepted_emit) >= effective_max_new:
                                break
                            accepted_emit.append(t)
                            if t == eos_id:
                                hit_eos = True
                                break

                        generated.extend(accepted_emit)
                        drafter.observe(accepted_emit)
                        pbar_pending += len(accepted_emit)
                        if pbar_pending >= _PBAR_BATCH_TOKENS:
                            pbar.update(pbar_pending)
                            pbar_pending = 0
                            if progress_callback is not None:
                                progress_callback(len(generated), effective_max_new)
                            if stream_callback is not None:
                                # Read-only view of the accepted tokens (live preview); must not mutate.
                                stream_callback(generated)

                        if hit_eos:
                            stopped_reason = "eos"
                            break

                        if stop_on_svg_close:
                            check_now = close_angle_ids is None or any(t in close_angle_ids for t in accepted_emit)
                            if check_now:
                                tail_str = tokenizer.decode(generated[-8:], skip_special_tokens=False)
                                if "</svg>" in tail_str:
                                    stopped_reason = "svg_close"
                                    break

                        if watchdog.update(accepted_emit):
                            stopped_reason = "anti_loop"
                            break
            finally:
                if pbar_pending > 0:
                    pbar.update(pbar_pending)
                    if progress_callback is not None:
                        progress_callback(len(generated), effective_max_new)

            if is_cuda:
                torch.cuda.synchronize(device)
            t_decode = time.perf_counter() - t_dec0
            t_total = time.perf_counter() - t_cand0

            raw_text = tokenizer.decode(generated, skip_special_tokens=False)
            if raw_text.endswith(DEFAULT_STOP_STR):
                raw_text = raw_text[: -len(DEFAULT_STOP_STR)]
            raw_text = raw_text.strip()

            tok_s = len(generated) / max(t_decode, 1e-6)
            stats = GenerationStats(
                prompt_tokens=prompt_len,
                generated_tokens=len(generated),
                elapsed_seconds=t_total,
                prefill_seconds=t_prefill if ci == 0 else 0.0,
                decode_seconds=t_decode,
                tokens_per_second=tok_s,
                speculative_steps=spec_steps,
                speculative_proposed=spec_proposed,
                speculative_accepted=spec_accepted,
                stopped_reason=stopped_reason,
                kv_dtype=kv_cache.kv_dtype,
                used_cuda_graph=used_cuda_graph_any,
            )
            results.append((raw_text, stats))
    finally:
        clear_graphs()
    return results
