"""Lossless SVG-tailored speculative decoding (O(1) rolling suffix lookup + token-ID SVG trie).

Zero extra draft model, 100% mathematically lossless for greedy decoding and exact
rejection sampling for stochastic decoding. Exploits the extreme structural repetition
in long-horizon SVG code (<path d="M, fill="#, stroke-width=", </g>, repeated motifs).
"""

from __future__ import annotations

from typing import Optional

import torch

from .kv_cache import MAX_SPEC_ROWS


# High-probability SVG snippets matching Unlimited-SVG's emitted formatting.
# Tokenized once into a pure token-ID trie (zero per-step decode/regex overhead!).
_SVG_TRIE_SNIPPETS: tuple[str, ...] = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ',
    '" />\n  <path d="M',
    ' />\n  <path d="M',
    'Z" fill="#',
    '" fill="none" stroke="#',
    '" stroke-width="1" />\n  <path d="M',
    '" stroke-width="2" />\n  <path d="M',
    '" stroke-width="3" />\n  <path d="M',
    '" fill="url(#',
    '" fill-opacity="',
    '" stroke-opacity="',
    '" stroke-linecap="round" stroke-linejoin="round"',
    '<linearGradient id="',
    '<radialGradient id="',
    '<stop offset="',
    '" stop-color="#',
    '</linearGradient>\n',
    '</radialGradient>\n',
    '<g id="',
    '<rect x="',
    '<circle cx="',
    '<ellipse cx="',
    '<polygon points="',
    '<polyline points="',
    '<text x="',
    '</g>\n</svg>',
)


class SVGDrafter:
    """True O(1) draft proposer combining 2-slot rolling n-gram lookup and a token-ID SVG trie."""

    def __init__(
        self,
        tokenizer=None,
        mode: str = "auto_svg_ngram_trie",
        max_draft: int = 3,
        max_ngram: int = 4,
        min_ngram: int = 2,
        bucket_widths: bool = False,
    ):
        self.tokenizer = tokenizer
        self.mode = mode
        self.max_draft = min(max_draft, MAX_SPEC_ROWS - 1)
        self.max_ngram = max_ngram
        self.min_ngram = min_ngram
        self.bucket_widths = bucket_widths

        # Map n-gram tuple -> (latest_pos, prev_pos) right after that n-gram in `history`.
        # Storing two slots gives O(1) exact lookup of the previous occurrence anywhere in
        # the full 32K document with zero linear scanning!
        self._ngram_pos: dict[tuple[int, ...], tuple[int, int]] = {}
        self.history: list[int] = []
        self._token_trie: dict[tuple[int, ...], list[int]] = {}

        if tokenizer is not None and mode == "auto_svg_ngram_trie":
            for snippet in _SVG_TRIE_SNIPPETS:
                ids = tokenizer.encode(snippet, add_special_tokens=False)
                if not ids or len(ids) < 2:
                    continue
                for n in (3, 2):
                    for i in range(len(ids) - n):
                        key = tuple(ids[i : i + n])
                        if key not in self._token_trie:
                            self._token_trie[key] = list(ids[i + n : i + n + self.max_draft])

    def reset(self) -> None:
        self._ngram_pos.clear()
        self.history.clear()

    def observe(self, token_ids: list[int]) -> None:
        """Record newly committed tokens into the O(1) rolling suffix lookup table."""
        if not token_ids:
            return
        start = len(self.history)
        self.history.extend(token_ids)
        end = len(self.history)

        hist = self.history
        ngram_pos = self._ngram_pos
        min_n = self.min_ngram
        max_n = self.max_ngram

        for pos in range(max(min_n, start + 1), end + 1):
            hi_n = max_n if pos >= max_n else pos
            for n in range(min_n, hi_n + 1):
                key = tuple(hist[pos - n : pos])
                old = ngram_pos.get(key)
                if old is None:
                    ngram_pos[key] = (pos, -1)
                elif old[0] != pos:
                    ngram_pos[key] = (pos, old[0])

    def propose(self, max_len: Optional[int] = None) -> list[int]:
        """Propose up to `max_len` draft tokens in O(1) time without mutating model state."""
        if self.mode == "off":
            return []
        limit = min(self.max_draft, max_len) if max_len is not None else self.max_draft
        if limit <= 0:
            return []

        hist = self.history
        hist_len = len(hist)
        ngram_pos = self._ngram_pos

        if self.bucket_widths:
            # Confidence-tiered bucketed drafting targeting CUDA graph widths {1, 2, 4}:
            # - High-confidence 3/4-gram or SVG token-trie match -> draft up to 3 (M=4)
            # - Medium-confidence 2-gram match -> draft 1 (M=2)
            # - No match -> [] (M=1)
            for n in range(min(self.max_ngram, hist_len), 2, -1):
                entry = ngram_pos.get(tuple(hist[hist_len - n : hist_len]))
                if entry is not None:
                    prev_pos = entry[0] if entry[0] < hist_len else entry[1]
                    if 0 <= prev_pos < hist_len:
                        draft = hist[prev_pos : min(prev_pos + limit, hist_len)]
                        if draft:
                            return self._snap_bucket(draft, limit)

            if self._token_trie:
                for n in (3, 2):
                    if hist_len >= n:
                        cand = self._token_trie.get(tuple(hist[hist_len - n : hist_len]))
                        if cand:
                            return self._snap_bucket(cand[:limit], limit)

            if hist_len >= 2:
                entry = ngram_pos.get((hist[hist_len - 2], hist[hist_len - 1]))
                if entry is not None:
                    prev_pos = entry[0] if entry[0] < hist_len else entry[1]
                    if 0 <= prev_pos < hist_len:
                        return [hist[prev_pos]]
            return []

        # Standard longest-match mode (honors arbitrary max_draft up to `limit`).
        for n in range(min(self.max_ngram, hist_len), self.min_ngram - 1, -1):
            entry = ngram_pos.get(tuple(hist[hist_len - n : hist_len]))
            if entry is not None:
                prev_pos = entry[0] if entry[0] < hist_len else entry[1]
                if 0 <= prev_pos < hist_len:
                    draft = hist[prev_pos : min(prev_pos + limit, hist_len)]
                    if draft:
                        return draft

        if self._token_trie:
            for n in (3, 2):
                if hist_len >= n:
                    cand = self._token_trie.get(tuple(hist[hist_len - n : hist_len]))
                    if cand:
                        return cand[:limit]
        return []

    @staticmethod
    def _snap_bucket(draft: list[int], limit: int) -> list[int]:
        """Snap draft length to {1, 3} so verify widths strictly stay in {1, 2, 4}."""
        d = draft[: min(3, limit)]
        if len(d) == 2:
            return d[:1]
        return d


class LoopWatchdog:
    """Detects degenerate repeating token loops common on natural photos at low temperature."""

    def __init__(self, enabled: bool = True, min_period: int = 8, max_period: int = 128, min_repeats: int = 6):
        self.enabled = enabled
        self.min_period = min_period
        self.max_period = max_period
        self.min_repeats = min_repeats
        self._window = max_period * (min_repeats + 1)
        self._buf: list[int] = []

    def reset(self) -> None:
        self._buf.clear()

    def update(self, token_ids: list[int]) -> bool:
        """Append tokens and return True if a stuck periodic loop is detected.

        A loop of period p means the last `min_repeats * p` tokens repeat with period p. Most
        periods are rejected by comparing the newest token with the one p back, so the full
        comparison only runs for candidates (this runs on the host between GPU decode steps).
        """
        if not self.enabled:
            return False
        buf = self._buf
        buf.extend(token_ids)
        if len(buf) > 2 * self._window:
            del buf[: len(buf) - self._window]
        n = min(len(buf), self._window)
        reps = self.min_repeats
        if n < self.min_period * reps:
            return False
        last = buf[-1]
        for p in range(self.min_period, min(self.max_period, n // reps) + 1):
            if buf[-1 - p] != last:
                continue
            tail = buf[-reps * p :]
            if tail[p:] == tail[:-p]:
                return True
        return False


def verify_draft_greedy_ids(
    preds: list[int],
    draft_ids: list[int],
) -> tuple[list[int], int]:
    """Lossless greedy verification from pre-computed argmax token IDs."""
    accepted: list[int] = []
    matched = 0
    for i, d_tok in enumerate(draft_ids):
        target_tok = preds[i]
        accepted.append(target_tok)
        if target_tok == d_tok:
            matched += 1
        else:
            return accepted, matched
    accepted.append(preds[len(draft_ids)])
    return accepted, matched


def verify_draft_greedy(
    logits: torch.Tensor,
    draft_ids: list[int],
) -> tuple[list[int], int]:
    """Lossless greedy verification of `draft_ids` against target `logits [1, K+1, V]`."""
    preds = torch.argmax(logits[0], dim=-1).tolist()
    return verify_draft_greedy_ids(preds, draft_ids)


def verify_draft_sampled(
    logits: torch.Tensor,
    draft_ids: list[int],
    temperature: float,
    top_p: float,
    top_k: int,
    generator: torch.Generator,
) -> tuple[list[int], int]:
    """Lossless stochastic verification (exact greedy-drafter rejection sampling)."""
    if temperature <= 0.0:
        return verify_draft_greedy(logits, draft_ids)

    scaled = logits[0].float() / max(temperature, 1e-5)
    probs = _filter_probs(scaled, top_p=top_p, top_k=top_k)  # [K+1, V]
    accepted: list[int] = []
    matched = 0
    u_vals = torch.rand((len(draft_ids),), generator=generator, device=probs.device)

    for i, d_tok in enumerate(draft_ids):
        p_row = probs[i]
        p_draft = p_row[d_tok]
        if float(u_vals[i].item()) < float(p_draft.item()):
            accepted.append(d_tok)
            matched += 1
        else:
            resid = p_row.clone()
            resid[d_tok] = 0.0
            total = resid.sum()
            if float(total.item()) > 1e-8:
                resid = resid / total
            else:
                resid = p_row
            tok = int(torch.multinomial(resid, num_samples=1, generator=generator).item())
            accepted.append(tok)
            return accepted, matched

    bonus = int(torch.multinomial(probs[len(draft_ids)], num_samples=1, generator=generator).item())
    accepted.append(bonus)
    return accepted, matched


def _filter_probs(logits_2d: torch.Tensor, top_p: float = 1.0, top_k: int = 0) -> torch.Tensor:
    """Apply top-k / top-p (nucleus) filtering and return normalized FP32 probabilities."""
    work = logits_2d
    if top_k > 0 and top_k < work.shape[-1]:
        vals, _ = torch.topk(work, top_k, dim=-1)
        cutoff = vals[:, -1:]
        work = work.masked_fill(work < cutoff, float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(work, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs > top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        work = torch.full_like(work, float("-inf"))
        work.scatter_(-1, sorted_idx, sorted_logits)

    return torch.softmax(work, dim=-1)
