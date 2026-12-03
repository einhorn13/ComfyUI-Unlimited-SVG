"""Live SVG preview: stream the decoded text to the browser tab that queued the run.

The node hands `LiveSVGStream` to the engine as its token callback. Every call decodes only the
new tokens and, at most every `min_interval` seconds, sends the new text over ComfyUI's
websocket as an `unlimited_svg.stream` event. The pack's frontend extension
(`web/unlimited_svg_live.js`) closes open tags, crops the letterbox and draws the partial SVG.
Repair and cropping run in the browser, so the decode loop only pays for an incremental
tokenizer decode and a non-blocking websocket send.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict
from typing import Optional

from .svg_utils import PadBox

EVENT = "unlimited_svg.stream"
_REPLACEMENT = "�"
_MAX_HELD_TOKENS = 64


def _prompt_server():
    try:
        from server import PromptServer
    except Exception:
        return None
    return getattr(PromptServer, "instance", None)


class LiveSVGStream:
    """Token callback that streams decoded SVG text deltas to the queuing client.

    Inactive (every method is a no-op) when no ComfyUI server or client is attached, e.g. API
    runs without a client id, tests and scripts.
    """

    def __init__(
        self,
        tokenizer,
        node_id: Optional[str],
        pad_box: Optional[PadBox] = None,
        min_interval: float = 0.2,
        server=None,
    ):
        self.server = server if server is not None else _prompt_server()
        self.sid = getattr(self.server, "client_id", None) if self.server is not None else None
        self.active = self.server is not None and self.sid is not None and node_id is not None
        self.tokenizer = tokenizer
        self.node_id = str(node_id) if node_id is not None else None
        self.display_node = getattr(self.server, "last_node_id", None) or self.node_id
        self.pad_box = pad_box
        self.min_interval = float(min_interval)
        self._decoded_ids = 0
        self._offset = 0
        self._pending: list[str] = []
        self._last_send = 0.0

    def _send(self, payload: dict) -> None:
        payload.update(node=self.node_id, display_node=self.display_node)
        try:
            self.server.send_sync(EVENT, payload, self.sid)
        except Exception:
            logging.debug("Unlimited-SVG live preview: send failed; disabling the stream.", exc_info=True)
            self.active = False

    def start(self) -> None:
        if not self.active:
            return
        self._last_send = time.perf_counter()
        self._send({"kind": "start", "pad_box": asdict(self.pad_box) if self.pad_box is not None else None})

    def _decode_new(self, generated: list[int]) -> None:
        if self._decoded_ids >= len(generated):
            return
        chunk = self.tokenizer.decode(generated[self._decoded_ids :], skip_special_tokens=False)
        # Byte-level BPE can split a multi-byte character across tokens; hold the tail until the
        # character completes so every delta is clean UTF-8 text.
        if chunk.endswith(_REPLACEMENT) and len(generated) - self._decoded_ids < _MAX_HELD_TOKENS:
            return
        self._pending.append(chunk)
        self._decoded_ids = len(generated)

    def _flush(self) -> None:
        text = "".join(self._pending)
        self._pending.clear()
        if not text:
            return
        self._send({"kind": "delta", "offset": self._offset, "text": text, "tokens": self._decoded_ids})
        self._offset += len(text)

    def __call__(self, generated: list[int]) -> None:
        if not self.active:
            return
        now = time.perf_counter()
        if now - self._last_send < self.min_interval:
            return
        self._last_send = now
        self._decode_new(generated)
        self._flush()

    def finish(self, svg_text: Optional[str], generated_tokens: int, stopped_reason: str) -> None:
        """Send the final (repaired, un-padded) SVG; `svg_text=None` marks a failed run."""
        if not self.active:
            return
        self._send({"kind": "done", "svg": svg_text, "tokens": int(generated_tokens), "stopped_reason": stopped_reason})
        self.active = False
