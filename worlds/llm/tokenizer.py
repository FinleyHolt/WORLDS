"""HuggingFace tokenizer factory keyed by model alias.

Consumed by the autocompact prompt sizer (``worlds.search.llm.compactor``) to
decide when a transcript exceeds its token budget. The served model's
tokenizer is a discovered fact: endpoint discovery loads it at startup and
aborts naming the repo when it cannot (``endpoint_spec._require_tokenizer``).
"""

from __future__ import annotations

import logging
import os
from typing import Any

from worlds.llm.model_cards import CARDS

try:  # optional dep: tokenizer-only, never loads model weights
    from transformers import AutoTokenizer
except Exception:  # noqa: BLE001 (transformers absent or import-incompatible)
    AutoTokenizer = None  # type: ignore[assignment]

log = logging.getLogger(__name__)

# Wire ids that are not a served alias: a hosted endpoint names the model by
# its vendor path. Every served alias resolves through its model card.
_WIRE_ID_TO_HF_TOKENIZER: dict[str, str] = {
    "qwen/qwen3.6-35b-a3b": "Qwen/Qwen3.6-35B-A3B",
}

_TOKENIZER_CACHE: dict[str, Any] = {}
_TOKENIZER_LOAD_FAILURES: set[str] = set()


def _hf_tokenizer_name(model: str) -> str:
    """Resolve the HF tokenizer repo: env override > the served alias's model
    card > a hosted wire id > ``model`` itself."""
    env = os.environ.get("SEARCH_COMPACT_TOKENIZER_NAME", "").strip()
    if env:
        return env
    alias = model.lower()
    card = CARDS.get(alias)
    if card is not None:
        return card["tokenizer"]
    return _WIRE_ID_TO_HF_TOKENIZER.get(alias, model)


def _tokenizer(model: str):
    """Return a cached HuggingFace tokenizer, or ``None`` if unavailable.

    ``None`` (cached) when ``transformers`` is absent or the repo cannot be
    loaded; the caller then skips compaction. First failure logs a WARNING.
    """
    if AutoTokenizer is None:
        return None
    hf_name = _hf_tokenizer_name(model)
    cached = _TOKENIZER_CACHE.get(hf_name)
    if cached is not None:
        return cached
    if hf_name in _TOKENIZER_LOAD_FAILURES:
        return None
    try:
        tok = AutoTokenizer.from_pretrained(hf_name)
    except Exception as exc:  # noqa: BLE001
        _TOKENIZER_LOAD_FAILURES.add(hf_name)
        log.warning(
            "tokenizer load failed for %r: %s; compaction skipped "
            "(identity passthrough). Set SEARCH_COMPACT_TOKENIZER_NAME to override.",
            hf_name, exc,
        )
        return None
    _TOKENIZER_CACHE[hf_name] = tok
    return tok
