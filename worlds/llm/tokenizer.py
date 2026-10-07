"""HuggingFace tokenizer factory keyed by model alias.

Consumed by the autocompact prompt sizer (``worlds.search.llm.compactor``) to
decide when a transcript exceeds its token budget. The served model's
tokenizer is a discovered fact: endpoint discovery loads it at startup and
aborts naming the repo when it cannot (``endpoint_spec._require_tokenizer``).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any

from worlds.llm.model_card import INKLING_ALIAS, INKLING_TOKENIZER

# transformers prints a "PyTorch was not found" advisory on import; only its
# tokenizers are used, so every process (and every worker it spawns) skips it.
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

_TOKENIZER_CACHE: dict[str, Any] = {}
# A compile's L Reasoners reach their first load at once; transformers' lazy
# import is not thread-safe, so one thread imports and loads while the rest
# wait for the cached tokenizer.
_LOAD_LOCK = threading.Lock()


def _hf_tokenizer_name(model: str) -> str:
    """Resolve the HF tokenizer repo: env override > Inkling's repo for its
    served alias > ``model`` itself."""
    env = os.environ.get("SEARCH_COMPACT_TOKENIZER_NAME", "").strip()
    if env:
        return env
    if model.lower() == INKLING_ALIAS:
        return INKLING_TOKENIZER
    return model


def load_tokenizer(model: str):
    """Return the cached HuggingFace tokenizer for ``model``; raises
    ``RuntimeError`` naming the repo when it cannot be loaded. ``transformers``
    is imported here, on first use, so a process that never sizes a prompt
    (``worlds-bench --help``, the readers) never imports it.
    """
    with _LOAD_LOCK:
        from transformers import AutoTokenizer

        hf_name = _hf_tokenizer_name(model)
        cached = _TOKENIZER_CACHE.get(hf_name)
        if cached is not None:
            return cached
        try:
            tok = AutoTokenizer.from_pretrained(hf_name)
        except Exception as exc:
            raise RuntimeError(
                f"tokenizer {hf_name!r} for served model {model!r} failed to load: {exc}. "
                f"Set SEARCH_COMPACT_TOKENIZER_NAME to the HF repo or local directory that carries it."
            ) from exc
        _TOKENIZER_CACHE[hf_name] = tok
        return tok


def tokenizer_sha256(model: str) -> str:
    """sha256 of what sizes a prompt for ``model``: the ``tokenizer.json``
    :func:`load_tokenizer` loads, found as ``from_pretrained`` finds it (a
    local directory, or the Hugging Face cache), when it has one, and its
    chat template."""
    from transformers.utils import cached_file

    digest = hashlib.sha256()
    path = cached_file(_hf_tokenizer_name(model), "tokenizer.json",
                       _raise_exceptions_for_missing_entries=False)
    if path:
        digest.update(Path(path).read_bytes())
    digest.update(json.dumps(load_tokenizer(model).chat_template, sort_keys=True).encode())
    return digest.hexdigest()
