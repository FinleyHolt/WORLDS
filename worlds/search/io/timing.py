"""Compatibility re-export for timing helpers now owned by perception."""

from __future__ import annotations

from worlds.perception.timing import Timer, reasoner_tag, record

__all__ = ["Timer", "reasoner_tag", "record"]
