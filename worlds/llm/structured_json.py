"""The JSON object a structured step asked for, read off the model's content.

The served reasoner puts its think block into the content field on a share
of structured calls (about one call in seven at Interpret on the Inkling
serves, measured on the headline logs): ``<think>...</think>`` and then the
JSON the schema asked for, sometimes closed as ``</thinking>``, sometimes
with prose after the object. ``json.loads`` on that text fails, the
reasoner counts as broken for the stage, and an ensemble of one aborts the
episode before takeoff. The object is there; this reads it: skip a leading
think block, decode the first object, ignore what follows.
"""

from __future__ import annotations

import json
import re

_THINK_CLOSE = re.compile(r"</think(?:ing)?>")


def leading_think(text: str) -> str:
    """The thought in ``text``'s leading think block, stripped; ``""`` when
    the text opens with none (or never closes it)."""
    body = text.lstrip()
    close = _THINK_CLOSE.search(body) if body.startswith("<think") else None
    return body[body.find(">") + 1:close.start()].strip() if close else ""


def after_think(text: str) -> str:
    """``text`` past its leading think block, left-stripped; all of it when
    it opens with none (or never closes it)."""
    body = text.lstrip()
    close = _THINK_CLOSE.search(body) if body.startswith("<think") else None
    return body[close.end():].lstrip() if close else body


def parse_structured_json(text: str) -> dict:
    """The first JSON object in ``text`` after any leading think block.

    Raises ``json.JSONDecodeError`` when no JSON object follows.
    """
    body = after_think(text)
    start = body.find("{")
    if start < 0:
        raise json.JSONDecodeError("no JSON object in structured step content", body, 0)
    value, _end = json.JSONDecoder().raw_decode(body, start)
    return value
