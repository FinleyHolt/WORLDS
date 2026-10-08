"""The JSON object a structured step asked for, read off the model's content.

The served reasoner sometimes puts its think block into the content field
(``<think>...</think>`` or ``</thinking>``, then the JSON, sometimes with
prose after it), where ``json.loads`` would fail. At effort none it leaks the
model's unconstrained draft object into the content ahead of the
grammar-held one (``{"answer": "26"}{"answer": 26}``), and that draft may
not decode. This skips a leading think block, decodes the last of
back-to-back objects (or, past a draft that does not decode, the object that
follows it and closes the content) and ignores what follows.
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


def parse_structured_json(text: str) -> tuple[dict, str]:
    """The last of the back-to-back JSON objects opening ``text`` after any
    leading think block, and ``text`` with the draft ahead of that object cut
    (``text`` itself when there was none).

    A draft that does not decode (a trailing comma, prose with a brace) is
    skipped when it ends in ``}``: the answer is then the object that follows
    it directly and closes the content. Raises ``json.JSONDecodeError`` when
    no JSON object follows, and on an answer cut off or malformed with no
    such object after it.
    """
    body = after_think(text)
    first = body.find("{")
    if first < 0:
        raise json.JSONDecodeError("no JSON object in structured step content", body, 0)
    decoder = json.JSONDecoder()
    try:
        value, end = decoder.raw_decode(body, first)
        held = first
        while (rest := body[end:].lstrip()).startswith("{"):
            try:
                value, n = decoder.raw_decode(rest)
            except json.JSONDecodeError:
                break
            held = len(body) - len(rest)
            end = held + n
    except json.JSONDecodeError as draft_error:
        held = first
        while (held := body.find("{", held + 1)) >= 0:
            if not body[:held].rstrip().endswith("}"):
                continue
            try:
                value, end = decoder.raw_decode(body, held)
            except json.JSONDecodeError:
                continue
            if not body[end:].strip():
                break
        else:
            raise draft_error
    if held == first:
        return value, text
    return value, text[: len(text) - len(body)] + body[held:]
