"""A structured step reads its JSON past the model's leaked think block.

The three shapes the headline logs carry (a ``</think>`` close, a
``</thinking>`` close, prose after the object) all yield the object; plain
JSON passes through unchanged; content with no object still raises, so a
truly empty answer stays a broken reasoner. Vacuity floor: both structured
steps route through the one parser.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from worlds.llm.structured_json import parse_structured_json

_OBJ = {"target_noun": "car", "rough_plan": "find the red car on Mill Road"}
_JSON = json.dumps(_OBJ)


@pytest.mark.parametrize(
    "text",
    [
        _JSON,
        "<think>\nAnchor: Mill Road. Target: red car.\n</think>\n\n" + _JSON,
        "<think>\nPlan: roads, then cars.\n</thinking>" + _JSON,
        _JSON + "\n\nThat is my plan.",
        "<think>\nnested {braces} in prose\n</think>\n" + _JSON + " trailing",
        "  \n" + _JSON,
    ],
    ids=["plain", "think", "thinking-typo", "extra-data", "think-then-extra", "leading-ws"],
)
def test_the_object_is_read(text: str):
    assert parse_structured_json(text) == _OBJ


@pytest.mark.parametrize("text", ["", "<think>\nonly thinking\n</think>\n", "no object here"])
def test_no_object_still_raises(text: str):
    with pytest.raises(json.JSONDecodeError):
        parse_structured_json(text)


def test_both_structured_steps_use_the_parser():
    root = Path(__file__).resolve().parents[1] / "worlds" / "search" / "reasoning"
    for name in ("reasoner_agent.py", "examiner_agent.py"):
        src = (root / name).read_text(encoding="utf-8")
        assert "parsed = parse_structured_json(text)" in src, name
        assert "parsed = json.loads(text)" not in src, name
