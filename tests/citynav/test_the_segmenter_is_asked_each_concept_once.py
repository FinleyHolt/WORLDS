"""The segmenter is asked each concept once, whatever the Reasoners wrote.

Each Reasoner's Interpret plan proposes the concepts the open-vocabulary
segmenter will look for at every stop (§III-C, "Interpretation"); their union
is what perception is asked. A concept is case-folded and its whitespace
collapsed, so two spellings of one phrase are one concept; a placeholder
("null", "N/A") or a class that is not a phrase is no concept; a role the
plan does not know is read as the target's. The union keeps each concept
once, in the order the Reasoners first proposed it. Driven through
``worlds-bench`` with only the two endpoints faked (the ``wire`` fixture):
the concepts are read off the segmenter's own requests.
"""

from __future__ import annotations

import json

MESSY = [{"class": "Red Car ", "role": "target"}, {"class": "red  car", "role": "anchor"},
         {"class": "null"}, {"class": "N/A", "role": "anchor"}, "industrial building",
         {"class": 7}, {"class": "car", "role": "landmark"}, ["not", "a", "concept"]]
OTHER = [{"class": "RED CAR", "role": "Target"}, {"class": "parking  Lot", "role": "anchor"}]


def test_each_concept_reaches_the_segmenter_once(wire):
    serve = wire.serve
    interpret = serve.script["interpret"]

    def messy(body: dict) -> dict:
        reply = interpret(body)
        plan = json.loads(reply["content"])
        plan["sam_concepts"] = MESSY if int(body.get("seed") or 0) % 2 else OTHER
        reply["content"] = json.dumps(plan)
        return reply

    serve.script["interpret"] = messy
    assert wire.run() == 0
    asked = {tuple(r["concepts"]) for r in wire.sam.requests}
    assert len(asked) == 1, asked  # one union, frozen for the episode
    (union,) = asked
    assert sorted(union) == ["car", "industrial building", "parking lot", "red car"]
    assert union[0] == "red car"
