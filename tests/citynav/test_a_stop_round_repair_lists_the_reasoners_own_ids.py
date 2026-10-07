"""A stop round's leader repair lists the ids the Reasoner can use first:
its own tour-plan bindings, then this stop's evidence ids and the objects it
segmented, then "or any id a lookup returns". It never lists the graph's ids alphabetically (the tile
holds buildings_0 too, which no Reasoner bound). Driven through
``worlds-bench`` with only the two endpoints faked (the ``wire`` fixture).
"""

from __future__ import annotations

import json

from tests.citynav.test_a_reasoner_is_repaired_back_onto_the_protocol import (
    _repairs,
    _since_packet,
)


def test_a_rejected_leaders_repair_lists_the_bindings_first(wire):
    serve = wire.serve
    good = serve.stop_round

    def stray_once(body: dict) -> dict:
        reply = good(body)
        if _repairs(_since_packet(body.get("messages") or [])):
            return reply
        call = reply["tool_calls"][0]["function"]
        args = json.loads(call["arguments"])
        args["leader"]["target_fid"] = "buildings_999"
        call["arguments"] = json.dumps(args)
        return reply

    serve.script["stop_round"] = stray_once
    assert wire.run() == 0

    repaired = [b for b in serve.bodies("stop_round") if _repairs(_since_packet(b["messages"]))]
    assert repaired, "no stop round was repaired"
    (repair,) = _repairs(_since_packet(repaired[0]["messages"]))
    assert "Offending fids: buildings_999" in repair
    # The bindings, then the detection this stop segmented, which the packet
    # lists as a legal candidate.
    assert "Grounded fids: buildings_1, detected_0, or any id a lookup returns" in repair, repair
    assert "buildings_0" not in repair
