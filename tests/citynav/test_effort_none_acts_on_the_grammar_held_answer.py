"""At effort none every structured role acts on the grammar-held answer.

SGLang 0.5.18 at ``reasoning_effort: "none"`` answers a strict json_schema
request with two back-to-back objects in the content: the model's
unconstrained draft (the reasoning span its parser failed to split off),
then the object the grammar held, e.g. ``{"answer": "26"}{"answer": 26}``.
Interpret, Ask, the Examiner's verdict and the Judge each read the second,
and no later request carries the draft back to the model.
"""

from __future__ import annotations

import json

import pytest

from benchmarks.citynav.analysis import rows as _rows

#: Per role, a draft that would change the episode were it read.
DRAFTS = {
    "judge": {"terminal": "submit_final_target", "target_fid": "buildings_2", "rationale": "draft"},
    "verdict": {"verdict": "PASS", "confidence": "high"},
    "interpret": {"target": "x"},
    "ask": {"plan": "look at it"},
}


def _draft_first(serve, role):
    grammar_held = serve.script[role]

    def reply(body):
        message = dict(grammar_held(body))
        message["content"] = json.dumps(DRAFTS[role]) + message["content"]
        message["reasoning_content"] = ""
        return message
    return reply


@pytest.mark.parametrize("role", list(DRAFTS))
def test_each_role_acts_on_the_second_object(wire, monkeypatch, role):
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "none")
    wire.serve.script[role] = _draft_first(wire.serve, role)
    assert wire.run() == 0
    (row,), _ = _rows.read_ledger(wire.out / "episodes.jsonl")
    assert (row["status"], row["commit_fid"], row["commit_path"], row["metrics"]["SR"]) == (
        "ok", "buildings_1", "judge", 1)
    assert wire.serve.roles().count("judge") == 1
    draft = json.dumps(DRAFTS[role])
    assert not [r for r, body in wire.serve.requests
                if any(draft in str(m.get("content")) for m in body.get("messages", ()))]
    if role == "verdict":
        (stop,) = sorted((wire.out / row["workdir"]).glob("compile/turn_*/stop_*/stop_round.json"))
        verdicts = [o["verdict"] for o in json.loads(stop.read_text())["observations_with_verdicts"]
                    if o["verdict"]]
        assert [v["predicates_passed"] for v in verdicts] == [[wire.serve.question]]
    if role == "interpret":
        assert all("industrial building" in text for text in wire.serve.user_texts("ask"))
