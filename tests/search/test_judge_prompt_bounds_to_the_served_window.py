"""The Judge's prompt is bounded against the window discovery measured.

A heavy pass can render a Judge prompt past the served window, which the
serve refuses with a 400 the repair loop cannot clear. The bound reads the
installed spec's input budget, the one every call is held to (the window
less the client's output reserve, min(40,000, window/4), and a margin), and
trims the oldest Examiner verdicts (and an oversized neighbours block) until
the prompt, as the served tokenizer counts it, fits under it; the Reasoners'
candidate lists are never trimmed. Here three stops are graded whose
verdicts each carry a long reasoning, against a 32,768-token and a
65,536-token serve. Vacuity floor: the same pass against the 262,144-token
serve reads all three verdicts.
"""

from __future__ import annotations

import pytest

from tests.wire import grade_stop, map_object, reasoner_record
from worlds.search.feature_tour import TourViewpoint
from worlds.search.llm.compactor import estimate_input_tokens

LEAF = {"id": "r0::q1", "kind": "leaf", "text": "is the roof red?",
        "referent_fid": "buildings_1", "attribute_axis": "other"}
ASKED = {"target_fid": "buildings_1", "question_ids": ["r0::q1"]}


def _heavy_pass(engine, words: int = 9_000) -> tuple[str, list[dict]]:
    """Three stops graded with long verdicts, then the Judge: what it was
    served."""
    loop = engine([map_object("buildings_1", (10, 20))],
                  reasoners=[reasoner_record(0, target_noun="building", observations=[ASKED],
                                             questions=[LEAF])],
                  instruction="the red roof")
    serve = engine.serve
    serve.question, serve.commit_fid = "is the roof red?", "buildings_1"
    verdict = serve.script["verdict"]

    def long_verdict(body: dict) -> dict:
        message = verdict(body)
        message["content"] = message["content"].replace(
            "the marked view shows it", "the marked view shows it " + "red " * words)
        return message

    serve.script["verdict"] = long_verdict
    for k in range(3):
        grade_stop(loop, TourViewpoint(fid=f"stop_{k:03d}", xy=(41.0, 21.0), observations=(ASKED,)),
                   workdir=engine.workdir, step_idx=k)
    loop.judge_tour_end(workdir=engine.workdir, operator_intel="the red roof")
    body = serve.bodies("judge")[0]
    return serve.user_texts("judge")[0], body["messages"]


def test_a_prompt_inside_the_window_passes_through(engine):
    judged, _messages = _heavy_pass(engine)
    assert [f"candidate buildings_1 @ stop_00{k}" in judged for k in range(3)] == [True] * 3


@pytest.mark.parametrize("window, words", [(32_768, 9_000), (65_536, 17_000)])
def test_a_prompt_past_the_input_budget_is_trimmed_to_fit(engine, served, window, words):
    spec = served(window=window)
    judged, messages = _heavy_pass(engine, words)
    # The oldest verdict went first; the candidate list stayed.
    assert "candidate buildings_1 @ stop_000" not in judged
    assert "candidate buildings_1 @ stop_002" in judged
    assert "  r0:\n    rank=0 fid=buildings_1 :: " in judged
    assert estimate_input_tokens(messages, model="inkling-small") <= spec.input_budget
