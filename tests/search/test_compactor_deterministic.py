"""The deterministic ladder sheds tokens without calling the model.

The ladder compacts a transcript when the summarizer answers with nothing, so
what it must preserve is the transcript's SHAPE and the tool protocol, not any
particular text: below budget it is the same object, above budget every
``role:"tool"`` still answers an earlier assistant turn, and no LLM call
happens on the ladder at all.

The token estimator is replaced with a character count. The real one loads an
HF tokenizer, which makes the ladder's arithmetic depend on a download; the
ladder's logic is what is under test, and a monotone size function exercises
every rung of it.
"""

from __future__ import annotations

import json

import pytest

from worlds.search.llm import compactor as C


#: The summarizer as shipped, for the one test that reaches the ladder through it.
_REAL_SUMMARIZER = C._call_summarizer


class _Resp:
    def __init__(self, text: str) -> None:
        self.choices = [type("C", (), {"message": type("M", (), {"content": text})()})()]


def _fake_estimate(messages, *, model, tools=None):
    """A monotone stand-in for the chat-template token count."""
    return sum(len(json.dumps(m, default=str)) for m in messages)


@pytest.fixture(autouse=True)
def _empty_summary(monkeypatch):
    """Reach the ladder the way a run does: a summarizer that answers with
    nothing."""
    monkeypatch.setattr(C, "_call_summarizer", lambda **_kw: "")
    monkeypatch.setattr(C, "estimate_input_tokens", _fake_estimate)


def _rows(n: int, tag: str) -> str:
    return json.dumps(
        [{"feature_id": f"prior_{tag}_{i}", "category": "buildings"} for i in range(n)],
        separators=(",", ":"),
    )


def _exchange(i: int, name: str, content: str) -> list[dict]:
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": f"call_{i}",
                    "type": "function",
                    "function": {"name": name, "arguments": '{"query":"x"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": f"call_{i}", "name": name, "content": content},
    ]


def _transcript(n_exchanges: int = 8, rows: int = 40) -> list[dict]:
    msgs: list[dict] = [
        {"role": "system", "content": "S" * 200},
        {"role": "user", "content": "find the red car"},
    ]
    for i in range(n_exchanges):
        msgs += _exchange(i, "search_features", _rows(rows, str(i)))
    return msgs


def _compact(messages, target, **kw):
    return C.compact_transcript(
        messages,
        target_input_tokens=target,
        model="inkling-small",
        vllm_url="http://unreachable.invalid",
        api_key="",
        **kw,
    )


def _tool_ids_all_closed(messages: list[dict]) -> None:
    """Every tool result answers an assistant turn that precedes it."""
    seen: set[str] = set()
    for m in messages:
        if m.get("role") == "assistant":
            seen |= {tc["id"] for tc in (m.get("tool_calls") or []) if tc.get("id")}
        elif m.get("role") == "tool":
            assert m.get("tool_call_id") in seen, f"orphan {m.get('tool_call_id')}"


def test_the_fixture_transcript_is_worth_compacting():
    """Vacuity floor: every budget below is chosen against these sizes, and a
    transcript that already fits would make each test pass by identity."""
    msgs = _transcript()
    assert len(msgs) == 18
    assert _fake_estimate(msgs, model="m") > 5000


def test_below_budget_is_identity():
    msgs = _transcript()
    out = _compact(msgs, target=10**9)
    assert out is msgs


def test_the_model_is_never_called(monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("the deterministic ladder called the model")

    monkeypatch.setattr(C, "chat_completions_raw", _boom)
    msgs = _transcript(n_exchanges=8, rows=8)
    target = int(_fake_estimate(msgs, model="m") * 0.5)
    out = _compact(msgs, target=target, tail_count=4)
    assert _fake_estimate(out, model="m") <= target


def test_repeated_identical_results_fold_to_a_pointer():
    """Two calls returning the same bytes carry one result's information."""
    same = _rows(40, "same")
    msgs: list[dict] = [{"role": "system", "content": "S" * 100}]
    for i in range(6):
        msgs += _exchange(i, "search_features", same)
    before = _fake_estimate(msgs, model="m")

    out = _compact(msgs, target=int(before * 0.75), tail_count=2)

    assert len(out) == len(msgs), "folding rewrites content, it never drops"
    stubs = [m for m in out if m.get("role") == "tool" and "[compacted:" in m["content"]]
    assert len(stubs) >= 1
    assert out[-1]["content"] == same, "the surviving copy keeps its bytes"
    _tool_ids_all_closed(out)


def test_old_row_dumps_truncate_with_a_census():
    msgs = _transcript(n_exchanges=8, rows=40)
    before = _fake_estimate(msgs, model="m")

    out = _compact(msgs, target=int(before * 0.5), tail_count=4)

    truncated = [
        m for m in out if m.get("role") == "tool" and "[compacted: kept the first" in m["content"]
    ]
    assert truncated, "no result was truncated"
    kept = json.loads(truncated[0]["content"].split("\n[compacted:")[0])
    assert len(kept) == C._KEEP_ROWS
    assert "rows 5/40" in truncated[0]["content"]
    assert "35 dropped" in truncated[0]["content"]
    assert len(out) == len(msgs), "truncation rewrites content, it never drops"
    assert out[-1]["content"] == msgs[-1]["content"], "the live tail keeps its bytes"


def _feature_context(bucket_rows: int = 30) -> str:
    """A `get_feature_context` result in the shape the tool emits.

    `relations` is a DICT of buckets, not a list (`tools/inspect_feature.py::_relations`), so the
    payload's bulk sits one level down. A truncation that only cut top-level
    lists would read this result as nothing to cut.
    """
    return json.dumps(
        {
            "id": "prior_7",
            "name": "Selfridges",
            "category": "buildings",
            "tags": {"building": "retail"},
            "centroid": [412.0, 233.5],
            "world_xy": [4120.0, 2335.0],
            "cell_count": 88,
            "relations": {
                "contains": [
                    {"id": f"prior_c{i}", "category": "parking", "distance_m": i}
                    for i in range(bucket_rows)
                ],
                "adjacent": [
                    {"id": f"prior_a{i}", "category": "roads", "distance_m": i}
                    for i in range(bucket_rows)
                ],
            },
        },
        separators=(",", ":"),
    )


def test_get_feature_context_buckets_truncate_one_level_down():
    body = _feature_context()
    out = C._truncate_rows(body, C._KEEP_ROWS)
    assert out is not None, "the tool's real result shape must be truncatable"
    kept = json.loads(out.split("\n[compacted:")[0])
    assert len(kept["relations"]["contains"]) == C._KEEP_ROWS
    assert len(kept["relations"]["adjacent"]) == C._KEEP_ROWS
    assert kept["centroid"] == [412.0, 233.5], "a short list is not a row list"
    assert kept["name"] == "Selfridges", "every field survives"
    assert "relations.contains 5/30" in out and "50 dropped" in out
    assert len(out) < len(body)


def test_a_truncation_that_would_grow_the_result_is_refused():
    """Tool results arrive already compact, so re-serialising recovers nothing
    and the census line is pure addition. A rewrite that is longer than what
    it replaces is not a compaction, and committing one walks the transcript
    making the prompt bigger."""
    for grows in (
        '{"a":[1,2,3,4,5,6]}',
        "[0,1,2,3,4,5,6]",
        json.dumps([{"n": "Caf\u00e9 R\u00e9union"} for _ in range(6)], separators=(",", ":")),
    ):
        out = C._truncate_rows(grows, C._KEEP_ROWS)
        assert out is None or len(out) < len(grows), f"grew: {grows}"


def test_a_short_result_is_left_alone():
    assert C._truncate_rows(_rows(2, "short"), C._KEEP_ROWS) is None
    assert C._truncate_rows("not json at all", C._KEEP_ROWS) is None
    assert C._truncate_rows('"a bare string"', C._KEEP_ROWS) is None
    assert C._truncate_rows("17", C._KEEP_ROWS) is None


def test_the_operator_instruction_is_never_dropped():
    """The mission is the transcript's second message. Oldest-first dropping
    would take it before anything else, and the summarize arm keeps it as
    prose inside the summary -- so dropping it here would make the two modes
    answer different questions."""
    msgs = _transcript(n_exchanges=8, rows=6)
    instruction = msgs[1]
    assert instruction["role"] == "user"

    out = _compact(msgs, target=int(_fake_estimate(msgs, model="m") * 0.4), tail_count=4)

    assert len(out) < len(msgs), "nothing was dropped, so nothing is proven"
    assert any(m is instruction for m in out), "the operator instruction was dropped"
    assert out[1] is instruction, "the instruction stays pinned beside the head"


def test_a_parallel_call_assistant_never_costs_the_live_tail():
    """One assistant with ten tool calls answered across the head/tail
    boundary: dropping it orphans every result, and the boundary sweep would
    take the live tail with it. The ladder refuses and raises instead."""
    msgs: list[dict] = [
        {"role": "system", "content": "S" * 100},
        {"role": "user", "content": "find the red car"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": f"call_{i}",
                    "type": "function",
                    "function": {"name": "search_features", "arguments": "{}"},
                }
                for i in range(10)
            ],
        },
    ]
    for i in range(10):
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": f"call_{i}",
                "name": "search_features",
                "content": _rows(20, str(i)),
            }
        )

    with pytest.raises(C.CompactionInfeasible):
        _compact(msgs, target=int(_fake_estimate(msgs, model="m") * 0.1), tail_count=6)


def test_an_unmeasurable_prompt_raises_rather_than_returning():
    """A prompt that stops being measurable mid-ladder is exactly the
    unmeasured overflow the budget exists to prevent."""
    calls = {"n": 0}

    def _dies(messages, *, model, tools=None):
        calls["n"] += 1
        return None if calls["n"] > 2 else _fake_estimate(messages, model=model)

    msgs = _transcript(n_exchanges=8, rows=20)

    import pytest as _pytest

    with _pytest.MonkeyPatch.context() as mp:
        mp.setattr(C, "estimate_input_tokens", _dies)
        with pytest.raises(C.CompactionInfeasible):
            _compact(msgs, target=300, tail_count=4)


def test_oldest_pairs_drop_whole_and_the_note_says_so():
    msgs = _transcript(n_exchanges=8, rows=6)
    before = _fake_estimate(msgs, model="m")

    out = _compact(msgs, target=int(before * 0.4), tail_count=4)

    assert len(out) < len(msgs), "nothing was dropped"
    notes = [
        m
        for m in out
        if m.get("role") == "user" and str(m.get("content", "")).startswith("[Compaction summary]")
    ]
    assert len(notes) == 1
    assert "dropped the" in notes[0]["content"]
    assert out[0] is msgs[0], "the head survives verbatim"
    assert out[1] is msgs[1], "the operator instruction stays pinned"
    assert out[2] is notes[0], "the note sits where the dropped span was"
    _tool_ids_all_closed(out)
    C._validate_invariants(out)


@pytest.mark.parametrize("fraction", [0.9, 0.7, 0.5, 0.4, 0.3])
def test_invariants_hold_at_every_depth(fraction):
    msgs = _transcript(n_exchanges=8, rows=20)
    target = int(_fake_estimate(msgs, model="m") * fraction)

    out = _compact(msgs, target=target, tail_count=4)

    assert _fake_estimate(out, model="m") <= target
    _tool_ids_all_closed(out)
    C._validate_invariants(out)


def test_a_second_fire_leaves_one_note():
    """The note is inserted only where messages were dropped, and dropping
    starts at the oldest message -- which is the previous note."""
    msgs = _transcript(n_exchanges=8, rows=6)
    once = _compact(msgs, target=int(_fake_estimate(msgs, model="m") * 0.5), tail_count=4)
    assert any(str(m.get("content", "")).startswith("[Compaction summary]") for m in once)
    # The conversation continues: four more exchanges land on the compacted
    # transcript before the next call sizes it again.
    grown = list(once)
    for i in range(8, 12):
        grown += _exchange(i, "search_features", _rows(6, str(i)))
    twice = _compact(grown, target=int(_fake_estimate(once, model="m") * 0.9), tail_count=4)
    assert len(twice) < len(grown), "the second fire dropped nothing, so it proves nothing"
    notes = [
        m
        for m in twice
        if m.get("role") == "user" and str(m.get("content", "")).startswith("[Compaction summary]")
    ]
    assert len(notes) == 1
    C._validate_invariants(twice)


def test_head_and_live_tail_over_budget_raises():
    msgs = _transcript(n_exchanges=8, rows=40)
    with pytest.raises(C.CompactionInfeasible):
        _compact(msgs, target=200, tail_count=6)


def test_an_empty_summary_falls_through_to_the_ladder(monkeypatch):
    """A serve that answers the summarizer with nothing must not break the
    reasoner holding the transcript: the deterministic ladder compacts it
    instead. Vacuity floor: the same transcript and budget under a summarizer
    that DOES answer comes back carrying the summary, so the fallback is what
    the empty answer selected, not the only path."""
    monkeypatch.setattr(C, "_call_summarizer", _REAL_SUMMARIZER)
    monkeypatch.setattr(C, "estimate_input_tokens", _fake_estimate)
    monkeypatch.setattr(C, "served_window", lambda: 262144)
    msgs = _transcript()
    budget = 9000
    assert _fake_estimate(msgs, model="m") > budget       # worth compacting

    monkeypatch.setattr(C, "chat_completions_raw", lambda url, key, **kw: _Resp("a real summary"))
    good = _compact(msgs, budget)
    assert any("a real summary" in str(m.get("content") or "") for m in good)

    monkeypatch.setattr(C, "chat_completions_raw", lambda url, key, **kw: _Resp("   "))
    out = C.compact_transcript(msgs, target_input_tokens=budget, model="m",
                               vllm_url="http://unreachable.invalid", api_key="")
    assert _fake_estimate(out, model="m") <= budget
    assert not any("a real summary" in str(m.get("content") or "") for m in out)
    _tool_ids_all_closed(out)


def test_a_summary_followed_by_a_stop_packet_takes_the_ladders_note():
    """A stored summary's kept tail opens with the stop packet, so the
    summary is not the last pinned message; the ladder's note still merges
    into it, and the transcript carries one summary."""
    head = [{"role": "system", "content": "s"}]
    body = [{"role": "user", "content": "[Compaction summary]\nsummary #1"},
            {"role": "user", "content": "STOP PACKET"}]
    for i in range(6):
        body += _exchange(i, "search_features", str(i) * 800)
    out, _, _ = C._compact_deterministic(
        head=head, body=body, tail_count=2, input_tokens=_fake_estimate(head + body, model="m"),
        target_input_tokens=3000, model="m", tools=None, site="t")
    notes = [m for m in out if m["role"] == "user" and str(m["content"]).startswith("[Compaction summary]")]
    assert len(notes) == 1 and notes[0]["content"].startswith("[Compaction summary]\nsummary #1\n")
    assert {"role": "user", "content": "STOP PACKET"} in out
