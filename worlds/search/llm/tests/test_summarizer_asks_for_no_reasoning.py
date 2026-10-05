"""The compaction summarizer's budget must buy content, not reasoning.

A thinking model handed a long transcript can spend the whole
``summary_max_tokens`` inside its reasoning channel and return
``content=""``, which raises ``CompactionInfeasible`` and breaks every
reasoner holding that transcript. Two template families turn thinking off two
different ways and a serve reads only its own, so the call carries both. It
samples from the served card's envelope, and its prompt fits the window the
serve was measured at.
"""

from __future__ import annotations

import pytest

from worlds.search.llm import compactor as C


class _Resp:
    def __init__(self, text: str) -> None:
        self.choices = [type("C", (), {"message": type("M", (), {"content": text})()})()]


def test_the_summarizer_call_turns_thinking_off_for_both_families(monkeypatch):
    """Vacuity floor: the call is made at all and its summary comes back."""
    seen: dict = {}

    def _fake_raw(url, key, **kwargs):
        seen.update(kwargs)
        return _Resp("a summary")

    monkeypatch.setattr(C, "_chat_completions_raw", _fake_raw)
    monkeypatch.setattr(C, "_estimate_input_tokens", lambda messages, *, model, tools=None: 10)
    out = C._call_summarizer(
        middle=[{"role": "user", "content": "x"}], model="m", vllm_url="http://x/v1",
        api_key="EMPTY", summary_max_tokens=2048, timeout=60.0,
        transport_subagent_id=None, max_model_len=262144, safety_margin=1024,
        cancel_event=None,
    )
    assert out == "a summary"
    assert seen["chat_template_kwargs"] == {"enable_thinking": False}   # a template that reads it
    assert seen["reasoning_effort"] == "none"                            # Inkling's dial
    assert seen["max_tokens"] == 2048
    # The served card's envelope, from the one sampling helper: no penalty
    # term, the card's top_k, no min_p.
    assert (seen["temperature"], seen["top_p"], seen["top_k"]) == (1.0, 0.95, 64)
    assert "presence_penalty" not in seen and "min_p" not in seen


def test_the_summary_prompt_fits_the_served_window(monkeypatch):
    """The window is the one endpoint discovery measured, not a constant."""
    windows: list[int] = []

    def _trim(middle, *, model, summary_max_tokens, max_model_len, safety_margin):
        windows.append(max_model_len)
        return middle, 0

    monkeypatch.setattr(C, "_trim_middle_for_summarizer", _trim)
    monkeypatch.setattr(C, "_chat_completions_raw", lambda url, key, **kw: _Resp("a summary"))
    monkeypatch.setattr(C, "_served_window", lambda: 32768)
    C._call_summarizer(
        middle=[{"role": "user", "content": "x"}], model="m", vllm_url="http://x/v1",
        api_key="EMPTY", summary_max_tokens=2048, timeout=60.0,
        transport_subagent_id=None, max_model_len=None, safety_margin=1024, cancel_event=None,
    )
    assert windows == [32768]


def test_an_empty_summary_falls_through_to_the_ladder(monkeypatch):
    """A serve that answers the summarizer with nothing must not break the
    reasoner holding the transcript: the deterministic ladder compacts it
    instead. Vacuity floor: the same transcript and budget under a summarizer
    that DOES answer comes back carrying the summary, so the fallback is what
    the empty answer selected, not the only path."""
    from worlds.search.llm.tests import test_compactor_deterministic as D

    monkeypatch.setattr(C, "_estimate_input_tokens", D._fake_estimate)
    monkeypatch.setattr(C, "_served_window", lambda: 262144)
    msgs = D._transcript()
    budget = 9000
    assert D._fake_estimate(msgs, model="m") > budget       # worth compacting

    monkeypatch.setattr(C, "_chat_completions_raw", lambda url, key, **kw: _Resp("a real summary"))
    good = D._compact(msgs, budget)
    assert any("a real summary" in str(m.get("content") or "") for m in good)

    monkeypatch.setattr(C, "_chat_completions_raw", lambda url, key, **kw: _Resp("   "))
    out = C.compact_transcript(msgs, target_input_tokens=budget, model="m",
                               vllm_url="http://unreachable.invalid", api_key="")
    assert D._fake_estimate(out, model="m") <= budget
    assert not any("a real summary" in str(m.get("content") or "") for m in out)
    D._tool_ids_all_closed(out)
