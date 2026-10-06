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

    monkeypatch.setattr(C, "chat_completions_raw", _fake_raw)
    monkeypatch.setattr(C, "estimate_input_tokens", lambda messages, *, model, tools=None: 10)
    monkeypatch.setattr(C, "served_window", lambda: 262_144)
    out = C._call_summarizer(
        middle=[{"role": "user", "content": "x"}], model="m", vllm_url="http://x/v1",
        api_key="EMPTY", summary_max_tokens=2048, timeout=60.0,
        transport_subagent_id=None, safety_margin=1024,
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
    monkeypatch.setattr(C, "chat_completions_raw", lambda url, key, **kw: _Resp("a summary"))
    monkeypatch.setattr(C, "served_window", lambda: 32768)
    C._call_summarizer(
        middle=[{"role": "user", "content": "x"}], model="m", vllm_url="http://x/v1",
        api_key="EMPTY", summary_max_tokens=2048, timeout=60.0,
        transport_subagent_id=None, safety_margin=1024, cancel_event=None,
    )
    assert windows == [32768]
