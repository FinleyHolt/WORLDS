"""A seam harness whose model is a script: each call gets the next reply."""

from __future__ import annotations

from types import SimpleNamespace

import pytest


@pytest.fixture
def scripted_llm(monkeypatch, served):
    """``scripted_llm(policy, replies) -> (harness, sent)``: a
    ``BaselineHarness`` reduced to its model calls. The transport answers
    each call with the next of ``replies`` and records each request's
    keyword arguments in ``sent``."""
    import worlds.llm.http as http
    from baselines.seam import BaselineHarness

    def make(policy: str, replies: list[str]):
        sent: list[dict] = []
        it = iter(replies)

        def fake(base_url, api_key, **kw):
            sent.append(kw)
            msg = SimpleNamespace(content=next(it))
            usage = SimpleNamespace(reasoning_tokens=0, completion_tokens=1)
            return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=usage)

        monkeypatch.setattr(http, "chat_completions_raw", fake)
        served("http://serve.example:8001")
        monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.9")
        monkeypatch.setenv("LLM_MODEL", "inkling-small")
        h = BaselineHarness.__new__(BaselineHarness)
        h.policy = policy
        h.llm_calls = h.reasoning_tokens = h.extraction_calls = h.reasoning_truncated = 0
        h.calls, h.phase_s = [], {"examine": 0.0}
        return h, sent

    return make
