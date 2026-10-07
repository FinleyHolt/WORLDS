"""An Examiner call its own prompt sinks degrades; only the serve's weather raises.

A transcript no compaction can fit under the budget is the call's own
overflow, the same failure as a request the serve refuses as too large, so
the verdict is the all-unknown fallback and the episode goes on. So is a
reply whose body does not parse. A transport fault still raises (it is
infra). Vacuity floor: the compaction really raised on each step the call
made, and the verdict names every question unknown.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import httpx
import pytest

from worlds.search.llm.compactor import CompactionInfeasible
from worlds.search.reasoning import chat_agent
from worlds.search.reasoning import examiner_agent as ex


def _bundle() -> ex.ExaminerBundle:
    return ex.ExaminerBundle(operator_intel="the red car", candidate_fid="parking_3",
                             required_predicates=["is a red car parked here?"])


def _ctx() -> SimpleNamespace:
    return SimpleNamespace(tool_cache_counters=None)


@pytest.fixture(autouse=True)
def _run_setup(monkeypatch):
    monkeypatch.setattr(ex.dataclasses, "replace", lambda ctx, **kw: SimpleNamespace(**kw))
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")


@pytest.mark.parametrize("crops", [[], [("view", b"\xff\xd8jpeg")]], ids=["text", "vision"])
def test_a_prompt_no_compaction_fits_is_the_fallback_verdict(monkeypatch, crops):
    raised: list[str] = []

    def _infeasible(_messages, **kw):
        raised.append(kw["site"])
        raise CompactionInfeasible("no strategy fits the budget")

    monkeypatch.setattr(chat_agent, "compact_transcript", _infeasible)
    monkeypatch.setattr("worlds.llm.vlm.build_vision_user_content", lambda text, jpegs: text)
    bundle = _bundle()
    bundle.crops = crops
    verdict = ex.score_one_candidate_vlm(bundle=bundle, ctx=_ctx(), model="m", vllm_url="", api_key="EMPTY", timeout=60.0,
                                         cancel_event=threading.Event())
    assert raised == ["examiner.step_tools", "examiner.step_structured"]
    assert verdict.predicates_unknown == ["is a red car parked here?"] and verdict.confidence == 0.0


def test_a_reply_that_does_not_parse_is_the_fallback_verdict(monkeypatch):
    monkeypatch.setattr(ex.ExaminerAgent, "step_tools",
                        lambda self, tools: (_ for _ in ()).throw(ValueError("not JSON")))
    monkeypatch.setattr(ex.ExaminerAgent, "step_structured",
                        lambda self, schema, schema_name="": (_ for _ in ()).throw(ValueError("not JSON")))
    verdict = ex.score_one_candidate(bundle=_bundle(), ctx=_ctx(), model="m", vllm_url="", api_key="EMPTY", timeout=60.0)
    assert verdict.predicates_unknown == ["is a red car parked here?"]


def test_the_serves_weather_still_raises(monkeypatch):
    monkeypatch.setattr(ex.ExaminerAgent, "step_tools", lambda self, tools: (
        _ for _ in ()).throw(httpx.ConnectError("Connection refused")))
    with pytest.raises(httpx.ConnectError):
        ex.score_one_candidate(bundle=_bundle(), ctx=_ctx(), model="m", vllm_url="", api_key="EMPTY", timeout=60.0)
