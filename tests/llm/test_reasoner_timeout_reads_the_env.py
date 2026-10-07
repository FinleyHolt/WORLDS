"""A Reasoner waits as long as SEARCH_REASONER_TIMEOUT_S says, 1800 s by
default (the Examiner as long as its caller says, the config's
``examiner_timeout_s``): long enough that a serve congested under a full run
answers a call rather than having it re-sent and resampled while it still
works on the first, and short enough that a call timing out on every attempt
ends inside each stage deadline a config declares."""

from pathlib import Path

import pytest
import yaml

from worlds.llm.http import _TIMEOUT_RETRIES, REASONER_TIMEOUT_DEFAULT_S, reasoner_timeout_s
from worlds.search.reasoning.examiner_agent import ExaminerAgent
from worlds.search.reasoning.reasoner_agent import Reasoner


def test_the_agents_take_the_env_timeout(monkeypatch):
    monkeypatch.delenv("SEARCH_REASONER_TIMEOUT_S", raising=False)
    assert Reasoner(vllm_url="u", model="m", examiner_enabled=True).timeout == REASONER_TIMEOUT_DEFAULT_S
    monkeypatch.setenv("SEARCH_REASONER_TIMEOUT_S", "3600")
    assert Reasoner(vllm_url="u", model="m", examiner_enabled=True).timeout == 3600.0
    monkeypatch.setenv("SEARCH_REASONER_TIMEOUT_S", "0")
    with pytest.raises(ValueError):
        Reasoner(vllm_url="u", model="m", examiner_enabled=True)


@pytest.mark.parametrize("raw", ["inf", "1e12", "nan", "", "  "])
def test_a_blank_or_unbounded_timeout_is_refused(monkeypatch, raw):
    monkeypatch.setenv("SEARCH_REASONER_TIMEOUT_S", raw)
    with pytest.raises(ValueError, match="SEARCH_REASONER_TIMEOUT_S"):
        reasoner_timeout_s()


def test_the_examiner_waits_as_long_as_its_caller_says():
    with pytest.raises(TypeError, match="timeout"):
        ExaminerAgent(vllm_url="u", model="m", system_prompt="")
    assert ExaminerAgent(vllm_url="u", model="m", system_prompt="", timeout=900.0).timeout == 900.0


def test_a_call_timing_out_on_every_attempt_ends_inside_every_stage_deadline():
    assert REASONER_TIMEOUT_DEFAULT_S == 1800.0
    worst = (1 + _TIMEOUT_RETRIES) * REASONER_TIMEOUT_DEFAULT_S
    deadlines = {}
    for path in sorted((Path(__file__).resolve().parents[2] / "configs").rglob("*.yaml")):
        cfg = yaml.safe_load(path.read_text()) or {}
        stages = {"stop_round": cfg.get("stop_round_deadline_s"),
                  **{k: (cfg.get("ensemble") or {}).get(f"{k}_deadline_s")
                     for k in ("interpret", "ground_and_ask")}}
        deadlines.update({(path.name, k): v for k, v in stages.items() if v is not None})
    assert {k for name, k in deadlines if name == "citynav.yaml"} == {
        "stop_round", "interpret", "ground_and_ask"}
    assert all(worst < v for v in deadlines.values()), deadlines
