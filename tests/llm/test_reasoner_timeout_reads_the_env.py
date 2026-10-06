"""The Reasoner and Examiner agents wait as long as SEARCH_REASONER_TIMEOUT_S says."""

import pytest

from worlds.llm.http import REASONER_TIMEOUT_DEFAULT_S
from worlds.search.reasoning.examiner_agent import ExaminerAgent
from worlds.search.reasoning.reasoner_agent import Reasoner


def test_the_agents_take_the_env_timeout(monkeypatch):
    monkeypatch.delenv("SEARCH_REASONER_TIMEOUT_S", raising=False)
    assert Reasoner(vllm_url="u", model="m").timeout == REASONER_TIMEOUT_DEFAULT_S
    monkeypatch.setenv("SEARCH_REASONER_TIMEOUT_S", "3600")
    assert Reasoner(vllm_url="u", model="m").timeout == 3600.0
    assert ExaminerAgent(vllm_url="u", model="m", system_prompt="").timeout == 3600.0
    monkeypatch.setenv("SEARCH_REASONER_TIMEOUT_S", "0")
    with pytest.raises(ValueError):
        Reasoner(vllm_url="u", model="m")
