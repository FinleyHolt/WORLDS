"""Every arm sends its reasoning effort; none rides the serve's default.

Inkling's chat template reads ``reasoning_effort`` and defaults to 0.9 when a
request omits it, so an arm that sends nothing runs at whatever the serve
was started with. Every paper config resolves to the effort, loading the config
exports it, and a Reasoner's request carries it; the effort sweep's shell
setting overrides it. Vacuity floor: the request body is the one the
transport would have posted.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import worlds.search.reasoning.chat_agent as chat_agent
import worlds.search.reasoning.reasoner_agent as reasoner_agent
from benchmarks.citynav.paths import REPO_ROOT
from benchmarks.citynav.run import config as run_config

_CONFIGS = sorted((REPO_ROOT / "configs").glob("**/*.yaml"))


def test_every_paper_config_resolves_to_the_effort():
    assert len(_CONFIGS) == 9
    for path in _CONFIGS:
        assert run_config.resolve_config(path).mapping["reasoning_effort"] == 0.99, path


@pytest.mark.parametrize("override, sent", [(None, "0.99"), ("0.3", "0.3"), ("xhigh", "xhigh")])
def test_a_reasoner_request_carries_the_configs_effort_or_the_override(monkeypatch, served_spec, override, sent):
    os.environ.pop("SEARCH_SAMPLING_REASONING_EFFORT", None)
    if override is not None:
        os.environ["SEARCH_SAMPLING_REASONING_EFFORT"] = override
    run_config.load_config(str(Path("configs") / "citynav.yaml"))

    bodies: list[dict] = []

    def _post(_url, _key, **body):
        bodies.append(body)
        message = SimpleNamespace(content='{"ok": true}', reasoning=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

    monkeypatch.setattr(chat_agent, "chat_completions_raw", _post)
    reasoner = reasoner_agent.Reasoner(vllm_url="http://serve.invalid/v1", model="inkling-small", examiner_enabled=True)
    reasoner.append_user("which building?")
    assert reasoner.step_structured({"type": "object"}, schema_name="stage1_plan") == {"ok": True}
    (body,) = bodies
    assert body["reasoning_effort"] == sent
