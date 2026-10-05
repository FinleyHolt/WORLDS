"""Every arm sends its reasoning effort; none rides the serve's default.

Inkling's chat template reads ``reasoning_effort`` and defaults to 0.9 when a
request omits it, so an arm that sends nothing runs at whatever the serve
was started with. Every paper config declares the effort, loading the config
exports it, and a Reasoner's request carries it; the effort sweep's shell
setting overrides it. Vacuity floor: the request body is the one the
transport would have posted.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import worlds.search.reasoning.reasoner_agent as reasoner_agent
from worlds.bench import run_citynav as rc

_CONFIGS = sorted((rc.REPO_ROOT / "configs").glob("**/*.yaml"))


def test_every_paper_config_declares_the_effort():
    assert len(_CONFIGS) == 9
    for path in _CONFIGS:
        assert yaml.safe_load(path.read_text())["reasoning_effort"] == 0.99, path


@pytest.mark.parametrize("override, sent", [(None, "0.99"), ("0.3", "0.3")])
def test_a_reasoner_request_carries_the_configs_effort_or_the_override(monkeypatch, override, sent):
    # Loading a config exports into the process env; this test's copy keeps
    # the export to itself.
    monkeypatch.setattr(os, "environ", os.environ.copy())
    os.environ.pop("SEARCH_SAMPLING_REASONING_EFFORT", None)
    if override is not None:
        os.environ["SEARCH_SAMPLING_REASONING_EFFORT"] = override
    rc._load_config(str(Path("configs") / "citynav.yaml"))

    bodies: list[dict] = []

    def _post(_url, _key, **body):
        bodies.append(body)
        message = SimpleNamespace(content='{"ok": true}', reasoning=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

    monkeypatch.setattr(reasoner_agent, "_chat_completions_raw", _post)
    reasoner = reasoner_agent.Reasoner(vllm_url="http://serve.invalid/v1", model="inkling-small")
    reasoner.append_user("which building?")
    assert reasoner.step_structured({"type": "object"}) == {"ok": True}
    (body,) = bodies
    assert body["reasoning_effort"] == sent
