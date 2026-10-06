"""Discovery refuses a serve whose strict ``json_schema`` answer carries no reasoning.

Interpret, Ask, the Examiner's verdict and the Judge each send a strict
``json_schema`` response format. A serve whose grammar applies from the
first token answers those four calls without thinking. Its reply's
``usage.reasoning_tokens`` does not show that (SGLang counts every token up to
the first end-of-message, whatever the block holds); its
``message.reasoning_content`` comes back empty. Discovery sends one such
request at the run's reasoning effort before any episode and refuses the
serve when the reasoning is empty.
"""

from __future__ import annotations

import pytest

from tests.wire import MODEL_ID, ScriptedServe
from worlds.llm import endpoint_spec
from worlds.llm.endpoint_spec import EndpointDiscoveryError


@pytest.fixture
def serve(served, monkeypatch):
    served(None)  # no spec installed yet; the tokenizer is the local one
    chat = ScriptedServe()
    for name in ("LLM_MODEL", "LLM_BASE_URL", "SEARCH_ENDPOINT_SPEC_OVERRIDE",
                 "SEARCH_ENDPOINT_OFFLINE", "SAM_SERVER_URL", "LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SEARCH_REASONER_URL", chat.url)
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")
    yield chat
    chat.close()


def test_a_serve_that_reasons_before_the_schema_is_installed(serve):
    spec = endpoint_spec.discover_and_install()
    assert serve.roles() == ["probe"]
    (probe,) = serve.bodies("probe")
    schema = probe["response_format"]
    assert schema["type"] == "json_schema" and schema["json_schema"]["strict"] is True
    assert probe["reasoning_effort"] == "0.99"
    assert probe["chat_template_kwargs"] == {"enable_thinking": True}
    assert "max_tokens" not in probe
    assert probe["model"] == MODEL_ID
    assert endpoint_spec.spec() is spec


def test_the_probe_carries_the_id_every_request_is_sent_under(serve, monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "inkling-small-alias")
    endpoint_spec.discover_and_install()
    (probe,) = serve.bodies("probe")
    assert probe["model"] == "inkling-small-alias"


@pytest.mark.parametrize("reasoning", [None, "", "  "])
def test_a_serve_whose_schema_applies_from_the_first_token_is_refused(serve, reasoning):
    serve.script["probe"] = lambda body: {
        "role": "assistant", "content": '{"answer": 30}', "reasoning_content": reasoning}
    with pytest.raises(EndpointDiscoveryError, match="reasoning_content") as refused:
        endpoint_spec.discover_and_install()
    message = str(refused.value)
    assert serve.url in message and "reasoning_effort=0.99" in message
    assert not endpoint_spec.spec_installed()


def test_an_offline_run_sends_no_probe(serve, monkeypatch):
    monkeypatch.setenv("SEARCH_ENDPOINT_OFFLINE", "1")
    monkeypatch.setenv("SEARCH_ENDPOINT_SPEC_OVERRIDE", f"{MODEL_ID}:262144")
    endpoint_spec.discover_and_install()
    assert serve.roles() == []
