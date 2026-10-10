"""Discovery refuses a serve whose strict ``json_schema`` answer carries no
reasoning, or no object the schema holds, or that ignores the per-request
reasoning effort.

Interpret, Ask, the Examiner's verdict and the Judge each send a strict
``json_schema`` response format. A serve whose grammar applies from the
first token answers those four calls without thinking. Its reply's
``usage.reasoning_tokens`` does not show that (SGLang counts every token up to
the first end-of-message, whatever the block holds); its
``message.reasoning_content`` comes back empty. Discovery sends one such
request before any episode, at reasoning effort 0.99 whatever the arm's (the
model does not think at the sweep's low rungs, and the probe tests the
serve), through the transport and its retries, and refuses the serve when
the reasoning is empty or the content is not the schema's object. It then
sends the same request at ``none`` and refuses a serve whose answer still
reasons: that serve does not pass the per-request effort to the model, and
the effort sweep and compaction set it per request. Last, at the arm's own
effort when it is neither, it refuses a serve that answers 4xx.
"""

from __future__ import annotations

import pytest

from tests.wire import MODEL_ID, ScriptedServe, SegmentServe, answer
from worlds.llm import endpoint_spec
from worlds.llm import http as llm_http
from worlds.llm.endpoint_spec import EndpointDiscoveryError


@pytest.fixture
def serve(served, monkeypatch):
    served(None)  # no spec installed yet; the tokenizer is the local one
    chat, sam = ScriptedServe(), SegmentServe()
    for name in ("LLM_MODEL", "LLM_BASE_URL", "SEARCH_ENDPOINT_SPEC_OVERRIDE", "LLM_API_KEY"):
        monkeypatch.setenv(name, "")  # restored at teardown, whatever discovery exports
        monkeypatch.delenv(name)
    monkeypatch.setenv("SEARCH_REASONER_URL", chat.url)
    monkeypatch.setenv("SAM_SERVER_URL", f"http://127.0.0.1:{sam.port}")
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")
    yield chat
    chat.close()
    sam.close()


def test_a_serve_that_reasons_before_the_schema_is_installed(serve):
    spec = endpoint_spec.discover_and_install()
    assert serve.roles() == ["probe", "probe"]
    probe, dial = serve.bodies("probe")
    assert dial == {**probe, "reasoning_effort": "none"}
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
    assert [p["model"] for p in serve.bodies("probe")] == ["inkling-small-alias"] * 2


@pytest.mark.parametrize("reasoning", [None, "", "  "])
def test_a_serve_whose_schema_applies_from_the_first_token_is_refused(serve, reasoning):
    serve.script["probe"] = lambda body: {
        "role": "assistant", "content": '{"answer": 30}', "reasoning_content": reasoning}
    with pytest.raises(EndpointDiscoveryError, match="reasoning_content") as refused:
        endpoint_spec.discover_and_install()
    message = str(refused.value)
    assert serve.url in message and "reasoning_effort=0.99" in message
    assert not endpoint_spec.spec_installed()


def _reasons_only_near_the_top(body: dict) -> dict:
    """Inkling-Small's recorded behaviour: no reasoning below effort 0.9."""
    effort = body["reasoning_effort"]
    if effort == "none" or float(effort) < 0.9:
        return {"role": "assistant", "content": '{"answer": 30}', "reasoning_content": ""}
    return answer({"answer": 30})


@pytest.mark.parametrize("arm_effort", ["0.0", "0.5", "0.8", "0.99", "none"])
def test_the_probe_runs_at_0_99_and_then_at_the_arms_effort(serve, monkeypatch, arm_effort):
    """The arm's own effort is sent once more when it is neither probe's,
    and only its acceptance is checked: the low rungs do not think."""
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", arm_effort)
    serve.script["probe"] = _reasons_only_near_the_top
    endpoint_spec.discover_and_install()
    extra = [] if arm_effort in ("0.99", "none") else [arm_effort]
    assert [p["reasoning_effort"] for p in serve.bodies("probe")] == ["0.99", "none", *extra]


@pytest.mark.parametrize("arm_effort", ["0.0", "0,6"])
def test_a_serve_that_refuses_the_arms_effort_is_refused_naming_it(serve, monkeypatch, arm_effort):
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", arm_effort)
    serve.script["probe"] = lambda body: (
        400 if body["reasoning_effort"] == arm_effort else _reasons_only_near_the_top(body))
    with pytest.raises(EndpointDiscoveryError,
                       match=f"refused the probe at reasoning_effort={arm_effort} ") as refused:
        endpoint_spec.discover_and_install()
    assert not endpoint_spec.spec_installed()
    # Where the effort came from, so the refusal names what to change.
    assert "the config's reasoning_effort" in str(refused.value)
    assert "SEARCH_SAMPLING_REASONING_EFFORT" in str(refused.value)


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
def test_reasoning_under_either_field_name_is_read(serve, field):
    def reply(body: dict) -> dict:
        if body["reasoning_effort"] == "none":
            return {"role": "assistant", "content": '{"answer": 30}'}
        return {"role": "assistant", "content": '{"answer": 30}', field: "eight legs each"}

    serve.script["probe"] = reply
    endpoint_spec.discover_and_install()
    assert endpoint_spec.spec_installed()


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
def test_a_serve_that_ignores_the_per_request_effort_is_refused(serve, field):
    serve.script["probe"] = lambda body: {"role": "assistant", "content": '{"answer": 30}',
                                          field: "eight legs each"}
    with pytest.raises(EndpointDiscoveryError, match="ignores the per-request reasoning_effort"):
        endpoint_spec.discover_and_install()
    assert [p["reasoning_effort"] for p in serve.bodies("probe")] == ["0.99", "none"]
    assert not endpoint_spec.spec_installed()


@pytest.mark.parametrize("content", [
    "There are 30 legs.", '{"answer": "thirty"}', '{"answer": 30.5}', '{"answer": true}',
    '{"legs": 30}', "[30]", "", 'Sure! {"answer": 30} hope that helps',
    '<think>count</think>Sure! {"answer": 30}', '<think>count {"answer": 30}',
])
def test_a_serve_that_does_not_hold_the_answer_to_the_schema_is_refused(serve, content):
    serve.script["probe"] = lambda body: {"role": "assistant", "content": content,
                                          "reasoning_content": "8 * 3 + 6"}
    with pytest.raises(EndpointDiscoveryError, match="schema") as refused:
        endpoint_spec.discover_and_install()
    assert serve.url in str(refused.value)
    assert not endpoint_spec.spec_installed()


@pytest.fixture
def delays(monkeypatch):
    waited: list[float] = []
    monkeypatch.setattr(llm_http, "_back_off", lambda delay_s, cancel_event: waited.append(delay_s))
    return waited


def test_a_probe_the_serve_drops_once_is_retried(serve, delays):
    replies = [503]
    serve.script["probe"] = lambda body: replies.pop() if replies else serve.probe(body)
    endpoint_spec.discover_and_install()
    assert serve.roles() == ["probe"] * 3 and delays == [1.0]


def test_a_probe_the_serve_never_answers_is_refused_naming_the_url(serve, delays):
    serve.script["probe"] = lambda body: 503
    with pytest.raises(EndpointDiscoveryError, match="503") as refused:
        endpoint_spec.discover_and_install()
    assert f"{serve.url}/chat/completions" in str(refused.value)
    assert serve.roles() == ["probe"] * 7 and delays == [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    assert not endpoint_spec.spec_installed()


@pytest.mark.parametrize("close", ["</think>", "</thinking>"])
def test_reasoning_left_in_the_content_as_a_think_block_counts(serve, close):
    """The served reasoner sometimes leaves its thought in the content, ahead
    of the JSON, with the reasoning field empty; the structured calls read
    the object after it (``structured_json``), and so does the probe."""
    def reply(body: dict) -> dict:
        if body["reasoning_effort"] == "none":
            return {"role": "assistant", "content": '{"answer": 30}', "reasoning_content": ""}
        return {"role": "assistant", "content": f'<think>eight legs each{close}\n{{"answer": 30}}',
                "reasoning_content": ""}

    serve.script["probe"] = reply
    endpoint_spec.discover_and_install()
    assert endpoint_spec.spec_installed()


def test_an_empty_think_block_is_no_reasoning(serve):
    serve.script["probe"] = lambda body: {"role": "assistant", "content": '<think> </think>{"answer": 30}'}
    with pytest.raises(EndpointDiscoveryError, match="reasoning_content"):
        endpoint_spec.discover_and_install()


def test_a_think_block_at_effort_none_is_reasoning(serve):
    serve.script["probe"] = lambda body: {"role": "assistant",
                                          "content": '<think>legs</think>{"answer": 30}'}
    with pytest.raises(EndpointDiscoveryError, match="ignores the per-request reasoning_effort"):
        endpoint_spec.discover_and_install()


@pytest.mark.parametrize("refused_at", ["0.99", "none"])
def test_a_probe_the_serve_refuses_names_the_effort_and_the_status(serve, refused_at):
    def reply(body: dict):
        return 400 if body["reasoning_effort"] == refused_at else serve.probe(body)

    serve.script["probe"] = reply
    with pytest.raises(EndpointDiscoveryError) as refused:
        endpoint_spec.discover_and_install()
    message = str(refused.value)
    assert f"refused the probe at reasoning_effort={refused_at} (HTTP 400: " in message
    assert "scripted 400" in message and "unreachable" not in message


def test_the_no_reasoning_refusal_names_every_place_reasoning_may_arrive(serve):
    serve.script["probe"] = lambda body: {"role": "assistant", "content": '{"answer": 30}'}
    with pytest.raises(EndpointDiscoveryError) as refused:
        endpoint_spec.discover_and_install()
    message = str(refused.value)
    assert all(place in message for place in (
        "message.reasoning_content", "message.reasoning,", "leading think block"))


def test_prose_after_the_object_is_accepted(serve):
    def reply(body: dict) -> dict:
        if body["reasoning_effort"] == "none":
            return {"role": "assistant", "content": '{"answer": 30} done'}
        return {"role": "assistant", "content": '<think>3 * 8 + 6</think>\n {"answer": 30}\nThirty.'}

    serve.script["probe"] = reply
    endpoint_spec.discover_and_install()
    assert endpoint_spec.spec_installed()


@pytest.mark.parametrize("raw", ["0", "-5", "30m", "nan"])
def test_a_bad_reasoner_timeout_reads_as_itself(serve, monkeypatch, raw):
    monkeypatch.setenv("SEARCH_REASONER_TIMEOUT_S", raw)
    with pytest.raises(EndpointDiscoveryError) as refused:
        endpoint_spec.discover_and_install()
    message = str(refused.value)
    assert f"SEARCH_REASONER_TIMEOUT_S={raw!r} is not a positive number of seconds" in message
    assert "non-JSON" not in message and serve.roles() == []


QWEN = "qwen38-flash-next-nvfp4"


def _qwen_template(body: dict):
    """Qwen3.8-Flash-Next's chat template behind a qwen3 reasoning parser:
    with thinking on it raises (a 400) on an effort but xhigh (its
    default), medium and low; with thinking off it does not think."""
    if body["chat_template_kwargs"].get("enable_thinking") is False:
        return {"role": "assistant", "content": '{"answer": 30}', "reasoning_content": ""}
    if body.get("reasoning_effort", "xhigh") not in ("xhigh", "medium", "low"):
        return 400
    return answer({"answer": 30})


@pytest.fixture
def qwen_serve(serve, monkeypatch):
    """The scripted serve, serving Qwen3.8-Flash-Next under its id."""
    import tests.wire

    monkeypatch.setattr(tests.wire, "MODEL_ID", QWEN)
    serve.script["probe"] = _qwen_template
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "xhigh")
    return serve


def test_a_qwen_serve_reasons_at_xhigh_and_not_with_thinking_off(qwen_serve):
    spec = endpoint_spec.discover_and_install()
    assert spec.model_id == QWEN
    on, off = qwen_serve.bodies("probe")
    assert on["reasoning_effort"] == "xhigh"
    assert on["chat_template_kwargs"] == {"enable_thinking": True}
    assert (on["top_p"], on["top_k"]) == (0.95, 20)
    assert off["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in off


def test_a_qwen_arms_own_effort_is_sent_once_more(qwen_serve, monkeypatch):
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "medium")
    endpoint_spec.discover_and_install()
    assert [p.get("reasoning_effort") for p in qwen_serve.bodies("probe")] == ["xhigh", None, "medium"]


@pytest.mark.parametrize("arm_effort", ["0.99", "high", "max"])
def test_an_effort_qwen_does_not_take_is_refused_before_any_probe(qwen_serve, monkeypatch, arm_effort):
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", arm_effort)
    with pytest.raises(EndpointDiscoveryError, match=f"reasoning_effort={arm_effort} ") as refused:
        endpoint_spec.discover_and_install()
    assert "low|medium|xhigh" in str(refused.value) and QWEN in str(refused.value)
    assert qwen_serve.bodies("probe") == []
    assert not endpoint_spec.spec_installed()


def test_a_qwen_serve_that_thinks_with_thinking_off_is_refused(qwen_serve):
    qwen_serve.script["probe"] = lambda body: answer({"answer": 30})
    with pytest.raises(EndpointDiscoveryError, match="ignores the per-request chat_template_kwargs"):
        endpoint_spec.discover_and_install()
    assert not endpoint_spec.spec_installed()


GEMMA = "gemma4-26b-a4b-nvfp4"


def _gemma_template(body: dict):
    """Gemma 4's chat template behind a gemma4 reasoning parser: it reads
    enable_thinking alone (a think token in the system turn, else an empty
    thought channel) and no effort."""
    if body["chat_template_kwargs"].get("enable_thinking") is False:
        return {"role": "assistant", "content": '{"answer": 30}', "reasoning_content": ""}
    return answer({"answer": 30})


@pytest.fixture
def gemma_serve(serve, monkeypatch):
    """The scripted serve, serving Gemma 4 26B-A4B under its id."""
    import tests.wire

    monkeypatch.setattr(tests.wire, "MODEL_ID", GEMMA)
    serve.script["probe"] = _gemma_template
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "high")
    return serve


def test_a_gemma_serve_reasons_at_high_and_not_with_thinking_off(gemma_serve):
    spec = endpoint_spec.discover_and_install()
    assert spec.model_id == GEMMA
    on, off = gemma_serve.bodies("probe")
    assert on["reasoning_effort"] == "high"
    assert on["chat_template_kwargs"] == {"enable_thinking": True}
    assert (on["top_p"], on["top_k"], on["presence_penalty"]) == (0.95, 64, 0.5)
    assert off["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in off
    assert off["presence_penalty"] == 0.5


@pytest.mark.parametrize("arm_effort", ["0.99", "low", "medium", "xhigh", "max"])
def test_an_effort_gemma_does_not_take_is_refused_before_any_probe(gemma_serve, monkeypatch, arm_effort):
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", arm_effort)
    with pytest.raises(EndpointDiscoveryError, match=f"reasoning_effort={arm_effort} ") as refused:
        endpoint_spec.discover_and_install()
    assert "takes high, or none" in str(refused.value) and GEMMA in str(refused.value)
    assert gemma_serve.bodies("probe") == []
    assert not endpoint_spec.spec_installed()


def test_a_gemma_serve_that_thinks_with_thinking_off_is_refused(gemma_serve):
    gemma_serve.script["probe"] = lambda body: answer({"answer": 30})
    with pytest.raises(EndpointDiscoveryError, match="ignores the per-request chat_template_kwargs"):
        endpoint_spec.discover_and_install()
    assert not endpoint_spec.spec_installed()
