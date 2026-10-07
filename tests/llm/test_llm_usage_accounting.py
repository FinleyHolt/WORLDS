"""Every LLM response's usage lands under the workdir its call started in,
and a read with clear=True hands the episode its total exactly once. The
prompt tokens the serve read from its prefix cache
(``usage.prompt_tokens_details.cached_tokens``) are summed beside the
prompt tokens, so a run's cache hit rate can be read off its rows; an
episode whose serve reports no cache carries no ``cached_tokens``, and reads
n/a."""

import httpx

from worlds.llm import http as llm_http


def test_usage_sums_per_workdir(monkeypatch):
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", "/tmp/ep-a")
    llm_http.episode_usage(clear=True)
    llm_http._account_usage({"usage": {"prompt_tokens": 100, "completion_tokens": 7}}, "/tmp/ep-a")
    llm_http._account_usage({"usage": {"prompt_tokens": 50, "completion_tokens": 3}}, "/tmp/ep-a")
    llm_http._account_usage({"choices": []}, "/tmp/ep-a")  # no usage block: counted as nothing
    llm_http._account_usage({"usage": {"prompt_tokens": 1, "completion_tokens": 1}}, "/tmp/ep-b")
    assert llm_http.episode_usage("/tmp/ep-a") == {
        "requests": 2, "prompt_tokens": 150, "completion_tokens": 10,
        "cancelled": 0, "timed_out": 0, "transport_retries": 0, "transport_failures": 0,
    }
    assert llm_http.episode_usage("/tmp/ep-a", clear=True)["requests"] == 2
    assert llm_http.episode_usage("/tmp/ep-a")["requests"] == 0
    assert llm_http.episode_usage("/tmp/ep-b")["prompt_tokens"] == 1


def test_the_cached_prompt_tokens_sum_what_the_wire_reports(monkeypatch, tmp_path):
    usages = iter([
        {"prompt_tokens": 9000, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 8192}},
        {"prompt_tokens": 9100, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 8960}},
        {"prompt_tokens": 300, "completion_tokens": 5, "prompt_tokens_details": None},
        {"prompt_tokens": 200, "completion_tokens": 5},
    ])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"index": 0, "message": {"content": "ok"}}],
                                         "usage": next(usages)})

    real_client = httpx.Client
    monkeypatch.setattr(llm_http.httpx, "Client",
                        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    for _ in range(4):
        llm_http.chat_completions_raw("http://serve.invalid/v1", None, timeout=60.0, model="m",
                                      messages=[{"role": "user", "content": "a"}])
    usage = llm_http.episode_usage(str(tmp_path), clear=True)
    assert (usage["requests"], usage["prompt_tokens"], usage["cached_tokens"]) == (4, 18600, 17152)


def test_a_serve_without_cache_reporting_carries_no_cached_count():
    llm_http.episode_usage("/tmp/ep-nocache", clear=True)
    llm_http._account_usage({"usage": {"prompt_tokens": 1000, "completion_tokens": 5}}, "/tmp/ep-nocache")
    llm_http._account_usage({"usage": {"prompt_tokens": 10, "completion_tokens": 1,
                                       "prompt_tokens_details": None}}, "/tmp/ep-nocache")
    usage = llm_http.episode_usage("/tmp/ep-nocache", clear=True)
    assert usage["requests"] == 2 and "cached_tokens" not in usage
    llm_http._account_usage({"usage": {"prompt_tokens": 10, "completion_tokens": 1,
                                       "prompt_tokens_details": {}}}, "/tmp/ep-nocache")
    assert llm_http.episode_usage("/tmp/ep-nocache", clear=True)["cached_tokens"] == 0
