"""Every LLM response's usage lands under the workdir its call started in,
and a read with clear=True hands the episode its total exactly once."""


from worlds.llm import http as llm_http


def test_usage_sums_per_workdir(monkeypatch):
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", "/tmp/ep-a")
    llm_http.episode_usage(clear=True)
    llm_http._account_usage({"usage": {"prompt_tokens": 100, "completion_tokens": 7}}, "/tmp/ep-a")
    llm_http._account_usage({"usage": {"prompt_tokens": 50, "completion_tokens": 3}}, "/tmp/ep-a")
    llm_http._account_usage({"choices": []}, "/tmp/ep-a")  # no usage block: counted as nothing
    llm_http._account_usage({"usage": {"prompt_tokens": 1, "completion_tokens": 1}}, "/tmp/ep-b")
    assert llm_http.episode_usage("/tmp/ep-a") == {
        "requests": 2, "prompt_tokens": 150, "completion_tokens": 10, "cancelled": 0, "timed_out": 0,
        "transport_retries": 0, "transport_failures": 0,
    }
    assert llm_http.episode_usage("/tmp/ep-a", clear=True)["requests"] == 2
    assert llm_http.episode_usage("/tmp/ep-a")["requests"] == 0
    assert llm_http.episode_usage("/tmp/ep-b")["prompt_tokens"] == 1
