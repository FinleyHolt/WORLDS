"""The transport builds no TLS context per call, and keeps no record of an episode past it.

Building an ``httpx.Client`` with httpx's default verification loads the CA
bundle into a new ``ssl.SSLContext``, about 40 ms of CPU on every attempt of
every call. The transport builds that context once, as httpx builds it, and
hands it to every client. The flight log's write-time bookkeeping (each
thread's last message digests, the params already written) is keyed by the
episode's workdir; clearing an episode's usage releases it, so a worker
flying hundreds of episodes does not carry them all.
"""

from __future__ import annotations

import ssl

import pytest

from tests.wire import ScriptedServe
from worlds.llm import http as llm_http


@pytest.fixture
def serve():
    chat = ScriptedServe()
    yield chat
    chat.close()


def _call(url: str, thread: str = "reasoner") -> None:
    llm_http.chat_completions_raw(
        url, None, timeout=60.0, max_retries=0, model="m", transport_kind=thread,
        messages=[{"role": "user", "content": "summarize"}],
        chat_template_kwargs={"enable_thinking": False},
    )


def test_every_attempt_reuses_one_tls_context(serve, monkeypatch):
    _call(serve.url)
    built = []
    create = ssl.create_default_context

    def counted(*args, **kwargs):
        built.append(args or kwargs)
        return create(*args, **kwargs)

    monkeypatch.setattr(ssl, "create_default_context", counted)
    for _ in range(3):
        _call(serve.url)
    assert built == []
    assert serve.roles() == ["compact"] * 4


def test_clearing_an_episodes_usage_releases_its_flight_records(serve, tmp_path, monkeypatch):
    episodes = [tmp_path / "a", tmp_path / "b"]
    for workdir in episodes:
        monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(workdir))
        _call(serve.url, "reasoner")
        _call(serve.url, "judge")
    flight = [str(w / "flight" / "llm") for w in episodes]

    def held(directory: str) -> bool:
        return (directory in llm_http._FLIGHT_PARAMS_SEEN
                or any(key[0] == directory for key in llm_http._FLIGHT_THREAD_DIGESTS))

    assert all(held(d) for d in flight)
    assert llm_http.episode_usage(str(episodes[0]), clear=True)["requests"] == 2
    assert not held(flight[0]) and held(flight[1])
    assert llm_http.episode_usage(str(episodes[1]))["requests"] == 2
    assert held(flight[1])
    llm_http.episode_usage(str(episodes[1]), clear=True)
    assert not held(flight[1])
