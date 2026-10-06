"""A mission that flies is a mission that is recorded.

The flight log's destination is DERIVED from the mission's own workdir:
every caller that sets ``SEARCH_COMPILE_WORKDIR`` is recorded whether it
asked to be or not, and no environment variable turns it off. The one
un-recorded case, a bare transport with no workdir, says so once.

These tests drive ``_chat_completions_raw`` itself against a mocked
endpoint, so what they pin is the call every reasoner, examiner, judge and
compactor request goes through, not a helper beside it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import httpx
import pytest

from worlds.llm import http as llm_http
from worlds.llm.vlm import build_image_part
from worlds.bench.paths import REPO_ROOT

JPEG = b"\xff\xd8\xff\xe0 exactly these bytes"
RESPONSE = {
    "id": "chatcmpl-1",
    "choices": [{
        "index": 0,
        "finish_reason": "stop",
        "message": {"role": "assistant", "content": "the tower"},
    }],
    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
}


@pytest.fixture(autouse=True)
def _quiet_the_once_per_process_warning(monkeypatch):
    """The no-workdir warning is said once per process; reset it per test
    so each case exercises the branch rather than the first one winning."""
    monkeypatch.setattr(llm_http, "_WARNED_NO_WORKDIR", False)


def _serve(monkeypatch, status: int = 200, body: dict = RESPONSE) -> list[dict]:
    """Stand a mocked chat-completions endpoint under ``httpx.Client``.

    Returns the list the handler appends each received wire body to."""
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(status, json=body)

    real_client = httpx.Client
    monkeypatch.setattr(
        llm_http.httpx, "Client",
        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
    )
    return seen


def _records(workdir: Path) -> list[dict]:
    text = (workdir / "flight" / "llm" / "transcript.jsonl").read_text()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _call(**kwargs):
    return llm_http._chat_completions_raw(
        "http://reasoner.invalid/v1", None, max_retries=0, **kwargs)


def test_a_workdir_is_all_it_takes_to_be_recorded(monkeypatch, tmp_path):
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    assert llm_http._resolved_flight_log_dir(llm_http._request_workdir()) == tmp_path / "flight" / "llm"


def test_the_workdir_is_expanded_like_any_other_path(monkeypatch):
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", "~/runs/ep0")
    resolved = llm_http._resolved_flight_log_dir(llm_http._request_workdir())
    assert "~" not in str(resolved)
    assert resolved == Path(os.path.expanduser("~/runs/ep0")) / "flight" / "llm"


def test_no_environment_variable_switches_recording_off(monkeypatch, tmp_path):
    """The vacuity floor: a switch-shaped variable, set to anything, must
    not change where or whether the mission is recorded."""
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    expected = tmp_path / "flight" / "llm"
    for name in ("SEARCH_LLM_FLIGHT_LOG", "SEARCH_LLM_FLIGHT_LOG_DISABLE",
                 "SEARCH_LLM_NO_FLIGHT_LOG", "SEARCH_LLM_FLIGHT_LOG_OFF"):
        for value in ("", "0", "off", "/dev/null", str(tmp_path / "elsewhere")):
            monkeypatch.setenv(name, value)
            assert llm_http._resolved_flight_log_dir(llm_http._request_workdir()) == expected


def test_a_call_under_a_workdir_leaves_its_request_and_response(
    monkeypatch, tmp_path
):
    """One call, the examiner's shape: a vision part, a subagent tag. The
    wire body keeps the image and drops the tags; the transcript keeps the
    tags and drops the image to a sha ref; the response record carries the
    choice the caller was handed."""
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    seen = _serve(monkeypatch)
    messages = [
        {"role": "system", "content": "You grade."},
        {"role": "user", "content": [
            {"type": "text", "text": "Is the tower in view?"},
            build_image_part(JPEG),
        ]},
    ]
    resp = _call(
        model="qwen", messages=messages, temperature=0.6,
        transport_kind="examiner", transport_subagent_id="0",
    )
    assert resp.choices[0].message.content == "the tower"

    # The wire saw the image and none of the attribution tags.
    (wire,) = seen
    assert wire["messages"][1]["content"][1]["type"] == "image_url"
    assert not [k for k in wire if k.startswith("transport_")]

    recs = _records(tmp_path)
    assert [r["kind"] for r in recs] == ["params", "request", "response"]
    params, request, response = recs
    assert params["params"] == {"model": "qwen", "temperature": 0.6}
    assert request["params_sha"] == params["sha"]
    assert request["transport"] == {"kind": "examiner", "subagent_id": "0"}
    assert request["n_prefix"] == 0 and request["n_messages"] == 2
    part = request["new_messages"][1]["content"][1]
    assert part["type"] == "image_ref"
    assert part["sha256"] == hashlib.sha256(JPEG).hexdigest()
    assert part["bytes"] == len(JPEG)
    assert "data:image" not in (tmp_path / "flight/llm/transcript.jsonl").read_text()
    assert response["request_id"] == request["request_id"]
    assert response["response"]["choices"][0]["message"]["content"] == "the tower"
    assert isinstance(response["ts"], float)


def test_the_request_lands_before_the_post_so_a_failed_call_stays_pending(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    _serve(monkeypatch, status=500, body={"error": "boom"})
    with pytest.raises(httpx.HTTPStatusError):
        _call(model="qwen", messages=[{"role": "user", "content": "a"}])
    assert [r["kind"] for r in _records(tmp_path)] == ["params", "request"]


def test_no_workdir_records_nothing_and_says_so_once(
    monkeypatch, tmp_path, caplog
):
    """No workdir means no mission, a bare transport rather than a flight.
    That is the one un-recorded case, and it is audible rather than silent,
    because 'no mission is running' and 'a mission is running unrecorded'
    are the two readings of an empty transcript."""
    monkeypatch.delenv("SEARCH_COMPILE_WORKDIR", raising=False)
    monkeypatch.chdir(tmp_path)
    _serve(monkeypatch)
    with caplog.at_level("WARNING", logger=llm_http.log.name):
        for _ in range(3):
            _call(model="qwen", messages=[{"role": "user", "content": "a"}])
    assert not list(tmp_path.iterdir())
    assert caplog.text.count("NOTHING is recording") == 1


def test_every_runner_sets_the_one_workdir_the_log_derives_from():
    """Derived, so it fails open; the floor pins the two runners by name."""
    root = REPO_ROOT
    setters = []
    for path in root.rglob("*.py"):
        if set(path.parts) & {"output", "__pycache__", ".claude", "node_modules"}:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if re.search(r'os\.environ\["SEARCH_COMPILE_WORKDIR"\]\s*=', text):
            setters.append(str(path.relative_to(root)))
    assert "benchmarks/citynav/run_benchmark/episode_runner.py" in setters, setters
    assert "benchmarks/flight/harness.py" in setters, setters
