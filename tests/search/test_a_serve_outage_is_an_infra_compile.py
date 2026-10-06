"""A compile every Reasoner lost to the serve is the infrastructure's, not a zero.

Each Reasoner's transport failure is caught per Reasoner, so an outage once
became ``interpret_all_failed``: an empty tour and a scored pre-flight abort.
When every launched Reasoner fails on the transport (after the transport's
own retries), the compile raises ``CompileInfraError(serve_unreachable)``
and the runner re-queues the episode; a Reasoner that failed on its own
output keeps the compile a scored outcome.
"""

from __future__ import annotations

import socket

import httpx
import pytest

import worlds.search.reasoning.compiler as compiler_mod
import worlds.search.reasoning.errors as errors_mod
import worlds.search.reasoning.reasoner_loop as loop_mod
from worlds.llm import http as llm_http
from worlds.search.protocol import CompilerInput, RobotPose
from worlds.search.reasoning.compiler import WorldsCompiler
from worlds.search.reasoning.errors import CompileInfraError, is_infra_fault
from worlds.search.reasoning.reasoner_loop import InterpretOutput
from worlds.sws.graph.model import ObjectGraph

_PLAN = {"target_noun": "car", "sam_concepts": ["car"], "anchors": []}


@pytest.fixture
def closed_port_url(monkeypatch):
    """A local URL nothing listens on; the transport's backoff is skipped."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    monkeypatch.setattr(llm_http, "_back_off", lambda delay_s, cancel_event: None)
    monkeypatch.delenv("SEARCH_KEEP_M", raising=False)
    monkeypatch.delenv("SEARCH_COMPILE_WORKDIR", raising=False)
    return f"http://127.0.0.1:{port}/v1"


def _post(url: str) -> None:
    llm_http.chat_completions_raw(url, None, model="m", messages=[{"role": "user", "content": "a"}])


def _input() -> CompilerInput:
    return CompilerInput(
        mission={"instruction": "the red car"}, scene=[], grid_shape=(10, 10), features={},
        tile_name="citynav::birmingham_block_1",
        graph=ObjectGraph(nodes={}, edges={}, cell_size_m=2.0),
        robot_pose=RobotPose(x=5.0, y=5.0, z=120.0, yaw_deg=0.0, timestamp=0.0),
        tile_origin_xy=(0.0, 0.0), cell_size_m=2.0, step_idx=0,
    )


def _compiler(url: str, n: int = 3) -> WorldsCompiler:
    return WorldsCompiler(model="m", vllm_url=url, api_key="x", launch_l=n)


def test_every_interpreting_reasoner_losing_the_serve_raises_infra(monkeypatch, closed_port_url):
    def interpret(**kw):
        _post(kw["vllm_url"])

    monkeypatch.setattr(compiler_mod, "run_interpret", interpret)
    with pytest.raises(CompileInfraError) as caught:
        _compiler(closed_port_url).compile(_input())
    assert caught.value.cause_tag == "serve_unreachable"
    assert isinstance(caught.value.__cause__, httpx.ConnectError)
    assert is_infra_fault(caught.value)


def test_every_grounding_reasoner_losing_the_serve_raises_infra(monkeypatch, closed_port_url):
    monkeypatch.setattr(
        compiler_mod, "run_interpret",
        lambda **kw: InterpretOutput(plan=dict(_PLAN), reasoner=None, instruction=kw["instruction"]),
    )
    monkeypatch.setattr(compiler_mod, "run_ground_and_ask", lambda interpreted, **kw: _post(closed_port_url))
    with pytest.raises(CompileInfraError) as caught:
        _compiler(closed_port_url).compile(_input())
    assert caught.value.cause_tag == "serve_unreachable"


def test_a_reasoner_dropped_on_the_transport_carries_its_fault(monkeypatch, closed_port_url):
    """Ground retries a transport error itself before dropping the Reasoner;
    the drop names the fault so the compiler can class the outage."""

    class _Unreachable:
        messages: list = []
        cancel_event = None

        def append_user(self, content):
            self.messages.append({"role": "user", "content": content})

        def step_tools(self, tools, tool_choice):
            _post(closed_port_url)

    monkeypatch.setattr(errors_mod.time, "sleep", lambda s: None)  # Ground's back-off
    out = loop_mod.run_ground_and_ask(
        InterpretOutput(plan=dict(_PLAN), reasoner=_Unreachable(), instruction="the red car"),
        ctx=None, reasoner_id=0,
    )
    fault = out["infra_fault"]
    assert out["dropped"] and is_infra_fault(fault)
    assert isinstance(fault.__cause__, httpx.ConnectError)


def test_a_reasoner_that_failed_on_its_own_output_keeps_the_compile_scored(monkeypatch, closed_port_url):
    def interpret(**kw):
        if kw["reasoner_index"] == 0:
            raise ValueError("reasoner structured step produced non-JSON")
        _post(kw["vllm_url"])

    monkeypatch.setattr(compiler_mod, "run_interpret", interpret)
    result = _compiler(closed_port_url).compile(_input())
    assert result["error_kind"] == "interpret_all_failed"
