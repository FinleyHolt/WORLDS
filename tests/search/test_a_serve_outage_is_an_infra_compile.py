"""A compile every Reasoner lost to the serve is the infrastructure's, not a zero.

When no Reasoner survives the compile and at least one was lost to the
transport (after the transport's own retries), the compile raises
``CompileInfraError`` and the runner re-queues the episode: four Reasoners lost to the serve and a fifth failing on its own
output is an outage, not a scored ``no_plans`` zero. Only a compile whose
every Reasoner failed on its own output stays a scored outcome, and one that
keeps a Reasoner names on its result how many the serve cost it.
"""

from __future__ import annotations

import socket

import httpx
import pytest

import worlds.search.reasoning.compiler as compiler_mod
import worlds.search.reasoning.errors as errors_mod
from worlds.llm import http as llm_http
from worlds.search.protocol import CompilerInput, RobotPose
from worlds.search.reasoning.compiler import WorldsCompiler
from worlds.search.reasoning.errors import CompileInfraError, is_infra_fault
from worlds.search.reasoning.interpret import InterpretOutput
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
    llm_http.chat_completions_raw(url, None, timeout=60.0, model="m",
                                  messages=[{"role": "user", "content": "a"}])


def _input() -> CompilerInput:
    return CompilerInput(
        mission={"instruction": "the red car"}, grid_shape=(10, 10), start_altitude_m=120.0, features={},
        tile_name="citynav::birmingham_block_1",
        graph=ObjectGraph(nodes={}, edges={}, cell_size_m=2.0),
        robot_pose=RobotPose(x=5.0, y=5.0, z=120.0, yaw_deg=0.0),
        tile_origin_xy=(0.0, 0.0), ortho_ground_z_m=0.0, cell_size_m=2.0, step_idx=0,
    )


def _compiler(url: str, workdir, n: int = 3) -> WorldsCompiler:
    compiler = WorldsCompiler(model="m", vllm_url=url, api_key="x", launch_l=n)
    compiler.workdir = workdir
    return compiler


def test_every_interpreting_reasoner_losing_the_serve_raises_infra(monkeypatch, closed_port_url, tmp_path):
    def interpret(**kw):
        _post(kw["vllm_url"])

    monkeypatch.setattr(compiler_mod, "run_interpret", interpret)
    with pytest.raises(CompileInfraError) as caught:
        _compiler(closed_port_url, tmp_path).compile(_input())
    assert isinstance(caught.value.__cause__, httpx.ConnectError)
    assert is_infra_fault(caught.value)


def test_every_grounding_reasoner_losing_the_serve_raises_infra(monkeypatch, closed_port_url, tmp_path):
    monkeypatch.setattr(
        compiler_mod, "run_interpret",
        lambda **kw: InterpretOutput(plan=dict(_PLAN), reasoner=None),
    )
    monkeypatch.setattr(compiler_mod, "run_ground_and_ask", lambda interpreted, **kw: _post(closed_port_url))
    with pytest.raises(CompileInfraError) as caught:
        _compiler(closed_port_url, tmp_path).compile(_input())
    assert "lost the serve" in str(caught.value)


def test_a_reasoner_dropped_on_the_transport_carries_its_fault(monkeypatch, closed_port_url):
    """Ground retries a transport error itself before dropping the Reasoner;
    the drop names the fault so the compiler can class the outage."""

    class _Unreachable:
        messages: list = []
        cancel_event = None

        def append_user(self, content):
            self.messages.append({"role": "user", "content": content})

        def step_tools(self, tools):
            _post(closed_port_url)

    monkeypatch.setattr(errors_mod.time, "sleep", lambda s: None)  # Ground's back-off
    record, fault = compiler_mod.run_ground_and_ask(
        InterpretOutput(plan=dict(_PLAN), reasoner=_Unreachable()),
        ctx=None, reasoner_id=0, examiner_enabled=True,
    )
    assert record["dropped"] and is_infra_fault(fault)
    assert isinstance(fault.__cause__, httpx.ConnectError)


def test_no_reasoner_surviving_interpret_is_infra_once_any_lost_the_serve(monkeypatch, closed_port_url, tmp_path):
    def interpret(**kw):
        if kw["reasoner_index"] == 0:
            raise ValueError("reasoner structured step produced non-JSON")
        _post(kw["vllm_url"])

    monkeypatch.setattr(compiler_mod, "run_interpret", interpret)
    with pytest.raises(CompileInfraError) as caught:
        _compiler(closed_port_url, tmp_path).compile(_input())
    assert "2 of 3" in str(caught.value)


def test_no_reasoner_surviving_ground_and_ask_is_infra_once_any_lost_the_serve(monkeypatch, closed_port_url, tmp_path):
    monkeypatch.setattr(
        compiler_mod, "run_interpret",
        lambda **kw: InterpretOutput(plan=dict(_PLAN), reasoner=None),
    )
    calls: list[int] = []

    def ground_and_ask(interpreted, *, reasoner_id, **kw):
        calls.append(reasoner_id)
        if reasoner_id == 0:
            _post(closed_port_url)
        raise ValueError("the tour plan never parsed")

    monkeypatch.setattr(compiler_mod, "run_ground_and_ask", ground_and_ask)
    with pytest.raises(CompileInfraError) as caught:
        _compiler(closed_port_url, tmp_path).compile(_input())
    assert sorted(calls) == [0, 1, 2]
    assert "1 of 3" in str(caught.value)


def test_a_compile_every_reasoner_failed_on_its_own_output_stays_scored(monkeypatch, closed_port_url, tmp_path):
    def interpret(**kw):
        raise ValueError("reasoner structured step produced non-JSON")

    monkeypatch.setattr(compiler_mod, "run_interpret", interpret)
    result = _compiler(closed_port_url, tmp_path).compile(_input())
    assert result["error_kind"] == "interpret_all_failed"
    assert result["ensemble"]["launch_l"] == 3


def test_a_compile_whose_every_plan_is_broken_says_so_and_how_many_launched(monkeypatch, closed_port_url, tmp_path):
    """The abort a pre-flight gate reads names its kind (the empty tour every
    broken plan leaves) and the Reasoners the compile launched, which its log
    line reports."""
    monkeypatch.setattr(
        compiler_mod, "run_interpret",
        lambda **kw: InterpretOutput(plan=dict(_PLAN), reasoner=None),
    )

    def ground_and_ask(interpreted, *, reasoner_id, **kw):
        raise ValueError("the tour plan never parsed")

    monkeypatch.setattr(compiler_mod, "run_ground_and_ask", ground_and_ask)
    result = _compiler(closed_port_url, tmp_path).compile(_input())
    assert (result["error_kind"], result["ensemble"]["launch_l"]) == ("no_resolvable_observation", 3)
    assert result["ensemble"]["alive_rids"] == []
    assert "reason" not in result


def test_a_follow_on_turn_counts_its_losses_against_the_reasoners_it_rearmed(monkeypatch, closed_port_url, tmp_path):
    """A follow-on turn re-arms only the live Reasoners, so its infra error
    counts the lost against those, not against L."""
    monkeypatch.setattr(compiler_mod, "run_ground_and_ask", lambda interpreted, **kw: _post(closed_port_url))
    with pytest.raises(CompileInfraError, match="3 of 3 lost the serve"):
        _compiler(closed_port_url, tmp_path, n=5).compile(
            _input(), reuse_reasoners={0: object(), 2: object(), 4: object()},
            reuse_plans={r: dict(_PLAN) for r in (0, 2, 4)}, delta_intel="revised", sam_concept_union=["car"],
        )
