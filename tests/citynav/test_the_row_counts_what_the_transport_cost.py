"""The row counts the failures the episode survived without scoring them.

A SAHI tile the segmenter could not answer leaves that tile's objects out of
the frame, and a Reasoner round its retries could not carry through the
serve's weather ends without a ranking; neither stops the episode, so each
is counted on the row (``metrics.sam_tiles_failed``,
``metrics.stop_rounds_lost_to_transport``) where a reader can see what a
flaky serve cost. A lost round is the one the round's reply says was lost
(``CarryOnReply.lost_to_transport``), whatever its free-text note reads.
A transport failure the round rides out spends none of its tool turns: two
hiccups once left every Reasoner capped with no evidence at the stop while
nothing on the row said why. Vacuity floor: one round really is lost and
three tiles really failed, and the row is the episode's scored one.
"""

from __future__ import annotations

import json
import threading
from collections import Counter
from types import SimpleNamespace

import httpx
import pytest

import worlds.search.reasoning.reasoner_loop as reasoner_loop
import worlds.search.reasoning.stop_round as stop_round
from benchmarks.citynav.run import episode_runner
from worlds.search import SearchLoop
import worlds.llm.http as http
from benchmarks.citynav.analysis import rows as _rows
from tests.wire import _since_last_user, _tool_call
from worlds.search.reasoning.reasoner_agent import Reasoner
from worlds.search.reasoning.reasoner_loop import CarryOnReply

def test_the_row_counts_lost_rounds_and_failed_tiles(
    tmp_path, monkeypatch, stub_block, replay_cfg, write_tour, citynav_row,
):
    workdir = write_tour(tmp_path / "citynav_20260101_000000_ep", [(0.0, 60.0)])
    stub_block(sahi_tiles_failed=3)

    def _compiled(self, **_kw):
        self.state.last_intel_text = "the red car"
        self.state.reasoner_alive_rids = {0}
        self.state.reasoners = {0: Reasoner(vllm_url="", model="m")}

    monkeypatch.setattr(SearchLoop, "update_compile", _compiled)
    monkeypatch.setattr(SearchLoop, "judge_tour_end", lambda self, **kw: None)
    monkeypatch.setattr(reasoner_loop, "advance_reasoner_one_round",
                        lambda **_kw: CarryOnReply(note="the serve stopped answering",
                                                   lost_to_transport=True))
    replay_cfg.perception_resume_mask_cache = False
    row, infra = episode_runner.run_episode(
        citynav_row(), replay_cfg, {"birmingham_block_1": [{}]}, SimpleNamespace(workdir=None),
        tmp_path, workdir=workdir,
    )
    assert infra is None and row["status"] == "ok"
    assert row["metrics"]["sam_tiles_failed"] == 3
    assert row["metrics"]["stop_rounds_lost_to_transport"] == 1


class _Unreachable:
    """A Reasoner whose serve refuses every connection."""

    def __init__(self) -> None:
        self.messages: list[dict] = []

    def append_user(self, content) -> None:
        self.messages.append({"role": "user", "content": content})

    def step_tools(self, tools, tool_choice):
        raise httpx.ConnectError("connection refused")


class _Unmoved(_Unreachable):
    """A Reasoner that answers and chooses to carry on."""

    def step_tools(self, tools, tool_choice):
        return {"kind": "text", "content": "nothing here moves my ranking"}


def test_only_a_round_the_transport_ended_says_it_was_lost(monkeypatch):
    monkeypatch.setattr(stop_round.time, "sleep", lambda _s: None)
    lost = reasoner_loop.advance_reasoner_one_round(
        reasoner=_Unreachable(), user_message="packet", ctx=None, rid_tag="r0",
    )
    kept = reasoner_loop.advance_reasoner_one_round(
        reasoner=_Unmoved(), user_message="packet", ctx=None, rid_tag="r0",
    )
    assert (lost.kind, lost.lost_to_transport) == ("carry_on", True)
    assert (kept.kind, kept.lost_to_transport) == ("carry_on", False)


class _Flaky(_Unreachable):
    """A Reasoner whose serve drops ``drops`` calls before answering; it
    looks ``lookups`` things up, then ranks."""

    def __init__(self, *, drops: int, lookups: int, fault=None) -> None:
        super().__init__()
        self.drops, self.lookups, self.calls = drops, lookups, 0
        self.fault = fault or httpx.ConnectError("connection refused")

    def step_tools(self, tools, tool_choice):
        self.calls += 1
        if self.drops:
            self.drops -= 1
            raise self.fault
        if self.lookups:
            self.lookups -= 1
            return {"kind": "tool_call", "tool_calls": [], "raw_message": {}}
        return {"kind": "text", "content": "ranked"}


def test_a_ridden_out_transport_failure_spends_no_tool_turn(monkeypatch):
    monkeypatch.setattr(stop_round.time, "sleep", lambda _s: None)
    monkeypatch.setattr(stop_round, "dispatch_tool_calls", lambda *a, **k: None)
    reasoner = _Flaky(drops=5, lookups=5)
    reply = reasoner_loop.advance_reasoner_one_round(
        reasoner=reasoner, user_message="packet", ctx=None, rid_tag="r0", max_tool_turns=6,
    )
    assert (reply.kind, reply.note, reply.lost_to_transport) == ("carry_on", "ranked", False)
    assert reasoner.calls == 11


def test_a_reply_the_model_got_wrong_still_spends_its_turn(monkeypatch):
    """Only the serve's weather is free: a reply that does not parse is the
    model's own turn, and a round of them ends capped, never 'lost to the
    transport'."""
    monkeypatch.setattr(stop_round.time, "sleep", lambda _s: None)
    reasoner = _Flaky(drops=100, lookups=0, fault=ValueError("tool arguments are not JSON"))
    reply = reasoner_loop.advance_reasoner_one_round(
        reasoner=reasoner, user_message="packet", ctx=None, rid_tag="r0", max_tool_turns=6,
    )
    assert (reply.note, reply.lost_to_transport) == ("max_tool_turns_capped", False)
    assert reasoner.calls == 6


@pytest.mark.parametrize("hiccup", [False, True])
def test_two_hiccups_in_a_stop_round_leave_every_reasoner_its_evidence(wire, monkeypatch, hiccup):
    """Each Reasoner looks four things up before ranking, inside the six tool
    turns a stop allows; on the hiccup arm two of its calls first outlast
    the transport's seven attempts. Its evidence lands either way, and the
    row counts the transport it rode out."""
    monkeypatch.setattr(http, "_back_off", lambda _d, _c: None)
    monkeypatch.setattr(stop_round, "time", SimpleNamespace(sleep=lambda s: None))
    serve = wire.serve
    fails: Counter = Counter()
    lock = threading.Lock()

    def answer(body):
        seed = body.get("seed")
        with lock:
            if hiccup and fails[seed] < 14:  # two calls x seven attempts each
                fails[seed] += 1
                return 503
        n_tools = sum(1 for m in _since_last_user(body.get("messages") or []) if m.get("role") == "tool")
        if n_tools < 4:
            return {"role": "assistant", "content": "", "reasoning_content": "look",
                    "tool_calls": [_tool_call("search_features", {"query": f"car {n_tools}"})]}
        return serve.stop_round(body)

    serve.script["stop_round"] = answer
    assert wire.run() == 0
    (row,), _ = _rows.read_ledger(wire.out / "episodes.jsonl")
    stop = json.loads((wire.out / row["workdir"] / "compile" / "turn_0000" / "stop_000"
                       / "stop_round.json").read_text())
    assert row["status"] == "ok" and len(stop["replies"]) == 3
    assert all(r["kind"] == "record_evidence" for r in stop["replies"].values())
    assert row["metrics"]["stop_rounds_lost_to_transport"] == 0
    if hiccup:
        assert row["llm_usage"]["transport_failures"] >= 6
