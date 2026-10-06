"""The row counts the failures the episode survived without scoring them.

A SAHI tile the segmenter could not answer leaves that tile's objects out of
the frame, and a Reasoner round its retries could not carry through the
serve's weather ends without a ranking; neither stops the episode, so each
is counted on the row (``metrics.sam_tiles_failed``,
``metrics.stop_rounds_lost_to_transport``) where a reader can see what a
flaky serve cost. A lost round is the one the round's reply says was lost
(``CarryOnReply.lost_to_transport``), whatever its free-text note reads.
Vacuity floor: one round really is lost and three tiles really failed, and
the row is the episode's scored one.
"""

from __future__ import annotations

from types import SimpleNamespace

import httpx

import worlds.search.reasoning.reasoner_loop as reasoner_loop
import worlds.search.reasoning.stop_round as stop_round
from benchmarks.citynav.run import episode_runner
from worlds.search import SearchLoop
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
