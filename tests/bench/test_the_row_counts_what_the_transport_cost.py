"""The row counts the failures the episode survived without scoring them.

A SAHI tile the segmenter could not answer leaves that tile's objects out of
the frame, and a Reasoner round its retries could not carry through the
serve's weather ends without a ranking; neither stops the episode, so each
is counted on the row (``metrics.sam_tiles_failed``,
``metrics.stop_rounds_lost_to_transport``) where a reader can see what a
flaky serve cost. Vacuity floor: one round really is lost and three tiles
really failed, and the row is the episode's scored one.
"""

from __future__ import annotations

from types import SimpleNamespace

import worlds.search.reasoning.reasoner_loop as reasoner_loop
from benchmarks.citynav.run_benchmark import episode_runner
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
                        lambda **_kw: CarryOnReply(note="transient_failures: ConnectError"))
    replay_cfg.perception_resume_mask_cache = False
    row, infra = episode_runner.run_episode(
        citynav_row(), replay_cfg, {"birmingham_block_1": [{}]}, SimpleNamespace(workdir=None),
        tmp_path, workdir=workdir,
    )
    assert infra is None and row["status"] == "ok"
    assert row["metrics"]["sam_tiles_failed"] == 3
    assert row["metrics"]["stop_rounds_lost_to_transport"] == 1
