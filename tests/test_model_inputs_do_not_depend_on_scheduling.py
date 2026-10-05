"""What a model reads does not depend on hash seeds or thread timing.

Two inputs used to: a multi-anchor Find answer listed equidistant candidates
in the order a set of fid strings iterated, which the interpreter's hash seed
decides per process; and a Reasoner's round on a stop read the live
cross-pollination archive, which the producer keeps appending to as it preps
the stops after it, so the packet held as many later stops' rows as the
scheduler had let it reach. Ties now sort by fid, and a round reads the
archive as it stood when its own stop's prep finished. Vacuity floor: thirty
tied candidates, and a later stop's row really is on the archive.
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

import worlds.search.reasoning.reasoner_loop as reasoner_loop_mod
import worlds.search.reasoning.stage_prompts as stage_prompts_mod
from worlds.search import SearchLoop, SearchLoopConfig
from worlds.search.llm import tools
from worlds.search.reasoning.reasoner_agent import Reasoner
from worlds.sws import GridDomain, WorldState
from worlds.sws.graph.model import MapObject, ObjectGraph

TIED = [f"buildings_{i}" for i in range(30)]


@pytest.mark.parametrize("multi, single", [
    (lambda ctx, anchors: tools._proximity_candidates_multi(ctx, anchors, 50.0), "_proximity_candidates"),
    (lambda ctx, anchors: tools._spatial_candidates_multi(ctx, anchors, "near"), "_spatial_candidates"),
])
def test_equidistant_candidates_list_in_fid_order(monkeypatch, multi, single):
    def _per_anchor(_ctx, _anchor, *_a, **_k):
        shuffled = list(TIED)
        random.Random(len(_anchor)).shuffle(shuffled)
        return [{"id": fid, "distance_m": 10.0} for fid in shuffled]

    monkeypatch.setattr(tools, single, _per_anchor)
    monkeypatch.setattr(tools, "_anchor_centroid", lambda _ctx, _fid: None)
    out = multi(SimpleNamespace(cell_size_m=2.0), ("roads_1", "parking_22"))
    assert [c["id"] for c in out] == sorted(TIED)


def test_a_stop_round_reads_the_sweep_as_its_prep_left_it(monkeypatch):
    node = MapObject(id="buildings_1", class_name="buildings", name=None, tags={},
                     centroid=(10, 20), bbox=(9, 19, 11, 21), cell_count=9,
                     orientation=None, provenance="prebaked")
    graph = ObjectGraph(nodes={"buildings_1": node}, edges={}, cell_size_m=2.0)
    world = WorldState(grid_domain=GridDomain(height=50, width=50, cell_size_m=2.0),
                       scene=[], object_graph=graph)
    loop = SearchLoop(
        SearchLoopConfig(examiner_enabled=False), world, tile_origin_xy=(0.0, 0.0), tile_name="t",
        base_features={}, compiler=SimpleNamespace(vllm_url="", api_key="", model="m"),
        observation_backend="ortho",
    )
    loop.start(prebake_graph=graph, runtime_graph=graph)
    loop.state.reasoners = {0: Reasoner(vllm_url="", model="m")}
    loop.state.reasoner_alive_rids = {0}
    loop.state.reasoner_questions = {0: [{"id": "r0::q1", "kind": "leaf", "text": "is the roof red?"}]}

    def _sweep(self, *, stop_id, frame_idx, cancel_event):
        with self._lock:
            self.state.cross_pollinate_records.append(
                {"stop_id": stop_id, "question_id": "r0::q1", "candidate_fid": "buildings_1"}
            )
        return 1

    seen: dict = {}

    def _packet(**kw):
        seen.update(kw)
        return "packet"

    monkeypatch.setattr(SearchLoop, "_run_cross_pollination_sweep", _sweep)
    monkeypatch.setattr(stage_prompts_mod, "build_stop_decision_packet", _packet)
    monkeypatch.setattr(reasoner_loop_mod, "advance_reasoner_one_round", lambda **kw: SimpleNamespace())

    def _prep(stop_id: str, step: int):
        return loop.advance_at_stop_prep(stop_id=stop_id, pose_xy=(0.0, 0.0), alt_m=90.0,
                                         heading_deg=0.0, observations=[], step_idx=step, frame_idx=step)

    first = _prep("stop_000", 0)
    _prep("stop_001", 1)  # the producer runs ahead of the round on stop_000
    assert [r["stop_id"] for r in loop.state.cross_pollinate_records] == ["stop_000", "stop_001"]
    loop.advance_at_stop_reasoner_for_rid(rid=0, prep_record=first)
    assert [r["stop_id"] for r in seen["sweep_by_fid"]["buildings_1"]] == ["stop_000"]
