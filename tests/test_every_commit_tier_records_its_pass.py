"""Every commit tier leaves the same record of its pass through the Judge.

``commit_path`` attributes a commitment to the tier that made it, and a reader
audits a commitment from the pass record: what the pass read and what it
decided. The Judge's own answer, the forced pre-flight choice (no runtime
evidence at all) and the reasoned constrained commit (the Judge named a fid
that does not ground) each write ``flight/judge/extension_<n>.json`` and the
rolling ``flight/commit_decision.json``, in one shape. Vacuity floor: the
three passes name three different tiers.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import worlds.search.reasoning.judge as judge_mod
from worlds.search import SearchLoop, SearchLoopConfig
from worlds.sws import GridDomain, WorldState
from worlds.sws.graph.model import MapObject, ObjectGraph


def _loop() -> SearchLoop:
    node = MapObject(id="buildings_1", class_name="buildings", name=None, tags={},
                     centroid=(10, 20), bbox=(9, 19, 11, 21), cell_count=9,
                     orientation=None, provenance="prebaked")
    graph = ObjectGraph(nodes={"buildings_1": node}, edges={}, cell_size_m=2.0)
    world = WorldState(grid_domain=GridDomain(height=50, width=50, cell_size_m=2.0),
                       scene=[], object_graph=graph)
    loop = SearchLoop(
        SearchLoopConfig(), world, tile_origin_xy=(100.0, 200.0), tile_name="t",
        base_features={}, compiler=SimpleNamespace(vllm_url="", api_key="", model=""),
        observation_backend="ortho",
    )
    loop.start(prebake_graph=graph, runtime_graph=graph)
    loop.state.reasoner_alive_rids = {0}
    # The Reasoner's question tree grounds the building; its receipt binds
    # nothing, so with no ranking either the pass has no runtime evidence.
    loop.state.reasoner_finalized = {0: {}}
    loop.state.reasoner_questions = {0: [{"id": "r0::q1", "kind": "leaf", "referent_fid": "buildings_1"}]}
    return loop


def _ranked(loop: SearchLoop) -> None:
    belief = SimpleNamespace(target_fid="buildings_1", rank=0, prose_belief="", question_verdicts=[])
    loop.state.reasoner_candidates = {0: [belief]}


@pytest.mark.parametrize("ranked, answers, tier", [
    (True, ["buildings_1"], "judge"),
    (False, [], "empty_archive_and_no_candidates"),
    (True, ["gone_9", "buildings_1"], "judge_target_fid_ungroundable:reasoned_constrained"),
])
def test_every_tier_writes_the_judge_pass_record(tmp_path, monkeypatch, ranked, answers, tier):
    loop = _loop()
    if ranked:
        _ranked(loop)
    replies = iter(answers)
    monkeypatch.setattr(judge_mod, "run_judge", lambda **kw: {
        "terminal": "submit_final_target", "target_fid": next(replies), "rationale": "the roof is red",
    })
    decision = loop.judge_tour_end(operator_intel="the red roof", workdir=tmp_path)
    assert decision["commit_path"] == tier and decision["target_fid"] == "buildings_1"

    record = json.loads((tmp_path / "flight" / "judge" / "extension_00.json").read_text())
    assert set(record) == {
        "extension_idx", "operator_intel", "parser_decomposition", "neighbours_block",
        "alive_reasoner_candidates", "runtime_examiner_verdicts", "candidate_world_xy", "decision",
    }
    assert record["operator_intel"] == "the red roof"
    assert record["decision"]["commit_path"] == tier
    assert record["decision"]["world_xy_resolved"] == [100.0 + 20.5 * 2.0, 200.0 + 10.5 * 2.0]
    rolling = json.loads((tmp_path / "flight" / "commit_decision.json").read_text())
    assert rolling == record


def test_a_second_pass_naming_its_candidate_commits_nothing(tmp_path, monkeypatch):
    """The Judge can ask for a second pass over the candidate it doubts. That
    pass is recorded, and the row reads no commit from it."""
    from benchmarks.citynav.run_benchmark import record

    loop = _loop()
    _ranked(loop)
    monkeypatch.setattr(judge_mod, "run_judge", lambda **kw: {
        "terminal": "request_second_pass", "target_fid": "buildings_1",
        "reason": "the rationale named no discriminator",
        "viewpoints_to_revisit": [{"target_fid": "buildings_1"}],
    })
    decision = loop.judge_tour_end(operator_intel="the red roof", workdir=tmp_path)
    assert decision["terminal"] == "request_second_pass"
    record_ = json.loads((tmp_path / "flight" / "judge" / "extension_00.json").read_text())
    assert record_["decision"]["target_fid"] == "buildings_1"
    assert not (tmp_path / "flight" / "commit_decision.json").exists()
    assert record.read_commit(tmp_path) == (None, "none")
    assert loop.snapshot().confirmed_target_xy is None
