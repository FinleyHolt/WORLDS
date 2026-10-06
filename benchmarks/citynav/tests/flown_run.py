"""A run root the runner itself writes, for the reader tests that need one.

Five attempts land through the batch loop's per-episode step
(``worlds.bench.cli._run_one``): one the Judge commits and the replay flies
home (``COMMITS``); one whose model request timed out on the wire, which still
committed (``SLOW``); one the method raised on, landed ``crashed``
(``CRASHES``); one that aborted before takeoff (``ABORTS``); and one the
infrastructure failed under, landed ``infra`` (``OUTAGE``) until the run
resumes. The manifest is the runner's. Stubbed are the compile (it writes the
tour the compiler would), the Judge's model call, the segmenter and the wire;
the sweep, the Judge's commit record, the replay, the row and the ledger are
the runner's own.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import httpx

import worlds.search.reasoning.judge as judge_mod
from benchmarks.citynav import paths as citynav_paths
from benchmarks.citynav.run_manifest import build_manifest
from worlds.bench import cli
from worlds.bench import paths as bench_paths
from worlds.bench import run_citynav as rc
from worlds.bench.adapter import parse_episode
from worlds.bench.eval import WorldBounds
from worlds.bench.flight_model import FlightModelConfig
from worlds.llm.http import _chat_completions_raw
from worlds.perception.concepts import ReasonerUnionConceptProvider
from worlds.search import SearchLoop
from worlds.sws.graph.model import MapObject, ObjectGraph

TARGET = (0.0, 60.0)
#: The building the Judge commits: grid (80, 50) on a 2 m grid from (-100, -100)
#: grounds at (1, 61), inside the target's ring.
COMMITTED = "buildings_3"

COMMITS, SLOW, CRASHES, ABORTS, OUTAGE = (
    "the grey building", "the building past the slow serve", "the building that raises",
    "nothing anyone can plan", "the building under an outage",
)


def _row(description: str) -> dict:
    return {
        "area": "birmingham", "block": "1", "descriptions": [description], "ann_ids": [7],
        "target_positions": [[*TARGET, 0.0]], "trajectory": [[0.0, 0.0, 120.0]],
    }


def _graph(_stem) -> ObjectGraph:
    node = MapObject(id=COMMITTED, class_name="buildings", name=None, tags={},
                     centroid=(80, 50), bbox=(79, 49, 81, 51), cell_count=9,
                     orientation=None, provenance="prebaked")
    return ObjectGraph(nodes={COMMITTED: node}, edges={}, cell_size_m=2.0)


def _compile(self, *, pose_xy, altitude_m, instruction, **_kw):
    """The compile: the tour the compiler writes, and one Reasoner ranking the
    building. The slow serve's request runs the real transport and times out."""
    if instruction == ABORTS:
        return None
    turn = Path(os.environ["SEARCH_COMPILE_WORKDIR"]) / "compile" / "turn_0000"
    turn.mkdir(parents=True, exist_ok=True)
    (turn / "tour.json").write_text(json.dumps({
        "start_xy": list(pose_xy), "altitude_m": float(altitude_m),
        "stops": [{"stop_id": "stop_000", "pose": {"x": 0.0, "y": 30.0, "alt_m": float(altitude_m),
                                                  "heading_deg": 0.0}}],
        "per_reasoner_plans": [{"h_index": 0, "observations": [
            {"observation": {"target_fid": COMMITTED}}]}],
    }))
    if instruction == SLOW:
        try:
            _chat_completions_raw("http://serve.invalid/v1", None, max_retries=0,
                                  model="m", messages=[{"role": "user", "content": "x"}])
        except httpx.TimeoutException:
            pass
    belief = SimpleNamespace(target_fid=COMMITTED, rank=0, prose_belief="", question_verdicts=[])
    self.state.reasoner_alive_rids = {0}
    self.state.reasoner_candidates = {0: [belief]}
    self.state.last_intel_text = instruction
    return None


def fly_run(tmp_path, monkeypatch):
    """Fly the five episodes into ``tmp_path / "run"`` through the batch loop's
    per-episode step. Returns ``(root, cfg, resume)``: ``resume()`` lifts the
    outage and runs the batch loop's next pass, which re-flies only the
    episode the root has not answered."""
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", "")
    # As the run config's ``reasoning_effort`` exports it.
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")
    # The runner's inputs, local to this run: the bake, the split, the answer
    # key and the ortho rasters the manifest stamps and run_report verifies.
    bake = tmp_path / "bake_under_test"
    bake.mkdir()
    (bake / "birmingham_block_1_graph.npz").write_bytes(b"graph")
    split = tmp_path / "citynav_test_unseen.json"
    split.write_text("[]")
    answer_key = tmp_path / "objects.json"
    answer_key.write_text("{}")
    rasters = tmp_path / "rgbd"
    rasters.mkdir()
    (rasters / "birmingham_block_1.png").write_bytes(b"png")
    monkeypatch.setattr(citynav_paths, "tiles_dir", lambda: bake)
    monkeypatch.setattr(bench_paths, "split_path", lambda _split: split)
    monkeypatch.setattr(bench_paths, "objects_json", lambda: answer_key)
    monkeypatch.setattr(bench_paths, "rgbd_dir", lambda: rasters)

    assets = rc.BlockAssets(
        map_name="birmingham_block_1",
        bounds=WorldBounds(x_min=-100.0, y_min=-100.0, x_max=100.0, y_max=100.0),
        cell_size_m=2.0, scene=[], grid_shape=(100, 100), base_features={},
    )
    monkeypatch.setattr(rc, "_load_block_assets", lambda map_name, cell_size_m: assets)
    monkeypatch.setattr(rc, "load_graph", _graph)
    monkeypatch.setattr(rc, "attach_mask_cache", lambda *a, **k: None)
    monkeypatch.setattr(rc, "crop_observation", lambda *a, **k: None)
    monkeypatch.setattr(rc, "_make_perception", lambda cfg: SimpleNamespace(
        concept_provider=ReasonerUnionConceptProvider(),
        detect=lambda obs, pose_xy, instruction_hint=None: [],
    ))
    monkeypatch.setattr(SearchLoop, "update_compile", _compile)
    monkeypatch.setattr(judge_mod, "run_judge", lambda **kw: {
        "terminal": "submit_final_target", "target_fid": COMMITTED,
        "rationale": "the grey building the tour inspected",
    })

    def _timeout(self, *a, **k):
        raise httpx.ReadTimeout("the serve did not answer")

    monkeypatch.setattr(httpx.Client, "post", _timeout)
    sweep = rc._compliant_parallel_sweep
    outages = {OUTAGE}

    def _sweep(**kw):
        description = kw["episode"].description
        if description == CRASHES:
            raise KeyError("buildings_9")
        if description in outages:
            raise httpx.ConnectError("Connection refused")
        return sweep(**kw)

    monkeypatch.setattr(rc, "_compliant_parallel_sweep", _sweep)

    cfg = rc.RunConfig(
        sensor="nadir_1008_90", flight_model=FlightModelConfig(),
        max_steps=200,
    )
    cfg.perception_resume_mask_cache = False
    root = tmp_path / "run"
    root.mkdir()
    rows = [_row(d) for d in (COMMITS, SLOW, CRASHES, ABORTS, OUTAGE)]
    build_manifest(
        out_root=root, config_path=rc.REPO_ROOT / "configs" / "citynav.yaml", split="test_unseen",
        sample_seed=1234, sample_offset=0, limit=len(rows), workers=1,
        episode_ids=[parse_episode(r, row_index=i).episode_id for i, r in enumerate(rows)],
        cfg=cfg, log=lambda *_: None,
    )
    compiler = SimpleNamespace(workdir=None, vllm_url="http://serve.invalid/v1", api_key="", model="m")
    objects = {"birmingham_block_1": [{}]}

    def fly() -> None:
        """One pass of the batch loop: every episode the root has not answered."""
        done = cli._done_ids(root)
        pending = [(i, r) for i, r in enumerate(rows)
                   if parse_episode(r, row_index=i).episode_id not in done]
        for n, (i, row) in enumerate(pending):
            cli._run_one(compiler, objects, cfg, root, i, row, n, len(pending))

    def resume() -> None:
        """The outage over, the run resumes into its own root."""
        outages.clear()
        fly()

    fly()
    return root, cfg, resume
