"""Every reader reads the run root the runner writes.

The readers were written against a contract; this drives the runner's own
writers into one run root and runs every reader in ``analysis/`` over it, so a
writer and a reader that disagree fail here rather than on a release run.

Five attempts land through the batch loop's per-episode step
(``worlds.bench.cli._run_one``): one the Judge commits and the replay flies
home; one whose model request timed out on the wire, which still committed;
one the method raised on (``crashed``); one that aborted before takeoff; and
one the infrastructure failed under (``infra``). A run that has not re-flown
its infrastructure casualty is unfinished, and every reader refuses it; the
run then resumes into its own root as the batch loop does, re-flying only
that episode, and every reader reads the finished root. The manifest is the
runner's. Stubbed are the compile (it writes the tour the compiler would),
the Judge's model call, the segmenter and the wire; the sweep, the Judge's
commit record, the replay, the row and the ledger are the runner's own.
Vacuity floor: every reader's headline names all five episodes.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

import worlds.search.reasoning.judge as judge_mod
from benchmarks.citynav import paths as citynav_paths
from benchmarks.citynav.analysis import (
    ab_report,
    arm_table,
    candidate_coverage,
    leg_accuracy,
    replay_at_budget,
    run_report,
    trajectory_outcomes,
)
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


def _fly_run(tmp_path, monkeypatch):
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
    monkeypatch.setattr(citynav_paths, "TILES_DIR", bake)
    monkeypatch.setattr(bench_paths, "split_path", lambda _split: split)
    monkeypatch.setattr(bench_paths, "OBJECTS_JSON", answer_key)
    monkeypatch.setattr(bench_paths, "CITYNAV_NATIVE_RGBD_DIR", rasters)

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


def test_every_reader_reads_the_root_the_runner_writes(tmp_path, monkeypatch, capsys):
    root, cfg, resume = _fly_run(tmp_path, monkeypatch)
    ledger = [json.loads(line) for line in (root / "episodes.jsonl").read_text().splitlines()]
    by_desc = {r.get("description"): r for r in ledger}
    assert [r["status"] for r in ledger] == ["ok", "ok", "crashed", "ok", "infra"]
    assert by_desc[COMMITS]["commit_path"] == "judge" and by_desc[COMMITS]["commit_fid"] == COMMITTED
    assert by_desc[SLOW]["llm_usage"]["timed_out"] == 1
    assert by_desc[CRASHES]["commit_path"] == "crash"
    assert by_desc[ABORTS]["metrics"]["no_tour_reason"] == "no_plans"
    (outage,) = [r for r in ledger if r["status"] == "infra"]
    assert outage["error"] == "ConnectError" and "metrics" not in outage

    # Unfinished: the infrastructure casualty is no miss, and no reader scores
    # the run without it.
    monkeypatch.setattr(replay_at_budget, "_load_config", lambda _path: cfg)
    monkeypatch.setattr(rc, "_load_config", lambda _path: cfg)
    for main in (run_report.main, arm_table.main, candidate_coverage.main, replay_at_budget.main,
                 trajectory_outcomes.main, leg_accuracy.main):
        with pytest.raises(SystemExit, match="scores 4 of the 5 episodes its manifest selects: "
                                             "1 only ever infrastructure casualties"):
            main([str(root)])

    resume()
    statuses = [json.loads(line)["status"] for line in (root / "episodes.jsonl").read_text().splitlines()]
    assert statuses == ["ok", "ok", "crashed", "ok", "infra", "ok"]

    capsys.readouterr()
    assert run_report.main([str(root)]) == 0
    out = capsys.readouterr().out
    assert "bake: verified " in out and "split, answer key and 1 ortho rasters match" in out
    assert ("scored=5  selected=5  attempts=6  replicates_discarded=0  "
            "no_metrics=1  crashed_attempts=1  infra_attempts=1") in out
    assert "PARTIAL" not in out
    assert "SR = 3/5 (60.0%)" in out and "OSR = 3/5 (60.0%)" in out
    assert "aborted before takeoff (no commit, never flew; scored as failures) = 1" in out
    assert "crashed (scored as failures) = 1" in out
    assert "no commitment = 1 (aborted 1, flew without a commit 0)" in out
    commit_line = next(line for line in out.splitlines() if line.startswith("commit_path:"))
    for tier in ("judge=3/5 (60.0%)", "crash=1/5 (20.0%)", "none=1/5 (20.0%)"):
        assert tier in commit_line
    assert "provenance prior: selected 3  SR = 3/3 (100.0%)" in out
    assert "llm requests: timed out=1  cancelled=0" in out

    assert arm_table.main([str(root), "--json"]) == 0
    (arm,) = json.loads(capsys.readouterr().out)
    assert (arm["n"], arm["selected"], arm["SR_pct"], arm["crashed"], arm["no_commit"], arm["infra"]) == (
        5, 5, 60.0, 1, 1, 1)
    assert arm["policy"] == "worlds" and arm["effort"] == "0.99"

    # A second arm: the same run under another root, as a paired reader sees it.
    twin = tmp_path / "twin"
    shutil.copytree(root, twin)
    assert ab_report.main([str(root), str(twin), "--allow-mismatch", "model"]) == 0
    out = capsys.readouterr().out
    assert "selection: identical" in out and "bake: identical" in out
    assert "A/B paired" in out and "n=5" in out and "Δ=+0.000" in out

    assert candidate_coverage.main([str(root), str(twin)]) == 0
    out = capsys.readouterr().out
    assert "Table II over the 3 episodes every arm planned and judged (of 5 every arm scored)" in out
    assert out.count("    100.0%        0.0%") == 2

    r = replay_at_budget.read(root, 100, cfg, 0.5)
    assert (r["scored"], r["selected"], r["replayable"], r["never_flew"], r["aborted"], r["crashed"]) == (
        5, 5, 3, 1, 1, 1)
    assert (r["mismatch"], r["missing"], r["sr_replayable"]) == (0, 0, 3)
    replay_at_budget.render(r, 100)
    assert "full selection (n=5;" in capsys.readouterr().out

    assert trajectory_outcomes.main([str(root)]) == 0
    out = capsys.readouterr().out
    assert "trajectory outcomes over 5 scored episodes" in out
    assert "    finished inside      3/5 (60.0%)" in out

    legs = leg_accuracy.read(root, cfg)
    assert (legs["episodes"], len(legs["completed"]), legs["cut"], legs["not_started"]) == (3, 3, 0, 0)
    leg_accuracy.render(leg_accuracy.summary(root, legs))
    assert "sensing legs over 3 episodes with a recorded flight: 3 completed" in capsys.readouterr().out

    # Every reader prints the same numbers as JSON on --json, and nothing else.
    for main, argv, headline, expected in (
        (run_report.main, [root], lambda j: j[0]["scored"], 5),
        (arm_table.main, [root], lambda j: j[0]["n"], 5),
        (ab_report.main, [root, twin, "--allow-mismatch", "model"], lambda j: j["paired"]["n"], 5),
        (candidate_coverage.main, [root, twin], lambda j: j["paired"], 3),
        (replay_at_budget.main, [root, "--budget", "100"], lambda j: j["roots"][0]["scored"], 5),
        (trajectory_outcomes.main, [root], lambda j: j[0]["n"], 5),
        (leg_accuracy.main, [root], lambda j: j[0]["completed"], 3),
    ):
        assert main([*map(str, argv), "--json"]) == 0
        assert headline(json.loads(capsys.readouterr().out)) == expected, main.__module__
