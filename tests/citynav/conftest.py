"""What the CityNav runner and reader tests share: the sweep's stand-ins
(``sweep``), a run root the runner itself writes (``flown_run``),
``worlds-bench`` over the tiny bake with only the two endpoints faked
(``wire``, ``tests/citynav/test_one_episode_flies_end_to_end.py``), and
``worlds-bench``'s CLI with every model-facing step stubbed (``bench``).
Both fly a one-worker run's pool in the test process
(:func:`one_worker_here`), so the stubs reach the episode; a wider run
spawns its workers as the runner does.

``sweep`` runs the pass sweep (``pass_sweep.run_pass_sweep``) over a stand-in for the engine
surface it touches and a segmenter that sees nothing.

``flown_run``: five attempts land through the batch loop's per-episode step
(``benchmarks.citynav.run.cli._attempt``): one the Judge commits and the
replay flies home (``COMMITS``); one whose model request timed out on the
wire, which still committed (``SLOW``); one the method raised on, landed
``crashed`` (``CRASHES``); one that aborted before takeoff (``ABORTS``); and
one the infrastructure failed under, landed ``infra`` (``OUTAGE``) until the
run resumes. The manifest is the runner's. Stubbed are the compile (it writes
the tour the compiler would), the Judge's model call, the segmenter and the
wire; the sweep, the Judge's commit record, the replay, the row and the ledger
are the runner's own.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

import worlds.search.reasoning.judge as judge_mod
from benchmarks.citynav import episodes as _episodes
from benchmarks.citynav import paths as citynav_paths
from benchmarks.citynav.dataset import parse_episode
from benchmarks.citynav.run import cli
from benchmarks.citynav.run import episode as rc
from benchmarks.citynav.run import pass_sweep, perceive, record
from benchmarks.citynav.run_manifest import build_manifest
from worlds.llm.endpoint_spec import EndpointSpec, install_spec
from worlds.llm.http import _account_usage, chat_completions_raw
from tests.conftest import blank_observation, write_sha256sums
from tests.wire import ScriptedServe, SegmentServe
from worlds.search import SearchLoop
from worlds.sws.graph import build_object_graph
from worlds.sws.graph.model import MapObject

#: The runner's process pool, for a test that needs a real one-worker pool.
SPAWNED_POOL = cli._run_pool


def one_worker_here(queue, *, workers, task, on_result, on_lost, initializer=None, initargs=()):
    """``cli._run_pool`` with its one worker in this process: the worker's
    start, then each item in turn. A wider pool is the runner's own."""
    if workers > 1:
        return SPAWNED_POOL(queue, workers=workers, task=task, on_result=on_result,
                            on_lost=on_lost, initializer=initializer, initargs=initargs)
    if initializer is not None:
        initializer(*initargs)
    while queue:
        item = queue.popleft()
        try:
            result = task(item)
        except Exception as exc:  # noqa: BLE001 - the pool hands a task's raise to on_lost
            on_lost(item, exc)
        else:
            on_result(item, result)


TARGET = (0.0, 60.0)
#: The building the Judge commits: grid (80, 50) on a 2 m grid from (-100, -100)
#: grounds at (1, 61), inside the target's ring.
COMMITTED = "buildings_3"

COMMITS, SLOW, CRASHES, ABORTS, OUTAGE = (
    "the grey building", "the building past the slow serve", "the building that raises",
    "nothing anyone can plan", "the building under an outage",
)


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
                                                  "heading_deg": 0.0}, "observations": []}],
        "per_reasoner_plans": [{"rid": 0, "observations": [
            {"observation": {"target_fid": COMMITTED}}]}],
    }))
    if instruction == SLOW:
        try:
            chat_completions_raw("http://serve.invalid/v1", None, timeout=60.0, max_retries=0,
                                  model="m", messages=[{"role": "user", "content": "x"}])
        except httpx.TimeoutException:
            pass
    belief = SimpleNamespace(target_fid=COMMITTED, rank=0, prose_belief="", question_verdicts=[])
    self.state.reasoner_alive_rids = {0}
    self.state.reasoner_candidates = {0: [belief]}
    self.state.last_intel_text = instruction
    return None


@pytest.fixture
def flown_run(tmp_path, monkeypatch, stub_block, replay_cfg, citynav_row):
    """Fly the five episodes into ``tmp_path / "run"`` through the batch loop's
    per-episode step. Returns a namespace: ``root``, the run's ``cfg``,
    ``resume()`` (lifts the outage and runs the batch loop's next pass, which
    re-flies only the episode the root has not answered), and the episode
    descriptions and committed fid above."""
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", "")
    # The runner's inputs, local to this run: the bake, the split and the
    # ortho rasters the manifest stamps and run_report verifies.
    bake = tmp_path / "bake_under_test"
    bake.mkdir()
    (bake / "birmingham_block_1_features.json").write_bytes(b"features")
    split = tmp_path / "citynav_test_unseen.json"
    split.write_text("[]")
    rasters = tmp_path / "rgbd"
    rasters.mkdir()
    (rasters / "birmingham_block_1.png").write_bytes(b"png")
    write_sha256sums(rasters)
    monkeypatch.setattr(citynav_paths, "tiles_dir", lambda: bake)
    monkeypatch.setattr(citynav_paths, "split_path", lambda _split: split)
    monkeypatch.setattr(citynav_paths, "rgbd_dir", lambda: rasters)

    stub_block(nodes=[MapObject(id=COMMITTED, class_name="buildings", name=None, tags={},
                                centroid=(80, 50), bbox=(79, 49, 81, 51), cell_count=9,
                                orientation=None, provenance="prebaked")])
    monkeypatch.setattr(SearchLoop, "update_compile", _compile)
    monkeypatch.setattr(judge_mod, "run_judge", lambda **kw: {
        "terminal": "submit_final_target", "target_fid": COMMITTED,
        "rationale": "the grey building the tour inspected",
    })

    def _timeout(self, *a, **k):
        raise httpx.ReadTimeout("the serve did not answer")

    monkeypatch.setattr(httpx.Client, "post", _timeout)
    sweep = rc.run_pass_sweep
    outages = {OUTAGE}

    def _sweep(**kw):
        description = kw["episode"].description
        if description == CRASHES:
            raise KeyError("buildings_9")
        if description in outages:
            raise httpx.ConnectError("Connection refused")
        return sweep(**kw)

    monkeypatch.setattr(rc, "run_pass_sweep", _sweep)

    cfg = replay_cfg
    root = tmp_path / "run"
    root.mkdir()
    rows = [citynav_row(d, target=TARGET) for d in (COMMITS, SLOW, CRASHES, ABORTS, OUTAGE)]
    build_manifest(
        out_root=root, config_path=citynav_paths.REPO_ROOT / "configs" / "citynav.yaml", split="test_unseen",
        sample_seed=1234, sample_offset=0, limit=len(rows),
        episode_ids=[parse_episode(r, row_index=i).episode_id for i, r in enumerate(rows)],
        cfg=cfg, log=lambda *_: None,
    )
    compiler = SimpleNamespace(workdir=None, vllm_url="http://serve.invalid/v1", api_key="", model="m")
    def fly() -> None:
        """One pass of the batch loop: every episode the root has not answered."""
        done = cli._done_ids(root)
        pending = [(i, r) for i, r in enumerate(rows)
                   if parse_episode(r, row_index=i).episode_id not in done]
        for n, (i, row) in enumerate(pending):
            cli._attempt(compiler, cfg, root, i, row, n, len(pending))

    def resume() -> None:
        """The outage over, the run resumes into its own root."""
        outages.clear()
        fly()

    fly()
    return SimpleNamespace(
root=root, resume=resume, COMMITTED=COMMITTED)


class SweepLoop:
    """The engine surface the sweep touches, with nothing behind it: no
    Reasoner is alive unless ``alive`` names one, every stop preps to its id,
    every round answers nothing, and the Judge falls through to the post-loop
    forced commit. A test subclasses it to watch or steer one method."""

    def __init__(self, alive=()) -> None:
        self.state = SimpleNamespace(reasoner_alive_rids=set(alive))

    def update_perception(self, **_kw) -> list:
        return []

    def snapshot(self):
        return None

    def advance_at_stop_prep(self, *, stop_id, **_kw):
        return SimpleNamespace(stop_id=stop_id)

    def advance_at_stop_reasoner_for_rid(self, *, rid, prep_record, cancel_event):
        return None, None

    def advance_at_stop_finalize(self, **_kw) -> None:
        return None

    def judge_tour_end(self, **_kw):
        return None


class NullSensor:
    """A segmenter that finds nothing in any frame."""

    def detect(self, _obs) -> list:
        return []


@pytest.fixture
def fly(tmp_path, monkeypatch, stub_block, replay_cfg, write_tour, citynav_row):
    """``fly(stop=(0, 60), compiler=None, **methods)``: one episode through the
    batch runner (``episode.run_episode``) over a one-stop tour on the
    stub block, each named ``SearchLoop`` method replaced; the Judge commits
    nothing unless ``judge_tour_end`` is given. Returns ``(row, infra)``."""

    def run(stop=(0.0, 60.0), compiler=None, **methods):
        workdir = write_tour(tmp_path / "citynav_20260101_000000_ep", [stop])
        stub_block()
        for name, fn in {"judge_tour_end": lambda self, **kw: None, **methods}.items():
            monkeypatch.setattr(SearchLoop, name, fn)
        return rc.run_episode(citynav_row(), replay_cfg,
                              compiler or SimpleNamespace(workdir=None),
                              tmp_path, workdir=workdir)

    return run


@pytest.fixture
def sweep(monkeypatch, replay_cfg):
    """``sweep(loop, viewpoints, **overrides)`` runs the compliant-parallel
    sweep over ``viewpoints`` with the control's config (``overrides`` set on
    it), a blank frame cropped (``crop`` stands in for the ortho crop when given),
    a drone at the origin at 120 m, and a 100 x 100
    block of 2 m cells (``grid_shape``); returns the late results it counted. ``sweep.Loop``
    and ``sweep.Sensor`` are the stand-ins to subclass."""

    def run(loop, viewpoints, *, sensor=None, description="x", map_name="birmingham_block_1",
            state=None, grid_shape=(100, 100), crop=None, **overrides):
        monkeypatch.setattr(perceive, "crop_observation", crop or blank_observation)
        for key, value in overrides.items():
            setattr(replay_cfg, key, value)
        tour = viewpoints if hasattr(viewpoints, "viewpoints") else SimpleNamespace(
            viewpoints=list(viewpoints), cursor=0)
        if state is None:
            state = SimpleNamespace(pose_xy=(0.0, 0.0), altitude_m=120.0, heading_deg=0.0,
                                    step_idx=0, belief_snapshot=None,
                                    graph=SimpleNamespace(nodes={}), detected_nodes_by_stop=[],
                                    perception_s=0.0)
        assets = SimpleNamespace(
            bounds=SimpleNamespace(x_min=0.0, y_min=0.0, x_max=200.0, y_max=200.0),
            cell_size_m=2.0, grid_shape=tuple(grid_shape),
        )
        return pass_sweep.run_pass_sweep(
            cfg=replay_cfg, state=state, assets=assets,
            episode=SimpleNamespace(map_name=map_name, description=description, episode_id="ep"),
            tile_frame=None, perception=sensor or NullSensor(), search_loop=loop, feature_tour=tour,
        )

    run.Loop = SweepLoop
    run.Sensor = NullSensor
    run.cfg = replay_cfg
    return run


# ---------------------------------------------------------------------------
# worlds-bench on the tiny bake, the two endpoints faked
# ---------------------------------------------------------------------------

BLOCK = "birmingham_block_13"
TARGET_NAME = "Timet"
INSTRUCTION = "Fly to the Timet industrial building on Holford Drive, the one with a red car beside it."
QUESTION = "Is a red car parked beside the building?"


def _world_xy(tiles: Path, fid: str) -> tuple[float, float]:
    """Where the runtime grounds ``fid``: its grid centroid's cell centre
    (``SearchLoop._world_xy_for_node_locked``,
    ``worlds.sws.spatial.cell_centre_xy``) over the block's bounds."""
    meta = json.loads((tiles / f"{BLOCK}_meta.json").read_text())
    features = json.loads((tiles / f"{BLOCK}_features.json").read_text())
    row, col = build_object_graph(
        features, cell_size_m=meta["cell_size_m"], grid_shape=tuple(meta["grid_shape"])
    ).nodes[fid].centroid
    b = meta["bounds"]
    return (b["x_min"] + (int(col) + 0.5) * 2.0, b["y_min"] + (int(row) + 0.5) * 2.0)


@pytest.fixture
def wire(tmp_path, monkeypatch, on_tiny_bake, served):
    """The run's world: the tiny bake, a CITYNAV_ROOT holding one split row,
    the two loopback endpoints, and a local tokenizer. Returns a namespace
    with ``serve``, ``sam``, ``out`` (the run root), ``target`` (the row's
    target position) and ``run(*argv)`` (``worlds-bench``)."""
    serve = ScriptedServe(target_query=TARGET_NAME, question=QUESTION, concepts=["car", "industrial building"])
    sam = SegmentServe()

    target = _world_xy(on_tiny_bake.tiles, "buildings_1")
    root = tmp_path / "citynav"
    (root / "data" / "citynav").mkdir(parents=True)
    row = {"area": "birmingham", "block": "13", "descriptions": [INSTRUCTION], "ann_ids": [3],
           "object_ids": [11], "target_positions": [[target[0], target[1], 12.0]],
           "trajectory": [[1210.0, 1205.0, 120.0, math.pi / 2, 0.0]]}
    (root / "data" / "citynav" / "citynav_test_unseen.json").write_text(json.dumps([row]))

    for name in ("LLM_MODEL", "LLM_BASE_URL", "SEARCH_ENDPOINT_SPEC_OVERRIDE",
                 "SEARCH_COMPILE_WORKDIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CITYNAV_ROOT", str(root))
    monkeypatch.setenv("SEARCH_REASONER_URL", f"http://127.0.0.1:{serve.port}/v1")
    monkeypatch.setenv("SAM_SERVER_URL", f"http://127.0.0.1:{sam.port}")
    monkeypatch.setenv("LLM_API_KEY", "")
    # Discovery installs one spec per process, and this test's process is the
    # run: none is installed until the run discovers it (with the local
    # tokenizer, which ``served`` points the run at).
    served(None)
    monkeypatch.setattr(cli, "load_env", lambda: None)
    monkeypatch.setattr(cli, "_run_pool", one_worker_here)

    out = tmp_path / "run"

    def run(*argv: str) -> int:
        return cli.main(["--limit", "1", "--out-dir", str(out), *argv])

    yield SimpleNamespace(serve=serve, sam=sam, out=out, target=target, run=run)
    serve.close()
    sam.close()


BENCH_SEED, BENCH_OFFSET, BENCH_LIMIT = 1234, 2, 3


def _bench_row(i: int, block: str = "13") -> dict:
    return {"area": "birmingham", "block": block, "descriptions": [f"the building {i}"],
            "ann_ids": [100 + i], "target_positions": [[1230.0, 1230.0, 0.0]],
            "trajectory": [[1210.0, 1210.0, 120.0, math.pi / 2, 0.0]]}


@pytest.fixture
def bench(tmp_path, monkeypatch, on_tiny_bake, served):
    """``worlds-bench`` (``cli.main``) with only what reaches a model stubbed:
    a CITYNAV_ROOT of six rows on the tiny bake, and ``main(*argv, outcome=)``:
    ``outcome(episode_id)`` names what the stubbed flight lands, ``ok``,
    ``crashed`` or an infra error string; ``spend`` books that many prompt
    tokens to the attempt's workdir first, as the transport would."""
    root = tmp_path / "citynav"
    (root / "data" / "citynav").mkdir(parents=True)
    rows = [_bench_row(i) for i in range(6)]
    (root / "data" / "citynav" / "citynav_test_unseen.json").write_text(json.dumps(rows))
    monkeypatch.setenv("CITYNAV_ROOT", str(root))
    monkeypatch.setenv("SEARCH_SAMPLING_REASONING_EFFORT", "0.99")
    monkeypatch.setattr(cli, "load_env", lambda: None)
    discovered: list[str] = []
    served(None)
    monkeypatch.setattr(cli, "discover_and_install", lambda: discovered.append("probe") or install_spec(
        EndpointSpec(model_id="inkling-small", base_url="http://serve.invalid/v1", max_model_len=262144,
                     tokenizer_name="t")))
    monkeypatch.setattr(cli, "build_compiler", lambda cfg: None)
    monkeypatch.setattr(cli, "load_tokenizer", lambda model_id: None)
    monkeypatch.setattr(cli, "_run_pool", one_worker_here)
    flown: list[str] = []
    workdirs: list[str] = []
    out = tmp_path / "run"

    def main(*argv: str, outcome=lambda eid: "ok", spend: int = 0) -> int:
        def run_episode(row, cfg, compiler, out_root, *, orig_idx, idx, total, workdir):
            eid = parse_episode(row, row_index=orig_idx).episode_id
            flown.append(eid)
            workdirs.append(str(workdir))
            if spend:  # the attempt's calls, booked under its workdir by the transport
                _account_usage({"usage": {"prompt_tokens": spend, "completion_tokens": 1}}, str(workdir))
            what = outcome(eid)
            if what not in ("ok", "crashed"):
                return None, what
            rec = {"episode_id": eid, "map_name": "birmingham_block_13",
                   "metrics": {"SR": int(what == "ok"), "OSR": 0, "NE": 5.0, "steps_taken": 3,
                               "wall_s": 1.0},
                   "llm_usage": {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}}
            if what == "crashed":
                rec["traceback"] = "Traceback: KeyError"
            workdir.mkdir(parents=True, exist_ok=True)
            return record.write_attempt(rec, workdir=workdir, out_root=out_root, status=what), None

        monkeypatch.setattr(cli, "run_episode", run_episode)
        return cli.main(["--sample-seed", str(BENCH_SEED), "--sample-offset", str(BENCH_OFFSET),
                         "--limit", str(BENCH_LIMIT), "--out-dir", str(out), *argv])

    selected = [parse_episode(r, row_index=i).episode_id
                for i, r in _episodes.select_shard(list(enumerate(rows)), seed=BENCH_SEED, offset=BENCH_OFFSET, limit=BENCH_LIMIT)]
    return SimpleNamespace(main=main, out=out, flown=flown, discovered=discovered, rows=rows,
                           selected=selected, workdirs=workdirs, row=_bench_row,
                           seed=BENCH_SEED, offset=BENCH_OFFSET, limit=BENCH_LIMIT)
