"""A policy behind the seam lands the harness's own row.

The comparison between a baseline and the headline arm stands on the seam
being the only thing that differs: the replay, the commit stamp the readers
score, and the row keys are the harness's. A stub policy that returns two
stops and a commit must therefore come back as a scored row whose ``pred_xy``
is that commit, whose ``commit_path`` names the policy's tier, and whose
metrics carry the policy's own numbers under its name.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

from baselines.seam import BaselineResult, Landmark, _extract_json, _landmarks_from_rows, endpoint_base_url, landmark_distance, match_landmarks, run_baseline_episode
from benchmarks.citynav.run_benchmark import record
from worlds.bench.flight_model import FlightModelConfig
from worlds.bench.run_citynav import RunConfig


def _cfg() -> RunConfig:
    cfg = RunConfig()
    cfg.policy = "stub"
    cfg.perception = "none"
    cfg.observation_backend = "ortho"
    cfg.compliant_parallel = True
    cfg.flight_model = FlightModelConfig()
    cfg.max_steps = 200
    cfg.altitude_m = 50.0
    cfg.success_radius_m = 20.0
    cfg.descend_to_land = False
    cfg.landing_altitude_m = 5.0
    return cfg


def _install_stub_policy(result: BaselineResult) -> None:
    pkg = types.ModuleType("baselines.stub")
    pkg.__path__ = []  # a package, so the dotted import resolves
    mod = types.ModuleType("baselines.stub.policy")
    mod.run_episode = lambda harness: result
    sys.modules["baselines.stub"] = pkg
    sys.modules["baselines.stub.policy"] = mod


def test_a_stub_policy_lands_a_scored_row_with_its_commit_stamped(tmp_path, monkeypatch):
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    _install_stub_policy(
        BaselineResult(
            stops=[((0.0, 60.0), 50.0), ((0.0, 120.0), 50.0)],
            commit_xy=(0.0, 100.0),
            commit_label="stub_object",
            commit_tier="stub:tier",
            lock_step=1,
            extra_metrics={"marks": 3},
        )
    )
    episode = SimpleNamespace(
        episode_id="unit::1#0",
        map_name="unit_block_0",
        description="the car by the depot",
        start_xy=(0.0, 0.0),
        target_xy=(0.0, 100.0),
    )
    assets = SimpleNamespace(
        bounds=SimpleNamespace(x_min=-500.0, y_min=-500.0, x_max=500.0, y_max=500.0),
        cell_size_m=2.0,
        grid_shape=(500, 500),
        base_features={"prior": []},
        raster=None,
    )
    rec = run_baseline_episode(
        cfg=_cfg(),
        episode=episode,
        assets=assets,
        graph=SimpleNamespace(nodes={}),
        start_alt_m=50.0,
        ground_z_m=0.0,
    )

    # The commit is the row's predicted goal, and the ring scored the pose
    # the replay actually reached.
    assert rec["pred_xy"] == [0.0, 100.0]
    assert rec["metrics"]["SR"] == 1
    assert rec["metrics"]["steps_taken"] > 0
    # One visited pose per replayed action: the replay owns the trajectory.
    assert len(rec["visited_xy"]) == rec["metrics"]["steps_taken"]
    # The policy's own numbers ride under its name.
    assert rec["metrics"]["stub_stops"] == 2
    assert rec["metrics"]["stub_marks"] == 3
    assert rec["metrics"]["commit_step"] == 1
    # The readers stamp commit_path off the decision the seam wrote.
    assert record.read_commit(tmp_path) == ("stub_object", "stub:tier")
    assert (tmp_path / "stub").is_dir()


def test_a_spawned_worker_finds_the_endpoint_in_its_environment(monkeypatch):
    """The pool's workers carry the exported wire env and no installed spec;
    the seam must resolve the serve from that env, the way the engine's own
    workers do, or every worker episode dies at its first call."""
    monkeypatch.setenv("LLM_BASE_URL", "http://serve.example:8001/v1")
    monkeypatch.setenv("SEARCH_REASONER_URL", "http://other.example:8001/v1")
    assert endpoint_base_url() == "http://serve.example:8001/v1"
    monkeypatch.delenv("LLM_BASE_URL")
    assert endpoint_base_url() == "http://other.example:8001/v1"


def _lm(name, contour):
    return Landmark(name=name, contour=contour, centroid=(sum(p[0] for p in contour) / len(contour), sum(p[1] for p in contour) / len(contour)), tags={})


def test_landmarks_match_on_their_distinctive_words():
    """Whole-name similarity sent "Helmore building" to Mumford Building on the
    first audit; the shared generic word carried the match."""
    sq = [(0, 0), (10, 0), (10, 10), (0, 10)]
    prior = [_lm("Mumford Building", sq), _lm("Helmore Building", sq), _lm("Willmore Road", sq), _lm("Science Centre", sq)]
    got = [lm.name for lm in match_landmarks(["Helmore building", "Willmore road", "Music Therapy Centre", "OCR building"], prior)]
    assert got == ["Helmore Building", "Willmore Road"]


def test_a_tie_on_the_distinctive_word_is_broken_by_the_whole_name():
    """The second audit: "Grafton Street" went to Grafton Centre and
    "Staffordshire Street" to Staffordshire Gardens, both alphabetically first
    on a tied token; a one-letter shared token matched F.Hinds; an all-generic
    landmark name ("Hall") matched "small building"."""
    sq = [(0, 0), (10, 0), (10, 10), (0, 10)]
    prior = [_lm(n, sq) for n in ["Grafton Centre", "Grafton Street", "Staffordshire Gardens", "Staffordshire Street",
                                  "F.Hinds", "Cambridge Magistrates Courts", "Hall", "Petty Cury"]]
    got = [lm.name for lm in match_landmarks(
        ["Grafton Street", "Staffordshire Street", "Great Court F", "tennis courts", "small building", "Petty Cury street"], prior)]
    assert got == ["Grafton Street", "Staffordshire Street", "Petty Cury"]


def test_landmark_distance_reads_the_area_not_the_centroid():
    street = _lm("Long Street", [(0, 0), (1000, 0), (1000, 6), (0, 6)])
    assert landmark_distance(street, (900.0, 3.0)) == 0.0
    assert abs(landmark_distance(street, (900.0, 20.0)) - 14.0) < 1e-6


def test_the_first_json_object_is_read_out_of_prose_or_a_fence():
    assert _extract_json('thinking... ```json\n{"verdict": "move", "n": 2}\n``` trailing') == {"verdict": "move", "n": 2}
    assert _extract_json('Here is my answer: {"a": [1, 2], "b": {"c": "x"}} and a tail {') == {"a": [1, 2], "b": {"c": "x"}}
    assert _extract_json("no json here") is None


def test_a_street_is_widened_to_its_carriageway_from_its_tags():
    """A 6 m ribbon never contained a parked car; CityRefer's road landmarks
    were the paved surface. Width tag first, lanes next, then the class."""
    line = [[0.0, 0.0], [100.0, 0.0]]
    rows = [
        {"name": "Tagged Road", "world_contour": line, "highway": "residential", "width": "12", "category": "roads"},
        {"name": "Lanes Road", "world_contour": line, "highway": "residential", "lanes": "4", "category": "roads"},
        {"name": "Plain Road", "world_contour": line, "highway": "residential", "category": "roads"},
        {"name": "Foot Path", "world_contour": line, "highway": "footway", "category": "roads"},
    ]
    by = {lm.name: lm for lm in _landmarks_from_rows(rows)}
    assert landmark_distance(by["Tagged Road"], (50.0, 5.9)) == 0.0
    assert landmark_distance(by["Lanes Road"], (50.0, 6.4)) == 0.0
    assert landmark_distance(by["Plain Road"], (50.0, 4.9)) == 0.0
    assert landmark_distance(by["Plain Road"], (50.0, 8.0)) > 2.0
    assert landmark_distance(by["Foot Path"], (50.0, 3.0)) > 0.5


def test_the_agl_override_starts_the_episode_above_the_ground(tmp_path, monkeypatch):
    """BASELINE_START_AGL_M=50 over ground 30 starts at 80 m, whatever the
    protocol band sampled; the harness the policy sees carries it."""
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    monkeypatch.setenv("BASELINE_START_AGL_M", "50")
    seen = {}

    def run(h):
        seen["alt"] = h.start_alt_m
        return BaselineResult(stops=[], commit_xy=(0.0, 100.0), commit_label="x", commit_tier="stub:tier")

    pkg = types.ModuleType("baselines.stub2")
    pkg.__path__ = []
    mod = types.ModuleType("baselines.stub2.policy")
    mod.run_episode = run
    sys.modules["baselines.stub2"] = pkg
    sys.modules["baselines.stub2.policy"] = mod
    cfg = _cfg()
    cfg.policy = "stub2"
    cfg.altitude_cap_m = 200.0
    run_baseline_episode(
        cfg=cfg,
        episode=SimpleNamespace(episode_id="unit::2#0", map_name="unit_block_0", description="d", start_xy=(0.0, 0.0), target_xy=(0.0, 100.0)),
        assets=SimpleNamespace(bounds=SimpleNamespace(x_min=-500.0, y_min=-500.0, x_max=500.0, y_max=500.0), cell_size_m=2.0, grid_shape=(500, 500), base_features={}, raster=None),
        graph=SimpleNamespace(nodes={}),
        start_alt_m=125.0,
        ground_z_m=30.0,
    )
    assert seen["alt"] == 80.0


def test_an_answer_that_is_not_json_is_reshaped_with_the_dial_off(monkeypatch):
    """The reshape call sets the dial on the flat request the sampling layer
    builds; a stale nested key raised KeyError on every reshape."""
    from baselines.seam import BaselineHarness
    import worlds.llm.http as http

    sent: list[dict] = []
    replies = iter(["The answer is the left building.", '{"pick": 3}'])

    def fake(base_url, api_key, **kw):
        sent.append(kw)
        msg = SimpleNamespace(content=next(replies))
        usage = SimpleNamespace(reasoning_tokens=0, completion_tokens=1)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=usage)

    monkeypatch.setattr(http, "_chat_completions_raw", fake)
    monkeypatch.setenv("LLM_BASE_URL", "http://serve.example:8001/v1")
    h = BaselineHarness.__new__(BaselineHarness)
    h.policy, h.cfg = "visa", SimpleNamespace(llm_model="inkling-small")
    h.llm_calls = h.reasoning_tokens = h.extraction_calls = h.reasoning_truncated = 0
    h.calls, h.phase_s = [], {"examine": 0.0}
    schema = {"type": "object", "properties": {"pick": {"type": "integer"}}, "required": ["pick"]}

    assert h.llm_json([{"role": "user", "content": "which?"}], schema, "pick") == {"pick": 3}
    assert "reasoning_effort" not in sent[0]["chat_template_kwargs"]
    assert sent[1]["chat_template_kwargs"]["reasoning_effort"] == "none"
