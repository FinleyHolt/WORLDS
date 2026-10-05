"""A stop the Judge appends is examined like any other stop.

The paper's extensions "add stops over the requested objects", and a stop
is where the open questions are graded. An appended stop therefore carries
the questions the tour asked about its object, and its own stop id, so the
per-Reasoner idempotency guard (keyed by stop id) never mistakes a second
pass over one object for the first. The tour here asks ``buildings_7`` one
question at its first stop; the Judge asks to see ``buildings_7`` again,
twice, then commits. Vacuity floor: the sweep preps four stops.

An appended stop names no altitude, so the sweep renders it at the held
pose. The Examiner's prep and the scored replay read the stop's pose too,
and they must read the pose the frame was rendered from, not the config's
cruise and a north heading.
"""

from __future__ import annotations

import json
import types

from worlds.bench import run_citynav as rc
from worlds.bench.feature_tour import FeatureTour

_QUESTION = {"target_fid": "buildings_7", "question_ids": ["r0:q1"], "priority": 1.0}


class _Loop:
    """The engine surface the sweep touches; the Judge asks for two passes."""

    def __init__(self) -> None:
        self.state = types.SimpleNamespace(reasoner_alive_rids={0})
        self.runtime_graph = types.SimpleNamespace(
            nodes={"buildings_7": types.SimpleNamespace(centroid=(10.0, 20.0))}
        )
        self.preps: list[dict] = []
        self.rendered: list[tuple[float, float]] = []
        self.rounds: list[str] = []
        self.decisions = [
            {"terminal": "request_second_pass", "viewpoints_to_revisit": [{"target_fid": "buildings_7"}]},
            {"terminal": "request_second_pass", "viewpoints_to_revisit": [{"target_fid": "buildings_7"}]},
            None,
        ]

    def update_perception(self, *, altitude_m, heading_deg, **_kw) -> list:
        self.rendered.append((altitude_m, heading_deg))
        return []

    def snapshot(self):
        return None

    def advance_at_stop_prep(self, **kw):
        self.preps.append(kw)
        return types.SimpleNamespace(stop_id=kw["stop_id"])

    def advance_at_stop_reasoner_for_rid(self, *, rid, prep_record):
        self.rounds.append(prep_record.stop_id)
        return None, None

    def advance_at_stop_finalize(self, **_kw) -> None:
        return None

    def close_stop_round(self) -> None:
        return None

    def judge_tour_end(self, **_kw):
        return self.decisions.pop(0)


class _Sensor:
    def detect(self, _obs, _pose_xy, instruction_hint=None) -> list:
        return []


def _sweep(tmp_path, monkeypatch) -> tuple[_Loop, FeatureTour]:
    turn = tmp_path / "compile" / "turn_0000"
    turn.mkdir(parents=True)
    (turn / "tour.json").write_text(json.dumps({"stops": [
        {"stop_id": "stop_000", "pose": {"x": 10.0, "y": 20.0, "alt_m": 90.0, "heading_deg": 30.0},
         "observations": [_QUESTION]},
        {"stop_id": "stop_001", "pose": {"x": 40.0, "y": 50.0, "alt_m": 88.0, "heading_deg": 45.0},
         "observations": [{"target_fid": "roads_2", "question_ids": ["r1:q4"], "priority": 0.5}]},
    ]}))
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    monkeypatch.setattr(rc, "crop_observation", lambda *_a, **_k: None)
    cfg = rc.RunConfig(
        planner="tour", fov_m=0.0, sensor="nadir_1008_90", tile_scope="per_block",
        compliant_parallel=True, observation_backend="ortho", altitude_m=125.0,
    )
    tour = FeatureTour.from_tour_json(tmp_path)
    loop = _Loop()
    state = types.SimpleNamespace(
        pose_xy=(0.0, 0.0), altitude_m=120.0, heading_deg=0.0, step_idx=0, belief_snapshot=None,
    )
    assets = types.SimpleNamespace(
        raster=None, bounds=types.SimpleNamespace(x_min=0.0, y_min=0.0, x_max=200.0, y_max=200.0),
        cell_size_m=2.0, grid_shape=(100, 100),
    )
    episode = types.SimpleNamespace(map_name="birmingham_block_1", description="the tall building")
    rc._compliant_parallel_sweep(
        cfg=cfg, state=state, assets=assets, episode=episode, tile_frame=None,
        perception=_Sensor(), search_loop=loop, feature_tour=tour,
    )
    return loop, tour


def test_an_appended_stop_carries_its_objects_questions_and_its_own_id(tmp_path, monkeypatch):
    loop, tour = _sweep(tmp_path, monkeypatch)
    ids = [p["stop_id"] for p in loop.preps]
    assert len(ids) == 4 and len(set(ids)) == 4
    assert [vp.fid for vp in tour.viewpoints] == ids
    for prep in loop.preps[2:]:
        assert [o["question_ids"] for o in prep["observations"]] == [["r0:q1"]]
        assert prep["observations"][0]["target_fid"] == "buildings_7"
    # Each pass reaches the Reasoner: no stop is mistaken for an earlier one.
    assert loop.rounds == ids


def test_every_stop_is_prepped_and_replayed_at_the_pose_it_was_rendered_from(tmp_path, monkeypatch):
    loop, tour = _sweep(tmp_path, monkeypatch)
    assert [(p["alt_m"], p["heading_deg"]) for p in loop.preps] == loop.rendered
    assert [vp.altitude_m for vp in tour.viewpoints] == [alt for alt, _ in loop.rendered]
    # The appended stops hold the last stop's pose, not the 125 m cruise.
    assert loop.rendered[2:] == [(88.0, 45.0), (88.0, 45.0)]
