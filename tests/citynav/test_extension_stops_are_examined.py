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
and they must read the pose the frame was rendered from (the ortho crop's
position and altitude) and the held heading, not the config's cruise and a
north heading.
"""

from __future__ import annotations

import json
import types

import pytest

from tests.conftest import blank_observation
from worlds.search.feature_tour import FeatureTour

_QUESTION = {"target_fid": "buildings_7", "question_ids": ["r0:q1"], "priority": 1.0}


@pytest.fixture
def swept(tmp_path, monkeypatch, sweep, write_tour):
    """The sweep over a two-stop tour whose Judge asks to see ``buildings_7``
    twice, then falls through to the forced commit. Returns the loop and the
    tour as the sweep left them."""

    class Loop(sweep.Loop):
        def __init__(self) -> None:
            super().__init__(alive={0})
            self.runtime_graph = types.SimpleNamespace(
                nodes={"buildings_7": types.SimpleNamespace(centroid=(10.0, 20.0))}
            )
            self.preps: list[dict] = []
            self.rendered: list[tuple[tuple[float, float], float]] = []
            self.rounds: list[str] = []
            self.decisions = [
                {"terminal": "request_second_pass", "viewpoints_to_revisit": [{"target_fid": "buildings_7"}]},
                {"terminal": "request_second_pass", "viewpoints_to_revisit": [{"target_fid": "buildings_7"}]},
                None,
            ]

        def advance_at_stop_prep(self, **kw):
            self.preps.append(kw)
            return types.SimpleNamespace(stop_id=kw["stop_id"])

        def advance_at_stop_reasoner_for_rid(self, *, rid, prep_record, cancel_event):
            self.rounds.append(prep_record.stop_id)
            return None, None

        def judge_tour_end(self, **_kw):
            return self.decisions.pop(0)

    turn = tmp_path / "compile" / "turn_0000"
    turn.mkdir(parents=True)
    (turn / "tour.json").write_text(json.dumps({"stops": [
        {"stop_id": "stop_000", "pose": {"x": 10.0, "y": 20.0, "alt_m": 90.0, "heading_deg": 30.0},
         "observations": [_QUESTION]},
        {"stop_id": "stop_001", "pose": {"x": 40.0, "y": 50.0, "alt_m": 88.0, "heading_deg": 45.0},
         "observations": [{"target_fid": "roads_2", "question_ids": ["r1:q4"], "priority": 0.5}]},
    ]}))
    monkeypatch.setenv("SEARCH_COMPILE_WORKDIR", str(tmp_path))
    tour = FeatureTour.from_tour_json(turn / "tour.json")
    loop = Loop()
    # The control's cruise is 125 m: an appended stop must not fly at it.
    assert sweep.cfg.altitude_m == 125.0
    def crop(pose_xy, *, altitude_m, **_kw):
        """The ortho crop: the frame is rendered over ``pose_xy`` from ``altitude_m``."""
        loop.rendered.append(((float(pose_xy[0]), float(pose_xy[1])), float(altitude_m)))
        return blank_observation()

    sweep(loop, tour, description="the tall building", crop=crop)
    return loop, tour


def test_an_appended_stop_carries_its_objects_questions_and_its_own_id(swept):
    loop, tour = swept
    ids = [p["stop_id"] for p in loop.preps]
    assert len(ids) == 4 and len(set(ids)) == 4
    assert [vp.fid for vp in tour.viewpoints] == ids
    for prep in loop.preps[2:]:
        assert [o["question_ids"] for o in prep["observations"]] == [["r0:q1"]]
        assert prep["observations"][0]["target_fid"] == "buildings_7"
    # Each pass reaches the Reasoner: no stop is mistaken for an earlier one.
    assert loop.rounds == ids


def test_every_stop_is_prepped_and_replayed_at_the_pose_it_was_rendered_from(swept):
    loop, tour = swept
    assert [(tuple(p["pose_xy"]), p["alt_m"]) for p in loop.preps] == loop.rendered
    assert [vp.altitude_m for vp in tour.viewpoints] == [alt for _xy, alt in loop.rendered]
    # The appended stops hold the last stop's altitude and heading, not the
    # 125 m cruise and a north heading.
    assert [alt for _xy, alt in loop.rendered[2:]] == [88.0, 88.0]
    assert [p["heading_deg"] for p in loop.preps] == [30.0, 45.0, 45.0, 45.0]
