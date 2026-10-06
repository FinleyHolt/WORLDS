"""The examiner sees one marked view of the candidate's ground and may
name the mark that IS the operator's object.

Pins: the view renders with a legend in mark order; masks on or beside
the candidate are chosen spatially (a car on a lot rides the lot's view,
a far mask does not); the examiner-named fid enters the Judge's
candidate set first; the verdict schema requires the field.
"""
from __future__ import annotations

import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from worlds.perception.examiner_view import MAX_MARKS, Mark, render_marked_view
from worlds.search.reasoning.examiner_agent import _EXAMINER_VERDICT_SCHEMA, _clean_fid
from worlds.search.reasoning.packets import _render_observation_verdict_block
from worlds.search import perception_fold
from worlds.search.adjudication import runtime_examiner_candidate_fids
from worlds.search.examiner_marks import marks_for_target
from worlds.search.loop_state import StopPerception
from worlds.util.mask_region import MaskRegion


def _region(shape, r0, c0, r1, c1):
    full = np.zeros(shape, dtype=bool)
    full[r0:r1, c0:c1] = True
    return MaskRegion.from_full(full)


def test_marked_view_renders_with_legend_in_mark_order():
    shape = (400, 400)
    frame = np.full((*shape, 3), 90, dtype=np.uint8)
    marks = [
        Mark("detected_3", _region(shape, 100, 100, 140, 160), "white car; colour white x4"),
        Mark("detected_9", _region(shape, 150, 120, 170, 150), "red car; colour red x2"),
    ]
    out = render_marked_view(frame, marks, target_size=256)
    assert out is not None
    jpeg, legend = out
    img = Image.open(io.BytesIO(jpeg))
    assert max(img.size) <= 256
    assert legend == [
        "mark 1 = detected_3: white car; colour white x4",
        "mark 2 = detected_9: red car; colour red x2",
    ]
    # the badges and outlines are white strokes on a grey field: at least
    # a few hundred near-white pixels, none in the bare frame
    px = np.asarray(img.convert("RGB")).astype(int)
    white = int(((px > 235).all(axis=2)).sum())
    assert white > 300, white


def test_marked_view_refuses_flecks_and_foreign_frames():
    shape = (200, 200)
    frame = np.zeros((*shape, 3), dtype=np.uint8)
    fleck = Mark("detected_1", _region(shape, 10, 10, 12, 12), "?")
    assert render_marked_view(frame, [fleck]) is None
    other = Mark("detected_2", _region((300, 300), 10, 10, 60, 60), "?")
    assert render_marked_view(frame, [other]) is None
    assert render_marked_view(None, [other]) is None
    assert MAX_MARKS >= 20


@pytest.fixture
def _loop(bare_search_loop):
    """A loop over these runtime and prebake nodes, for one locked helper."""
    return lambda runtime_nodes, prebake_nodes: bare_search_loop(
        state=SimpleNamespace(runtime_graph=SimpleNamespace(nodes=runtime_nodes)),
        graph=SimpleNamespace(nodes=prebake_nodes),
    )


def test_marks_on_the_candidates_ground_are_chosen_spatially():
    shape = (300, 300)
    node = lambda bbox, centroid: SimpleNamespace(bbox=bbox, centroid=centroid)  # noqa: E731
    runtime = {
        "detected_car": node((20, 20, 22, 23), (21, 21)),      # inside the lot's box
        "detected_far": node((200, 200, 205, 205), (202, 202)),  # far away
        "detected_roof": node((60, 60, 70, 70), (65, 65)),      # beyond the margin
        "detected_edge": node((5, 5, 8, 8), (6, 6)),          # within the margin
    }
    prebake = {"parking_0": node((10, 10, 40, 40), (25, 25))}
    masks = {
        fid: {"mask": _region(shape, 10 * i, 10 * i, 10 * i + 30, 10 * i + 30), "wedge_idx": 0}
        for i, fid in enumerate(runtime)
    }
    graph = dict(runtime_nodes=runtime, prebake_nodes=prebake)
    chosen = [fid for fid, _ in marks_for_target("parking_0", masks, **graph)]
    assert "detected_far" not in chosen and "detected_roof" not in chosen
    assert set(chosen) == {"detected_car", "detected_edge"}
    assert chosen[0] == "detected_car"  # nearest the lot's centroid
    # a detection candidate leads with its own mask
    chosen = [fid for fid, _ in marks_for_target("detected_car", masks, **graph)]
    assert chosen[0] == "detected_car"


def test_examiner_named_fid_leads_the_judges_candidates():
    records = [
        {"candidate_fid": "parking_0", "target_fid": "parking_0", "satisfying_fid": "detected_3"},
        {"candidate_fid": "roads_1", "satisfying_fid": None},
    ]
    assert runtime_examiner_candidate_fids(records) == ["detected_3", "parking_0", "roads_1"]


def test_verdict_schema_requires_the_named_mark():
    assert "satisfying_fid" in _EXAMINER_VERDICT_SCHEMA["required"]
    assert _EXAMINER_VERDICT_SCHEMA["properties"]["satisfying_fid"]["type"] == ["string", "null"]
    assert _clean_fid("null") is None and _clean_fid("") is None and _clean_fid(" detected_4 ") == "detected_4"


def test_stop_packet_shows_the_named_mark():
    block = _render_observation_verdict_block(
        {
            "observation": {"target_fid": "parking_0", "intel_target": "the white car", "question_ids": [], "resolved_leaves": []},
            "verdict": {"predicates_passed": [], "predicates_failed": [], "predicates_unknown": [], "confidence": 0.8, "reasoning": "", "satisfying_fid": "detected_3"},
        }
    )
    assert "satisfying_fid=detected_3" in block


def test_update_perception_forwards_the_view_corners(bare_search_loop, monkeypatch):
    loop = bare_search_loop(state=SimpleNamespace(), _world_tracker=None,
                            _cfg=SimpleNamespace(belief_shrink_on_miss=False))
    seen = {}
    monkeypatch.setattr(perception_fold, "fold_stop", lambda state, **kw: seen.update(kw) or [])
    loop.update_perception(
        step_idx=0, pose_xy=(0.0, 0.0), altitude_m=100.0, heading_deg=0.0,
        instruction="x", detections=[], sensor_frames_rgb=[np.zeros((4, 4, 3), np.uint8)],
        view_corners_by_wedge=[((0, 0), (1, 0), (1, 1), (0, 1))],
    )
    assert seen["view_corners_by_wedge"] == [((0, 0), (1, 0), (1, 1), (0, 1))]


def test_each_stop_is_graded_on_its_own_frame(_loop):
    """A pass perceives every stop before it grades any. The Examiner's view
    for stop 0 is drawn on stop 0's frame after stop 1 is perceived; a stop
    whose own frame holds no mask of the candidate gets no view."""
    shape = (300, 300)
    car = SimpleNamespace(bbox=(20, 20, 30, 30), centroid=(25, 25), provenance="detected",
                          name="red car", tags={}, semantic_attributes={}, confidence=0.9)
    loop = _loop({"detected_car": car}, {})
    loop._state.perception_by_step = {
        0: StopPerception(frames=[np.full((*shape, 3), 40, np.uint8)], corners=None,
                          masks={"detected_car": {"mask": _region(shape, 100, 100, 160, 160), "wedge_idx": 0}}),
        1: StopPerception(frames=[np.full((*shape, 3), 210, np.uint8)], corners=None, masks={}),
    }
    with loop._lock:
        own = loop._build_examiner_crops_locked(target_fid="detected_car", questions=["red?"], frame_idx=0)
        later = loop._build_examiner_crops_locked(target_fid="detected_car", questions=["red?"], frame_idx=1)
        unseen = loop._build_examiner_crops_locked(target_fid="detected_car", questions=["red?"], frame_idx=9)
    assert len(own) == 1 and later == [] and unseen == []
    px = np.asarray(Image.open(io.BytesIO(own[0][1])).convert("L")).astype(int)
    assert np.median(px) < 120, "the view is drawn on stop 1's bright frame"
