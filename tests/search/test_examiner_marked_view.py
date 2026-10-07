"""The examiner sees one marked view of the candidate's ground and may
name the mark that IS the operator's object.

Pins: the view renders with a legend in mark order; masks on or beside
the candidate are chosen spatially (a car on a lot rides the lot's view,
a far mask does not), nearest first; each stop is graded on its own frame,
and a candidate the frame does not show is graded from text; the
examiner-named fid enters the Judge's candidate set first; the verdict
schema requires the field. The views are read off the Examiner's request
to the loopback serve, the stop's frame folded through the loop's own
perception step.
"""
from __future__ import annotations

import io
import re
from types import SimpleNamespace

import numpy as np
from PIL import Image

from tests.wire import examined, grade_stop, map_object, perceive_stop, reasoner_record
from worlds.perception.examiner_view import MAX_MARKS, Mark, render_marked_view
from worlds.search.adjudication import runtime_examiner_candidate_fids
from worlds.search.examiner_marks import mark_caption
from worlds.search.feature_tour import TourViewpoint
from worlds.search.reasoning.examiner_agent import _EXAMINER_VERDICT_SCHEMA, _clean_fid
from worlds.search.reasoning.packets import _render_observation_verdict_block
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


FRAME_PX = 100


def _box(r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    mask = np.zeros((FRAME_PX, FRAME_PX), dtype=bool)
    mask[r0:r1 + 1, c0:c1 + 1] = True
    return mask


#: The frame is 100 px over the 100 m square around (100, 100), on a grid of
#: 2 m cells from the origin; the lot's grid box is rows 42-58 and columns
#: 40-60. Listed in the order the segmenter returned them, each with the
#: grid box it folds onto:
MASKS = [
    ("shed", _box(10, 15, 38, 43), 0.3),    # rows 67-69: 9 rows north, just past the margin
    ("roof", _box(12, 17, 54, 59), 0.5),    # rows 66-68: 8 rows north, on the margin
    ("pallet", _box(82, 87, 60, 65), 0.2),  # rows 31-33: 9 rows south, just past it
    ("crate", _box(80, 85, 48, 53), 0.6),   # rows 32-34: 8 rows south, on the margin
    ("cone", _box(50, 55, 10, 15), 0.4),    # cols 30-32: 8 columns west, on the margin
    ("bin", _box(44, 49, 86, 91), 0.7),     # cols 68-70: 8 columns east, on the margin
    ("post", _box(64, 69, 88, 93), 0.25),   # cols 69-71: 9 columns east, just past it
    ("car", _box(46, 51, 48, 53), 0.91),    # rows and cols 49-51: on the lot's centroid
]
CAR = MASKS[-1]
ASKED = {"target_fid": "parking_0", "question_ids": ["r0::q1"]}
LEAF = {"id": "r0::q1", "kind": "leaf", "text": "is a white car in the lot?",
        "referent_fid": "parking_0", "attribute_axis": "other"}


def _a_lot(engine):
    loop = engine([map_object("parking_0", (50, 50), cls="parking", half=(8, 10))],
                  reasoners=[reasoner_record(0, target_noun="car", observations=[ASKED],
                                             questions=[LEAF], concepts=["car"])],
                  instruction="the white car in the lot")
    engine.serve.commit_fid = "parking_0"
    return loop


def _frame(level: int, masks) -> np.ndarray:
    rgb = np.full((FRAME_PX, FRAME_PX, 3), level, np.uint8)
    for _label, mask, _conf in masks:
        rgb[mask] = (235, 235, 235)
    return rgb


def _perceive(engine, loop, step, masks, level=110):
    perceive_stop(loop, step, masks, center_xy=(100.0, 100.0), half_m=50.0, tile=engine.tile,
                  frame_px=FRAME_PX, rgb=_frame(level, masks))


def _grade(engine, loop, step, target="parking_0"):
    asked = dict(ASKED, target_fid=target)
    grade_stop(loop, TourViewpoint(fid=f"stop_{step:03d}", xy=(100.0, 100.0), observations=(asked,)),
               workdir=engine.workdir, step_idx=step)


def test_marks_on_the_candidates_ground_are_chosen_spatially_nearest_first(engine):
    """The view of a lot leads with the lot's own footprint (projected
    through the frame's corners, which the fold kept), then every mask on
    the lot or within eight cells of it, on any side, nearest its centroid
    first; each caption names its label, colour, confidence and place. A
    mask past the margin is left out."""
    loop = _a_lot(engine)
    _perceive(engine, loop, 0, MASKS)
    fid = {node.name: f for f, node in loop.runtime_graph.nodes.items() if node.name}
    _grade(engine, loop, 0)

    text, (view,) = examined(engine.serve.bodies("examine")[0])
    legend = [line.strip() for line in text.split("legend:", 1)[1].splitlines() if "mark " in line]
    assert [line.split(":", 1)[0] for line in legend] == ["mark 1 = parking_0"] + [
        f"mark {i} = {fid[name]}" for i, name in enumerate(("car", "crate", "roof", "bin", "cone"), 2)]
    assert legend[0] == "mark 1 = parking_0: the candidate's own map footprint (parking)"
    assert re.fullmatch(rf"mark 2 = {fid['car']}: car; colour [a-z]+ \d+%(, [a-z]+ \d+%)?; conf 0\.91; "
                        r"world_xy=\(101\.0, 101\.0\)", legend[1]), legend[1]
    assert all(fid[name] not in text for name in ("shed", "pallet", "post"))


def test_a_detection_candidate_leads_its_view_with_its_own_mask(engine):
    """A candidate segmented at this stop is marked first by its own mask
    (no footprint is drawn for it), then by what sits beside it, once each."""
    loop = _a_lot(engine)
    beside = [CAR, ("scooter", _box(40, 43, 56, 59), 0.6)]
    _perceive(engine, loop, 0, beside)
    fid = {node.name: f for f, node in loop.runtime_graph.nodes.items() if node.name}
    _grade(engine, loop, 0, target=fid["car"])

    text, (_view,) = examined(engine.serve.bodies("examine")[0])
    legend = [line.strip() for line in text.split("legend:", 1)[1].splitlines() if "mark " in line]
    assert [line.split(":", 1)[0] for line in legend] == [f"mark 1 = {fid['car']}", f"mark 2 = {fid['scooter']}"]
    assert legend[0].startswith(f"mark 1 = {fid['car']}: car; colour ")


def test_the_legend_caption_names_label_colour_votes_confidence_and_place():
    """The two largest colour shares over the views that voted, largest first."""
    node = SimpleNamespace(name=None, tags={"label": "car"}, class_name="pois", confidence=0.9,
                           semantic_attributes={"color": {"white": 1, "red": 3, "gray": 2}})
    caption = mark_caption("detected_1", runtime_nodes={"detected_1": node},
                           world_xy={"detected_1": (12.0, 34.5)}.get)
    assert caption == "car; colour red 50%, gray 33% over 6 views; conf 0.90; world_xy=(12.0, 34.5)"
    assert mark_caption("detected_9", runtime_nodes={}, world_xy=lambda fid: None) == "(no node)"


def test_each_stop_is_graded_on_its_own_frame(engine):
    """A pass perceives every stop before it grades any. The Examiner's view
    for stop 0 is drawn on stop 0's dark frame after stop 1's bright one is
    perceived; once stop 0 is finalized its frame is released, and a later
    grading on that frame has no view to draw."""
    loop = _a_lot(engine)
    car = [CAR]
    _perceive(engine, loop, 0, car, level=40)
    _perceive(engine, loop, 1, [], level=210)
    _grade(engine, loop, 0)
    _grade(engine, loop, 1)
    _grade(engine, loop, 0)

    own, later, released = (examined(body) for body in engine.serve.bodies("examine"))
    assert len(own[1]) == 1 and np.median(own[1][0]) < 120, "stop 0 was drawn on another frame"
    assert len(later[1]) == 1 and np.median(later[1][0]) > 150
    assert released[1] == [] and "CROPS" not in released[0]


def test_a_candidate_the_frame_does_not_show_is_examined_from_text(engine):
    """A stop whose frame neither shows the candidate's footprint nor holds a
    mask on or beside it gives the Examiner no view: its request carries no
    image and no marked view, and the candidate is still graded."""
    loop = _a_lot(engine)
    far_car = [("car", _box(45, 54, 45, 54), 0.9)]  # the frame's centre: grid rows and cols 84-86
    perceive_stop(loop, 0, far_car, center_xy=(170.0, 170.0), half_m=20.0, tile=engine.tile,
                  frame_px=FRAME_PX, rgb=_frame(110, far_car))
    _grade(engine, loop, 0)

    (body,) = engine.serve.bodies("examine")
    text, views = examined(body)
    assert views == [] and "marked view" not in text
    assert "parking_0" in text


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
        }, with_verdict=True
    )
    assert "satisfying_fid=detected_3" in block


def test_a_valid_mark_past_the_first_max_marks_still_shows_when_flecks_lead(monkeypatch):
    """The view keeps the first ``MAX_MARKS`` marks that can be drawn, so
    flecks ahead of a real mask never crowd it out."""
    from worlds.search import examiner_marks

    shape = (200, 200)
    flecks = [(f"detected_{i}", {"mask": _region(shape, 10, 10, 12, 12)}) for i in range(MAX_MARKS)]
    real = ("detected_99", {"mask": _region(shape, 50, 50, 90, 90)})
    monkeypatch.setattr(examiner_marks, "footprint_mark", lambda *a, **k: None)
    monkeypatch.setattr(examiner_marks, "marks_for_target", lambda *a, **k: [*flecks, real])
    monkeypatch.setattr(examiner_marks, "mark_caption", lambda fid, **k: fid)
    record = SimpleNamespace(frame=np.zeros((*shape, 3), dtype=np.uint8), corners=None, masks={})
    views = examiner_marks.marked_views(
        record, target_fid="parking_1", runtime_graph=SimpleNamespace(nodes={}),
        tile_origin_xy=(0.0, 0.0), cell_size_m=1.0, world_xy=lambda fid: None)
    assert len(views) == 1 and "mark 1 = detected_99" in views[0][0]


def test_a_candidate_whose_own_mask_is_a_fleck_is_examined_from_text(monkeypatch):
    """Mark 1 is the candidate whenever the candidate has a mark: when its own
    mask at this stop is too small to draw, the view would lead with a
    neighbour, so the Examiner takes the text path instead."""
    from worlds.search import examiner_marks

    shape = (200, 200)
    own = ("detected_5", {"mask": _region(shape, 50, 50, 53, 53)})
    beside = ("detected_7", {"mask": _region(shape, 60, 60, 90, 90)})
    monkeypatch.setattr(examiner_marks, "footprint_mark", lambda *a, **k: None)
    monkeypatch.setattr(examiner_marks, "marks_for_target", lambda *a, **k: [own, beside])
    monkeypatch.setattr(examiner_marks, "mark_caption", lambda fid, **k: fid)
    record = SimpleNamespace(frame=np.zeros((*shape, 3), dtype=np.uint8), corners=None, masks={})
    views = examiner_marks.marked_views(
        record, target_fid="detected_5", runtime_graph=SimpleNamespace(nodes={}),
        tile_origin_xy=(0.0, 0.0), cell_size_m=1.0, world_xy=lambda fid: None)
    assert views == []
