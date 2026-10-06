"""A detection seen again at a later stop is the same runtime node, refined.

Paper §III-B, Updates from perception: repeated detections of the same
object across stops are merged into a single runtime node; unmatched ones
instantiate new nodes. A re-sighting is matched by the world tracker's
identity first (it follows an object across a position shift no footprint
overlap would bridge), then by the 3D voxels it covers whatever it was
labelled, then, with no voxels, by its footprint within its class; a
detection the fold could not project onto the grid is matched by place. A
merge counts the observation, keeps the confidence as the mean over them,
takes the latest frame's footprint and track, and grows the node's 3D
belief with the voxels it had not covered. Every sighting is also one
evidence item, which the next compile reads.

Each stop's frame is segmented and folded through the loop's own perception
step (``tests.wire.perceive_stop``), as the sweep folds a pass.
"""

from __future__ import annotations

import numpy as np

from tests.wire import map_object, perceive_stop


def _box(r0: int, r1: int, c0: int, c1: int, px: int = 100) -> np.ndarray:
    mask = np.zeros((px, px), dtype=bool)
    mask[r0:r1 + 1, c0:c1 + 1] = True
    return mask


def _detected(loop) -> dict:
    return {fid: node for fid, node in loop.runtime_graph.nodes.items() if node.provenance == "detected"}


def _a_lot(engine):
    return engine([map_object("parking_0", (50, 50), cls="parking", half=8)])


def test_a_car_seen_from_two_stops_is_one_node_each_sighting_refines(engine):
    loop = _a_lot(engine)
    kw = dict(half_m=50.0, tile=engine.tile)
    # The same car from two stops 10 m apart, seen longer from the second.
    perceive_stop(loop, 0, [("car", _box(46, 51, 48, 53), 0.9)], center_xy=(100.0, 100.0), **kw)
    (fid, node), = _detected(loop).items()
    first_voxels = len(node.mask_belief[0])
    perceive_stop(loop, 1, [("car", _box(43, 51, 58, 63), 0.5)], center_xy=(90.0, 100.0), **kw)

    assert list(_detected(loop)) == [fid]
    assert node.observation_count == 2 and node.confidence == 0.7
    assert node.bbox == (49, 49, 53, 51) and node.centroid == (51, 50)  # the latest frame's footprint
    assert len(node.evidence_refs) == 2
    assert len(node.mask_belief[0]) > first_voxels  # the belief grew by the voxels newly seen

    # Relabelled at a third stop: the tracker's class gate gives it a new
    # identity, and the voxels it covers find the node regardless.
    track = node.track_id
    perceive_stop(loop, 2, [("vehicle", _box(46, 51, 58, 63), 0.7)], center_xy=(90.0, 100.0), **kw)
    assert list(_detected(loop)) == [fid]
    assert node.observation_count == 3 and node.track_id != track
    assert node.bbox == (49, 49, 51, 51)


def test_a_small_object_the_tracker_follows_across_a_shift_is_one_node(engine):
    """A 2 m bollard seen 2.5 m apart covers none of the voxels it covered
    before: only the tracker's identity carries it across."""
    loop = _a_lot(engine)
    kw = dict(center_xy=(100.0, 100.0), half_m=50.0, tile=engine.tile, frame_px=200)
    perceive_stop(loop, 0, [("bollard", _box(100, 103, 60, 63, 200), 0.9)], **kw)
    perceive_stop(loop, 1, [("bollard", _box(100, 103, 65, 68, 200), 0.9)], **kw)

    (node,) = _detected(loop).values()
    assert node.observation_count == 2


def test_without_voxels_a_sighting_rematches_by_its_footprint(engine):
    """A frame with no voxels: a re-sighting the tracker gives a new
    identity (relabelled) is matched by its footprint's overlap within its
    class."""
    loop = _a_lot(engine)
    kw = dict(center_xy=(100.0, 100.0), half_m=50.0, tile=engine.tile, voxels=False)
    perceive_stop(loop, 0, [("car", _box(46, 51, 48, 53), 0.9)], **kw)
    perceive_stop(loop, 1, [("van", _box(46, 51, 50, 55), 0.5)], **kw)

    (node,) = _detected(loop).values()
    assert node.observation_count == 2 and node.mask_belief is None
    assert node.bbox == (49, 50, 51, 52)


def test_a_sighting_the_fold_could_not_project_merges_by_place(engine):
    """A frame the fold had no ground projection for: each detection is
    matched by place, and the merge adds its colour vote to the node's."""
    loop = _a_lot(engine)
    kw = dict(center_xy=(100.0, 100.0), half_m=50.0, tile=engine.tile, project=False)
    perceive_stop(loop, 0, [("car", _box(46, 51, 48, 53), 0.9)], **kw)
    perceive_stop(loop, 1, [("car", _box(46, 51, 48, 53), 0.5)], **kw)

    (node,) = _detected(loop).values()
    assert node.observation_count == 2 and node.confidence == 0.7
    (votes,) = node.semantic_attributes["color"].values()
    assert votes == 2


class _RecordingCompiler:
    """A compiler that records the input each compile is handed and keeps
    no Reasoner."""

    vllm_url, api_key, model = "", "", "m"

    def __init__(self) -> None:
        self.inputs: list = []

    def compile(self, compiler_input, **_kw) -> dict:
        self.inputs.append(compiler_input)
        return {"alive_rids": [], "reasoners": [], "ensemble": {}}


def test_every_sighting_is_evidence_a_follow_on_compile_reads(engine):
    """Each detection folded lands one sensor-update evidence item, which the
    next compile's input carries; the node keeps a reference to each."""
    compiler = _RecordingCompiler()
    loop = engine([map_object("parking_0", (50, 50), cls="parking", half=8)], compiler=compiler)
    kw = dict(center_xy=(100.0, 100.0), half_m=50.0, tile=engine.tile)
    perceive_stop(loop, 0, [("car", _box(46, 51, 48, 53), 0.9), ("van", _box(20, 25, 70, 75), 0.6)], **kw)
    perceive_stop(loop, 1, [("car", _box(46, 51, 48, 53), 0.8)], **kw)

    loop.update_compile(step_idx=2, pose_xy=(100.0, 100.0), altitude_m=120.0, heading_deg=0.0,
                        instruction="the van by the lot")
    (seen,) = compiler.inputs
    items = [e for e in seen.evidence_log if e.kind == "sensor_update"]
    assert [e.raw["label"] for e in items] == ["car", "van", "car"]
    car = next(n for n in loop.runtime_graph.nodes.values() if n.name == "car")
    assert set(car.evidence_refs) == {items[0].id, items[2].id}
