"""One frame's sightings that land on one node are one view of it.

A stop's frame can split one object into several masks (SAHI tile
fragments). Every sighting in a batch that lands on the same node folds in
once: the node's footprint is the union of the fragments, its voxels gain
all of theirs, it counts one view, takes the highest confidence and the
largest fragment's attribute reads (a new node its name and tags too), and each of its relations is stored
once.
"""

from __future__ import annotations

import numpy as np

from worlds.sws.graph import MapObject, ObjectGraph, attach_mask_cache, upsert_tracked_detected_batch

H = W = 40


def _voxels(mask: np.ndarray) -> np.ndarray:
    """The mask's ground voxels on the 0.5 m lattice (4x the 2 m grid)."""
    rows, cols = np.nonzero(np.kron(mask, np.ones((4, 4), dtype=bool)))
    return np.stack([np.zeros_like(rows), rows, cols], axis=1).astype(np.int32)


def _sighting(track_id: str, rows: slice, cols: slice, *, colour: str = "red 1.00", confidence: float = 0.9,
              label: str = "car") -> dict:
    base = MapObject(
        id="pending", class_name="pois", name=label, tags={"label": label},
        centroid=(0, 0), bbox=(0, 0, 0, 0), cell_count=1, orientation=None,
        provenance="detected", semantic_attributes={"color": {colour: 1}},
    )
    mask = np.zeros((H, W), dtype=bool)
    mask[rows, cols] = True
    return {"track_id": track_id, "base_node": base, "grid_mask": mask, "confidence": confidence,
            "voxel_set": _voxels(mask), "voxel_z_range": (0.0, 0.5)}


def _graph() -> ObjectGraph:
    graph = ObjectGraph(nodes={}, edges={}, cell_size_m=2.0)
    attach_mask_cache(graph, (H, W))
    return graph


def _relations(graph: ObjectGraph, fid: str) -> list[tuple[str, str]]:
    return sorted((e.target_id, e.relation) for e in graph.edges[fid])


def test_a_nodes_fragments_in_one_frame_store_each_relation_once():
    graph = _graph()
    car, neighbour = upsert_tracked_detected_batch(
        graph, [_sighting("wt_0", slice(5, 7), slice(5, 7)), _sighting("wt_1", slice(7, 9), slice(5, 7))]
    )
    before = (_relations(graph, car), _relations(graph, neighbour))
    assert before == ([(neighbour, "adjacent")], [(car, "adjacent")])
    again = [_sighting("wt_0", slice(5, 7), slice(5, 7)) for _ in range(3)]
    assert upsert_tracked_detected_batch(graph, again) == [car, car, car]
    assert (_relations(graph, car), _relations(graph, neighbour)) == before


def test_a_nodes_fragments_in_one_frame_are_its_footprint_and_one_view():
    graph = _graph()
    (fid,) = upsert_tracked_detected_batch(graph, [_sighting("wt_0", slice(5, 9), slice(5, 9))])
    halves = [
        _sighting("wt_3", slice(5, 9), slice(5, 7), colour="black 1.00", confidence=0.5),
        _sighting("wt_4", slice(5, 9), slice(7, 9), colour="red 0.60 / gray 0.40", confidence=0.7),
        _sighting("wt_5", slice(5, 9), slice(8, 9), colour="white 1.00", confidence=0.2),
    ]
    assert upsert_tracked_detected_batch(graph, halves) == [fid, fid, fid]
    node = graph.nodes[fid]
    assert (node.cell_count, node.centroid, node.bbox) == (16, (6, 6), (5, 5, 8, 8))
    assert node.observation_count == 2
    assert node.confidence == (0.9 + 0.7) / 2
    assert node.semantic_attributes["color"] == {"red 1.00": 1, "black 1.00": 1}
    assert node.track_id == "wt_3"
    assert {tuple(v) for v in node.voxels} == {tuple(v) for v in _voxels(halves[0]["grid_mask"] | halves[1]["grid_mask"])}


def test_a_new_objects_fragments_in_one_frame_start_one_node_with_one_view():
    graph = _graph()
    whole = _sighting("wt_0", slice(5, 9), slice(5, 9), colour="red 1.00", confidence=0.6, label="red car")
    inner = _sighting("wt_1", slice(5, 9), slice(7, 9), colour="black 1.00", confidence=0.8)
    fids = upsert_tracked_detected_batch(graph, [inner, whole])
    assert fids[0] == fids[1] and list(graph.nodes) == [fids[0]]
    node = graph.nodes[fids[0]]
    assert (node.cell_count, node.centroid, node.observation_count) == (16, (6, 6), 1)
    assert node.confidence == 0.8
    assert node.semantic_attributes["color"] == {"red 1.00": 1}
    assert node.track_id == "wt_0"
    assert (node.name, node.tags) == ("red car", {"label": "red car"})
