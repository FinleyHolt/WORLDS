"""The 3D track matcher builds each node's voxel keys once per belief.

``_find_track_3d`` runs for every fresh detection at a stop against every
runtime node of its class. A node's belief is replaced, never mutated, on
each update, so its voxel count, z range and sorted keys are computed once
per belief and reused by every later match; the detection's own keys are
built once per call. The matches are the ones the plain loop makes: a
seeded multi-stop sequence, with churned track ids, overlapping objects of
several classes and growing beliefs, matches identically call for call.
"""

from __future__ import annotations

import numpy as np

from worlds.sws.graph import MapObject, ObjectGraph, attach_mask_cache, runtime, runtime_match
from worlds.sws.graph import classmap, upsert_tracked_detected_batch

H = W = 80
_Z_TOP_M = {"pois": 2.0, "buildings": 15.0, "parking": 0.5, "natural": 8.0}


def _reference_find_track_3d(graph, track_id, *, class_name, voxel_set, voxel_z_range,
                             z_gap_max_m=runtime_match.Z_GAP_MAX_M):
    """The matcher as a plain loop: every candidate's voxels re-read and
    re-keyed on every call."""
    for fid, node in graph.nodes.items():
        if node.provenance == "detected" and node.track_id == track_id:
            return fid
    if voxel_set.shape[0] == 0:
        return None
    best_inter, best_fid = -1, None
    sam_keys = classmap.voxels_to_keys(voxel_set)
    for fid, node in graph.nodes.items():
        if node.provenance != "detected" or node.class_name != class_name:
            continue
        if node.mask_belief is None or not node.mask_belief[0]:
            continue
        cand = np.asarray(node.mask_belief[0], dtype=np.int32).reshape(-1, 3)
        if not classmap.z_ranges_compatible(voxel_z_range, classmap.voxel_z_range(cand),
                                            gap_max_m=z_gap_max_m):
            continue
        inter = int(np.intersect1d(sam_keys, classmap.voxels_to_keys(cand)).size)
        frac_in, frac_of = inter / voxel_set.shape[0], inter / cand.shape[0]
        if runtime_match._rules_match(frac_in, frac_of) and inter > best_inter:
            best_inter, best_fid = inter, fid
    return best_fid


def _objects(rng: np.random.Generator, n: int) -> list[dict]:
    objects = []
    for i in range(n):
        cls = str(rng.choice(sorted(_Z_TOP_M)))
        r0, c0 = (int(v) for v in rng.integers(2, H - 16, size=2))
        h, w = (int(v) for v in rng.integers(1, 12, size=2))
        objects.append({"cls": cls, "box": (r0, c0, h, w), "track": f"wt_{i}"})
    return objects


def _sighting(rng: np.random.Generator, obj: dict) -> dict:
    r0, c0, h, w = obj["box"]
    dr, dc = (int(v) for v in rng.integers(-1, 2, size=2))
    r0, c0 = r0 + dr, c0 + dc
    mask = np.zeros((H, W), dtype=bool)
    mask[r0 : r0 + h, c0 : c0 + w] = True
    z_top = int(_Z_TOP_M[obj["cls"]] / classmap.VOXEL_LENGTH_M)
    rr, cc = np.meshgrid(np.arange(r0 * 4, (r0 + h) * 4), np.arange(c0 * 4, (c0 + w) * 4), indexing="ij")
    zz = rng.integers(0, max(1, z_top), size=rr.size)
    voxels = np.stack([zz, rr.ravel(), cc.ravel()], axis=1).astype(np.int32)
    voxels = np.unique(voxels[rng.random(voxels.shape[0]) < 0.8], axis=0)
    if rng.random() < 0.5:
        obj["track"] = f"wt_{int(rng.integers(1000, 10**6))}"  # the tracker re-bore it
    base = MapObject(
        id="pending", class_name=obj["cls"], name=obj["cls"], tags={}, centroid=(0, 0),
        bbox=(0, 0, 0, 0), cell_count=1, orientation=None, provenance="detected",
    )
    return {
        "track_id": obj["track"], "base_node": base, "grid_mask": mask, "confidence": 0.8,
        "voxel_set": voxels, "voxel_z_range": classmap.voxel_z_range(voxels),
    }


def _fly(monkeypatch, matcher_check) -> ObjectGraph:
    shipped = runtime_match._find_track_3d

    def checked(graph, track_id, **kwargs):
        got = shipped(graph, track_id, **kwargs)
        matcher_check(graph, track_id, kwargs, got)
        return got

    monkeypatch.setattr(runtime_match, "_find_track_3d", checked)
    monkeypatch.setattr(runtime, "_find_track_3d", checked)
    rng = np.random.default_rng(11)
    graph = ObjectGraph(nodes={}, edges={}, cell_size_m=2.0)
    attach_mask_cache(graph, (H, W))
    objects = _objects(rng, 40)
    for _stop in range(8):
        seen = [o for o in objects if rng.random() < 0.6]
        upsert_tracked_detected_batch(graph, [_sighting(rng, o) for o in seen])
    return graph


def test_every_match_of_a_seeded_sequence_is_the_plain_loops(monkeypatch):
    paths = {"track_id": 0, "coverage": 0, "none": 0}

    def same_as_reference(graph, track_id, kwargs, got):
        assert got == _reference_find_track_3d(graph, track_id, **kwargs)
        by_id = any(n.track_id == track_id for n in graph.nodes.values())
        paths["track_id" if by_id else ("coverage" if got else "none")] += 1

    graph = _fly(monkeypatch, same_as_reference)
    assert sum(paths.values()) > 150 and min(paths.values()) > 10, paths
    assert len({n.class_name for n in graph.nodes.values()}) == 4


def test_a_nodes_voxel_keys_are_built_once_per_belief(monkeypatch):
    keyed: list[int] = []
    real = classmap.voxels_to_keys

    def counting(voxels):
        keyed.append(int(voxels.shape[0]))
        return real(voxels)

    monkeypatch.setattr(classmap, "voxels_to_keys", counting)
    monkeypatch.setattr(runtime_match, "voxels_to_keys", counting, raising=False)
    beliefs: dict[int, object] = {}  # held, so no two beliefs share an id
    calls = [0]

    def count_beliefs(graph, track_id, kwargs, got):
        calls[0] += 1
        beliefs.update((id(n.mask_belief), n.mask_belief) for n in graph.nodes.values() if n.mask_belief)

    graph = _fly(monkeypatch, count_beliefs)
    assert len(graph.nodes) > 20
    # One keying per match call (the detection's) and one per belief a
    # match ever read, never one per candidate per call.
    assert len(keyed) <= calls[0] + len(beliefs), (len(keyed), calls[0], len(beliefs))
