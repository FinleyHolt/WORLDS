"""Every admitted detection gets a world-track identity, kept across a
revisit and apart across classes: ``_find_track_3d``'s exact-id match keys on
it, so two objects sharing a frame-local index never share an id.
"""
from __future__ import annotations

from worlds.perception.detection import DetectedObject
from worlds.perception.world_tracker import WorldTracker, WorldTrackerConfig


def _det(xy, conf, idx):
    return DetectedObject(
        world_xy=(float(xy[0]), float(xy[1])), label="parking",
        confidence=conf, source_tier="sam",
        metadata={"sam3_1_object_id": idx})


def test_a_low_conf_detection_still_earns_a_track_identity():
    """conf 0.41 with score_threshold 0.3 admitted it; the tracker must
    identify it. Two frames, two far-apart objects sharing the same
    frame-local index -> two DISTINCT wt_ ids."""
    tr = WorldTracker(WorldTrackerConfig())
    a = _det((1805.0, 908.0), 0.41, 0)
    tr.update([a])
    b = _det((2100.0, 908.0), 0.41, 0)     # same frame index, 295 m away
    tr.update([b])
    ta, tb = a.metadata.get("track_id"), b.metadata.get("track_id")
    assert ta and ta.startswith("wt_"), a.metadata
    assert tb and tb.startswith("wt_"), b.metadata
    assert ta != tb, (ta, tb)


def test_a_revisit_re_identifies_the_dormant_track():
    """Confirmed tracks are never deleted: a sighting after many misses
    binds back to the same wt_ id (the covariance inflates, capped, so the
    chi-square gate widens for re-acquisition)."""
    tr = WorldTracker(WorldTrackerConfig(n_init=2))
    first = _det((100.0, 100.0), 0.9, 0)
    tr.update([first])
    tr.update([_det((100.4, 99.8), 0.9, 0)])  # second hit: confirmed
    for _ in range(50):
        tr.update([])  # dormant
    again = _det((101.5, 100.5), 0.9, 0)
    tr.update([again])
    assert again.metadata["track_id"] == first.metadata["track_id"]


def test_the_class_gate_keeps_labels_apart():
    tr = WorldTracker(WorldTrackerConfig())
    car = _det((0.0, 0.0), 0.9, 0)
    tr.update([car])
    lot = _det((0.2, 0.1), 0.9, 0)
    lot.label = "car"
    tr.update([lot])
    assert lot.metadata["track_id"] != car.metadata["track_id"]
