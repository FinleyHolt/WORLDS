"""The tour resolves any prior fid the graph carries.

The OSM bake mints ``<category>_<i>`` ids. The viewpoint picker's feature
dict, the target lookup, and the workdir tour reader all address a prior by
that fid; a filter on one id family here empties every tour.
"""

from __future__ import annotations

import json

import numpy as np

from worlds.bench.eval import WorldBounds
from worlds.bench.feature_tour import FeatureTour
from worlds.search.reasoning.tour_synth import (
    _runtime_graph_to_prior_features,
    _target_xy_from_features,
)
from worlds.sws.graph.model import MapObject, ObjectGraph

_BOUNDS = (100.0, 200.0, 500.0, 600.0)
_CELL_M = 2.0


def _node(fid: str, cls: str, cells: list[list[int]], provenance: str = "prebaked") -> MapObject:
    arr = np.asarray(cells, dtype=np.int32)
    return MapObject(
        id=fid,
        class_name=cls,
        name=None,
        tags={"source": "osm"},
        centroid=(int(arr[:, 0].mean()), int(arr[:, 1].mean())),
        bbox=(int(arr[:, 0].min()), int(arr[:, 1].min()), int(arr[:, 0].max()), int(arr[:, 1].max())),
        cell_count=len(cells),
        orientation=None,
        orientation_confidence=0.0,
        provenance=provenance,
        cells=arr,
    )


def _graph() -> ObjectGraph:
    nodes = {
        "buildings_0": _node("buildings_0", "buildings", [[10, 10], [10, 11], [11, 10], [11, 11]]),
        "roads_1": _node("roads_1", "roads", [[20, 5], [20, 6], [20, 7]]),
        "detected_0": _node("detected_0", "car", [[30, 30]], provenance="detected"),
    }
    return ObjectGraph(nodes=nodes, edges={fid: [] for fid in nodes}, cell_size_m=_CELL_M)


def test_prior_features_carry_every_prior_fid_and_skip_detections():
    feats = _runtime_graph_to_prior_features(_graph())
    assert set(feats) == {"buildings", "roads"}
    fids = {f["fid"] for rows in feats.values() for f in rows}
    assert fids == {"buildings_0", "roads_1"}


def test_target_xy_resolves_by_fid():
    feats = _runtime_graph_to_prior_features(_graph())
    xy = _target_xy_from_features(feats, "roads_1", _BOUNDS, _CELL_M)
    assert xy == (100.0 + (6 + 0.5) * _CELL_M, 200.0 + (20 + 0.5) * _CELL_M)
    assert _target_xy_from_features(feats, "detected_0", _BOUNDS, _CELL_M) is None
    assert _target_xy_from_features(feats, "cityref_7", _BOUNDS, _CELL_M) is None


def test_workdir_tour_visits_osm_ids(tmp_path):
    turn = tmp_path / "compile" / "turn_0000"
    turn.mkdir(parents=True)
    (turn / "candidates.json").write_text(
        json.dumps({"candidates": [{"mask_id": "buildings_0", "prob": 0.7}]})
    )
    (turn / "finalized").mkdir()
    (turn / "finalized" / "r0.json").write_text(
        json.dumps({"program": {"layers": [{"source": "features:ids=roads_1"}]}})
    )
    tour = FeatureTour.from_workdir(
        tmp_path,
        runtime_graph=_graph(),
        bounds=WorldBounds(*_BOUNDS),
        cell_size_m=_CELL_M,
        start_xy=(100.0, 200.0),
        dedup_radius_m=0.0,
    )
    assert {vp.fid for vp in tour.viewpoints} == {"buildings_0", "roads_1"}
