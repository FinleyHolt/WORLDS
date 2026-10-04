"""A prior's colour is read off its projected footprint.

No detection confirms a map feature; the frame does. Each in-view prior's
mask-cache cells are projected into the frame through the inverse of the
view affine, the M6 extractor reads the pixels under them, and the read
lands on the prior under the best-view rule.
"""
from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np

from worlds.perception.geolocate import footprint_region, frame_px_of_world
from worlds.perception.viz.color import color_from_mask_m6, color_from_mask_m6_bounded
from worlds.util.mask_region import MaskRegion
from worlds.search.search_loop import SearchLoop
from worlds.sws.graph import MapObject, ObjectGraph, attach_mask_cache, upsert_prior_percept
from worlds.sws.graph.provenance import build_confirmed_set
from worlds.sws.graph.runtime import apply_best_view_color

VIEW = ((0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0))  # FL, FR, BR, BL


def test_inverse_affine_round_trips_the_forward_one():
    corners = ((100.0, 200.0), (130.0, 240.0), (90.0, 270.0), (60.0, 230.0))  # rotated square
    h, w = 101, 101
    rows = np.array([0, 50, 100, 25], dtype=np.float64)
    cols = np.array([0, 50, 100, 75], dtype=np.float64)
    (flx, fly), (frx, fry), _, (blx, bly) = corners
    u, v = cols / (w - 1), rows / (h - 1)
    xs = flx + u * (frx - flx) + v * (blx - flx)
    ys = fly + u * (fry - fly) + v * (bly - fly)
    r2, c2 = frame_px_of_world(corners, (h, w), xs, ys)
    assert np.allclose(r2, rows) and np.allclose(c2, cols)


def _lot():
    return MapObject(
        id="parking_0", class_name="parking", name=None, tags={},
        centroid=(7, 7), bbox=(5, 5, 9, 9), cell_count=25, orientation=None,
    )


def test_best_view_replaces_only_from_a_larger_view():
    lot = _lot()
    assert apply_best_view_color(lot, {"color": "red 0.9", "color_conf": "0.9"}, 100)
    assert lot.semantic_attributes["color"] == {"red 0.9": 1}
    assert not apply_best_view_color(lot, {"color": "blue 0.9"}, 100)  # not strictly larger
    assert apply_best_view_color(lot, {"color": "blue 0.9"}, 101)
    assert lot.semantic_attributes["color"] == {"blue 0.9": 1}
    assert "color_conf" not in lot.semantic_attributes  # absent keys clear
    graph = ObjectGraph(nodes={"parking_0": lot}, edges={}, cell_size_m=2.0)
    assert upsert_prior_percept(graph, "parking_0", {"color": "red 0.8"}, px=50, now=1.0)
    assert lot.observation_count == 1 and lot.first_seen_t == 1.0
    assert not upsert_prior_percept(graph, "nope", {"color": "red"}, px=1)
    assert build_confirmed_set(graph) == {"parking_0"}


def test_sweep_reads_the_lot_red_off_the_frame():
    lot = _lot()
    graph = ObjectGraph(nodes={"parking_0": lot}, edges={}, cell_size_m=2.0)
    attach_mask_cache(graph, (20, 20))
    frame = np.full((200, 200, 3), 40, dtype=np.uint8)
    frame[50:100, 50:100] = (220, 30, 30)  # the lot's cells 5..9 at 0.2 m/px
    loop = SearchLoop.__new__(SearchLoop)
    loop._state = SimpleNamespace(runtime_graph=graph)
    loop._lock = threading.RLock()
    with loop._lock:
        n = loop._read_prior_percepts_locked(
            frames=[frame], corners=[VIEW], bounds_min=(0.0, 0.0), cell_size_m=2.0, now=5.0
        )
    assert n == 1
    assert lot.observation_count == 1 and lot.best_view_px > 0
    (colour,) = lot.semantic_attributes["color"].keys()
    assert "red" in colour
    assert build_confirmed_set(graph) == {"parking_0"}
    # the same view again bumps the sighting but keeps the read
    with loop._lock:
        loop._read_prior_percepts_locked(
            frames=[frame], corners=[VIEW], bounds_min=(0.0, 0.0), cell_size_m=2.0, now=6.0
        )
    assert lot.observation_count == 2


def test_footprint_region_draws_the_cells_and_refuses_degenerate_corners():
    cells = np.array([[r, c] for r in range(5, 10) for c in range(5, 10)], dtype=np.int32)
    region = footprint_region(cells, (0.0, 0.0), 2.0, VIEW, (200, 200))
    assert region is not None
    r0, c0, r1, c1 = region.bbox
    assert 45 <= r0 <= 52 and 95 <= r1 <= 105 and 45 <= c0 <= 52 and 95 <= c1 <= 105
    assert 2000 <= region.area <= 3200  # ~50 px square, drawn as 25 cell squares
    assert footprint_region(cells[:0], (0.0, 0.0), 2.0, VIEW, (200, 200)) is None
    flat = ((0.0, 0.0), (40.0, 0.0), (80.0, 0.0), (40.0, 0.0))  # collinear corners
    assert footprint_region(cells, (0.0, 0.0), 2.0, flat, (200, 200)) is None
    far = np.array([[500, 500]], dtype=np.int32)  # outside the view
    assert footprint_region(far, (0.0, 0.0), 2.0, VIEW, (200, 200)) is None


def test_bounded_read_agrees_with_the_full_read_on_a_large_footprint():
    frame = np.full((600, 600, 3), 40, dtype=np.uint8)
    frame[100:500, 100:500] = (200, 40, 40)
    full_mask = np.zeros((600, 600), dtype=bool)
    full_mask[100:500, 100:500] = True
    region = MaskRegion.from_full(full_mask)
    assert region.area == 160000
    a = color_from_mask_m6(frame, region)
    b = color_from_mask_m6_bounded(frame, region, max_pixels=2000)
    assert a and b and "red" in a["color"] and "red" in b["color"]
    small = MaskRegion.from_full(full_mask[:, :] & np.pad(np.ones((20, 20), bool), ((100, 480), (100, 480))))
    assert color_from_mask_m6_bounded(frame, small, max_pixels=2000) == color_from_mask_m6(frame, small)
