"""A SAM concept mask splits into its instances, and a frame emits at most its cap.

SAM 3 returns one mask per concept with no instance separation, so
``split_into_instances`` cuts a mask into its 8-connected components: the
largest always stays, a smaller one stays unless it is speckle (under
``max(min_area_px, 10% of the class's median clean-mask area)``) or mostly
under another detection's primary. A mask none of whose components projects
is emitted whole (the union fallback), and a frame emits at most
``max_per_step`` detections, in mask order.
"""

from __future__ import annotations

import numpy as np

from worlds.perception.sam import detect_client as dc
from worlds.util.mask_region import MaskRegion

FRAME = (60, 60)


def _mask(*boxes: tuple[int, int, int, int]) -> MaskRegion:
    """One region over the frame holding each ``(r0, c0, rows, cols)`` box."""
    full = np.zeros(FRAME, dtype=bool)
    for r0, c0, rows, cols in boxes:
        full[r0 : r0 + rows, c0 : c0 + cols] = True
    return MaskRegion.from_full(full)


# Three components: 100 px, 40 px and a 4 px speck.
THREE = ((2, 2, 10, 10), (30, 30, 5, 8), (50, 50, 2, 2))


def _areas(parts) -> list[int]:
    return [p.area for p in parts]


def test_a_mask_keeps_its_largest_component_first_and_drops_speckle():
    parts = dc.split_into_instances(_mask(*THREE), min_area_px=32)
    assert _areas(parts) == [100, 40]
    assert parts[1].bbox == (30, 30, 34, 37)  # each part re-boxed to its own extent


def test_one_component_comes_back_as_it_was():
    region = _mask((5, 5, 3, 3))
    assert dc.split_into_instances(region, min_area_px=32) == [region]


def test_the_speckle_floor_rises_with_the_classs_median_mask():
    parts = dc.split_into_instances(_mask(*THREE), ref_area_px=1000.0, min_area_px=32)
    assert _areas(parts) == [100]  # 10% of 1000 px is a 100 px floor


def test_a_component_mostly_under_another_primary_is_dropped():
    coverage = np.zeros(FRAME, dtype=np.int32)
    coverage[30:35, 30:35] = 1  # 25 of the 40 px component's pixels
    parts = dc.split_into_instances(_mask(*THREE), min_area_px=32, coverage_count=coverage)
    assert _areas(parts) == [100]
    coverage[30:35, 30:34] = 0  # 5 of 40: kept
    coverage[30:35, 34] = 1
    parts = dc.split_into_instances(_mask(*THREE), min_area_px=32, coverage_count=coverage)
    assert _areas(parts) == [100, 40]


def _client(max_per_step: int) -> dc.SamDetectClient:
    return dc.SamDetectClient(concept_provider=None, score_threshold=0.3, min_area_px=32,
                              max_per_step=max_per_step, sahi_overlap=0.2, sahi_nms_iou=0.5)


def test_a_mask_none_of_whose_parts_projects_is_packed_whole(monkeypatch):
    client = _client(8)
    whole = _mask(*THREE)
    monkeypatch.setattr(client, "_pack", lambda region, *_a, **_k: "whole" if region is whole else None)
    packs, fallback = client._split_and_pack((whole, "car", 0.9), obs=None, class_ref={},
                                             coverage_by_label={})
    assert (packs, fallback) == ([], "whole")

    monkeypatch.setattr(client, "_pack", lambda region, *_a, **_k: region.area)
    packs, fallback = client._split_and_pack((whole, "car", 0.9), obs=None, class_ref={},
                                             coverage_by_label={})
    assert (packs, fallback) == ([100, 40], None)


def test_a_frame_emits_in_mask_order_up_to_its_cap():
    pass2 = [([], "a_whole"), ([], None), (["b1", "b2"], None), (["c1"], None)]
    assert _client(8)._emit_under_cap(pass2, n_decoded=4) == ["a_whole", "b1", "b2", "c1"]
    assert _client(2)._emit_under_cap(pass2, n_decoded=4) == ["a_whole", "b1"]
    assert _client(1)._emit_under_cap(pass2, n_decoded=4) == ["a_whole"]
