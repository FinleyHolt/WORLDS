"""The Judge reads a detection's label and colour, as the Reasoners do.

A detection's graph class is the OSM class its label maps to (a car, a
person and a vehicle are all ``pois``), so the Judge's neighbours block read
every detection as ``detected_0 class=pois`` while the Reasoner's stop
packet showed ``label='car'``. The neighbours block now carries the label
and the colour votes from the same node fields the stop packet reads.
Vacuity floor: a map feature's row is unchanged.
"""

from __future__ import annotations

from worlds.search.reasoning.candidate_aggregator import build_runtime_neighbours_block
from worlds.sws.graph.model import MapObject, ObjectGraph


def test_a_detection_reaches_the_judge_with_its_label_and_colour():
    car = MapObject(id="detected_0", class_name="pois", name=None, tags={"label": "car"},
                    centroid=(12, 12), bbox=(11, 11, 13, 13), cell_count=9, orientation=None,
                    provenance="detected", confidence=0.9,
                    semantic_attributes={"color": {"red": 3, "white": 1}})
    lot = MapObject(id="parking_0", class_name="parking", name=None, tags={}, centroid=(14, 14),
                    bbox=(10, 10, 18, 18), cell_count=81, orientation=None)
    graph = ObjectGraph(nodes={"detected_0": car, "parking_0": lot}, edges={}, cell_size_m=2.0)
    place = {"detected_0": (25.0, 25.0), "parking_0": (29.0, 29.0)}
    block = build_runtime_neighbours_block(
        [("buildings_1", (20.0, 20.0))], graph, radius_m=80.0, world_xy_resolver=place.get)
    (car_row,) = [line for line in block.splitlines() if "detected_0" in line]
    assert "detected_0 class=pois label='car' colour=red 75%, white 25% over 4 views world_xy=" in car_row
    (lot_row,) = [line for line in block.splitlines() if "parking_0" in line]
    assert "parking_0 class=parking world_xy=" in lot_row and "label=" not in lot_row
