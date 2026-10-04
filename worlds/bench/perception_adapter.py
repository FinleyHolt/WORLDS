"""CityRefer objects → ``GTObject`` seeds for the gt_perfect diagnostic tier.

The one module that knows both the CityRefer schema and the perfect sensor.
Reads ``object_type`` / ``position`` / ``contour`` / ``dimension`` / ``id``
and the offline colour table; ``name`` and ``descriptions`` are read nowhere
here, so no catalogue identity reaches the reasoner.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from worlds.bench.adapter import CityRefObject
from worlds.perception.class_hint import resolve_class_hint
from worlds.perception.synthetic import GTObject

log = logging.getLogger(__name__)

#: CityRefer ``object_type`` -> the class noun the graph node is named by.
#: A class noun, never the CityRefer name: the runtime sets the node name
#: from ``det.label`` and ``search_features`` surfaces it.
_CLASS_NOUN_BY_TYPE: dict[str, str] = {
    "Building": "building",
    "Wall": "wall",
    "Bridge": "bridge",
    "TrafficRoad": "road",
    "Rail": "rail",
    "Footpath": "footpath",
    "Parking": "parking",
    "Water": "water",
    "HighVegetation": "vegetation",
    "Ground": "ground",
    "StreetFurniture": "street_furniture",
    "Car": "car",
    "Bike": "bike",
}


def citynav_to_gt_perfect_objects(
    cityref_objects: list[CityRefObject],
    color_table: dict[str, dict] | None = None,
) -> list[GTObject]:
    """Flatten CityRefer objects to ``GTObject`` seeds.

    ``color_table`` is this map's ``{object_id: {"color", "color_conf"}}``
    sub-table; a missing row leaves ``attributes`` empty (masks only).
    """
    table = color_table or {}
    out: list[GTObject] = []
    for obj in cityref_objects:
        label = _CLASS_NOUN_BY_TYPE.get(str(obj.object_type)) or (
            str(obj.object_type).lower() or "object"
        )
        out.append(
            GTObject(
                world_xy=(float(obj.position[0]), float(obj.position[1])),
                label=label,
                class_hint=resolve_class_hint(label),
                object_type=str(obj.object_type),
                id=int(obj.id),
                contour=list(obj.contour) or None,
                attributes=dict(table.get(str(obj.id), {})),
                dimension=(
                    tuple(float(d) for d in obj.dimension)
                    if obj.dimension is not None
                    else None
                ),
            )
        )
    return out


def load_gt_color_table(path: str | None, map_name: str) -> dict[str, dict]:
    """This map's sub-table of the offline GT colour table, or ``{}``.

    The file is ``{map_name: {object_id: {"color", "color_conf"}}}``
    (``worlds/bench/build_gt_color_table.py``). An unset or missing path
    degrades the tier to masks only, with a warning; it never raises.
    """
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        log.warning("gt_perfect: color_table_path %s missing -> masks only", path)
        return {}
    try:
        raw = json.loads(p.read_text())
    except (OSError, ValueError) as exc:
        log.warning("gt_perfect: unreadable colour table %s (%s) -> masks only", path, exc)
        return {}
    table = raw.get(map_name) or {}
    log.info("gt_perfect: loaded %d GT colours for %s", len(table), map_name)
    return table
