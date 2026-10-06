"""A Judge's second pass names graph objects and nothing about the view.

The paper's extension "adds stops over the requested objects": a stop is a
north-up nadir view centred on the object, so the Judge's request carries
a ``target_fid`` (and a sentence on what the look would resolve) and no
view intent, face, altitude or heading. The runner reads only the fields
the schema allows, so a stray altitude or an unknown alias key shapes no
stop. Vacuity floor: the request below carries every retired field and the
runner appends exactly one stop.
"""

from __future__ import annotations

import types

from worlds.bench import run_citynav as rc
from worlds.bench.feature_tour import FeatureTour
from worlds.search.reasoning import judge


def test_the_decision_schema_asks_only_for_the_object():
    items = judge._DECISION_SCHEMA_BOTH["properties"]["viewpoints_to_revisit"]["items"]
    assert set(items["properties"]) == {"target_fid", "rationale"}
    assert items["required"] == ["target_fid"]
    served = judge._JUDGE_SYSTEM_PROMPT + str(judge._DECISION_SCHEMA_BOTH)
    for retired in ("view_intent", "view_face", "view_spec", "view_from_fid", "range_hint"):
        assert retired not in served


def test_the_runner_reads_only_the_schemas_fields():
    tour = FeatureTour.empty()
    loop = types.SimpleNamespace(runtime_graph=types.SimpleNamespace(
        nodes={"buildings_7": types.SimpleNamespace(centroid=(10.0, 20.0))},
    ))
    xy = rc._apply_judge_extension(
        search_loop=loop, feature_tour=tour,
        viewpoints=[
            {"target_fid": "buildings_7", "altitude_m": 40.0, "heading_deg": 90.0,
             "view_intent": "side", "view_face": "north"},
            {"fid": "buildings_7"},
        ],
        bounds_tuple=(0.0, 0.0, 200.0, 200.0), cell_size_m=2.0,
    )
    assert xy == (41.0, 21.0)
    (stop,) = tour.viewpoints
    assert (stop.altitude_m, stop.heading_deg) == (None, None)
