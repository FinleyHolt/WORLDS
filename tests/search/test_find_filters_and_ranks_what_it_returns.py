"""Find returns what its filters admit, best first.

``search_features`` (the graph tool a Reasoner calls as Find) composes its
filters with AND: a category keeps only that category, open-vocab ("building"
finds the tile's ``buildings``), on every path including an anchored one; an
anchor keeps what stands in the asked relation to it (a weaker relation
includes the stronger: ``adjacent`` includes ``overlaps`` and ``contains``),
within a radius of it, or in a direction from it (a cardinal and the wedge on
each side), and with several anchors only what satisfies every one, each row
then placed from every anchor; an anchor id the graph does not hold is named
in an error. A text query ranks: the exact name first,
wherever the index holds it; a query no row carries every word of is tried
fuzzily, under the same open-vocab category, and one nothing carries says
which words matched nothing.

The block is baked from features by the bake's own builder, so the relations
are the bake's edges.
"""

from __future__ import annotations

import json
import uuid

import pytest

from worlds.search.llm.tools import ToolContext, search_features
from worlds.search.llm.tools.schemas import TOOL_SCHEMAS
from worlds.sws.graph import build_object_graph, load_graph, save_graph

GRID = (60, 60)


def _block(rows: range, cols: range) -> list[list[int]]:
    return [[r, c] for r in rows for c in cols]


#: Larger row is north. The lot spans rows and columns 20-35.
FEATURES = {
    "parking": [{"cells": _block(range(20, 36), range(20, 36)), "amenity": "parking"}],
    "buildings": [
        {"cells": _block(range(36, 42), range(24, 31)), "building": "yes", "name": "Oak House"},  # north of the lot, touching
        {"cells": _block(range(26, 30), range(26, 30)), "building": "kiosk", "name": "Elm Kiosk"},  # inside the lot
        {"cells": _block(range(25, 31), range(50, 56)), "building": "yes", "name": "Ash House"},  # far east
        {"cells": _block(range(8, 13), range(40, 46)), "building": "garage", "name": "Garage Row Oak"},
        {"cells": _block(range(2, 6), range(2, 6)), "building": "garage", "name": "Oak Garage Works"},
        {"cells": _block(range(50, 54), range(50, 54)), "building": "garage", "name": "Oak Garage"},
    ],
    "roads": [{"cells": _block(range(19, 20), range(10, 56)), "highway": "residential", "name": "Oak Street"}],
}


@pytest.fixture
def ctx(tmp_path) -> ToolContext:
    """The block as a run reads it: baked, written, loaded back."""
    stem = str(tmp_path / "block")
    save_graph(build_object_graph(FEATURES, cell_size_m=2.0, grid_shape=GRID), stem)
    graph = load_graph(stem)
    # A tile name of its own: the token weights are this tile's alone.
    return ToolContext(features=FEATURES, graph=graph,
                       cell_size_m=2.0, tile_name=f"t::{uuid.uuid4().hex}")


def _ids(rows: list[dict]) -> list[str]:
    return [r["id"] for r in rows if "id" in r]


def _named(ctx, name: str) -> str:
    (fid,) = [f for f, n in ctx.graph.nodes.items() if n.name == name]
    return fid


def test_a_category_keeps_only_that_category_open_vocab(ctx):
    every = set(ctx.graph.nodes)
    buildings = {f for f in every if f.startswith("buildings_")}
    assert set(_ids(search_features(ctx, category="buildings"))) == buildings
    assert set(_ids(search_features(ctx, category="building"))) == buildings
    assert _ids(search_features(ctx, category="Roads")) == ["roads_0"]
    assert search_features(ctx, category="helipads") == []


def test_an_anchor_keeps_its_relations_the_weaker_including_the_stronger(ctx):
    oak, elm = _named(ctx, "Oak House"), _named(ctx, "Elm Kiosk")
    adjacent = search_features(ctx, anchor_feature_id="parking_0", relation="adjacent")
    assert set(_ids(adjacent)) == {oak, elm, "roads_0"}
    assert {r["id"]: r["relation"] for r in adjacent}[elm] in ("contains", "overlaps")
    assert _ids(search_features(ctx, anchor_feature_id="parking_0", relation="contains")) == [elm]
    # The category holds on the anchored path too.
    near = search_features(ctx, anchor_feature_id="parking_0", relation="adjacent", category="buildings")
    assert set(_ids(near)) == {oak, elm}
    assert _ids(search_features(ctx, anchor_feature_id="parking_0", relation="adjacent",
                                direction="north")) == [oak]
    assert search_features(ctx, anchor_feature_id="parking_0", relation="beside") == []


def test_an_anchored_row_is_placed_from_the_anchor(ctx):
    ash = _named(ctx, "Ash House")
    east = {r["id"]: r for r in search_features(ctx, anchor_feature_id="parking_0", direction="east")}
    assert ash in east and _named(ctx, "Oak House") not in east and "parking_0" not in east
    row = east[ash]
    assert row["cardinal_direction"] == "east" and 80.0 <= row["bearing_deg"] <= 100.0
    lot, house = ctx.graph.nodes["parking_0"].centroid, ctx.graph.nodes[ash].centroid
    want = round(((house[0] - lot[0]) ** 2 + (house[1] - lot[1]) ** 2) ** 0.5 * 2.0, 1)
    assert row["distance_m"] == want


def test_a_radius_keeps_what_stands_within_it_nearest_first(ctx):
    rows = search_features(ctx, anchor_feature_id="parking_0", radius_m=30.0)
    ids = _ids(rows)
    assert "parking_0" not in ids and _named(ctx, "Elm Kiosk") in ids
    assert _named(ctx, "Ash House") not in ids  # some 50 m east
    assert all(r["distance_m"] <= 30.0 for r in rows)


COMPASS = ("north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest")


def test_a_relation_a_radius_and_a_direction_compose_with_and(ctx):
    """Each anchored filter keeps what it keeps alone, whichever others are
    set; a direction means one thing with or without a relation, the wedge
    named and the one on each side of it."""
    oak, elm = _named(ctx, "Oak House"), _named(ctx, "Elm Kiosk")

    def ids(**filters) -> set[str]:
        return set(_ids(search_features(ctx, anchor_feature_id="parking_0", **filters)))

    adjacent, within_20, within_30 = ids(relation="adjacent"), ids(radius_m=20.0), ids(radius_m=30.0)
    # Oak House is adjacent to the lot, its centroid 22 m from the lot's.
    assert ids(relation="adjacent", radius_m=20.0) == adjacent & within_20 == {elm, "roads_0"}
    assert ids(radius_m=30.0, direction="north") == within_30 & ids(direction="north") == {oak}
    # Oak House stands north of the lot: a diagonal admits the cardinal beside it.
    assert ids(relation="adjacent", direction="northeast") == {oak}
    for d in COMPASS:
        toward = ids(direction=d)
        assert ids(relation="adjacent", direction=d) == adjacent & toward, d
        assert ids(radius_m=30.0, direction=d) == within_30 & toward, d
        assert ids(relation="adjacent", radius_m=20.0, direction=d) == adjacent & within_20 & toward, d
    # Against every anchor: south of the lot and of Ash House, within 50 m of both.
    ash, garage_row = _named(ctx, "Ash House"), _named(ctx, "Garage Row Oak")
    both = search_features(ctx, anchor_feature_id=["parking_0", ash], radius_m=50.0, direction="south")
    assert set(_ids(both)) == {"roads_0", garage_row}


def test_several_anchors_keep_what_satisfies_every_one(ctx):
    oak, elm, ash = _named(ctx, "Oak House"), _named(ctx, "Elm Kiosk"), _named(ctx, "Ash House")
    garage_row = _named(ctx, "Garage Row Oak")
    both = search_features(ctx, anchor_feature_id=["parking_0", ash], radius_m=50.0)
    alone = _ids(search_features(ctx, anchor_feature_id="parking_0", radius_m=50.0))
    assert set(alone) == {oak, elm, "roads_0", garage_row, ash}
    # Nearest to the anchors on average first; neither anchor is its own neighbour.
    assert _ids(both) == [elm, "roads_0", garage_row]
    for row in both:
        assert set(row["distance_m_by_anchor"]) == {"parking_0", ash}
        assert all(d <= 50.0 for d in row["distance_m_by_anchor"].values())
    # A list a model's serialiser quoted is the list; an unknown id is named.
    quoted = search_features(ctx, anchor_feature_id=json.dumps(["parking_0", ash]), radius_m=50.0)
    assert _ids(quoted) == _ids(both)
    (unknown,) = search_features(ctx, anchor_feature_id=["parking_0", "buildings_99"],
                                 relation="adjacent", direction="north")
    assert unknown["error"].startswith("unknown anchor id(s): buildings_99;")


def test_the_exact_name_leads_wherever_the_index_holds_it(ctx):
    ranked = _ids(search_features(ctx, query="oak garage"))
    assert ranked[0] == _named(ctx, "Oak Garage")
    assert set(ranked[1:3]) == {_named(ctx, "Oak Garage Works"), _named(ctx, "Garage Row Oak")}


def test_a_query_no_row_carries_is_tried_fuzzily_then_named(ctx):
    fuzzy = _ids(search_features(ctx, query="Oak Hause"))
    assert fuzzy and fuzzy[0] == _named(ctx, "Oak House")
    # The retry reads the category as the first try does, open-vocab.
    for category in ("buildings", "building", "Building"):
        assert _ids(search_features(ctx, query="Oak Hause", category=category))[0] == _named(ctx, "Oak House")
    assert _ids(search_features(ctx, query="Oak Hause", category="road")) == ["roads_0"]
    # A row matching only some of the words carries its score, as the served
    # description of the query says.
    (street,) = search_features(ctx, query="Oak Street zzz")
    assert street["id"] == "roads_0" and 0.9 < street["score"] < 1.0
    served = TOOL_SCHEMAS[0]["input_schema"]["properties"]["query"]["description"]
    assert "retried fuzzily" in served and "only some of the words" in served and "`score`" in served
    (note,) = search_features(ctx, query="zeppelin hangar")
    assert note["note"] == "some query words are on no feature"
    assert set(note["tokens_matching_nothing"]) == {"zeppelin", "hangar"}


def test_the_provenance_filter_keeps_its_rows_before_the_cut():
    """Twenty-five prior buildings stand nearer the park than the one runtime
    detection; Find's twenty-row cut applies after the provenance filter, so
    an anchored search for runtime objects returns the detection."""
    from tests.wire import map_object
    from worlds.sws.graph.model import ObjectGraph

    nodes = [map_object("leisure_0", (25, 25), cls="leisure", half=1)]
    nodes += [map_object(f"buildings_{i}", (26 + i % 5, 26 + i // 5), half=0) for i in range(25)]
    nodes.append(map_object("detected_1", (40, 40), cls="car", half=1, provenance="detected"))
    graph = ObjectGraph(nodes={n.id: n for n in nodes}, edges={}, cell_size_m=2.0)
    ctx = ToolContext(features={}, graph=graph, tile_name="t::provenance-cut", cell_size_m=2.0)
    rows = search_features(ctx, anchor_feature_id="leisure_0", radius_m=100.0, provenance_filter="runtime")
    assert [(r["id"], r["provenance_state"]) for r in rows] == [("detected_1", "runtime")]
    assert len(search_features(ctx, anchor_feature_id="leisure_0", radius_m=100.0)) == 20


def test_an_empty_search_names_why_it_kept_nothing(ctx):
    """The filters note only when one feature carries every word; words that
    sit on different features get their own note; the filters hint names
    every filter kind."""
    big = {"anchor_feature_id": "parking_0", "radius_m": 100000.0}
    (split,) = search_features(ctx, query="Elm Ash", **big)
    assert split == {
        "note": "no one feature carries every word of the query",
        "query": "Elm Ash",
        "hint": "search the words separately, or drop one",
    }
    (filtered,) = search_features(ctx, query="Ash House", min_cell_count=10**7)
    assert filtered["note"] == "features carry every word of the query, but none passes the other filters"
    for kind in ("category", "anchor", "radius_m", "direction", "relation", "orientation",
                 "size", "provenance_filter"):
        assert kind in filtered["hint"], kind
    served = TOOL_SCHEMAS[0]["description"]
    assert "different features" in served


def test_a_colour_query_ranks_a_detection_by_its_most_observed_colour():
    """A detection votes a colour per view; Find ranks it by the colour most
    views saw, so a car three views read as a confident red leads a car one
    view read as a middling red, whatever its first view read."""
    from tests.wire import map_object
    from worlds.sws.graph.model import ObjectGraph

    tags = {"source_tier": "sam3_1_image", "label": "car"}
    nodes = [
        map_object("detected_0", (20, 20), cls="pois", half=1, provenance="detected", name="car",
                   tags=tags, semantic_attributes={
                       "color": {"red 0.60 / gray 0.40": 1, "red 0.90 / gray 0.10": 3},
                       "color_conf": {"0.200": 1, "0.900": 3}}),
        map_object("detected_1", (40, 40), cls="pois", half=1, provenance="detected", name="car",
                   tags=tags, semantic_attributes={
                       "color": {"red 0.70 / gray 0.30": 1}, "color_conf": {"0.500": 1}}),
    ]
    graph = ObjectGraph(nodes={n.id: n for n in nodes}, edges={}, cell_size_m=2.0)
    ctx = ToolContext(features={}, graph=graph, tile_name="t::detection-colour",
                      cell_size_m=2.0)
    assert _ids(search_features(ctx, query="red car")) == ["detected_0", "detected_1"]


def test_text_search_reads_names_and_tag_values_not_row_metadata(tmp_path):
    """A row's provenance (``source``, every ``source_*`` tag, ``osm_id``) and a
    detection's colour read (``color``, ``color_conf``) are not text a query
    can hit: "osm", "way", a bare id digit or a confidence digit finds
    nothing, on a map row or a detection, while a name or tag word still
    does, and a colour word still ranks."""
    from tests.wire import map_object

    features = {"buildings": [{"cells": _block(range(2, 6), range(2, 6)), "building": "yes",
                               "name": "Elm House", "source": "osm", "osm_id": "('way', 4242)",
                               "source_tag": "laser measured ground survey",
                               "source_name": "View from road"}]}
    stem = str(tmp_path / "block")
    save_graph(build_object_graph(features, cell_size_m=2.0, grid_shape=GRID), stem)
    graph = load_graph(stem)
    graph.nodes["detected_0"] = map_object(
        "detected_0", (40, 40), cls="pois", half=1, provenance="detected", name="car",
        tags={"source_tier": "sam3_1_image", "label": "car", "source_ref": "bing"},
        semantic_attributes={"color": {"red": 1}, "color_conf": {"0.734": 1}})
    ctx = ToolContext(features=features, graph=graph, cell_size_m=2.0,
                      tile_name=f"t::{uuid.uuid4().hex}")
    assert _ids(search_features(ctx, query="elm house")) == ["buildings_0"]
    assert _ids(search_features(ctx, query="car")) == ["detected_0"]
    assert _ids(search_features(ctx, query="red car")) == ["detected_0"]
    for meta in ("osm", "way", "4242", "prebake", "sam3_1_image", "7", "0.734",
                 "ground", "survey", "view", "bing"):
        assert _ids(search_features(ctx, query=meta)) == [], meta
