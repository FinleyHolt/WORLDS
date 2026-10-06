"""A detection's class is a graph category, the one its OSM feature files under.

``resolve_class_hint`` turns a segmenter label into the class a runtime node
carries, which ``search_features`` filters by ``category=`` beside the
prior's nodes and the 3D matcher gates on. Its vocabulary is the prior's
(``osm_prior.CATEGORIES``), and a label that names an OSM feature lands
where ``category_of`` files that feature, so a detected pool and the mapped
pool beside it answer the same ``category=``.
"""

from __future__ import annotations

import pytest

from worlds.perception.class_hint import _load_map, resolve_class_hint
from worlds.sws.osm_prior import CATEGORIES, category_of


def test_every_class_a_label_can_take_is_a_graph_category():
    assert set(_load_map().values()) <= set(CATEGORIES)
    assert resolve_class_hint("an object nobody listed") in CATEGORIES


@pytest.mark.parametrize(
    "label, osm_row",
    [
        ("swimming pool", {"leisure": "swimming_pool"}),
        ("pool", {"leisure": "swimming_pool"}),
        ("park", {"leisure": "park"}),
        ("playground", {"leisure": "playground"}),
        ("stadium", {"leisure": "stadium"}),
        ("sports field", {"leisure": "pitch"}),
        ("fountain", {"amenity": "fountain"}),
        ("building", {"building": "yes"}),
        ("road", {"highway": "residential"}),
        ("parking lot", {"amenity": "parking"}),
        ("river", {"waterway": "river"}),
        ("tree", {"natural": "tree"}),
        ("cemetery", {"landuse": "cemetery"}),
        ("grass", {"landuse": "grass"}),
        ("lawn", {"landuse": "grass"}),
        ("meadow", {"landuse": "meadow"}),
        ("tennis court", {"leisure": "pitch", "sport": "tennis"}),
        ("office building", {"building": "office"}),
        ("garage", {"building": "garage"}),
        ("parking area", {"amenity": "parking"}),
        ("car", {}),
    ],
)
def test_a_label_files_where_its_osm_feature_does(label, osm_row):
    assert resolve_class_hint(label) == category_of(osm_row)
