"""A tool call's arguments are bent to the schema's declared types before
dispatch, so a model that sends a boolean where the contract says a list of
relation names loses the call's intent, never the Reasoner. A flag or a
number sent as a string means its value; a list sent as one item or a map
means its items."""

from worlds.search.reasoning.tool_dispatch import coerce_tool_args


def test_include_relations_bool_and_scalar_forms():
    assert coerce_tool_args("get_feature_context", {"feature_id": "roads_5", "include_relations": True})["include_relations"] == ["contains", "overlaps", "adjacent"]
    assert coerce_tool_args("get_feature_context", {"feature_id": "roads_5", "include_relations": False})["include_relations"] == []
    assert coerce_tool_args("get_feature_context", {"feature_id": "roads_5", "include_relations": None})["include_relations"] == []
    assert coerce_tool_args("get_feature_context", {"feature_id": "roads_5", "include_relations": "adjacent"})["include_relations"] == ["adjacent"]
    assert coerce_tool_args("get_feature_context", {"feature_id": "roads_5", "include_relations": ["adjacent"]})["include_relations"] == ["adjacent"]


def test_numeric_strings_and_unknown_tools_pass_through():
    out = coerce_tool_args("get_feature_context", {"feature_id": "roads_5", "within_m": "50"})
    assert out["within_m"] == 50.0
    assert coerce_tool_args("no_such_tool", {"x": True}) == {"x": True}
    assert coerce_tool_args("get_feature_context", "not a dict") == {}


def test_a_boolean_or_integer_sent_as_a_string_means_its_value():
    def ctx(**args):
        return coerce_tool_args("get_feature_context", {"feature_id": "roads_5", **args})

    for said, meant in ((" Yes ", True), ("true", True), ("1", True),
                        ("no", False), ("0", False), ("", False), ("FALSE", False)):
        assert ctx(include_short_side_neighbors=said)["include_short_side_neighbors"] is meant, said
    assert ctx(include_short_side_neighbors="maybe")["include_short_side_neighbors"] == "maybe"
    top = ctx(within_top_k="5")["within_top_k"]
    assert top == 5 and isinstance(top, int)
    assert ctx(within_top_k="five")["within_top_k"] == "five"
    assert coerce_tool_args("search_features", {"min_cell_count": "12", "radius_m": "7.5"}) == {
        "min_cell_count": 12, "radius_m": 7.5}


def test_a_list_argument_sent_as_a_scalar_or_a_map_is_its_items():
    def ctx(**args):
        return coerce_tool_args("get_feature_context", {"feature_id": "roads_5", **args})

    assert ctx(related_to="buildings_1")["related_to"] == ["buildings_1"]
    assert ctx(related_to={"a": "buildings_1", "b": "parking_2"})["related_to"] == ["buildings_1", "parking_2"]
    assert ctx(within_categories=True)["within_categories"] == []  # no members to mean
    assert ctx(within_categories=None, within_m=12)["within_categories"] == []
    assert ctx(within_m=12)["within_m"] == 12  # already fits
