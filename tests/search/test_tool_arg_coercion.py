"""A tool call's arguments are bent to the schema's declared types before
dispatch, so a model that sends a boolean where the contract says a list of
relation names loses the call's intent, never the Reasoner."""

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
